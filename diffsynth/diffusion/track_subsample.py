"""
Sparse-supervision augmentation for Track4D v1.5.

At training time, optionally subsample a dense track-validity mask to a target
density and fill the now-invalid pixels in the dense track tensor. The mask
returned controls which pixels contribute to loss (via the existing
track_valid_mask plumbing in
`diffsynth/diffusion/loss.py`); the inpainted fill exists only so the dense
track field is model-friendly -- the loss is already masked to the
originally-kept pixels. For modality-forcing-style sparse supervision,
`inpaint_mode="gaussian"` fills unsupervised points with isotropic Gaussian
noise so the model does not learn nearest-fill geometry as a fake target.

Calibration use: subsample dense Kubric GT to e.g. 5% density, train, compare
against the unmodified dense run on the same scenes. If the curves track
closely, the masked-supervision plumbing is correct and the same loss path is
safe to enable on natively sparse datasets (PointOdyssey, Dynamic Replica,
TAP-Vid).

See docs/2026-05-14_trackcraft3r_sparse_supervision_mechanism.md for design
notes and validation order.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch


def _coerce_mask_4d(mask: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    """Return (B,T,H,W) bool mask and a flag indicating whether batch was added."""
    if mask.dim() == 3:
        return mask.bool().unsqueeze(0), True
    if mask.dim() == 4:
        return mask.bool(), False
    raise ValueError(f"track_valid_mask must be (T,H,W) or (B,T,H,W); got {tuple(mask.shape)}")


def _coerce_track_5d(track: torch.Tensor) -> Tuple[torch.Tensor, bool]:
    """Return (B,C,T,H,W) tensor and a flag indicating whether batch was added."""
    if track.dim() == 4:
        return track.unsqueeze(0), True
    if track.dim() == 5:
        return track, False
    raise ValueError(f"track must be (C,T,H,W) or (B,C,T,H,W); got {tuple(track.shape)}")


def subsample_valid_mask(
    track_valid_mask: torch.Tensor,
    density: float,
    query_frame_idx: int = 0,
    seed: Optional[int] = None,
    sampling_mask: Optional[torch.Tensor] = None,
    sampling_mode: str = "random",
) -> torch.Tensor:
    """
    Amodal-anchored random subsample of a per-pixel validity mask.

    In the default "random" mode, a pixel is kept in the output mask iff:
      1. it was valid at the query frame in the input mask, AND
      2. it passes a Bernoulli(density) random draw.

    In "dynamic_mask" and "dynamic_motion" modes, the same target density is
    sampled from the query-frame intersection of valid pixels and sampling_mask.
    The Bernoulli probability is rescaled so density remains relative to all
    valid query pixels, not only the dynamic candidate set.

    The kept set is then expanded amodally across all T frames so the loss
    supervises through later-frame occlusion. This mirrors TrackCraft3R's
    frame-0 amodal anchor (`train.py:454-456`).

    Args:
        track_valid_mask: bool/float mask, (T,H,W) or (B,T,H,W).
        density: fraction of query-frame-valid pixels to keep, in [0, 1].
        query_frame_idx: anchor frame index. Clamped to [0, T-1].
        seed: optional RNG seed for reproducibility.
        sampling_mask: optional candidate mask, same shape as track_valid_mask.
        sampling_mode: "random", "dynamic_mask", or "dynamic_motion".

    Returns:
        Mask with the same shape as input.
    """
    sampling_mode = str(sampling_mode or "random").strip().lower()
    dynamic_modes = {"dynamic_mask", "dynamic_motion"}
    if density >= 1.0 and sampling_mode not in dynamic_modes:
        return track_valid_mask.bool()
    if density <= 0.0:
        return torch.zeros_like(track_valid_mask, dtype=torch.bool)

    mask4d, added_batch = _coerce_mask_4d(track_valid_mask)
    b, t, h, w = mask4d.shape
    device = mask4d.device

    qf = max(0, min(t - 1, int(query_frame_idx)))
    query_valid = mask4d[:, qf, :, :]  # (B, H, W)
    sampling4d = None
    if sampling_mask is not None:
        sampling4d, _ = _coerce_mask_4d(sampling_mask)
        if sampling4d.shape != mask4d.shape:
            raise ValueError(
                f"sampling_mask shape {tuple(sampling4d.shape)} must match "
                f"track_valid_mask shape {tuple(mask4d.shape)}"
            )
    if sampling_mode in dynamic_modes and sampling4d is None:
        raise ValueError(f"sampling_mode={sampling_mode!r} requires sampling_mask")
    if sampling_mode not in {"random", *dynamic_modes}:
        raise ValueError(
            f"Unknown sampling_mode={sampling_mode!r}. "
            "Expected 'random', 'dynamic_mask', or 'dynamic_motion'."
        )

    gen: Optional[torch.Generator] = None
    if seed is not None:
        gen = torch.Generator(device=device)
        gen.manual_seed(int(seed))

    out = torch.zeros_like(mask4d)
    for bi in range(b):
        u = torch.rand((h, w), device=device, generator=gen)
        candidates = query_valid[bi]
        keep_prob = float(density)
        if sampling_mode in dynamic_modes:
            candidates = candidates & sampling4d[bi, qf, :, :]
            candidate_count = int(candidates.sum().item())
            valid_count = int(query_valid[bi].sum().item())
            if candidate_count <= 0 or valid_count <= 0:
                keep = torch.zeros((h, w), dtype=torch.bool, device=device)
                out[bi] = keep.unsqueeze(0).expand(t, h, w)
                continue
            if density >= 1.0:
                keep_prob = 1.0
            else:
                keep_prob = min(1.0, float(density) * float(valid_count) / float(candidate_count))
        keep = candidates & (u < keep_prob)
        out[bi] = keep.unsqueeze(0).expand(t, h, w)

    if added_batch:
        return out.squeeze(0)
    return out


def inpaint_track_nearest(
    track: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Per-frame nearest-valid inpainting of `track` at pixels where `valid_mask=False`.

    Uses scipy's exact Euclidean distance transform; runs on CPU. For typical
    Track4D v1.5 resolutions (288x288, 49 frames, B=1-4) this is fast enough
    to run in the dataloader path.

    If a frame has zero valid pixels, the frame is left as-is (the loss will
    mask everything anyway).

    Args:
        track: float, (C,T,H,W) or (B,C,T,H,W).
        valid_mask: bool, (T,H,W) or (B,T,H,W); broadcast-compatible with track.

    Returns:
        Filled track tensor with the same shape, dtype, and device as input.
    """
    from scipy.ndimage import distance_transform_edt  # local import to avoid hard dep at module load

    track5d, added_batch_t = _coerce_track_5d(track)
    mask4d, added_batch_m = _coerce_mask_4d(valid_mask)

    b_t = track5d.shape[0]
    b_m = mask4d.shape[0]
    if b_t != b_m:
        raise ValueError(
            f"Batch mismatch: track batch={b_t}, mask batch={b_m}. "
            "Both must be (B,*) with the same B (or both unbatched)."
        )

    track_np = track5d.detach().to(dtype=torch.float32, device="cpu").numpy()
    mask_np = mask4d.detach().to(device="cpu").numpy().astype(bool)

    b, c, t, h, w = track_np.shape
    for bi in range(b):
        for ti in range(t):
            m = mask_np[bi, ti]
            if m.all() or not m.any():
                continue
            _, (iy, ix) = distance_transform_edt(~m, return_indices=True)
            for ci in range(c):
                src = track_np[bi, ci, ti]
                track_np[bi, ci, ti] = src[iy, ix]

    filled = torch.from_numpy(track_np).to(device=track.device, dtype=track.dtype)
    if added_batch_t:
        filled = filled.squeeze(0)
    return filled


def inpaint_track_linear(
    track: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    """
    Per-frame piecewise-linear interpolation from valid sparse track pixels.

    This is the irregular-grid analogue of bilinear interpolation: kept pixels
    are triangulated in image space, dropped pixels inside the convex hull are
    linearly interpolated, and pixels outside the hull fall back to nearest
    valid fill. Kept pixels are restored exactly after interpolation.
    """
    from scipy.interpolate import griddata
    from scipy.ndimage import distance_transform_edt

    track5d, added_batch_t = _coerce_track_5d(track)
    mask4d, _added_batch_m = _coerce_mask_4d(valid_mask)

    b_t = track5d.shape[0]
    b_m = mask4d.shape[0]
    if b_t != b_m:
        raise ValueError(
            f"Batch mismatch: track batch={b_t}, mask batch={b_m}. "
            "Both must be (B,*) with the same B (or both unbatched)."
        )

    track_np = track5d.detach().to(dtype=torch.float32, device="cpu").numpy()
    mask_np = mask4d.detach().to(device="cpu").numpy().astype(bool)

    b, c, t, h, w = track_np.shape
    yy, xx = np.mgrid[0:h, 0:w]
    grid_points = np.stack([yy.reshape(-1), xx.reshape(-1)], axis=-1)

    for bi in range(b):
        for ti in range(t):
            m = mask_np[bi, ti]
            if m.all() or not m.any():
                continue
            if int(m.sum()) < 3:
                _, (iy, ix) = distance_transform_edt(~m, return_indices=True)
                for ci in range(c):
                    src = track_np[bi, ci, ti]
                    track_np[bi, ci, ti] = src[iy, ix]
                continue

            points = np.stack(np.nonzero(m), axis=-1)
            _, (iy, ix) = distance_transform_edt(~m, return_indices=True)
            for ci in range(c):
                src = track_np[bi, ci, ti]
                nearest = src[iy, ix]
                linear = griddata(
                    points,
                    src[m],
                    grid_points,
                    method="linear",
                    fill_value=np.nan,
                ).reshape(h, w)
                filled = np.where(np.isfinite(linear), linear, nearest)
                filled[m] = src[m]
                track_np[bi, ci, ti] = filled

    filled = torch.from_numpy(track_np).to(device=track.device, dtype=track.dtype)
    if added_batch_t:
        filled = filled.squeeze(0)
    return filled


def inpaint_track_gaussian(
    track: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    std: float = 1.0,
    mean: float = 0.0,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """Fill invalid track pixels with iid isotropic Gaussian noise.

    This mirrors sparse depth diffusion supervision: invalid/unsupervised
    positions stay out of the explicit loss mask, while their dense target
    values are random noise rather than zero or copied geometry.
    """
    track5d, added_batch_t = _coerce_track_5d(track)
    mask4d, _added_batch_m = _coerce_mask_4d(valid_mask)

    if track5d.shape[0] != mask4d.shape[0]:
        raise ValueError(
            f"Batch mismatch: track batch={track5d.shape[0]}, mask batch={mask4d.shape[0]}. "
            "Both must be (B,*) with the same B (or both unbatched)."
        )
    if track5d.shape[2:] != mask4d.shape[1:]:
        raise ValueError(
            f"Spatial/temporal mismatch: track {tuple(track5d.shape)} vs mask {tuple(mask4d.shape)}"
        )

    gen: Optional[torch.Generator] = None
    if seed is not None:
        gen = torch.Generator(device=track.device)
        gen.manual_seed(int(seed))

    noise = torch.randn(
        track5d.shape,
        device=track.device,
        dtype=track.dtype,
        generator=gen,
    )
    noise = noise * float(std) + float(mean)
    valid_bc = mask4d[:, None].to(device=track.device, dtype=torch.bool)
    filled = torch.where(valid_bc, track5d, noise)
    if added_batch_t:
        filled = filled.squeeze(0)
    return filled


def apply_track_subsample_and_inpaint(
    track: torch.Tensor,
    track_valid_mask: Optional[torch.Tensor],
    density: float,
    inpaint_mode: str = "nearest",
    gaussian_std: float = 1.0,
    query_frame_idx: int = 0,
    seed: Optional[int] = None,
    sampling_mask: Optional[torch.Tensor] = None,
    sampling_mode: str = "random",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    One-shot wrapper: subsample mask to `density`, optionally inpaint.

    Args:
        track: (C,T,H,W) or (B,C,T,H,W) float.
        track_valid_mask: (T,H,W) or (B,T,H,W) bool/float, or None (treated as all-valid).
        density: fraction in [0, 1]. >=1.0 is a no-op (returns inputs).
        inpaint_mode: "nearest", "linear", "gaussian", or "none".
        gaussian_std: Standard deviation for isotropic Gaussian invalid fill.
        query_frame_idx: amodal anchor frame.
        seed: RNG seed.
        sampling_mask: optional candidate mask for non-random sampling modes.
        sampling_mode: "random" or "dynamic_mask".

    Returns:
        (track_filled, new_valid_mask) -- shapes match the corresponding inputs.
    """
    sampling_mode_norm = str(sampling_mode or "random").strip().lower()
    inpaint_mode_norm = str(inpaint_mode or "nearest").strip().lower()
    gaussian_modes = {"gaussian", "isotropic_gaussian", "noise", "random"}
    dynamic_modes = {"dynamic_mask", "dynamic_motion"}
    if density >= 1.0 and sampling_mode_norm not in dynamic_modes:
        if track_valid_mask is None:
            # Caller may want a real mask back; build one from track shape.
            if track.dim() == 5:
                _, _, t, h, w = track.shape
                m = torch.ones((track.shape[0], t, h, w), dtype=torch.bool, device=track.device)
            else:
                _, t, h, w = track.shape
                m = torch.ones((t, h, w), dtype=torch.bool, device=track.device)
            return track, m
        mask = track_valid_mask.bool()
        if inpaint_mode_norm in gaussian_modes and bool((~mask).any()):
            return inpaint_track_gaussian(track, mask, std=float(gaussian_std), seed=seed), mask
        return track, mask

    if track_valid_mask is None:
        if track.dim() == 5:
            _, _, t, h, w = track.shape
            track_valid_mask = torch.ones((track.shape[0], t, h, w), dtype=torch.bool, device=track.device)
        else:
            _, t, h, w = track.shape
            track_valid_mask = torch.ones((t, h, w), dtype=torch.bool, device=track.device)

    new_mask = subsample_valid_mask(
        track_valid_mask=track_valid_mask,
        density=float(density),
        query_frame_idx=int(query_frame_idx),
        seed=seed,
        sampling_mask=sampling_mask,
        sampling_mode=sampling_mode,
    )

    if inpaint_mode_norm == "none":
        return track, new_mask
    if inpaint_mode_norm == "nearest":
        return inpaint_track_nearest(track, new_mask), new_mask
    if inpaint_mode_norm == "linear":
        return inpaint_track_linear(track, new_mask), new_mask
    if inpaint_mode_norm in gaussian_modes:
        return inpaint_track_gaussian(track, new_mask, std=float(gaussian_std), seed=seed), new_mask
    raise ValueError(
        f"Unknown inpaint_mode={inpaint_mode!r}. Expected 'none', 'nearest', 'linear', or 'gaussian'."
    )
