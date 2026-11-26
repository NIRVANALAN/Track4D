from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Optional, Tuple, List

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
import imageio


@dataclass(frozen=True)
class V2VSlices:
    cond_latents: torch.Tensor
    target_latents: torch.Tensor
    cond_slice: Tuple[Any, ...]
    target_slice: Tuple[Any, ...]
    # For 3-way split (multi-modality):
    # - NVS:      target_rgb_latents=target_rgb, target_depth_latents=target_depth
    # - Tracking: target_rgb_latents=target_track, target_depth_latents=target_track_video
    # For 4-way split (track_depth):
    # - target_rgb_latents=target_rgb, target_track_latents=target_track, target_depth_latents=target_depth
    target_rgb_latents: Optional[torch.Tensor] = None
    target_track_latents: Optional[torch.Tensor] = None
    target_depth_latents: Optional[torch.Tensor] = None
    target_rgb_slice: Optional[Tuple[Any, ...]] = None
    target_track_slice: Optional[Tuple[Any, ...]] = None
    target_depth_slice: Optional[Tuple[Any, ...]] = None
    num_domains: int = 2


def _mkdir(path: str) -> str:
    os.makedirs(path, exist_ok=True)
    return path


def _write_mp4(frames, save_path: str, fps: int = 16, quality: int = 5) -> None:
    writer = imageio.get_writer(save_path, fps=int(fps), quality=int(quality))
    try:
        for frame in frames:
            writer.append_data(np.asarray(frame))
    finally:
        writer.close()


def _maybe_truncate_frames(frames, max_frames: Optional[int]):
    if max_frames is None:
        return frames
    max_frames = int(max_frames)
    if max_frames <= 0:
        return frames[:0]
    return frames[:max_frames]


def _build_column_labels(
    *,
    v2v_concat_mode: str,
    multimodality_nvs: bool,
    multimodality_tracking: bool,
    has_xyz_cond: bool,
    has_query_impulse: bool,
    has_absolute_track: bool,
    has_depth_secondary: bool = False,
    channel_condition_label: Optional[str] = None,
    has_error_map: bool = False,
) -> List[str]:
    if v2v_concat_mode in {"none", "rgb_only"}:
        labels = ["rgb_input", "rgb_input_xt", "pred_tracking"]
        if has_absolute_track:
            labels.append("tgt_absolute_gt")
        if has_error_map:
            labels.append("tgt_abs_error")
        return labels

    if v2v_concat_mode == "channel":
        labels = []
        if channel_condition_label:
            labels.append(channel_condition_label)
        labels.append("tgt_residual_gt" if has_absolute_track else "x0_gt")
        if has_xyz_cond:
            labels.append("xyz_reference")
        if has_query_impulse:
            labels.append("query_impulse")
        labels.extend(
            ["tgt_residual_noisy", "pred_residual"]
            if has_absolute_track else
            ["xt", "x0_hat"]
        )
        if has_absolute_track:
            labels.append("tgt_absolute_gt")
        if has_error_map:
            labels.append("tgt_abs_error")
        return labels

    labels = ["src_rgb"]
    if has_xyz_cond:
        labels.append("xyz_reference")
    if has_query_impulse:
        labels.append("query_impulse")

    if multimodality_nvs:
        labels.extend(
            [
                "tgt_rgb_gt",
                "tgt_depth_gt",
                "tgt_rgb_noisy",
                "tgt_depth_noisy",
                "tgt_rgb_denoised",
                "tgt_depth_denoised",
            ]
        )
        return labels

    if multimodality_tracking:
        sec_gt = "depth_gt" if has_depth_secondary else "tgt_track_video_gt"
        sec_noisy = "depth_noisy" if has_depth_secondary else "tgt_track_video_noisy"
        sec_denoised = "depth_denoised" if has_depth_secondary else "tgt_track_video_denoised"
        if has_absolute_track:
            labels.extend(
                [
                    "tgt_track_residual_gt",
                    "tgt_track_residual_noisy",
                    "tgt_track_residual_denoised",
                    sec_gt,
                    sec_noisy,
                    sec_denoised,
                    "tgt_track_absolute_gt",
                ]
            )
        else:
            labels.extend(
                [
                    "tgt_track_gt",
                    "tgt_track_noisy",
                    "tgt_track_denoised",
                    sec_gt,
                    sec_noisy,
                    sec_denoised,
                ]
            )
        return labels

    if has_absolute_track:
        labels.extend(
            [
                "tgt_residual_gt",
                "tgt_residual_noisy",
                "tgt_residual_denoised",
                "tgt_absolute_gt",
            ]
        )
    else:
        labels.extend(["tgt_gt", "tgt_noisy", "tgt_denoised"])
    return labels


def _draw_column_captions(frame: Image.Image, labels: List[str]) -> Image.Image:
    if not labels:
        return frame
    w, h = frame.size
    n = len(labels)
    if n <= 1 or w < n:
        return frame

    footer_h = max(20, min(40, h // 9))
    out = Image.new("RGB", (w, h + footer_h), color=(0, 0, 0))
    out.paste(frame, (0, 0))
    draw = ImageDraw.Draw(out)
    font = ImageFont.load_default()
    col_w = w / float(n)
    def _text_size(text: str) -> tuple[int, int]:
        if hasattr(draw, "textbbox"):
            bbox = draw.textbbox((0, 0), text, font=font)
            return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])
        return draw.textsize(text, font=font)

    for i, raw in enumerate(labels):
        x0 = int(round(i * col_w))
        x1 = int(round((i + 1) * col_w))
        if i > 0:
            draw.line([(x0, h), (x0, h + footer_h)], fill=(80, 80, 80), width=1)
        text = str(raw).replace("_", " ")
        max_text_w = max(12, (x1 - x0) - 8)
        while len(text) > 3:
            tw, _th = _text_size(text)
            if tw <= max_text_w:
                break
            text = text[:-4] + "..."
        tw, th = _text_size(text)
        tx = x0 + max(2, ((x1 - x0) - tw) // 2)
        ty = h + max(1, (footer_h - th) // 2)
        draw.text((tx, ty), text, fill=(230, 230, 230), font=font)
    return out


def _colorize_depth_frame(arr: np.ndarray, vmin: float = None, vmax: float = None) -> np.ndarray:
    """
    Apply turbo colormap to a single decoded depth frame (H, W, 3).
    Since depth is stored as 3-channel replicated, average channels first.
    Uses p2/p98 percentile for robust normalization. Invalid regions (near-zero) are black.
    """
    depth = arr.astype(np.float32).mean(axis=2)  # (H, W)
    # Treat near-zero as invalid (VAE-decoded background)
    valid = depth > (depth.max() * 0.01 + 1e-6)
    if not valid.any():
        return np.zeros_like(arr)
    if vmin is None:
        vmin = float(np.percentile(depth[valid], 2))
    if vmax is None:
        vmax = float(np.percentile(depth[valid], 98))
    if vmax - vmin < 1e-6:
        vmax = vmin + 1.0
    depth_norm = np.clip((depth - vmin) / (vmax - vmin), 0, 1)
    colored = cv2.applyColorMap((depth_norm * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
    colored[~valid] = 0  # black for invalid regions
    return colored


def _colorize_depth_frames(frames: List[Image.Image]) -> List[Image.Image]:
    """Apply turbo depth colorization with consistent normalization across frames."""
    arrays = [np.array(f).astype(np.float32).mean(axis=2) for f in frames]
    # Compute global p2/p98 across all frames for consistent colorization
    all_depths = np.concatenate([a.ravel() for a in arrays])
    valid_all = all_depths > (all_depths.max() * 0.01 + 1e-6)
    if valid_all.any():
        vmin = float(np.percentile(all_depths[valid_all], 2))
        vmax = float(np.percentile(all_depths[valid_all], 98))
    else:
        vmin, vmax = 0.0, 1.0
    return [Image.fromarray(_colorize_depth_frame(np.array(f), vmin=vmin, vmax=vmax)) for f in frames]


def _input_video_to_pil_frames(pipe, video: Any) -> Optional[List[Image.Image]]:
    """
    Convert the original pipeline input video to RGB frames for debug panels.

    This intentionally bypasses VAE decoding. Track4D debug runs may replace
    the Wan VAE decoder head with an XYZ/residual head, so decoding RGB
    condition latents through the current VAE can make the "rgb_input" panel
    gray or otherwise non-RGB.
    """
    if video is None:
        return None

    if isinstance(video, list) and all(isinstance(frame, Image.Image) for frame in video):
        return [frame.convert("RGB") for frame in video]

    if torch.is_tensor(video):
        if video.ndim == 4:
            return pipe.vae_output_to_video(video, pattern="C T H W", min_value=-1, max_value=1)
        if video.ndim == 5:
            return pipe.vae_output_to_video(video, pattern="B C T H W", min_value=-1, max_value=1)

    return None


def _resize_track_mask_to_tensor(mask: Any, target: torch.Tensor) -> Optional[torch.Tensor]:
    """Return bool mask shaped (B,T,H,W), resized to decoded tensor resolution."""
    if mask is None:
        return None
    try:
        if not torch.is_tensor(mask):
            mask_t = torch.as_tensor(mask)
        else:
            mask_t = mask
        mask_t = mask_t.detach().to(device=target.device)
        if mask_t.ndim == 5:
            # Accept (B,1,T,H,W) or (B,C,T,H,W); any channel marks valid.
            mask_t = mask_t.bool().any(dim=1)
        elif mask_t.ndim == 4:
            mask_t = mask_t.bool()
        elif mask_t.ndim == 3:
            mask_t = mask_t.bool().unsqueeze(0)
        else:
            return None
        b, _c, t, h, w = target.shape
        if int(mask_t.shape[0]) != int(b):
            if int(mask_t.shape[0]) == 1:
                mask_t = mask_t.expand(b, -1, -1, -1)
            else:
                return None
        if tuple(mask_t.shape[1:]) != (int(t), int(h), int(w)):
            mask_t = torch.nn.functional.interpolate(
                mask_t.float().unsqueeze(1),
                size=(int(t), int(h), int(w)),
                mode="nearest",
            ).squeeze(1).bool()
        return mask_t
    except Exception:
        return None


def _absolute_track_error_frames(
    pred_abs: torch.Tensor,
    gt_abs: torch.Tensor,
    valid_mask: Optional[torch.Tensor],
    *,
    max_frames: Optional[int] = None,
) -> tuple[List[Image.Image], dict]:
    """
    Build per-pixel absolute-track L2 error frames from decoded tensors.

    The tensors are decoded VAE outputs in the model's normalized coordinate
    space, so this is a visual training/debug error rather than metric-space EPE.
    """
    with torch.no_grad():
        if int(pred_abs.shape[1]) > 3:
            pred_abs = pred_abs[:, :3]
        if int(gt_abs.shape[1]) > 3:
            gt_abs = gt_abs[:, :3]
        err = torch.linalg.norm((pred_abs - gt_abs).float(), dim=1)  # (B,T,H,W)
        if valid_mask is not None:
            valid = valid_mask.bool()
        else:
            valid = torch.ones_like(err, dtype=torch.bool)
        valid_err = err[valid]
        if valid_err.numel() > 0:
            vmax = float(torch.quantile(valid_err.detach().flatten(), 0.95).cpu().item())
            mean = float(valid_err.detach().mean().cpu().item())
            p95 = float(torch.quantile(valid_err.detach().flatten(), 0.95).cpu().item())
        else:
            vmax, mean, p95 = 1.0, 0.0, 0.0
        if not np.isfinite(vmax) or vmax <= 1e-8:
            vmax = 1.0

        err_np = err[0].detach().cpu().numpy()
        valid_np = valid[0].detach().cpu().numpy().astype(bool)

    frames: List[Image.Image] = []
    t = int(err_np.shape[0])
    if max_frames is not None and int(max_frames) > 0:
        t = min(t, int(max_frames))
    for i in range(t):
        norm = np.clip(err_np[i] / float(vmax), 0.0, 1.0)
        colored = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
        colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
        colored[~valid_np[i]] = 0
        frames.append(Image.fromarray(colored))
    return frames, {"mean": mean, "p95": p95, "vmax": float(vmax)}


def _normalized_delta_debug_frames(
    pipe,
    x0_hat: torch.Tensor,
    inputs_shared: dict,
    *,
    track_query_idx: int,
    tiled: bool,
    tile_size,
    tile_stride,
    max_frames: Optional[int],
    valid_mask_source,
):
    """
    Render GT residual + absolute-track debug frames in the SAME
    normalized_delta / metric space the explicit loss operates in.

    In normalized_delta explicit training the diffusion target x0 is the
    signed_log residual encoding, while the model output x0_hat is trained so
    that decode(x0_hat) ~= gt_track_scaled / condition_scale (linear
    normalized_delta). Decoding x0 as the "gt residual" would put the GT column
    in a different normalization than the pred column, and adding x0+xyz in
    latent space corrupts the absolute track (nonlinear VAE + mixed spaces).

    This returns frames computed consistently:
    - gt_residual  = (track / condition_scale).clamp(-1,1)
    - pred_residual = decode(x0_hat).clamp(-1,1)            (the displayed col)
    - absolute      = residual_in_metric + xyz_cond[query]  (pixel-space add)

    Returns dict or None (None -> caller keeps legacy decode(x0) behavior).
    """
    space = str(inputs_shared.get("explicit_motion_loss_space", "") or "")
    weight = float(inputs_shared.get("explicit_motion_loss_weight", 0.0) or 0.0)
    if space != "normalized_delta" or weight <= 0.0:
        return None
    try:
        from diffsynth.diffusion.loss import (
            _condition_query_radius_scale,
            _coerce_bcthw,
            _coerce_mask_b1thw,
        )

        track = _coerce_bcthw(inputs_shared.get("track"), name="track")
        xyz_cond = _coerce_bcthw(inputs_shared.get("xyz_video_cond"), name="xyz_video_cond")
        if track is None or xyz_cond is None:
            return None

        pred_norm = decode_latents_to_tensor(
            pipe, x0_hat, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride
        ).float()
        if int(pred_norm.shape[1]) > 3:
            pred_norm = pred_norm[:, :3]
        track = track.float().to(pred_norm.device)
        xyz_cond = xyz_cond.float().to(pred_norm.device)
        if tuple(track.shape) != tuple(pred_norm.shape) or tuple(xyz_cond.shape[-2:]) != tuple(pred_norm.shape[-2:]):
            return None
        b, c, t, h, w = pred_norm.shape

        mode = str(inputs_shared.get("explicit_motion_loss_condition_scale_mode", "xyz_query_radius") or "xyz_query_radius")
        mult = float(inputs_shared.get("explicit_motion_loss_condition_scale_multiplier", 0.01) or 0.01)
        quant = float(inputs_shared.get("explicit_motion_loss_condition_scale_quantile", 0.95) or 0.95)
        min_s = float(inputs_shared.get("explicit_motion_loss_condition_scale_min", 1e-4) or 1e-4)
        max_s = float(inputs_shared.get("explicit_motion_loss_condition_scale_max", 1.0) or 1.0)
        xyz_valid = _coerce_mask_b1thw(
            inputs_shared.get("xyz_video_valid_mask"), batch=b, t=t, h=h, w=w
        ).to(pred_norm.device)
        if mode == "xyz_query_radius":
            scale = _condition_query_radius_scale(
                xyz_cond, xyz_valid, inputs_shared,
                multiplier=mult, quantile=quant, min_scale=min_s, max_scale=max_s,
            )
        else:
            scale = torch.full((b, 1, 1, 1, 1), float(mult), device=pred_norm.device).clamp(min=min_s, max=max_s)

        gt_residual_norm = (track / scale).clamp(-1.0, 1.0)
        pred_residual_norm = pred_norm.clamp(-1.0, 1.0)

        q = max(0, min(int(track_query_idx), t - 1))
        xyz_query = xyz_cond[:, :, q:q + 1]
        gt_abs = track + xyz_query
        pred_abs = pred_residual_norm * scale + xyz_query

        gt_residual_frames = _maybe_truncate_frames(
            pipe.vae_output_to_video(gt_residual_norm, min_value=-1, max_value=1), max_frames
        )
        with torch.no_grad():
            flat = gt_abs[0].reshape(int(c), -1).float()
            lo = float(torch.quantile(flat, 0.02, dim=1).min().item())
            hi = float(torch.quantile(flat, 0.98, dim=1).max().item())
        if (not np.isfinite(lo)) or (not np.isfinite(hi)) or (hi - lo) < 1e-6:
            lo, hi = -1.0, 1.0
        gt_abs_frames = _maybe_truncate_frames(
            pipe.vae_output_to_video(gt_abs, min_value=lo, max_value=hi), max_frames
        )
        valid_mask = _resize_track_mask_to_tensor(valid_mask_source, gt_abs)
        abs_error_frames, abs_error_stats = _absolute_track_error_frames(
            pred_abs, gt_abs, valid_mask, max_frames=max_frames
        )
        return {
            "gt_residual_frames": gt_residual_frames,
            "gt_abs_frames": gt_abs_frames,
            "abs_error_frames": abs_error_frames,
            "abs_error_stats": abs_error_stats,
        }
    except Exception as e:
        print(f"  ⚠ normalized_delta debug frames failed, falling back to decode(x0): {e}")
        return None


def _direct_residual_metric_debug_frames(
    pipe,
    x0_hat: torch.Tensor,
    inputs_shared: dict,
    *,
    track_query_idx: int,
    tiled: bool,
    tile_size,
    tile_stride,
    max_frames: Optional[int],
    valid_mask_source,
):
    """
    Render direct residual debug frames in the same metric residual space as eval.

    The normal debug path decodes x0/x0_hat through the VAE head. For direct
    residual training with target scaling (for example metric_constant=0.5m),
    decode(x0) is not a metric displacement image, so the GT residual panel can
    look nearly gray even when the supervised motion is nonzero. This mirrors
    the overfit residual diagnostic video instead:
    - GT residual: inputs_shared["track"] * common_scale, valid non-query points
    - pred residual: decode(x0_hat), inverted through target_scale/gain, then
      multiplied by common_scale
    - shared GT-valid p95 meter scale for GT and pred
    """
    space = str(inputs_shared.get("explicit_motion_loss_space", "") or "")
    weight = float(inputs_shared.get("explicit_motion_loss_weight", 0.0) or 0.0)
    if space != "direct" or weight <= 0.0:
        return None
    try:
        from diffsynth.diffusion.loss import (
            _coerce_bcthw,
            _coerce_mask_b1thw,
            _common_scale_b1111,
            _direct_residual_target_scale,
        )

        gt_track_scaled = _coerce_bcthw(inputs_shared.get("track"), name="track")
        if gt_track_scaled is None:
            return None

        pred_loss_space = decode_latents_to_tensor(
            pipe, x0_hat, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride
        ).float()
        if int(pred_loss_space.shape[1]) > 3:
            pred_loss_space = pred_loss_space[:, :3]
        gt_track_scaled = gt_track_scaled.float().to(pred_loss_space.device)
        if tuple(gt_track_scaled.shape) != tuple(pred_loss_space.shape):
            return None

        b, _c, t, h, w = pred_loss_space.shape
        gt_valid = _coerce_mask_b1thw(
            valid_mask_source,
            batch=b,
            t=t,
            h=h,
            w=w,
        ).to(device=pred_loss_space.device)
        q = max(0, min(int(track_query_idx), int(t) - 1))
        gt_valid_nonquery = gt_valid.clone()
        gt_valid_nonquery[:, :, q] = False

        xyz_cond = _coerce_bcthw(inputs_shared.get("xyz_video_cond"), name="xyz_video_cond", expected_batch=b)
        xyz_valid = None
        if xyz_cond is not None:
            xyz_cond = xyz_cond.float().to(device=pred_loss_space.device)
            xyz_valid = _coerce_mask_b1thw(
                inputs_shared.get("xyz_video_valid_mask"),
                batch=b,
                t=t,
                h=h,
                w=w,
            ).to(device=pred_loss_space.device)

        target_scale = _direct_residual_target_scale(
            xyz_cond,
            xyz_valid,
            inputs_shared,
            mode=str(inputs_shared.get("explicit_motion_loss_target_scale_mode", "none") or "none"),
            batch=b,
            t=t,
        ).to(device=pred_loss_space.device, dtype=pred_loss_space.dtype)
        target_gain = float(inputs_shared.get("explicit_motion_loss_target_gain", 1.0) or 1.0)
        if target_gain <= 0.0:
            target_gain = 1.0
        pred_scaled = (pred_loss_space / float(target_gain)) * target_scale

        common_scale = _common_scale_b1111(
            inputs_shared.get("common_scale"),
            batch=b,
            device=pred_loss_space.device,
            dtype=pred_loss_space.dtype,
        )
        if common_scale is None:
            return None
        gt_res_metric = gt_track_scaled * common_scale
        pred_res_metric = pred_scaled * common_scale
        err_metric = torch.linalg.norm((pred_res_metric - gt_res_metric).float(), dim=1, keepdim=True)

        valid_bc = gt_valid_nonquery.expand(-1, 3, -1, -1, -1)
        gt_vals = gt_res_metric.detach().abs()[valid_bc]
        vmax = float(torch.quantile(gt_vals.float(), 0.95).cpu().item()) if gt_vals.numel() > 0 else 1.0
        if not np.isfinite(vmax) or vmax <= 1e-8:
            vmax = 1.0
        err_vals = err_metric.detach()[gt_valid_nonquery]
        emax = float(torch.quantile(err_vals.float(), 0.95).cpu().item()) if err_vals.numel() > 0 else 1.0
        if not np.isfinite(emax) or emax <= 1e-8:
            emax = 1.0

        def _residual_frames(vec_metric: torch.Tensor, mask_b1thw: torch.Tensor) -> List[Image.Image]:
            vec = vec_metric[0, :3].detach().float().cpu().permute(1, 2, 3, 0).numpy()
            mask = mask_b1thw[0, 0].detach().cpu().numpy().astype(bool)
            frames: List[Image.Image] = []
            n = int(vec.shape[0])
            if max_frames is not None and int(max_frames) > 0:
                n = min(n, int(max_frames))
            for ti in range(n):
                rgb = np.clip((vec[ti] / float(vmax)) * 0.5 + 0.5, 0.0, 1.0)
                rgb = (rgb * 255.0 + 0.5).astype(np.uint8)
                rgb[~mask[ti]] = 0
                frames.append(Image.fromarray(rgb))
            return frames

        def _error_frames() -> List[Image.Image]:
            err = err_metric[0, 0].detach().float().cpu().numpy()
            mask = gt_valid_nonquery[0, 0].detach().cpu().numpy().astype(bool)
            frames: List[Image.Image] = []
            n = int(err.shape[0])
            if max_frames is not None and int(max_frames) > 0:
                n = min(n, int(max_frames))
            for ti in range(n):
                norm = np.clip(err[ti] / float(emax), 0.0, 1.0)
                colored = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
                colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
                colored[~mask[ti]] = 0
                frames.append(Image.fromarray(colored))
            return frames

        pred_mask = torch.isfinite(pred_res_metric[:, :3]).all(dim=1, keepdim=True)
        gt_residual_frames = _residual_frames(gt_res_metric, gt_valid_nonquery)
        pred_residual_frames = _residual_frames(pred_res_metric, pred_mask)
        abs_error_frames = _error_frames()

        gt_abs_frames = None
        if xyz_cond is not None and tuple(xyz_cond.shape) == tuple(gt_track_scaled.shape):
            gt_abs_scaled = gt_track_scaled + xyz_cond[:, :, q:q + 1]
            with torch.no_grad():
                flat = gt_abs_scaled[0, :3].reshape(3, -1).float()
                lo = float(torch.quantile(flat, 0.02, dim=1).min().item())
                hi = float(torch.quantile(flat, 0.98, dim=1).max().item())
            if (not np.isfinite(lo)) or (not np.isfinite(hi)) or (hi - lo) < 1e-6:
                lo, hi = -1.0, 1.0
            gt_abs_frames = _maybe_truncate_frames(
                pipe.vae_output_to_video(gt_abs_scaled, min_value=lo, max_value=hi),
                max_frames,
            )

        valid_err = err_metric.detach()[gt_valid_nonquery]
        mean = float(valid_err.float().mean().cpu().item()) if valid_err.numel() > 0 else 0.0
        return {
            "gt_residual_frames": gt_residual_frames,
            "pred_residual_frames": pred_residual_frames,
            "gt_abs_frames": gt_abs_frames,
            "abs_error_frames": abs_error_frames,
            "abs_error_stats": {"mean": mean, "p95": float(emax), "vmax": float(emax), "residual_vmax_m": float(vmax)},
        }
    except Exception as e:
        print(f"  ⚠ direct residual metric debug frames failed, falling back to decode(x0): {e}")
        return None


def _signed_log_norm_debug_frames(
    pipe,
    x0_hat: torch.Tensor,
    inputs_shared: dict,
    *,
    track_query_idx: int,
    tiled: bool,
    tile_size,
    tile_stride,
    max_frames: Optional[int],
    valid_mask_source,
    pred_norm_override: Optional[torch.Tensor] = None,
):
    """
    Render the signed-log explicit residual targets used by README/ratio resets.

    The legacy debug path decodes x0/xt/x0_hat latents directly. For
    signed_log_norm explicit supervision, the meaningful comparison is:
      target = clamp(sign(track_scaled) * log1p(abs(track_scaled)) * K, -1, 1)
      pred   = decode(x0_hat).clamp(-1, 1)
    This branch keeps the display in that exact bounded loss space.
    """
    space = str(inputs_shared.get("explicit_motion_loss_space", "") or "")
    weight = float(inputs_shared.get("explicit_motion_loss_weight", 0.0) or 0.0)
    if space not in {"signed_log_norm", "vae_norm", "normalized_signed_log", "signed_log_ratio", "4rc_ratio", "trackcraft3r_ratio"} or weight <= 0.0:
        return None
    try:
        from diffsynth.diffusion.loss import (
            _coerce_bcthw,
            _coerce_mask_b1thw,
            _signed_log_ratio_target_and_decode_context,
        )

        gt_track_scaled = _coerce_bcthw(inputs_shared.get("track"), name="track")
        if gt_track_scaled is None:
            return None

        if pred_norm_override is not None:
            # Stage-A pixel-token dual-stream: pred is the decoded track tokens
            # (ratio-K space) from forward_dual_stream, NOT a VAE decode of x0_hat.
            pred_norm = pred_norm_override.float()
        else:
            pred_norm = decode_latents_to_tensor(
                pipe, x0_hat, tiled=tiled, tile_size=tile_size, tile_stride=tile_stride
            ).float()
        if int(pred_norm.shape[1]) > 3:
            pred_norm = pred_norm[:, :3]
        gt_track_scaled = gt_track_scaled.float().to(pred_norm.device)
        if tuple(gt_track_scaled.shape) != tuple(pred_norm.shape):
            return None

        b, _c, t, h, w = pred_norm.shape
        gt_valid = _coerce_mask_b1thw(
            valid_mask_source,
            batch=b,
            t=t,
            h=h,
            w=w,
        ).to(device=pred_norm.device)
        q = max(0, min(int(track_query_idx), int(t) - 1))
        gt_valid_nonquery = gt_valid.clone()
        gt_valid_nonquery[:, :, q] = False

        k = float(inputs_shared.get("residual_log_scale_factor", 3.0) or 3.0)
        if space in {"signed_log_ratio", "4rc_ratio", "trackcraft3r_ratio"}:
            gt_norm, gt_valid_nonquery, _xyz_query, _query_log, _scale = _signed_log_ratio_target_and_decode_context(
                gt_track_scaled=gt_track_scaled,
                gt_valid=gt_valid,
                inputs=inputs_shared,
                k=float(k),
            )
        else:
            gt_norm = torch.sign(gt_track_scaled) * torch.log1p(gt_track_scaled.abs()) * float(k)
            gt_norm = gt_norm.clamp(-1.0, 1.0)
            pred_norm = pred_norm.clamp(-1.0, 1.0)

        err = torch.linalg.norm((pred_norm[:, :3] - gt_norm[:, :3]).float(), dim=1, keepdim=True)
        err_vals = err.detach()[gt_valid_nonquery]
        emax = float(torch.quantile(err_vals.float(), 0.95).cpu().item()) if err_vals.numel() > 0 else 1.0
        if not np.isfinite(emax) or emax <= 1e-8:
            emax = 1.0
        mean = float(err_vals.float().mean().cpu().item()) if err_vals.numel() > 0 else 0.0

        def _bounded_frames(vec_norm: torch.Tensor, mask_b1thw: torch.Tensor) -> List[Image.Image]:
            vec = vec_norm[0, :3].detach().float().cpu().permute(1, 2, 3, 0).numpy()
            mask = mask_b1thw[0, 0].detach().cpu().numpy().astype(bool)
            frames: List[Image.Image] = []
            n = int(vec.shape[0])
            if max_frames is not None and int(max_frames) > 0:
                n = min(n, int(max_frames))
            for ti in range(n):
                rgb = np.clip(vec[ti] * 0.5 + 0.5, 0.0, 1.0)
                rgb = (rgb * 255.0 + 0.5).astype(np.uint8)
                rgb[~mask[ti]] = 0
                frames.append(Image.fromarray(rgb))
            return frames

        def _error_frames() -> List[Image.Image]:
            err_np = err[0, 0].detach().float().cpu().numpy()
            mask = gt_valid_nonquery[0, 0].detach().cpu().numpy().astype(bool)
            frames: List[Image.Image] = []
            n = int(err_np.shape[0])
            if max_frames is not None and int(max_frames) > 0:
                n = min(n, int(max_frames))
            for ti in range(n):
                norm = np.clip(err_np[ti] / float(emax), 0.0, 1.0)
                colored = cv2.applyColorMap((norm * 255.0).astype(np.uint8), cv2.COLORMAP_TURBO)
                colored = cv2.cvtColor(colored, cv2.COLOR_BGR2RGB)
                colored[~mask[ti]] = 0
                frames.append(Image.fromarray(colored))
            return frames

        pred_mask = torch.isfinite(pred_norm[:, :3]).all(dim=1, keepdim=True)
        return {
            "gt_residual_frames": _bounded_frames(gt_norm, gt_valid_nonquery),
            "pred_residual_frames": _bounded_frames(pred_norm, pred_mask),
            "abs_error_frames": _error_frames(),
            "abs_error_stats": {
                "mean": mean,
                "p95": float(emax),
                "vmax": float(emax),
                "signed_log_k": float(k),
                "signed_log_space": space,
            },
        }
    except Exception as e:
        print(f"  ⚠ signed-log debug frames failed, falling back to decode(x0): {e}")
        return None


def _build_two_row_frame(
    row1_panels: List[np.ndarray],
    row1_labels: List[str],
    row2_panels: List[np.ndarray],
    row2_labels: List[str],
) -> Image.Image:
    """
    Build a 2-row debug frame.
    Row 1 (reference/inputs) panels are scaled to match the total width of Row 2 (predictions).
    Each row gets its own column labels drawn at the bottom.
    """
    h, w = row2_panels[0].shape[:2]
    row2_total_w = len(row2_panels) * w
    row1_panel_w = row2_total_w // len(row1_panels)

    row1_resized = [
        np.array(Image.fromarray(p).resize((row1_panel_w, h), resample=Image.BILINEAR))
        for p in row1_panels
    ]
    row1_combined = np.concatenate(row1_resized, axis=1)
    # Pad to exact width in case of integer rounding
    if row1_combined.shape[1] < row2_total_w:
        pad_w = row2_total_w - row1_combined.shape[1]
        row1_combined = np.concatenate(
            [row1_combined, np.zeros((h, pad_w, 3), dtype=np.uint8)], axis=1
        )

    row2_combined = np.concatenate(row2_panels, axis=1)

    row1_img = _draw_column_captions(Image.fromarray(row1_combined), row1_labels)
    row2_img = _draw_column_captions(Image.fromarray(row2_combined), row2_labels)

    final = np.concatenate([np.array(row1_img), np.array(row2_img)], axis=0)
    return Image.fromarray(final)


def _build_multi_row_frame(
    rows_panels: List[List[np.ndarray]],
    rows_labels: List[List[str]],
) -> Image.Image:
    """
    Build a stacked debug frame with per-row captions.
    Each row is resized to the same total width so rows can be vertically concatenated.
    """
    if not rows_panels or len(rows_panels) != len(rows_labels):
        raise ValueError("rows_panels and rows_labels must be non-empty and have the same length")

    ref_panel = None
    max_cols = 1
    for row in rows_panels:
        if row:
            ref_panel = row[0]
            max_cols = max(max_cols, len(row))
    if ref_panel is None:
        raise ValueError("At least one panel is required")

    h, w = ref_panel.shape[:2]
    total_w = max_cols * w
    rendered_rows = []
    for panels, labels in zip(rows_panels, rows_labels):
        if not panels:
            continue
        row_panel_w = total_w // len(panels)
        resized = [
            np.array(Image.fromarray(p).resize((row_panel_w, h), resample=Image.BILINEAR))
            for p in panels
        ]
        row_combined = np.concatenate(resized, axis=1)
        if row_combined.shape[1] < total_w:
            pad_w = total_w - row_combined.shape[1]
            row_combined = np.concatenate(
                [row_combined, np.zeros((h, pad_w, 3), dtype=np.uint8)], axis=1
            )
        rendered_rows.append(np.array(_draw_column_captions(Image.fromarray(row_combined), labels)))

    final = np.concatenate(rendered_rows, axis=0)
    return Image.fromarray(final)


def _blank_panel_like(panel: np.ndarray) -> np.ndarray:
    return np.zeros_like(panel, dtype=np.uint8)


def _add_panel_border(panel: np.ndarray, color: tuple[int, int, int], border_px: int = 4) -> np.ndarray:
    out = np.array(panel, copy=True)
    if out.ndim != 3 or out.shape[2] != 3:
        raise ValueError(f"panel must be HxWx3, got shape {tuple(out.shape)}")
    b = max(1, min(int(border_px), out.shape[0] // 2, out.shape[1] // 2))
    out[:b, :, :] = color
    out[-b:, :, :] = color
    out[:, :b, :] = color
    out[:, -b:, :] = color
    return out


def _has_true_xyz_condition(batch_data: dict, inputs_shared: dict) -> bool:
    """Distinguish real XYZ control from impulse-only control latents in debug exports."""
    for source in (batch_data, inputs_shared):
        if not isinstance(source, dict):
            continue
        raw = source.get("use_xyz_video_condition", False)
        if torch.is_tensor(raw):
            if raw.numel() == 1 and bool(raw.detach().cpu().item()):
                return True
        elif bool(raw):
            return True
        if source.get("xyz_video_cond", None) is not None:
            return True
    return False


def _split_v2v_latents(
    input_latents: torch.Tensor,
    v2v_concat_mode: str,
    multimodality_nvs: bool = False,
    multimodality_tracking: bool = False,
    multimodality_track_depth: bool = False,
) -> V2VSlices:
    """
    Split concatenated V2V latents into source and target(s).

    Args:
        input_latents: Concatenated latents
        v2v_concat_mode: 'width' or 'frame'
        multimodality_nvs: If True, expects 3-way split [source | target_rgb | target_depth]
        multimodality_tracking: If True, expects 3-way split [source | target_track | target_track_video]
        multimodality_track_depth: If True, expects 4-way split [source | target_rgb | target_track | target_depth]
        If all False, expects 2-way split [source | target]

    Returns:
        V2VSlices with cond_latents and target_latents, plus optional per-domain splits
    """
    if multimodality_track_depth:
        num_domains = 4
    elif multimodality_nvs or multimodality_tracking:
        num_domains = 3
    else:
        num_domains = 2

    def _w_slice(start, end):
        return (slice(None), slice(None), slice(None), slice(None), slice(start, end))

    def _t_slice(start, end):
        return (slice(None), slice(None), slice(start, end), Ellipsis)

    if v2v_concat_mode == "width":
        if input_latents.shape[4] % num_domains != 0:
            raise ValueError(f"V2V width mode with {num_domains} domains expects width divisible by {num_domains}, got W={input_latents.shape[4]}.")
        s = input_latents.shape[4] // num_domains
        mk = _w_slice
    elif v2v_concat_mode == "frame":
        if input_latents.shape[2] % num_domains != 0:
            raise ValueError(f"V2V frame mode with {num_domains} domains expects frame length divisible by {num_domains}, got T={input_latents.shape[2]}.")
        s = input_latents.shape[2] // num_domains
        mk = _t_slice
    else:
        raise ValueError(f"Unsupported v2v_concat_mode for splitting: {v2v_concat_mode}")

    cond_slice = mk(0, s)
    cond_latents = input_latents[cond_slice]
    target_slice = mk(s, None)

    if multimodality_track_depth:
        # 4-way: [source | target_rgb | target_track | target_depth]
        target_rgb_slice = mk(s, 2 * s)
        target_track_slice = mk(2 * s, 3 * s)
        target_depth_slice = mk(3 * s, 4 * s)
        return V2VSlices(
            cond_latents=cond_latents,
            target_latents=input_latents[target_slice],
            cond_slice=cond_slice,
            target_slice=target_slice,
            target_rgb_latents=input_latents[target_rgb_slice],
            target_track_latents=input_latents[target_track_slice],
            target_depth_latents=input_latents[target_depth_slice],
            target_rgb_slice=target_rgb_slice,
            target_track_slice=target_track_slice,
            target_depth_slice=target_depth_slice,
            num_domains=4,
        )
    elif multimodality_nvs or multimodality_tracking:
        # 3-way: [source | target_rgb | target_depth_or_trackvid]
        target_rgb_slice = mk(s, 2 * s)
        target_depth_slice = mk(2 * s, None)
        return V2VSlices(
            cond_latents=cond_latents,
            target_latents=input_latents[target_slice],
            cond_slice=cond_slice,
            target_slice=target_slice,
            target_rgb_latents=input_latents[target_rgb_slice],
            target_depth_latents=input_latents[target_depth_slice],
            target_rgb_slice=target_rgb_slice,
            target_depth_slice=target_depth_slice,
            num_domains=3,
        )
    else:
        # 2-way: [source | target]
        return V2VSlices(
            cond_latents=cond_latents,
            target_latents=input_latents[target_slice],
            cond_slice=cond_slice,
            target_slice=target_slice,
            num_domains=2,
        )


@torch.no_grad()
def decode_latents_to_video_frames(
    pipe,
    latents: torch.Tensor,
    *,
    tiled: bool = True,
    tile_size: Tuple[int, int] = (30, 52),
    tile_stride: Tuple[int, int] = (15, 26),
    frame_independent_vae: Optional[bool] = None,
):
    def _to_debug_video(decoded: torch.Tensor):
        # A Track3R-confidence decoder head returns 4 channels:
        # XYZ/residual + confidence logit. These debug strips are RGB-like
        # visualizations, so render only the first three geometry channels.
        if int(decoded.shape[1]) > 3:
            decoded = decoded[:, :3]
        return pipe.vae_output_to_video(decoded)

    pipe.load_models_to_device(["vae"])
    if frame_independent_vae is None:
        frame_independent_vae = bool(getattr(pipe, "_debug_frame_independent_vae", False))
    if bool(frame_independent_vae):
        if latents.ndim != 5:
            raise ValueError(f"Expected latents with shape (B,C,T,H,W), got {tuple(latents.shape)}")
        b, c, t, h, w = latents.shape
        frame_latents = latents.permute(0, 2, 1, 3, 4).reshape(b * t, c, 1, h, w).contiguous()
        decoded = pipe.vae.decode(
            frame_latents,
            device=pipe.device,
            tiled=bool(tiled),
            tile_size=tuple(tile_size),
            tile_stride=tuple(tile_stride),
        )
        if int(decoded.shape[2]) != 1:
            raise ValueError(
                "frame_independent_vae debug decode expects one decoded frame per latent frame, "
                f"but VAE returned T={int(decoded.shape[2])} for single-frame latent input."
        )
        out_c, out_h, out_w = int(decoded.shape[1]), int(decoded.shape[3]), int(decoded.shape[4])
        video = decoded.reshape(b, t, out_c, 1, out_h, out_w).squeeze(3).permute(0, 2, 1, 3, 4).contiguous()
        return _to_debug_video(video)

    video = pipe.vae.decode(
        latents,
        device=pipe.device,
        tiled=bool(tiled),
        tile_size=tuple(tile_size),
        tile_stride=tuple(tile_stride),
    )
    return _to_debug_video(video)


@torch.no_grad()
def decode_latents_to_tensor(
    pipe,
    latents: torch.Tensor,
    *,
    tiled: bool = True,
    tile_size: Tuple[int, int] = (30, 52),
    tile_stride: Tuple[int, int] = (15, 26),
    frame_independent_vae: Optional[bool] = None,
) -> torch.Tensor:
    """
    Decode latents to tensor (without converting to PIL frames).

    Returns:
        Decoded tensor in (B, C, T, H, W) format
    """
    pipe.load_models_to_device(["vae"])
    if frame_independent_vae is None:
        frame_independent_vae = bool(getattr(pipe, "_debug_frame_independent_vae", False))
    if bool(frame_independent_vae):
        if latents.ndim != 5:
            raise ValueError(f"Expected latents with shape (B,C,T,H,W), got {tuple(latents.shape)}")
        b, c, t, h, w = latents.shape
        frame_latents = latents.permute(0, 2, 1, 3, 4).reshape(b * t, c, 1, h, w).contiguous()
        decoded = pipe.vae.decode(
            frame_latents,
            device=pipe.device,
            tiled=bool(tiled),
            tile_size=tuple(tile_size),
            tile_stride=tuple(tile_stride),
        )
        if int(decoded.shape[2]) != 1:
            raise ValueError(
                "frame_independent_vae debug decode expects one decoded frame per latent frame, "
                f"but VAE returned T={int(decoded.shape[2])} for single-frame latent input."
            )
        out_c, out_h, out_w = int(decoded.shape[1]), int(decoded.shape[3]), int(decoded.shape[4])
        return decoded.reshape(b, t, out_c, 1, out_h, out_w).squeeze(3).permute(0, 2, 1, 3, 4).contiguous()

    video = pipe.vae.decode(
        latents,
        device=pipe.device,
        tiled=bool(tiled),
        tile_size=tuple(tile_size),
        tile_stride=tuple(tile_stride),
    )
    return video


def _extract_pointmap_stats(batch_data: dict) -> Optional[dict]:
    """
    Extract pointmap normalization stats from batch data.

    Returns:
        dict with keys: pointmap_q_low, pointmap_q_high, common_scale
        or None if pointmap stats are not available
    """
    if "pointmap_q_low" not in batch_data or "pointmap_q_high" not in batch_data:
        return None

    # Stream3R adapter returns these as float/list (not tensors)
    pointmap_q_low = batch_data.get("pointmap_q_low")
    pointmap_q_high = batch_data.get("pointmap_q_high")
    common_scale = batch_data.get("common_scale", 1.0)

    # Convert to numpy arrays if needed
    if isinstance(pointmap_q_low, (int, float)):
        pointmap_q_low = np.array([pointmap_q_low, pointmap_q_low, pointmap_q_low])
    elif torch.is_tensor(pointmap_q_low):
        pointmap_q_low = pointmap_q_low.cpu().numpy()
    else:
        pointmap_q_low = np.array(pointmap_q_low)

    if isinstance(pointmap_q_high, (int, float)):
        pointmap_q_high = np.array([pointmap_q_high, pointmap_q_high, pointmap_q_high])
    elif torch.is_tensor(pointmap_q_high):
        pointmap_q_high = pointmap_q_high.cpu().numpy()
    else:
        pointmap_q_high = np.array(pointmap_q_high)

    if torch.is_tensor(common_scale):
        common_scale = float(common_scale.cpu().item())
    else:
        common_scale = float(common_scale)

    return {
        "pointmap_q_low": pointmap_q_low,
        "pointmap_q_high": pointmap_q_high,
        "common_scale": common_scale,
    }


def _extract_z_channel_frames(
    pointmap_tensor: torch.Tensor,
) -> List[Image.Image]:
    """
    Extract z-channel from pointmap and convert to grayscale video frames.

    Matches the approach in Wan2.2-TI2V-5B-v2v_inference_stream3r.py:723-743

    Args:
        pointmap_tensor: (B, C, T, H, W) pointmap in normalized space [-1, 1]

    Returns:
        List of PIL Images with z-channel as grayscale (brighter = larger z)
    """
    # Extract z channel only: (B, C, T, H, W) -> (1, T, H, W)
    z_channel = pointmap_tensor[0, 2:3, :, :, :]  # (1, T, H, W) - z channel only
    z_channel_rgb = z_channel.repeat(3, 1, 1, 1)  # (3, T, H, W) - repeat to RGB

    # Convert to numpy: (3, T, H, W)
    z_channel_rgb_np = z_channel_rgb.cpu().float().numpy()
    z_channel_rgb_np = z_channel_rgb_np.transpose(1, 0, 2, 3)  # (T, 3, H, W)

    # Normalize from [-1, 1] to [0, 1] for visualization
    z_channel_rgb_np = np.clip((z_channel_rgb_np + 1.0) / 2.0, 0.0, 1.0)

    # Convert to PIL images
    z_frames = []
    for t in range(z_channel_rgb_np.shape[0]):
        frame = (z_channel_rgb_np[t].transpose(1, 2, 0) * 255).astype(np.uint8)  # (H, W, 3)
        z_frames.append(Image.fromarray(frame))

    return z_frames


@torch.no_grad()
def log_flowmatch_v2v_latents(
    training_module,
    batch_data: dict,
    *,
    output_root: str,
    global_step: int,
    fps: int = 16,
    quality: int = 5,
    max_frames: Optional[int] = None,
    tiled_decode: bool = True,
    tile_size: Tuple[int, int] = (30, 52),
    tile_stride: Tuple[int, int] = (15, 26),
) -> dict:
    """
    Logs (to disk) V2V latents decoded back to RGB space for debugging:
    - conditioning (RGB) latents (decoded)
    - clean x0 (ground truth) latents (decoded)
    - noisy xt at a random training timestep (decoded)
    - predicted x0_hat inferred from flow-matching output (decoded)
    """
    pipe = training_module.pipe
    pipe.scheduler.training = True
    pipe._debug_frame_independent_vae = bool(getattr(training_module, "frame_independent_vae", False))

    step_dir = _mkdir(os.path.join(output_root, f"step-{int(global_step):06d}"))

    # Run the same preprocessing graph as training to obtain latents + conditioning.
    inputs = training_module.get_pipeline_inputs(batch_data)
    inputs = training_module.transfer_data_to_device(inputs, pipe.device, pipe.torch_dtype)
    for unit in pipe.units:
        inputs = pipe.unit_runner(unit, pipe, *inputs)
    inputs_shared, inputs_posi, _inputs_nega = inputs

    if not hasattr(training_module, "track_pixel_token_diffusion"):
        raise AttributeError(
            "log_flowmatch_v2v_latents requires training_module.track_pixel_token_diffusion. "
            "This flag is part of the Track4D Hydra/argparse contract and must be set explicitly."
        )
    if bool(training_module.track_pixel_token_diffusion):
        # Stage-A pixel-token dual-stream debug: teacher-forced single-step
        # reconstruction. Build the difference-of-logs token target (same as the
        # loss), noise it at a fixed mid debug timestep, run forward_dual_stream
        # (x-prediction), decode pred + gt tokens to ratio-K space, render
        # gt | pred | error -- identical panels to the explicit / Stage-B viz.
        from .track_pixel_tokens import (
            TrackPixelConfig,
            decode_temporal_compressed_track_token_target,
            decode_track_token_target,
            encode_temporal_compressed_track_token_target,
            encode_track_token_target,
        )
        from .loss import _coerce_bcthw, _coerce_mask_b1thw, _signed_log_ratio_target_and_decode_context

        gt_track_scaled = _coerce_bcthw(inputs_shared.get("track"), name="track")
        if gt_track_scaled is None:
            raise ValueError("Stage-A debug requires inputs['track'] (scaled residual).")
        gt_track_scaled = gt_track_scaled.float().to(pipe.device)
        b, _c, t, h, w = gt_track_scaled.shape
        gt_valid = _coerce_mask_b1thw(inputs_shared.get("track_valid_mask"), batch=b, t=t, h=h, w=w).to(pipe.device)
        k = float(inputs_shared.get("residual_log_scale_factor", 6.0) or 6.0)
        gt_ratio, full_valid, *_ = _signed_log_ratio_target_and_decode_context(
            gt_track_scaled=gt_track_scaled, gt_valid=gt_valid, inputs=inputs_shared, k=k,
        )
        patch = int(inputs_shared.get("track_pixel_token_patch_size", 16) or 16)
        temporal_compression = int(inputs_shared.get("track_pixel_token_temporal_compression", 1) or 1)
        cfg = TrackPixelConfig(normalize_mode=("none",), patch_size=patch)
        gt_ratio_m = torch.where(
            full_valid.expand(-1, gt_ratio.shape[1], -1, -1, -1), gt_ratio, torch.zeros_like(gt_ratio)
        )
        if temporal_compression > 1:
            track_target = encode_temporal_compressed_track_token_target(
                gt_ratio_m.to(pipe.torch_dtype),
                cfg,
                temporal_compression=temporal_compression,
            )
        else:
            track_target = encode_track_token_target(gt_ratio_m.to(pipe.torch_dtype), cfg)

        n_ts = len(pipe.scheduler.timesteps)
        tid = max(0, min(n_ts - 1, n_ts // 2))   # fixed mid timestep (reproducible across steps)
        timestep = pipe.scheduler.timesteps[tid].reshape(1).to(dtype=pipe.torch_dtype, device=pipe.device)
        sigma = pipe.scheduler.sigmas[tid].to(device=pipe.device, dtype=track_target.dtype)
        noised = (1.0 - sigma) * track_target + sigma * torch.randn_like(track_target)
        context = (inputs_posi or {}).get("context")
        if context is None:
            context = inputs_shared.get("context")
        with torch.no_grad():
            pred_tokens = pipe.dit.forward_dual_stream(
                inputs_shared["input_latents"], noised, timestep, context,
            )
        if temporal_compression > 1:
            pred_norm = decode_temporal_compressed_track_token_target(
                pred_tokens.float(),
                cfg,
                num_frames=t,
                temporal_compression=temporal_compression,
                undo_normalization=False,
            )
        else:
            pred_norm = decode_track_token_target(pred_tokens.float(), cfg, undo_normalization=False)
        # Decode the actual noised input the model saw at the mid timestep, so the
        # panel shows raw_rgb | gt | noisy_input | pred | error (not just gt|pred|error).
        if temporal_compression > 1:
            noisy_norm = decode_temporal_compressed_track_token_target(
                noised.float(),
                cfg,
                num_frames=t,
                temporal_compression=temporal_compression,
                undo_normalization=False,
            )
        else:
            noisy_norm = decode_track_token_target(noised.float(), cfg, undo_normalization=False)

        sl = _signed_log_norm_debug_frames(
            pipe, None, inputs_shared,
            track_query_idx=int(inputs_shared.get("residual_query_idx", 0) or 0),
            tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride,
            max_frames=max_frames, valid_mask_source=inputs_shared.get("track_valid_mask"),
            pred_norm_override=pred_norm,
        )
        paths = {}
        if sl is not None:
            gtf, pf, ef = sl["gt_residual_frames"], sl["pred_residual_frames"], sl["abs_error_frames"]

            def _resid_rgb_frames(norm_bcthw, n_keep):
                # Same encoding as _bounded_frames: residual xyz -> RGB (vec*0.5+0.5).
                vec = norm_bcthw[0, :3].detach().float().cpu().permute(1, 2, 3, 0).numpy()
                out = []
                for ti in range(min(int(vec.shape[0]), n_keep)):
                    rgb = (np.clip(vec[ti] * 0.5 + 0.5, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
                    out.append(Image.fromarray(rgb))
                return out

            nframes = len(gtf)
            noisyf = _resid_rgb_frames(noisy_norm, nframes)
            # Raw RGB condition (bypasses VAE; None-safe), resized to panel height.
            rawf = _input_video_to_pil_frames(pipe, inputs_shared.get("input_video", None))
            H = np.asarray(gtf[0]).shape[0]
            if rawf is not None:
                rawf = [im.convert("RGB").resize((H, H)) for im in rawf[:nframes]]

            # Error column = single-channel error MAGNITUDE ||pred - gt|| over xyz (size only,
            # no direction), like a depth error map. Fixed scale (EMAX=1.0 in ratio units, NOT
            # adaptive p95) so it's comparable across frames/steps; colored with Spectral_r.
            def _error_mag_frames(n_keep):
                import matplotlib
                cmap = matplotlib.colormaps.get_cmap('Spectral_r')
                p = pred_norm[0, :3].detach().float().cpu()
                g = gt_ratio_m[0, :3].detach().float().cpu()
                mag = (p - g).pow(2).sum(0).clamp_min(0).sqrt().numpy()  # (T,H,W)
                EMAX = 1.0
                out = []
                for ti in range(min(int(mag.shape[0]), n_keep)):
                    norm = np.clip(mag[ti] / EMAX, 0.0, 1.0)
                    rgb = (cmap(norm)[..., :3] * 255.0 + 0.5).astype(np.uint8)
                    out.append(Image.fromarray(rgb))
                return out

            difff = _error_mag_frames(nframes)

            # Captions: column labels (footer) + a header with the exact teacher-forced
            # timestep so the panel is self-describing (is this an easy small-sigma denoise
            # or a hard high-sigma one?). NOTE: this is a FIXED mid-schedule t_id, one step,
            # NOT free sampling -- teacher-forced is easy at any sigma because the input is
            # the true noised GT, not the model's own rollout.
            col_labels = (["raw_rgb"] if rawf is not None else []) + \
                ["gt_residual", "noisy_input", "pred_residual", "err_mag(Spectral_r,vmax1)"]
            sig_f = float(sigma.reshape(-1)[0]); t_f = float(timestep.reshape(-1)[0])
            header = (f"step {int(global_step)} | teacher-forced 1-step (NOT sampling) | "
                      f"t_id {int(tid)}/{int(n_ts)} | sigma {sig_f:.3f} | t {t_f:.0f}")

            def _annotate(img):
                img = _draw_column_captions(img, col_labels)
                w, h = img.size
                hh = max(16, min(28, w // 40))
                out = Image.new("RGB", (w, h + hh), color=(0, 0, 0))
                out.paste(img, (0, hh))
                ImageDraw.Draw(out).text((4, max(1, (hh - 10) // 2)), header,
                                         fill=(255, 230, 120), font=ImageFont.load_default())
                return out

            combined = []
            for i in range(nframes):
                cols = []
                if rawf is not None and i < len(rawf):
                    cols.append(np.asarray(rawf[i]))
                cols += [np.asarray(gtf[i]), np.asarray(noisyf[i]), np.asarray(pf[i]), np.asarray(difff[i])]
                combined.append(_annotate(Image.fromarray(np.hstack(cols))))

            diag_rel = os.path.join(f"step-{int(global_step):06d}", "pixel_token_residual_diag.mp4")
            _write_mp4(combined, os.path.join(step_dir, "pixel_token_residual_diag.mp4"), fps=fps, quality=quality)
            paths["residual_diag"] = diag_rel
            cols_desc = ("raw_rgb | " if rawf is not None else "") + "gt | noisy_input | pred | diff(pred-gt, gray=0)"
            print(f"  [debug_latents] Stage-A {cols_desc} -> {diag_rel} "
                  f"(t_id={tid}, err_mean={(sl.get('abs_error_stats') or {}).get('mean')})")
        return {"paths": paths, "skipped": False, "stage_a_debug_timestep_id": int(tid)}

    v2v_concat_mode = inputs_shared.get("v2v_concat_mode")
    if v2v_concat_mode is None:
        v2v_concat_mode = getattr(training_module, "v2v_concat_mode", None)
    if v2v_concat_mode is None:
        raise ValueError("V2V debug requested but `v2v_concat_mode` is missing.")

    # Detect multi-modality mode
    multimodality_nvs = inputs_shared.get("multimodality_nvs", False)
    multimodality_tracking = inputs_shared.get("multimodality_tracking", False)
    multimodality_track_depth = inputs_shared.get("multimodality_track_depth", False)
    # When depth_video_raw=True the secondary modality is depth (3-ch replicated) not trackvid
    depth_secondary = bool(inputs_shared.get("depth_video_raw", False))

    max_timestep_boundary = int(inputs_shared.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs_shared.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))
    timestep_id = torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
    sigma = pipe.scheduler.sigmas[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device).reshape(1, 1, 1, 1, 1)

    # Compute xt and x0_hat in the same parameterization used by FlowMatchScheduler:
    # xt = x0 + sigma * v, with v = noise - x0 (training_target).
    v2v_concat_mode = str(v2v_concat_mode).strip().lower()
    if v2v_concat_mode in {"none", "rgb_only"}:
        input_latents = inputs_shared["input_latents"]
        x0 = input_latents
        xt = input_latents

        inputs_for_model = dict(inputs_shared)
        inputs_for_model["latents"] = xt
        inputs_for_model["v2v_concat_mode"] = "none"
        pipe.load_models_to_device(pipe.in_iteration_models)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        x0_hat = pipe.model_fn(**models, **inputs_for_model, **inputs_posi, timestep=timestep)

        frames_channel_cond = _input_video_to_pil_frames(pipe, inputs_shared.get("input_video", None))
        if frames_channel_cond is None:
            frames_channel_cond = decode_latents_to_video_frames(
                pipe, x0, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
            )
        frames_x0_concat = frames_channel_cond
        frames_xt_concat = frames_channel_cond
        frames_x0_hat_concat = decode_latents_to_video_frames(
            pipe, x0_hat, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
        )
    elif v2v_concat_mode == "channel":
        cond_latents = inputs_shared.get("cond_latents", None)
        if cond_latents is None:
            raise ValueError("Channel concat mode requires `cond_latents` for debugging.")

        x0 = inputs_shared["input_latents"]
        from diffsynth.diffusion.v2v_target_latents import make_v2v_target_latents

        noise = make_v2v_target_latents(
            getattr(pipe, "dit", None),
            x0,
            mode=inputs_shared.get("v2v_target_latent_init_mode", "gaussian"),
            init_std=float(inputs_shared.get("v2v_target_latent_init_std", 0.02) or 0.02),
            noise_std=float(inputs_shared.get("v2v_target_latent_noise_std", 0.0) or 0.0),
        )
        xt = pipe.scheduler.add_noise(x0, noise, timestep)

        inputs_for_model = dict(inputs_shared)
        inputs_for_model["latents"] = xt
        pipe.load_models_to_device(pipe.in_iteration_models)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        v_hat = pipe.model_fn(**models, **inputs_for_model, **inputs_posi, timestep=timestep)
        x0_hat = xt - sigma * v_hat

        # For channel mode, show the clean conditioning stream separately.
        # RGB condition must come from the original input frames rather than
        # VAE-decoding cond_latents: explicit-3D runs may replace the VAE
        # decoder head with an XYZ/residual head, making decoded RGB latents
        # gray or otherwise invalid as an input visualization.  Also, faithful
        # TrackCraft3r-style rgb_xyz_cat uses [RGB|Pj] condition latents (32C)
        # plus a 16C target latent, so the combined condition stream is not a
        # valid single Wan-VAE latent tensor.
        channel_source = str(inputs_shared.get("v2v_channel_condition_source", "rgb") or "rgb").strip().lower()
        frames_channel_cond = None
        if channel_source == "rgb" or channel_source in {"rgb_xyz_add", "rgb+xyz", "rgb_xyz", "rgb_xyz_cat", "rgb|xyz", "rgb_xyz_concat"}:
            frames_channel_cond = _input_video_to_pil_frames(pipe, inputs_shared.get("input_video", None))
        if frames_channel_cond is None:
            cond_latents_to_decode = cond_latents
            try:
                vae_z_dim = int(getattr(getattr(pipe, "vae", None).model, "z_dim", int(cond_latents.shape[1])))
                if int(cond_latents_to_decode.shape[1]) > vae_z_dim:
                    cond_latents_to_decode = cond_latents_to_decode[:, :vae_z_dim]
            except Exception:
                cond_latents_to_decode = cond_latents
            frames_channel_cond = decode_latents_to_video_frames(
                pipe, cond_latents_to_decode, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
            )
        frames_x0_concat = decode_latents_to_video_frames(pipe, x0, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride)
        frames_xt_concat = decode_latents_to_video_frames(pipe, xt, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride)
        frames_x0_hat_concat = decode_latents_to_video_frames(pipe, x0_hat, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride)
    else:
        frames_channel_cond = None
        input_latents = inputs_shared["input_latents"]
        slices = _split_v2v_latents(
            input_latents,
            v2v_concat_mode,
            multimodality_nvs=multimodality_nvs,
            multimodality_tracking=multimodality_tracking,
            multimodality_track_depth=multimodality_track_depth,
        )
        x0 = input_latents
        from diffsynth.diffusion.v2v_target_latents import make_v2v_target_latents

        noise = make_v2v_target_latents(
            getattr(pipe, "dit", None),
            x0,
            mode=inputs_shared.get("v2v_target_latent_init_mode", "gaussian"),
            init_std=float(inputs_shared.get("v2v_target_latent_init_std", 0.02) or 0.02),
            noise_std=float(inputs_shared.get("v2v_target_latent_noise_std", 0.0) or 0.0),
        )
        xt = pipe.scheduler.add_noise(x0, noise, timestep)
        xt[slices.cond_slice] = x0[slices.cond_slice]

        inputs_for_model = dict(inputs_shared)
        inputs_for_model["latents"] = xt
        pipe.load_models_to_device(pipe.in_iteration_models)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        v_hat = pipe.model_fn(**models, **inputs_for_model, **inputs_posi, timestep=timestep)
        x0_hat = xt - sigma * v_hat
        x0_hat[slices.cond_slice] = x0[slices.cond_slice]

        # Decode strategy:
        # - width/channel concat: decoding the full tensor is fine (layout is spatial/channel-wise)
        # - frame concat: decoding the full tensor can be misleading because Wan's temporal packing
        #   does not compose cleanly across concatenated latent sequences; decode per-domain instead.
        frames_x0_concat = None
        frames_xt_concat = None
        frames_x0_hat_concat = None
        if v2v_concat_mode != "frame":
            frames_x0_concat = decode_latents_to_video_frames(pipe, x0, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride)
            frames_xt_concat = decode_latents_to_video_frames(pipe, xt, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride)
            frames_x0_hat_concat = decode_latents_to_video_frames(pipe, x0_hat, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride)

    # Save to disk: combined video with optimal layout
    t_float = float(timestep.detach().float().cpu().item())
    if frames_x0_concat is not None:
        frames_x0_concat = _maybe_truncate_frames(frames_x0_concat, max_frames)
    if frames_xt_concat is not None:
        frames_xt_concat = _maybe_truncate_frames(frames_xt_concat, max_frames)
    if frames_x0_hat_concat is not None:
        frames_x0_hat_concat = _maybe_truncate_frames(frames_x0_hat_concat, max_frames)
    if frames_channel_cond is not None:
        frames_channel_cond = _maybe_truncate_frames(frames_channel_cond, max_frames)

    # Optional: decode and save XYZ conditioning video (if enabled in preprocessing).
    frames_xyz_cond: Optional[List[Image.Image]] = None
    control_xyz_latents_input = inputs_shared.get("control_xyz_latents_input", None)
    xyz_control_latents_input = control_xyz_latents_input
    # Query frame index (if provided by dataset/adapter). Used for labeling and query-impulse visualization.
    try:
        track_query_idx = int(batch_data.get("track_query_idx", inputs_shared.get("track_query_idx", 0)))
    except Exception:
        track_query_idx = 0
    use_query_frame_impulse = bool(
        batch_data.get("use_query_frame_impulse_condition", False)
        or inputs_shared.get("use_query_frame_impulse_condition", False)
    )

    def _impulse_col(h: int, w: int, *, is_query: bool) -> np.ndarray:
        val = 255 if bool(is_query) else 0
        return np.full((int(h), int(w), 3), val, dtype=np.uint8)
    has_true_xyz_condition = _has_true_xyz_condition(batch_data, inputs_shared)

    if control_xyz_latents_input is not None and has_true_xyz_condition:
        # If control latents were channel-concatenated (e.g., [xyz | query-impulse]), keep only xyz for visualization.
        try:
            vae_z_dim = int(getattr(getattr(pipe, "vae", None).model, "z_dim", int(control_xyz_latents_input.shape[1])))
            if int(control_xyz_latents_input.shape[1]) > vae_z_dim:
                xyz_control_latents_input = control_xyz_latents_input[:, :vae_z_dim]
        except Exception:
            xyz_control_latents_input = control_xyz_latents_input

    if xyz_control_latents_input is not None and has_true_xyz_condition:
        try:
            frames_xyz_cond = decode_latents_to_video_frames(
                pipe,
                xyz_control_latents_input,
                tiled=tiled_decode,
                tile_size=tile_size,
                tile_stride=tile_stride,
            )
            frames_xyz_cond = _maybe_truncate_frames(frames_xyz_cond, max_frames)
        except Exception as e:
            print(f"  ⚠ Failed to decode xyz condition latents: {e}")
            frames_xyz_cond = None

    # RESIDUAL MODE: If predicting residuals, decode absolute track = residual + xyz_cond[query_frame]
    # This provides visual reference to understand what the model is learning
    # IMPORTANT: Since residual = track - xyz[query], we only add query frame's xyz back
    frames_absolute_track: Optional[List[Image.Image]] = None
    frames_absolute_error: Optional[List[Image.Image]] = None
    absolute_error_stats: Optional[dict] = None
    predict_residual = batch_data.get("predict_track_residual", False) or inputs_shared.get("predict_track_residual", False)

    # In direct/normalized_delta explicit modes, render GT residual + pred/error
    # in the same tensor space the loss/eval metrics use. Plain decode(x0) is a
    # latent/target-space visualization and can hide real residual motion.
    direct_debug = None
    if v2v_concat_mode == "channel" and predict_residual:
        direct_debug = _direct_residual_metric_debug_frames(
            pipe,
            x0_hat,
            inputs_shared,
            track_query_idx=track_query_idx,
            tiled=tiled_decode,
            tile_size=tile_size,
            tile_stride=tile_stride,
            max_frames=max_frames,
            valid_mask_source=inputs_shared.get("track_valid_mask", batch_data.get("track_valid_mask", None)),
        )
    if direct_debug is not None:
        frames_x0_concat = direct_debug["gt_residual_frames"]
        frames_x0_hat_concat = direct_debug["pred_residual_frames"]
        if direct_debug["gt_abs_frames"] is not None:
            frames_absolute_track = direct_debug["gt_abs_frames"]
        frames_absolute_error = direct_debug["abs_error_frames"]
        absolute_error_stats = direct_debug["abs_error_stats"]
        print(
            "  ✓ direct residual debug: GT/pred residual rendered in metric meters "
            f"(query_frame={track_query_idx}, scale={absolute_error_stats.get('residual_vmax_m', 0.0):.4g}m)"
        )

    # In normalized_delta explicit mode, render GT residual + absolute track in the
    # same space the model is trained against (decode(x0) would be signed_log, not
    # comparable to the normalized_delta pred). Falls back to None for other runs.
    nd_debug = None
    if direct_debug is None and v2v_concat_mode == "channel" and predict_residual and xyz_control_latents_input is not None:
        nd_debug = _normalized_delta_debug_frames(
            pipe,
            x0_hat,
            inputs_shared,
            track_query_idx=track_query_idx,
            tiled=tiled_decode,
            tile_size=tile_size,
            tile_stride=tile_stride,
            max_frames=max_frames,
            valid_mask_source=inputs_shared.get("track_valid_mask", batch_data.get("track_valid_mask", None)),
        )
    if nd_debug is not None:
        frames_x0_concat = nd_debug["gt_residual_frames"]
        frames_absolute_track = nd_debug["gt_abs_frames"]
        frames_absolute_error = nd_debug["abs_error_frames"]
        absolute_error_stats = nd_debug["abs_error_stats"]
        print(f"  ✓ normalized_delta debug: GT residual + absolute rendered in metric space (query_frame={track_query_idx})")

    sl_debug = None
    if direct_debug is None and nd_debug is None and predict_residual:
        sl_debug = _signed_log_norm_debug_frames(
            pipe,
            x0_hat,
            inputs_shared,
            track_query_idx=track_query_idx,
            tiled=tiled_decode,
            tile_size=tile_size,
            tile_stride=tile_stride,
            max_frames=max_frames,
            valid_mask_source=inputs_shared.get("track_valid_mask", batch_data.get("track_valid_mask", None)),
        )
    if sl_debug is not None:
        frames_x0_concat = sl_debug["gt_residual_frames"]
        frames_x0_hat_concat = sl_debug["pred_residual_frames"]
        frames_absolute_error = sl_debug["abs_error_frames"]
        absolute_error_stats = sl_debug["abs_error_stats"]
        print(
            "  ✓ signed-log debug: GT/pred rendered in explicit loss space "
            f"({absolute_error_stats.get('signed_log_space', 'signed_log')}, "
            f"query_frame={track_query_idx}, K={absolute_error_stats.get('signed_log_k', 0.0):.4g})"
        )

    if direct_debug is None and nd_debug is None and sl_debug is None and predict_residual and xyz_control_latents_input is not None:
        try:
            # In residual mode, we need to add xyz_cond_latents (query frame only, in latent space) to residual_latents
            # to get absolute_track_latents, then decode to pixel space.
            # IMPORTANT: Addition must happen in LATENT space, not pixel space!

            # Get query frame index (default to 0 if not provided)
            track_query_idx = int(track_query_idx)

            # Extract query frame from xyz_cond latents (B, C, T, H, W) -> (B, C, 1, H, W)
            xyz_query_latents = xyz_control_latents_input[:, :, track_query_idx:track_query_idx+1, :, :]

            if v2v_concat_mode == "channel":
                # Channel mode: x0/xt/x0_hat are full tensors (RGB+residual concatenated)
                # In this case, target is the residual track
                x0_absolute_latents = x0 + xyz_query_latents
                x0_hat_absolute_latents = x0_hat + xyz_query_latents
                frames_absolute_track = decode_latents_to_video_frames(
                    pipe, x0_absolute_latents, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
                )
                frames_absolute_track = _maybe_truncate_frames(frames_absolute_track, max_frames)
                gt_abs_tensor = decode_latents_to_tensor(
                    pipe, x0_absolute_latents, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
                )
                pred_abs_tensor = decode_latents_to_tensor(
                    pipe, x0_hat_absolute_latents, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
                )
                valid_mask = _resize_track_mask_to_tensor(
                    inputs_shared.get("track_valid_mask", batch_data.get("track_valid_mask", None)),
                    gt_abs_tensor,
                )
                frames_absolute_error, absolute_error_stats = _absolute_track_error_frames(
                    pred_abs_tensor,
                    gt_abs_tensor,
                    valid_mask,
                    max_frames=max_frames,
                )
            else:
                # Width/frame mode: only the target portion contains residual latents
                slices = _split_v2v_latents(
                    x0,
                    v2v_concat_mode,
                    multimodality_nvs=multimodality_nvs,
                    multimodality_tracking=multimodality_tracking,
                    multimodality_track_depth=multimodality_track_depth,
                )
                # For 3-way multimodality layouts, residual is defined on the primary target only
                # (NVS: target_rgb, Tracking: target_track), not on the secondary modality.
                if (multimodality_nvs or multimodality_tracking) and slices.target_rgb_slice is not None:
                    residual_latents_x0 = x0[slices.target_rgb_slice]
                else:
                    residual_latents_x0 = x0[slices.target_slice]

                # Add xyz_cond latents (query frame only, in latent space) to residual latents
                # Broadcasting will expand query frame to all frames
                absolute_latents_x0 = residual_latents_x0 + xyz_query_latents
                pred_absolute_latents_x0 = (
                    x0_hat[slices.target_rgb_slice] if (multimodality_nvs or multimodality_tracking) and slices.target_rgb_slice is not None
                    else x0_hat[slices.target_slice]
                ) + xyz_query_latents

                frames_absolute_track = decode_latents_to_video_frames(
                    pipe, absolute_latents_x0, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
                )
                frames_absolute_track = _maybe_truncate_frames(frames_absolute_track, max_frames)
                gt_abs_tensor = decode_latents_to_tensor(
                    pipe, absolute_latents_x0, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
                )
                pred_abs_tensor = decode_latents_to_tensor(
                    pipe, pred_absolute_latents_x0, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
                )
                valid_mask = _resize_track_mask_to_tensor(
                    inputs_shared.get("track_valid_mask", batch_data.get("track_valid_mask", None)),
                    gt_abs_tensor,
                )
                frames_absolute_error, absolute_error_stats = _absolute_track_error_frames(
                    pred_abs_tensor,
                    gt_abs_tensor,
                    valid_mask,
                    max_frames=max_frames,
                )

            print(f"  ✓ Decoded absolute track (residual + xyz_cond[query_frame={track_query_idx}]) for visualization")
        except Exception as e:
            print(f"  ⚠ Failed to decode absolute track in residual mode: {e}")
            frames_absolute_track = None
            frames_absolute_error = None
            absolute_error_stats = None

    # For width/frame concat modes: avoid duplicating RGB 3 times
    # Layout: RGB (cond) | target_x0 | target_xt | target_x0_hat
    # For channel mode: use full videos (no split needed)
    frames_combined = []
    _is_two_row = False  # Set True for multimodality_tracking+abs_gt layouts; skips global caption pass

    if v2v_concat_mode in {"none", "rgb_only"}:
        assert frames_x0_concat is not None and frames_xt_concat is not None and frames_x0_hat_concat is not None
        n_frames = min(len(frames_x0_concat), len(frames_xt_concat), len(frames_x0_hat_concat))
        q_vis = max(0, min(int(track_query_idx), int(n_frames) - 1)) if n_frames > 0 else 0
        for i, (f_x0, f_xt, f_x0_hat) in enumerate(zip(frames_x0_concat, frames_xt_concat, frames_x0_hat_concat)):
            arr_x0 = np.array(f_x0)
            arr_xt = np.array(f_xt)
            arr_x0_hat = np.array(f_x0_hat)
            if arr_xt.shape[:2] != arr_x0.shape[:2]:
                arr_xt = np.array(
                    Image.fromarray(arr_xt).resize((arr_x0.shape[1], arr_x0.shape[0]), resample=Image.BILINEAR)
                )
            if arr_x0_hat.shape[:2] != arr_x0.shape[:2]:
                arr_x0_hat = np.array(
                    Image.fromarray(arr_x0_hat).resize((arr_x0.shape[1], arr_x0.shape[0]), resample=Image.BILINEAR)
                )
            parts = [arr_x0, arr_xt, arr_x0_hat]
            if frames_absolute_track is not None and i < len(frames_absolute_track):
                arr_abs = np.array(frames_absolute_track[i])
                if arr_abs.shape[:2] != arr_x0.shape[:2]:
                    arr_abs = np.array(
                        Image.fromarray(arr_abs).resize((arr_x0.shape[1], arr_x0.shape[0]), resample=Image.BILINEAR)
                    )
                parts.append(arr_abs)
            if frames_absolute_error is not None and i < len(frames_absolute_error):
                arr_err = np.array(frames_absolute_error[i])
                if arr_err.shape[:2] != arr_x0.shape[:2]:
                    arr_err = np.array(
                        Image.fromarray(arr_err).resize((arr_x0.shape[1], arr_x0.shape[0]), resample=Image.BILINEAR)
                    )
                parts.append(arr_err)
            combined = np.concatenate(parts, axis=1)
            frames_combined.append(Image.fromarray(combined))
    elif v2v_concat_mode == "channel":
        assert frames_x0_concat is not None and frames_xt_concat is not None and frames_x0_hat_concat is not None
        # Channel mode: show the clean condition first, then target/noisy/prediction.
        n_frames = min(len(frames_x0_concat), len(frames_xt_concat), len(frames_x0_hat_concat))
        if frames_channel_cond is not None:
            n_frames = min(n_frames, len(frames_channel_cond))
        q_vis = max(0, min(int(track_query_idx), int(n_frames) - 1)) if n_frames > 0 else 0
        for i, (f_x0, f_xt, f_x0_hat) in enumerate(zip(frames_x0_concat, frames_xt_concat, frames_x0_hat_concat)):
            arr_x0 = np.array(f_x0)
            arr_xt = np.array(f_xt)
            arr_x0_hat = np.array(f_x0_hat)
            parts = []
            if frames_channel_cond is not None and i < len(frames_channel_cond):
                arr_cond = np.array(frames_channel_cond[i])
                if arr_cond.shape[:2] != arr_x0.shape[:2]:
                    arr_cond = np.array(
                        Image.fromarray(arr_cond).resize((arr_x0.shape[1], arr_x0.shape[0]), resample=Image.BILINEAR)
                    )
                parts.append(arr_cond)
            parts.append(arr_x0)
            if frames_xyz_cond is not None and i < len(frames_xyz_cond):
                arr_xyz = np.array(frames_xyz_cond[i])
                if arr_xyz.shape[:2] != arr_x0.shape[:2]:
                    arr_xyz = np.array(
                        Image.fromarray(arr_xyz).resize((arr_x0.shape[1], arr_x0.shape[0]), resample=Image.BILINEAR)
                    )
                parts.append(arr_xyz)
            if use_query_frame_impulse:
                parts.append(_impulse_col(arr_x0.shape[0], arr_x0.shape[1], is_query=(int(i) == int(q_vis))))
            parts.extend([arr_xt, arr_x0_hat])
            if frames_absolute_track is not None and i < len(frames_absolute_track):
                arr_abs = np.array(frames_absolute_track[i])
                if arr_abs.shape[:2] != arr_x0.shape[:2]:
                    arr_abs = np.array(
                        Image.fromarray(arr_abs).resize((arr_x0.shape[1], arr_x0.shape[0]), resample=Image.BILINEAR)
                    )
                parts.append(arr_abs)
            if frames_absolute_error is not None and i < len(frames_absolute_error):
                arr_err = np.array(frames_absolute_error[i])
                if arr_err.shape[:2] != arr_x0.shape[:2]:
                    arr_err = np.array(
                        Image.fromarray(arr_err).resize((arr_x0.shape[1], arr_x0.shape[0]), resample=Image.BILINEAR)
                    )
                parts.append(arr_err)
            combined = np.concatenate(parts, axis=1)
            frames_combined.append(Image.fromarray(combined))
    elif v2v_concat_mode == "frame":
        # Frame mode: decode source/target latents separately to avoid temporal packing artifacts.
        slices_x0 = _split_v2v_latents(
            x0,
            v2v_concat_mode,
            multimodality_nvs=multimodality_nvs,
            multimodality_tracking=multimodality_tracking,
            multimodality_track_depth=multimodality_track_depth,
        )
        slices_xt = _split_v2v_latents(
            xt,
            v2v_concat_mode,
            multimodality_nvs=multimodality_nvs,
            multimodality_tracking=multimodality_tracking,
            multimodality_track_depth=multimodality_track_depth,
        )
        slices_x0_hat = _split_v2v_latents(
            x0_hat,
            v2v_concat_mode,
            multimodality_nvs=multimodality_nvs,
            multimodality_tracking=multimodality_tracking,
            multimodality_track_depth=multimodality_track_depth,
        )

        frames_src = decode_latents_to_video_frames(
            pipe, slices_x0.cond_latents, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
        )
        frames_src = _maybe_truncate_frames(frames_src, max_frames)

        if multimodality_nvs:
            assert slices_x0.target_rgb_latents is not None and slices_x0.target_depth_latents is not None
            assert slices_xt.target_rgb_latents is not None and slices_xt.target_depth_latents is not None
            assert slices_x0_hat.target_rgb_latents is not None and slices_x0_hat.target_depth_latents is not None

            frames_tgt_rgb_x0 = decode_latents_to_video_frames(
                pipe, slices_x0.target_rgb_latents, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
            )
            frames_tgt_depth_x0 = decode_latents_to_video_frames(
                pipe, slices_x0.target_depth_latents, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
            )
            frames_tgt_rgb_xt = decode_latents_to_video_frames(
                pipe, slices_xt.target_rgb_latents, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
            )
            frames_tgt_depth_xt = decode_latents_to_video_frames(
                pipe, slices_xt.target_depth_latents, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
            )
            frames_tgt_rgb_x0_hat = decode_latents_to_video_frames(
                pipe, slices_x0_hat.target_rgb_latents, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
            )
            frames_tgt_depth_x0_hat = decode_latents_to_video_frames(
                pipe, slices_x0_hat.target_depth_latents, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
            )

            frames_tgt_rgb_x0 = _maybe_truncate_frames(frames_tgt_rgb_x0, max_frames)
            frames_tgt_depth_x0 = _maybe_truncate_frames(frames_tgt_depth_x0, max_frames)
            frames_tgt_rgb_xt = _maybe_truncate_frames(frames_tgt_rgb_xt, max_frames)
            frames_tgt_depth_xt = _maybe_truncate_frames(frames_tgt_depth_xt, max_frames)
            frames_tgt_rgb_x0_hat = _maybe_truncate_frames(frames_tgt_rgb_x0_hat, max_frames)
            frames_tgt_depth_x0_hat = _maybe_truncate_frames(frames_tgt_depth_x0_hat, max_frames)

            frames_tgt_depth_x0 = _colorize_depth_frames(frames_tgt_depth_x0)
            frames_tgt_depth_xt = _colorize_depth_frames(frames_tgt_depth_xt)
            frames_tgt_depth_x0_hat = _colorize_depth_frames(frames_tgt_depth_x0_hat)

            n_frames = min(
                    len(frames_src),
                    len(frames_tgt_rgb_x0),
                    len(frames_tgt_depth_x0),
                    len(frames_tgt_rgb_xt),
                    len(frames_tgt_depth_xt),
                    len(frames_tgt_rgb_x0_hat),
                    len(frames_tgt_depth_x0_hat),
            )
            q_vis = max(0, min(int(track_query_idx), int(n_frames) - 1)) if n_frames > 0 else 0
            for i in range(n_frames):
                src_rgb = np.array(frames_src[i])
                arr_xyz = None
                if frames_xyz_cond is not None and i < len(frames_xyz_cond):
                    arr_xyz = np.array(frames_xyz_cond[i])
                    if arr_xyz.shape[:2] != src_rgb.shape[:2]:
                        arr_xyz = np.array(
                            Image.fromarray(arr_xyz).resize((src_rgb.shape[1], src_rgb.shape[0]), resample=Image.BILINEAR)
                        )
                xyz_placeholder = (
                    arr_xyz
                    if arr_xyz is not None else
                    _add_panel_border(_blank_panel_like(src_rgb), color=(255, 0, 0), border_px=4)
                )
                impulse_panel = (
                    _impulse_col(src_rgb.shape[0], src_rgb.shape[1], is_query=(int(i) == int(q_vis)))
                    if use_query_frame_impulse else _blank_panel_like(src_rgb)
                )

                row1_panels = [src_rgb, xyz_placeholder, impulse_panel]
                row1_labels = [
                    "src_rgb",
                    "xyz_reference" if arr_xyz is not None else "xyz_reference_off",
                    "query_impulse" if use_query_frame_impulse else "",
                ]
                row2_panels = [
                    np.array(frames_tgt_rgb_x0[i]),
                    np.array(frames_tgt_depth_x0[i]),
                    np.array(frames_tgt_rgb_xt[i]),
                ]
                row2_labels = ["tgt_rgb_gt", "tgt_depth_gt", "tgt_rgb_noisy"]
                row3_panels = [
                    np.array(frames_tgt_depth_xt[i]),
                    np.array(frames_tgt_rgb_x0_hat[i]),
                    np.array(frames_tgt_depth_x0_hat[i]),
                ]
                row3_labels = ["tgt_depth_noisy", "tgt_rgb_denoised", "tgt_depth_denoised"]
                _is_two_row = True
                frames_combined.append(
                    _build_multi_row_frame(
                        [row1_panels, row2_panels, row3_panels],
                        [row1_labels, row2_labels, row3_labels],
                    )
                )
        elif multimodality_tracking:
            assert slices_x0.target_rgb_latents is not None and slices_x0.target_depth_latents is not None
            assert slices_xt.target_rgb_latents is not None and slices_xt.target_depth_latents is not None
            assert slices_x0_hat.target_rgb_latents is not None and slices_x0_hat.target_depth_latents is not None

            # Primary target: track residual/track
            # Secondary target: track_video
            frames_tgt_track_x0 = decode_latents_to_video_frames(
                pipe, slices_x0.target_rgb_latents, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
            )
            frames_tgt_track_xt = decode_latents_to_video_frames(
                pipe, slices_xt.target_rgb_latents, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
            )
            frames_tgt_track_x0_hat = decode_latents_to_video_frames(
                pipe, slices_x0_hat.target_rgb_latents, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
            )

            # Secondary target: show GT + noisy + denoised
            frames_tgt_trackvid_x0 = decode_latents_to_video_frames(
                pipe, slices_x0.target_depth_latents, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
            )
            frames_tgt_trackvid_xt = decode_latents_to_video_frames(
                pipe, slices_xt.target_depth_latents, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
            )
            frames_tgt_trackvid_x0_hat = decode_latents_to_video_frames(
                pipe, slices_x0_hat.target_depth_latents, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
            )

            frames_tgt_track_x0 = _maybe_truncate_frames(frames_tgt_track_x0, max_frames)
            frames_tgt_track_xt = _maybe_truncate_frames(frames_tgt_track_xt, max_frames)
            frames_tgt_track_x0_hat = _maybe_truncate_frames(frames_tgt_track_x0_hat, max_frames)
            frames_tgt_trackvid_x0 = _maybe_truncate_frames(frames_tgt_trackvid_x0, max_frames)
            frames_tgt_trackvid_xt = _maybe_truncate_frames(frames_tgt_trackvid_xt, max_frames)
            frames_tgt_trackvid_x0_hat = _maybe_truncate_frames(frames_tgt_trackvid_x0_hat, max_frames)

            # Colorize secondary modality when it carries depth (3-ch replicated → Spectral_r)
            if depth_secondary:
                frames_tgt_trackvid_x0 = _colorize_depth_frames(frames_tgt_trackvid_x0)
                frames_tgt_trackvid_xt = _colorize_depth_frames(frames_tgt_trackvid_xt)
                frames_tgt_trackvid_x0_hat = _colorize_depth_frames(frames_tgt_trackvid_x0_hat)

            use_two_row = frames_absolute_track is not None
            if use_two_row:
                _is_two_row = True
                sec_gt_lbl = "depth_gt" if depth_secondary else "tgt_track_video_gt"
                sec_noisy_lbl = "depth_noisy" if depth_secondary else "tgt_track_video_noisy"
                sec_dn_lbl = "depth_denoised" if depth_secondary else "tgt_track_video_denoised"
                row1_labels = (
                    ["src_rgb"]
                    + (["xyz_reference"] if frames_xyz_cond is not None else [])
                    + ["tgt_track_absolute_gt"]
                )
                row2_labels = [
                    "tgt_track_residual_gt", "tgt_track_residual_noisy", "tgt_track_residual_denoised",
                    sec_gt_lbl, sec_noisy_lbl, sec_dn_lbl,
                ]

            n_frames = min(
                len(frames_src),
                len(frames_tgt_track_x0),
                len(frames_tgt_track_xt),
                len(frames_tgt_track_x0_hat),
                len(frames_tgt_trackvid_x0),
                len(frames_tgt_trackvid_xt),
                len(frames_tgt_trackvid_x0_hat),
            )
            q_vis = max(0, min(int(track_query_idx), int(n_frames) - 1)) if n_frames > 0 else 0
            for i in range(n_frames):
                src_rgb = np.array(frames_src[i])
                arr_xyz = None
                if frames_xyz_cond is not None and i < len(frames_xyz_cond):
                    arr_xyz = np.array(frames_xyz_cond[i])
                    if arr_xyz.shape[:2] != src_rgb.shape[:2]:
                        arr_xyz = np.array(
                            Image.fromarray(arr_xyz).resize((src_rgb.shape[1], src_rgb.shape[0]), resample=Image.BILINEAR)
                        )

                tgt_track_x0_arr = np.array(frames_tgt_track_x0[i])
                tgt_track_xt_arr = np.array(frames_tgt_track_xt[i])
                tgt_track_x0_hat_arr = np.array(frames_tgt_track_x0_hat[i])
                tgt_depth_x0_arr = np.array(frames_tgt_trackvid_x0[i])
                tgt_depth_xt_arr = np.array(frames_tgt_trackvid_xt[i])
                tgt_depth_x0_hat_arr = np.array(frames_tgt_trackvid_x0_hat[i])

                if use_two_row and frames_absolute_track is not None and i < len(frames_absolute_track):
                    arr_abs = np.array(frames_absolute_track[i])
                    if arr_abs.shape[:2] != src_rgb.shape[:2]:
                        arr_abs = np.array(
                            Image.fromarray(arr_abs).resize((src_rgb.shape[1], src_rgb.shape[0]), resample=Image.BILINEAR)
                        )
                    row1_panels = [src_rgb] + ([arr_xyz] if arr_xyz is not None else []) + [arr_abs]
                    row2_panels = [
                        tgt_track_x0_arr, tgt_track_xt_arr, tgt_track_x0_hat_arr,
                        tgt_depth_x0_arr, tgt_depth_xt_arr, tgt_depth_x0_hat_arr,
                    ]
                    frames_combined.append(_build_two_row_frame(row1_panels, row1_labels, row2_panels, row2_labels))
                else:
                    parts = [src_rgb]
                    if arr_xyz is not None:
                        parts.append(arr_xyz)
                    if use_query_frame_impulse:
                        parts.append(_impulse_col(src_rgb.shape[0], src_rgb.shape[1], is_query=(int(i) == int(q_vis))))
                    parts.extend([
                        tgt_track_x0_arr, tgt_track_xt_arr, tgt_track_x0_hat_arr,
                        tgt_depth_x0_arr, tgt_depth_xt_arr, tgt_depth_x0_hat_arr,
                    ])
                    if frames_absolute_track is not None and i < len(frames_absolute_track):
                        arr_abs = np.array(frames_absolute_track[i])
                        if arr_abs.shape[:2] != src_rgb.shape[:2]:
                            arr_abs = np.array(
                                Image.fromarray(arr_abs).resize((src_rgb.shape[1], src_rgb.shape[0]), resample=Image.BILINEAR)
                            )
                        parts.append(arr_abs)
                    frames_combined.append(Image.fromarray(np.concatenate(parts, axis=1)))
        else:
            frames_tgt_x0 = decode_latents_to_video_frames(
                pipe, slices_x0.target_latents, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
            )
            frames_tgt_xt = decode_latents_to_video_frames(
                pipe, slices_xt.target_latents, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
            )
            frames_tgt_x0_hat = decode_latents_to_video_frames(
                pipe, slices_x0_hat.target_latents, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride
            )

            frames_tgt_x0 = _maybe_truncate_frames(frames_tgt_x0, max_frames)
            frames_tgt_xt = _maybe_truncate_frames(frames_tgt_xt, max_frames)
            frames_tgt_x0_hat = _maybe_truncate_frames(frames_tgt_x0_hat, max_frames)

            n_frames = min(len(frames_src), len(frames_tgt_x0), len(frames_tgt_xt), len(frames_tgt_x0_hat))
            q_vis = max(0, min(int(track_query_idx), int(n_frames) - 1)) if n_frames > 0 else 0
            for i in range(n_frames):
                src_rgb = np.array(frames_src[i])
                parts = [src_rgb]
                if frames_xyz_cond is not None and i < len(frames_xyz_cond):
                    arr_xyz = np.array(frames_xyz_cond[i])
                    if arr_xyz.shape[:2] != src_rgb.shape[:2]:
                        arr_xyz = np.array(
                            Image.fromarray(arr_xyz).resize((src_rgb.shape[1], src_rgb.shape[0]), resample=Image.BILINEAR)
                        )
                    parts.append(arr_xyz)
                if use_query_frame_impulse:
                    parts.append(_impulse_col(src_rgb.shape[0], src_rgb.shape[1], is_query=(int(i) == int(q_vis))))

                tgt_x0 = np.array(frames_tgt_x0[i])
                tgt_xt = np.array(frames_tgt_xt[i])
                tgt_x0_hat = np.array(frames_tgt_x0_hat[i])
                parts.extend([tgt_x0, tgt_xt, tgt_x0_hat])

                # Add absolute track if in residual mode
                if frames_absolute_track is not None and i < len(frames_absolute_track):
                    arr_abs = np.array(frames_absolute_track[i])
                    if arr_abs.shape[:2] != src_rgb.shape[:2]:
                        arr_abs = np.array(
                            Image.fromarray(arr_abs).resize((src_rgb.shape[1], src_rgb.shape[0]), resample=Image.BILINEAR)
                        )
                    parts.append(arr_abs)

                frames_combined.append(Image.fromarray(np.concatenate(parts, axis=1)))
    else:
        assert frames_x0_concat is not None and frames_xt_concat is not None and frames_x0_hat_concat is not None
        # Width/Frame mode: extract RGB once, then show target portions
        n_frames = min(len(frames_x0_concat), len(frames_xt_concat), len(frames_x0_hat_concat))
        q_vis = max(0, min(int(track_query_idx), int(n_frames) - 1)) if n_frames > 0 else 0
        for i, (f_x0, f_xt, f_x0_hat) in enumerate(zip(frames_x0_concat, frames_xt_concat, frames_x0_hat_concat)):
            arr_x0 = np.array(f_x0)
            arr_xt = np.array(f_xt)
            arr_x0_hat = np.array(f_x0_hat)
            arr_xyz = None
            if frames_xyz_cond is not None and i < len(frames_xyz_cond):
                arr_xyz = np.array(frames_xyz_cond[i])

            # Split each frame to extract RGB and target portions
            if v2v_concat_mode == "width":
                # Split horizontally (width dimension)
                if multimodality_track_depth:
                    num_domains = 4
                elif multimodality_nvs or multimodality_tracking:
                    num_domains = 3
                else:
                    num_domains = 2
                split_w = arr_x0.shape[1] // num_domains

                # Always extract source RGB (from x0)
                src_rgb = arr_x0[:, :split_w, :]

                if multimodality_track_depth:
                    # 4-way split: [source_rgb | target_rgb | target_track | target_depth]
                    tgt_rgb_x0 = arr_x0[:, split_w:2*split_w, :]
                    tgt_track_x0 = arr_x0[:, 2*split_w:3*split_w, :]
                    tgt_depth_x0 = arr_x0[:, 3*split_w:, :]

                    tgt_rgb_xt = arr_xt[:, split_w:2*split_w, :]
                    tgt_track_xt = arr_xt[:, 2*split_w:3*split_w, :]
                    tgt_depth_xt = arr_xt[:, 3*split_w:, :]

                    tgt_rgb_x0_hat = arr_x0_hat[:, split_w:2*split_w, :]
                    tgt_track_x0_hat = arr_x0_hat[:, 2*split_w:3*split_w, :]
                    tgt_depth_x0_hat = arr_x0_hat[:, 3*split_w:, :]

                    tgt_depth_x0 = _colorize_depth_frame(tgt_depth_x0)
                    tgt_depth_xt = _colorize_depth_frame(tgt_depth_xt)
                    tgt_depth_x0_hat = _colorize_depth_frame(tgt_depth_x0_hat)

                    if arr_xyz is not None and arr_xyz.shape[:2] != src_rgb.shape[:2]:
                        arr_xyz = np.array(
                            Image.fromarray(arr_xyz).resize((src_rgb.shape[1], src_rgb.shape[0]), resample=Image.BILINEAR)
                        )
                    xyz_placeholder = (
                        arr_xyz
                        if arr_xyz is not None else
                        _add_panel_border(_blank_panel_like(src_rgb), color=(255, 0, 0), border_px=4)
                    )
                    impulse_panel = (
                        _impulse_col(src_rgb.shape[0], src_rgb.shape[1], is_query=(int(i) == int(q_vis)))
                        if use_query_frame_impulse else _blank_panel_like(src_rgb)
                    )
                    _is_two_row = True
                    combined = np.array(
                        _build_multi_row_frame(
                            [
                                [src_rgb, xyz_placeholder, impulse_panel, _blank_panel_like(src_rgb)],
                                [tgt_rgb_x0, tgt_track_x0, tgt_depth_x0, tgt_rgb_xt],
                                [tgt_track_xt, tgt_depth_xt, tgt_rgb_x0_hat, tgt_track_x0_hat],
                                [tgt_depth_x0_hat, _blank_panel_like(src_rgb), _blank_panel_like(src_rgb), _blank_panel_like(src_rgb)],
                            ],
                            [
                                ["src_rgb", "xyz_reference" if arr_xyz is not None else "xyz_reference_off", "query_impulse" if use_query_frame_impulse else "", ""],
                                ["tgt_rgb_gt", "tgt_track_gt", "tgt_depth_gt", "tgt_rgb_noisy"],
                                ["tgt_track_noisy", "tgt_depth_noisy", "tgt_rgb_denoised", "tgt_track_denoised"],
                                ["tgt_depth_denoised", "", "", ""],
                            ],
                        )
                    )
                elif multimodality_nvs:
                    # 3-way split: [source_rgb | target_rgb | target_depth]
                    # Extract target RGB and target depth separately
                    tgt_rgb_x0 = arr_x0[:, split_w:2*split_w, :]
                    tgt_depth_x0 = arr_x0[:, 2*split_w:, :]

                    tgt_rgb_xt = arr_xt[:, split_w:2*split_w, :]
                    tgt_depth_xt = arr_xt[:, 2*split_w:, :]

                    tgt_rgb_x0_hat = arr_x0_hat[:, split_w:2*split_w, :]
                    tgt_depth_x0_hat = arr_x0_hat[:, 2*split_w:, :]

                    tgt_depth_x0 = _colorize_depth_frame(tgt_depth_x0)
                    tgt_depth_xt = _colorize_depth_frame(tgt_depth_xt)
                    tgt_depth_x0_hat = _colorize_depth_frame(tgt_depth_x0_hat)
                    if arr_xyz is not None and arr_xyz.shape[:2] != src_rgb.shape[:2]:
                        arr_xyz = np.array(
                            Image.fromarray(arr_xyz).resize((src_rgb.shape[1], src_rgb.shape[0]), resample=Image.BILINEAR)
                        )
                    xyz_placeholder = (
                        arr_xyz
                        if arr_xyz is not None else
                        _add_panel_border(_blank_panel_like(src_rgb), color=(255, 0, 0), border_px=4)
                    )
                    impulse_panel = (
                        _impulse_col(src_rgb.shape[0], src_rgb.shape[1], is_query=(int(i) == int(q_vis)))
                        if use_query_frame_impulse else _blank_panel_like(src_rgb)
                    )
                    _is_two_row = True
                    combined = np.array(
                        _build_multi_row_frame(
                            [
                                [src_rgb, xyz_placeholder, impulse_panel],
                                [tgt_rgb_x0, tgt_depth_x0, tgt_rgb_xt],
                                [tgt_depth_xt, tgt_rgb_x0_hat, tgt_depth_x0_hat],
                            ],
                            [
                                ["src_rgb", "xyz_reference" if arr_xyz is not None else "xyz_reference_off", "query_impulse" if use_query_frame_impulse else ""],
                                ["tgt_rgb_gt", "tgt_depth_gt", "tgt_rgb_noisy"],
                                ["tgt_depth_noisy", "tgt_rgb_denoised", "tgt_depth_denoised"],
                            ],
                        )
                    )
                elif multimodality_tracking:
                    # 3-way split: [source_rgb | target_track | target_track_video/depth]
                    tgt_track_x0 = arr_x0[:, split_w:2 * split_w, :]
                    tgt_track_xt = arr_xt[:, split_w:2 * split_w, :]
                    tgt_track_x0_hat = arr_x0_hat[:, split_w:2 * split_w, :]

                    tgt_trackvid_x0 = arr_x0[:, 2 * split_w:, :]
                    tgt_trackvid_xt = arr_xt[:, 2 * split_w:, :]
                    tgt_trackvid_x0_hat = arr_x0_hat[:, 2 * split_w:, :]

                    # Colorize secondary modality if it carries depth
                    if depth_secondary:
                        tgt_trackvid_x0 = _colorize_depth_frame(tgt_trackvid_x0)
                        tgt_trackvid_xt = _colorize_depth_frame(tgt_trackvid_xt)
                        tgt_trackvid_x0_hat = _colorize_depth_frame(tgt_trackvid_x0_hat)

                    if frames_absolute_track is not None and i < len(frames_absolute_track):
                        # 2-row layout: Row 1 = inputs/GT, Row 2 = predictions
                        arr_abs = np.array(frames_absolute_track[i])
                        if arr_abs.shape[:2] != src_rgb.shape[:2]:
                            arr_abs = np.array(
                                Image.fromarray(arr_abs).resize((src_rgb.shape[1], src_rgb.shape[0]), resample=Image.BILINEAR)
                            )
                        if arr_xyz is not None and arr_xyz.shape[:2] != src_rgb.shape[:2]:
                            arr_xyz = np.array(
                                Image.fromarray(arr_xyz).resize((src_rgb.shape[1], src_rgb.shape[0]), resample=Image.BILINEAR)
                            )
                        _is_two_row = True
                        sec_gt_lbl = "depth_gt" if depth_secondary else "tgt_track_video_gt"
                        sec_noisy_lbl = "depth_noisy" if depth_secondary else "tgt_track_video_noisy"
                        sec_dn_lbl = "depth_denoised" if depth_secondary else "tgt_track_video_denoised"
                        row1_panels = [src_rgb] + ([arr_xyz] if arr_xyz is not None else []) + [arr_abs]
                        row1_lbls = (
                            ["src_rgb"]
                            + (["xyz_reference"] if arr_xyz is not None else [])
                            + ["tgt_track_absolute_gt"]
                        )
                        row2_panels = [
                            tgt_track_x0, tgt_track_xt, tgt_track_x0_hat,
                            tgt_trackvid_x0, tgt_trackvid_xt, tgt_trackvid_x0_hat,
                        ]
                        row2_lbls = [
                            "tgt_track_residual_gt", "tgt_track_residual_noisy", "tgt_track_residual_denoised",
                            sec_gt_lbl, sec_noisy_lbl, sec_dn_lbl,
                        ]
                        combined = np.array(_build_two_row_frame(row1_panels, row1_lbls, row2_panels, row2_lbls))
                    else:
                        parts = [src_rgb]
                        if arr_xyz is not None:
                            if arr_xyz.shape[:2] != src_rgb.shape[:2]:
                                arr_xyz = np.array(
                                    Image.fromarray(arr_xyz).resize((src_rgb.shape[1], src_rgb.shape[0]), resample=Image.BILINEAR)
                                )
                            parts.append(arr_xyz)
                        if use_query_frame_impulse:
                            parts.append(_impulse_col(src_rgb.shape[0], src_rgb.shape[1], is_query=(int(i) == int(q_vis))))
                        parts.extend([tgt_track_x0, tgt_track_xt, tgt_track_x0_hat,
                                       tgt_trackvid_x0, tgt_trackvid_xt, tgt_trackvid_x0_hat])
                        combined = np.concatenate(parts, axis=1)
                else:
                    # 2-way split: [source_rgb | target_rgb]
                    tgt_rgb_x0 = arr_x0[:, split_w:, :]
                    tgt_rgb_xt = arr_xt[:, split_w:, :]
                    tgt_rgb_x0_hat = arr_x0_hat[:, split_w:, :]

                    if arr_xyz is not None and arr_xyz.shape[:2] != src_rgb.shape[:2]:
                        arr_xyz = np.array(
                            Image.fromarray(arr_xyz).resize((src_rgb.shape[1], src_rgb.shape[0]), resample=Image.BILINEAR)
                        )

                    # RGB-only Track4D debug: arrange conditioning on the first row and
                    # GT/noisy/denoised target RGB on the second row.
                    if frames_absolute_track is None and (arr_xyz is not None or use_query_frame_impulse):
                        _is_two_row = True
                        xyz_placeholder = (
                            arr_xyz
                            if arr_xyz is not None else
                            _add_panel_border(_blank_panel_like(src_rgb), color=(255, 0, 0), border_px=4)
                        )
                        row1_panels = [
                            src_rgb,
                            xyz_placeholder,
                            _impulse_col(src_rgb.shape[0], src_rgb.shape[1], is_query=(int(i) == int(q_vis)))
                            if use_query_frame_impulse else _blank_panel_like(src_rgb),
                        ]
                        row1_lbls = [
                            "src_rgb",
                            "xyz_reference" if arr_xyz is not None else "xyz_reference_off",
                            "query_impulse" if use_query_frame_impulse else "",
                        ]
                        row2_panels = [tgt_rgb_x0, tgt_rgb_xt, tgt_rgb_x0_hat]
                        row2_lbls = ["tgt_gt", "tgt_noisy", "tgt_denoised"]
                        combined = np.array(_build_two_row_frame(row1_panels, row1_lbls, row2_panels, row2_lbls))
                    else:
                        # Layout: src_rgb | tgt_rgb_gt | tgt_rgb_noisy | tgt_rgb_denoised
                        parts = [src_rgb]
                        if arr_xyz is not None:
                            parts.append(arr_xyz)
                        if use_query_frame_impulse:
                            parts.append(_impulse_col(src_rgb.shape[0], src_rgb.shape[1], is_query=(int(i) == int(q_vis))))
                        parts.extend([tgt_rgb_x0, tgt_rgb_xt, tgt_rgb_x0_hat])

                        # Add absolute track if in residual mode
                        if frames_absolute_track is not None and i < len(frames_absolute_track):
                            arr_abs = np.array(frames_absolute_track[i])
                            if arr_abs.shape[:2] != src_rgb.shape[:2]:
                                arr_abs = np.array(
                                    Image.fromarray(arr_abs).resize((src_rgb.shape[1], src_rgb.shape[0]), resample=Image.BILINEAR)
                                )
                            parts.append(arr_abs)

                        combined = np.concatenate(parts, axis=1)
            frames_combined.append(Image.fromarray(combined))

    has_query_idx = ("track_query_idx" in batch_data) or bool(use_query_frame_impulse) or bool(predict_residual)
    channel_source = str(
        inputs_shared.get(
            "v2v_channel_condition_source",
            getattr(training_module, "v2v_channel_condition_source", "rgb"),
        )
        or "rgb"
    ).strip().lower()
    channel_condition_label = None
    if v2v_concat_mode == "channel" and frames_channel_cond is not None:
        channel_condition_label = "rgb_input" if channel_source == "rgb" else f"{channel_source}_input"
    column_labels = _build_column_labels(
        v2v_concat_mode=str(v2v_concat_mode),
        multimodality_nvs=bool(multimodality_nvs),
        multimodality_tracking=bool(multimodality_tracking),
        has_xyz_cond=frames_xyz_cond is not None,
        has_query_impulse=bool(use_query_frame_impulse),
        has_absolute_track=frames_absolute_track is not None,
        has_depth_secondary=bool(depth_secondary),
        channel_condition_label=channel_condition_label,
        has_error_map=frames_absolute_error is not None,
    )
    # 2-row frames already have per-row captions drawn inline; skip global pass for those
    if frames_combined and not _is_two_row:
        frames_combined = [_draw_column_captions(f, column_labels) for f in frames_combined]
    if has_query_idx:
        combined_name = f"debug_t{t_float:.3f}_q{int(track_query_idx)}.mp4"
    else:
        combined_name = f"debug_t{t_float:.3f}.mp4"
    combined_path = os.path.join(step_dir, combined_name)
    _write_mp4(frames_combined, combined_path, fps=fps, quality=quality)

    paths = {"combined_mp4": combined_path}

    if frames_xyz_cond is not None:
        xyz_path = os.path.join(step_dir, f"xyz_condition_t{t_float:.3f}.mp4")
        _write_mp4(frames_xyz_cond, xyz_path, fps=fps, quality=quality)
        paths["xyz_condition_mp4"] = xyz_path

    if frames_absolute_error is not None:
        err_path = os.path.join(step_dir, f"absolute_track_error_t{t_float:.3f}.mp4")
        _write_mp4(frames_absolute_error, err_path, fps=fps, quality=quality)
        paths["absolute_track_error_mp4"] = err_path

    # === Pointmap Z-Channel Visualization ===
    # If predicting pointmaps, extract and save z-channel as grayscale videos
    # (matches the approach in Wan2.2-TI2V-5B-v2v_inference_stream3r.py:717-743)
    pointmap_stats = _extract_pointmap_stats(batch_data)
    if pointmap_stats is not None:
        try:
            # For frame/width concat modes, we need to extract only the pointmap latents
            # For channel mode, x0/xt/x0_hat are already pointmap latents
            if v2v_concat_mode in {"channel", "none", "rgb_only"}:
                pointmap_latents_x0 = x0
                pointmap_latents_xt = xt
                pointmap_latents_x0_hat = x0_hat
            else:
                # Split concatenated latents to get pointmap portion
                slices = _split_v2v_latents(
                    x0,
                    v2v_concat_mode,
                    multimodality_nvs=multimodality_nvs,
                    multimodality_tracking=multimodality_tracking,
                    multimodality_track_depth=multimodality_track_depth,
                )
                if (multimodality_nvs or multimodality_tracking) and slices.target_rgb_slice is not None:
                    # Pointmap visualization should use the primary target branch.
                    pointmap_latents_x0 = x0[slices.target_rgb_slice]
                    pointmap_latents_xt = xt[slices.target_rgb_slice]
                    pointmap_latents_x0_hat = x0_hat[slices.target_rgb_slice]
                else:
                    pointmap_latents_x0 = x0[slices.target_slice]
                    pointmap_latents_xt = xt[slices.target_slice]
                    pointmap_latents_x0_hat = x0_hat[slices.target_slice]

            # Decode pointmap latents to get pointmap tensors (B, 3, T, H, W)
            pointmap_x0 = decode_latents_to_tensor(pipe, pointmap_latents_x0, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride)
            pointmap_xt = decode_latents_to_tensor(pipe, pointmap_latents_xt, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride)
            pointmap_x0_hat = decode_latents_to_tensor(pipe, pointmap_latents_x0_hat, tiled=tiled_decode, tile_size=tile_size, tile_stride=tile_stride)

            # Extract z-channel (grayscale visualization, brighter = larger z)
            # Input is decoded normalized pointmap in [-1, 1]
            z_frames_x0 = _extract_z_channel_frames(pointmap_x0)
            z_frames_xt = _extract_z_channel_frames(pointmap_xt)
            z_frames_x0_hat = _extract_z_channel_frames(pointmap_x0_hat)

            # Truncate frames if needed
            z_frames_x0 = _maybe_truncate_frames(z_frames_x0, max_frames)
            z_frames_xt = _maybe_truncate_frames(z_frames_xt, max_frames)
            z_frames_x0_hat = _maybe_truncate_frames(z_frames_x0_hat, max_frames)

            # Save individual z-channel videos
            z_x0_path = os.path.join(step_dir, f"pointmap_z_x0_t{t_float:.3f}.mp4")
            z_xt_path = os.path.join(step_dir, f"pointmap_z_xt_t{t_float:.3f}.mp4")
            z_x0_hat_path = os.path.join(step_dir, f"pointmap_z_x0_hat_t{t_float:.3f}.mp4")

            _write_mp4(z_frames_x0, z_x0_path, fps=fps, quality=quality)
            _write_mp4(z_frames_xt, z_xt_path, fps=fps, quality=quality)
            _write_mp4(z_frames_x0_hat, z_x0_hat_path, fps=fps, quality=quality)

            # Save combined z-channel video (x0 | xt | x0_hat side-by-side)
            z_frames_combined = []
            for z_x0, z_xt, z_x0_hat in zip(z_frames_x0, z_frames_xt, z_frames_x0_hat):
                arr_z_x0 = np.array(z_x0)
                arr_z_xt = np.array(z_xt)
                arr_z_x0_hat = np.array(z_x0_hat)
                combined_z = np.concatenate([arr_z_x0, arr_z_xt, arr_z_x0_hat], axis=1)
                z_frames_combined.append(_draw_column_captions(Image.fromarray(combined_z), ["z_x0", "z_xt", "z_x0_hat"]))

            z_combined_path = os.path.join(step_dir, f"pointmap_z_combined_t{t_float:.3f}.mp4")
            _write_mp4(z_frames_combined, z_combined_path, fps=fps, quality=quality)

            paths.update({
                "pointmap_z_x0": z_x0_path,
                "pointmap_z_xt": z_xt_path,
                "pointmap_z_x0_hat": z_x0_hat_path,
                "pointmap_z_combined": z_combined_path,
            })

            print(f"  ✓ Saved pointmap z-channel visualizations (t={t_float:.3f})")

        except Exception as e:
            print(f"  ⚠ Failed to save pointmap z-channel visualizations: {e}")

    # Determine layout description based on concat mode and multi-modality
    if v2v_concat_mode in {"none", "rgb_only"}:
        layout_desc = "rgb_input | rgb_input_xt | pred_tracking (RGB-only TrackCraft3r-style debug)"
    elif v2v_concat_mode == "channel":
        cond_desc = channel_condition_label or "cond_input"
        layout_desc = f"{cond_desc} | x0_gt | xt | x0_hat (horizontal, channel-concat debug)"
        if frames_xyz_cond is not None:
            layout_desc = f"{cond_desc} | x0_gt | xyz_reference | xt | x0_hat (horizontal, channel-concat debug)"
        if frames_absolute_track is not None:
            if frames_xyz_cond is not None:
                layout_desc = f"{cond_desc} | tgt_residual_gt | xyz_reference | tgt_residual_noisy | pred_residual | tgt_absolute_gt (channel-concat residual debug)"
            else:
                layout_desc = f"{cond_desc} | tgt_residual_gt | tgt_residual_noisy | pred_residual | tgt_absolute_gt (channel-concat residual debug)"
            if frames_absolute_error is not None:
                layout_desc = layout_desc.replace(" (channel-concat", " | tgt_abs_error (channel-concat")
    elif v2v_concat_mode == "width":
        if multimodality_nvs:
            layout_desc = "src_rgb | tgt_rgb_gt | tgt_depth_gt | tgt_rgb_noisy | tgt_depth_noisy | tgt_rgb_denoised | tgt_depth_denoised (7 components, multi-modality)"
            if frames_xyz_cond is not None:
                layout_desc = "src_rgb | xyz_reference | tgt_rgb_gt | tgt_depth_gt | tgt_rgb_noisy | tgt_depth_noisy | tgt_rgb_denoised | tgt_depth_denoised (8 components, multi-modality)"
        elif multimodality_tracking:
            layout_desc = "src_rgb | tgt_track_gt | tgt_track_noisy | tgt_track_denoised | tgt_track_video_gt | tgt_track_video_noisy | tgt_track_video_denoised (7 components, multimodality tracking)"
            if frames_xyz_cond is not None:
                layout_desc = "src_rgb | xyz_reference | tgt_track_gt | tgt_track_noisy | tgt_track_denoised | tgt_track_video_gt | tgt_track_video_noisy | tgt_track_video_denoised (8 components, multimodality tracking)"
            if frames_absolute_track is not None:
                if frames_xyz_cond is not None:
                    layout_desc = "src_rgb | xyz_reference | tgt_track_residual_gt | tgt_track_residual_noisy | tgt_track_residual_denoised | tgt_track_video_gt | tgt_track_video_noisy | tgt_track_video_denoised | tgt_track_absolute_gt (9 components, multimodality tracking residual)"
                else:
                    layout_desc = "src_rgb | tgt_track_residual_gt | tgt_track_residual_noisy | tgt_track_residual_denoised | tgt_track_video_gt | tgt_track_video_noisy | tgt_track_video_denoised | tgt_track_absolute_gt (8 components, multimodality tracking residual)"
        else:
            layout_desc = "src_rgb | tgt_gt | tgt_noisy | tgt_denoised (4 components, RGB-only)"
            if frames_xyz_cond is not None:
                layout_desc = "src_rgb | xyz_reference | tgt_gt | tgt_noisy | tgt_denoised (5 components, RGB-only)"
            if frames_absolute_track is not None:
                # In residual mode: tgt_gt is residual, add absolute track column
                if frames_xyz_cond is not None:
                    layout_desc = "src_rgb | xyz_reference | tgt_residual_gt | tgt_residual_noisy | tgt_residual_denoised | tgt_absolute_gt (6 components, residual mode)"
                else:
                    layout_desc = "src_rgb | tgt_residual_gt | tgt_residual_noisy | tgt_residual_denoised | tgt_absolute_gt (5 components, residual mode)"
    else:  # frame mode
        if multimodality_nvs:
            layout_desc = "src_rgb | tgt_rgb_gt | tgt_depth_gt | tgt_rgb_noisy | tgt_depth_noisy | tgt_rgb_denoised | tgt_depth_denoised (7 components, multi-modality)"
            if frames_xyz_cond is not None:
                layout_desc = "src_rgb | xyz_reference | tgt_rgb_gt | tgt_depth_gt | tgt_rgb_noisy | tgt_depth_noisy | tgt_rgb_denoised | tgt_depth_denoised (8 components, multi-modality)"
        elif multimodality_tracking:
            layout_desc = "src_rgb | tgt_track_gt | tgt_track_noisy | tgt_track_denoised | tgt_track_video_gt | tgt_track_video_noisy | tgt_track_video_denoised (7 components, multimodality tracking)"
            if frames_xyz_cond is not None:
                layout_desc = "src_rgb | xyz_reference | tgt_track_gt | tgt_track_noisy | tgt_track_denoised | tgt_track_video_gt | tgt_track_video_noisy | tgt_track_video_denoised (8 components, multimodality tracking)"
            if frames_absolute_track is not None:
                if frames_xyz_cond is not None:
                    layout_desc = "src_rgb | xyz_reference | tgt_track_residual_gt | tgt_track_residual_noisy | tgt_track_residual_denoised | tgt_track_video_gt | tgt_track_video_noisy | tgt_track_video_denoised | tgt_track_absolute_gt (9 components, multimodality tracking residual)"
                else:
                    layout_desc = "src_rgb | tgt_track_residual_gt | tgt_track_residual_noisy | tgt_track_residual_denoised | tgt_track_video_gt | tgt_track_video_noisy | tgt_track_video_denoised | tgt_track_absolute_gt (8 components, multimodality tracking residual)"
        else:
            layout_desc = "src_rgb | tgt_gt | tgt_noisy | tgt_denoised (4 components, frame concat)"
            if frames_xyz_cond is not None:
                layout_desc = "src_rgb | xyz_reference | tgt_gt | tgt_noisy | tgt_denoised (5 components, frame concat)"
            if frames_absolute_track is not None:
                # In residual mode: tgt_gt is residual, add absolute track column
                if frames_xyz_cond is not None:
                    layout_desc = "src_rgb | xyz_reference | tgt_residual_gt | tgt_residual_noisy | tgt_residual_denoised | tgt_absolute_gt (6 components, residual mode)"
                else:
                    layout_desc = "src_rgb | tgt_residual_gt | tgt_residual_noisy | tgt_residual_denoised | tgt_absolute_gt (5 components, residual mode)"
    if use_query_frame_impulse and "query_impulse" not in layout_desc:
        if "xyz_reference | " in layout_desc:
            layout_desc = layout_desc.replace("xyz_reference | ", "xyz_reference | query_impulse | ")
        elif "src_rgb | " in layout_desc:
            layout_desc = layout_desc.replace("src_rgb | ", "src_rgb | query_impulse | ")
        elif "x0_gt | " in layout_desc:
            layout_desc = layout_desc.replace("x0_gt | ", "x0_gt | query_impulse | ")

    if _is_two_row and multimodality_nvs:
        layout_desc = "row1: src_rgb | xyz_reference/xyz_reference_off | query_impulse; row2: tgt_rgb_gt | tgt_depth_gt | tgt_rgb_noisy; row3: tgt_depth_noisy | tgt_rgb_denoised | tgt_depth_denoised (3x3 RGB+depth debug layout)"
    elif _is_two_row and not (multimodality_nvs or multimodality_tracking):
        layout_desc = "row1: src_rgb | xyz_reference(optional) | query_impulse(optional); row2: tgt_gt | tgt_noisy | tgt_denoised (2x3 RGB-only debug layout)"

    track_video_prenorm_flag = inputs_shared.get("track_video_prenormalized", False)
    if torch.is_tensor(track_video_prenorm_flag):
        track_video_prenorm_flag = bool(track_video_prenorm_flag.detach().cpu().bool().any().item())
    else:
        track_video_prenorm_flag = bool(track_video_prenorm_flag)

    meta = {
        "global_step": int(global_step),
        "v2v_concat_mode": str(v2v_concat_mode),
        "multimodality_nvs": bool(multimodality_nvs),
        "multimodality_tracking": bool(multimodality_tracking),
        "track_video_prenormalized": bool(track_video_prenorm_flag),
        "track_query_idx": int(track_query_idx),
        "query_impulse_present": bool(use_query_frame_impulse),
        "xyz_condition_present": frames_xyz_cond is not None,
        "xyz_reference_present": frames_xyz_cond is not None,
        "channel_condition_label": channel_condition_label,
        "predict_residual": bool(predict_residual),
        "absolute_track_present": frames_absolute_track is not None,
        "absolute_track_error_present": frames_absolute_error is not None,
        "absolute_track_error_stats": absolute_error_stats,
        "timestep_id": int(timestep_id.item()),
        "timestep": float(timestep.detach().float().cpu().item()),
        "sigma": float(sigma.detach().float().cpu().item()),
        "min_timestep_boundary": int(min_timestep_boundary),
        "max_timestep_boundary": int(max_timestep_boundary),
        "paths": {k: os.path.relpath(v, output_root) for k, v in paths.items()},
        "shapes": {
            "x0": tuple(int(x) for x in x0.shape),
            "xt": tuple(int(x) for x in xt.shape),
            "x0_hat": tuple(int(x) for x in x0_hat.shape),
        },
        "layout": layout_desc,
        "pointmap_mode": pointmap_stats is not None,
    }

    # Add pointmap-specific metadata if available
    if pointmap_stats is not None:
        meta["pointmap_stats"] = {
            "pointmap_q_low": pointmap_stats["pointmap_q_low"].tolist() if isinstance(pointmap_stats["pointmap_q_low"], np.ndarray) else pointmap_stats["pointmap_q_low"],
            "pointmap_q_high": pointmap_stats["pointmap_q_high"].tolist() if isinstance(pointmap_stats["pointmap_q_high"], np.ndarray) else pointmap_stats["pointmap_q_high"],
            "common_scale": pointmap_stats["common_scale"],
        }
    with open(os.path.join(step_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    # Best-effort restore training compute models (esp. under VRAM management).
    pipe.load_models_to_device(list(pipe.in_iteration_models))

    return meta
