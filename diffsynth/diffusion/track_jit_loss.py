"""Flow-matching loss for the from-scratch TrackJiT model (VDM-feature-conditioned 3D-track diffusion).

NEW, self-contained, BACKWARD-COMPATIBLE: only imported by the new ``sft:trackjit`` task path; existing
losses/tasks are untouched. Reuses the EXACT K-space signed-log-ratio target builder from ``loss.py`` so
the supervision matches the current pixel-token runs, then diffuses it with TrackJiT conditioned on
frozen Wan-VDM features (cross-attn).

Expects on ``pipe``:
  - ``pipe.dit``                 = a TrackJiT instance (installed by the training seam)
  - ``pipe.vdm_feature_provider``= a VDMFeatureProvider (online mode) OR cached VDM features in inputs
  - ``pipe.scheduler``           = the usual Wan flow-matching scheduler
And in ``inputs``: ``track`` (scaled residual), ``track_valid_mask``, ``xyz_video_cond`` (+ quantiles),
``residual_log_scale_factor`` (K, e.g. 18), plus either cached feature metadata or ``input_video`` for
the online VDM featurizer.
"""
from __future__ import annotations

import os
import re
import hashlib
from pathlib import Path

import torch
from safetensors.torch import load_file


def _string_scalar(value) -> str:
    if value is None:
        return ""
    if torch.is_tensor(value):
        if value.numel() == 0:
            return ""
        return str(value.detach().cpu().flatten()[0].item())
    if isinstance(value, (list, tuple)):
        return _string_scalar(value[0]) if value else ""
    return str(value)


def _cached_feature_scene_key(sample_info: str) -> str:
    text = str(sample_info or "")
    match = re.search(r"scene_(\d{5})_cam(\d+)", text)
    if match:
        return f"scene_{match.group(1)}_cam{match.group(2)}"
    match = re.search(r"(\d{5})_cam(\d+)", text)
    if match:
        return f"scene_{match.group(1)}_cam{match.group(2)}"
    # Non-kubric labels (e.g. WorldTrack PO/PStudio sequence names): sanitize to a stable fs-safe key.
    # MUST match the feature-extractor's key derivation (scripts/features/extract_worldtrack_*; same regex)
    # so the cached features.safetensors are found at <root>/<key>/.
    key = re.sub(r"[^0-9A-Za-z]+", "_", text).strip("_")
    if key:
        return key
    raise ValueError(
        "Cannot infer cached VDM feature scene key from sample_info="
        f"{text!r}; expected e.g. '00001_cam0', 'scene_00001_cam0', or a non-empty label."
    )


def _load_one_scene_feat(pipe, root: str, feature_key: str, scene_key: str) -> torch.Tensor:
    """Load one scene's features -> (1, S, C) on CPU. By default CPU-caches in a growing dict (fine for a few
    scenes); set TRACK_JIT_FEATURE_NO_CACHE=1 to load ONLINE each step (no growing RAM cache) for large corpora
    (1000s of scenes) — the safetensors read is ~ms and the OS page-cache handles repeats."""
    path = Path(root) / scene_key / "features.safetensors"
    if not path.is_file():
        raise FileNotFoundError(f"Cached VDM features not found: {path}")
    if os.environ.get("TRACK_JIT_FEATURE_NO_CACHE"):             # online: load fresh, don't retain in RAM
        tensors = load_file(str(path), device="cpu")
        if feature_key not in tensors:
            raise KeyError(f"{path} does not contain key {feature_key!r}; keys={sorted(tensors.keys())}")
        feat = tensors[feature_key].contiguous()
        if feat.ndim != 3:
            raise ValueError(f"Cached feature {path}:{feature_key} must be BxSxC, got {tuple(feat.shape)}")
        return feat
    cache = getattr(pipe, "_track_jit_feature_cache_cpu", None)
    if cache is None:
        cache = {}
        setattr(pipe, "_track_jit_feature_cache_cpu", cache)
    cache_key = (str(path), feature_key)
    if cache_key not in cache:
        tensors = load_file(str(path), device="cpu")
        if feature_key not in tensors:
            raise KeyError(f"{path} does not contain key {feature_key!r}; keys={sorted(tensors.keys())}")
        feat = tensors[feature_key].contiguous()
        if feat.ndim != 3:
            raise ValueError(f"Cached feature {path}:{feature_key} must be BxSxC, got {tuple(feat.shape)}")
        cache[cache_key] = feat
        if int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")) or "0") == 0:
            print(f"[TrackJiT] loaded cached VDM features {path}:{feature_key} shape={tuple(feat.shape)}")
    return cache[cache_key]


def _load_cached_vdm_features(pipe, inputs, batch: int) -> torch.Tensor | None:
    root = _string_scalar(inputs.get("track_jit_cached_feature_root", "")).strip()
    if not root:
        return None
    feature_key = _string_scalar(inputs.get("track_jit_cached_feature_key", "")).strip()
    if not feature_key:
        layer = int(inputs.get("track_jit_vdm_layer", 20))
        feature_key = f"layer_{layer:02d}"

    # PER-SAMPLE scene lookup so a mixed-scene batch (e.g. 2-sample overfit) gets each sample's own
    # features. sample_info is a per-sample list under default collation; fall back to a single key
    # (broadcast) if it's a scalar.
    sample_info = inputs.get("sample_info", inputs.get("info-dataset_label_instance", ""))
    si_list = list(sample_info) if isinstance(sample_info, (list, tuple)) else [sample_info]
    if len(si_list) == 1 and batch > 1:
        si_list = si_list * batch
    scene_keys = [_cached_feature_scene_key(_string_scalar(si)) for si in si_list]
    feats = [_load_one_scene_feat(pipe, root, feature_key, k) for k in scene_keys]  # each (1, S, C) CPU
    feat = torch.cat(feats, dim=0).to(device=pipe.device, dtype=pipe.torch_dtype)   # (len, S, C)

    if feat.shape[0] == 1 and batch > 1:
        feat = feat.expand(batch, -1, -1)
    elif feat.shape[0] != batch:
        raise ValueError(
            f"Cached feature batch {feat.shape[0]} != training batch {batch} "
            f"(sample_info gave {len(scene_keys)} scene keys)."
        )
    return feat


def _align_vdm_to_track(vdm_features, target, temporal_compression: int, token_patch: int = 16, vae_rate: int = 4,
                        mode: str = "causal_nearest"):
    """Make the VDM token sequence match the track TOKEN grid so joint attention + the shared (t,h,w) 3D
    RoPE line up spatially. The VDM is on the Wan-DiT 16x16 spatial grid (256 tokens/frame).
      tc>1 : target is already the token grid (B,C,T',16,16) -> slice to the leading T'*16*16 tokens.
      tc==1: target is the RAW field (B,3,nf,H,W); the model patchifies it by `token_patch` -> nf*(H/p)*(W/p)
             tokens. The cache has only t_lat = (nf-1)//rate + 1 latent frames, upsampled to nf by `mode`:
               'causal_nearest' (default): frame f -> latent (0 if f==0 else 1+(f-1)//rate). Faithful to the
                  causal-VAE chunk (each latent IS its 4-frame group); blocky (frames in a group identical).
               'trilinear': linear-in-time interp (spatial 16x16 already matches, so trilinear==temporal
                  linear). align_corners=True maps frame f -> latent f/rate, i.e. latent i at frame rate*i =
                  the END of its causal window, latent 0 at frame 0 -> matches the causal-VAE time coords.
                  Smooth + per-frame-distinct (no new info; the 13 latents, interpolated).
    """
    from .track_pixel_tokens import _compressed_frame_count
    t_track = int(target.shape[2])
    if int(temporal_compression) > 1:
        spatial = int(target.shape[3]) * int(target.shape[4])     # token grid (16x16)
        s_track = t_track * spatial
        if vdm_features.shape[1] > s_track:
            return vdm_features[:, :s_track].contiguous()
        if vdm_features.shape[1] < s_track:
            raise ValueError(f"cached VDM tokens {vdm_features.shape[1]} < track tokens {s_track}; cannot align.")
        return vdm_features
    # tc == 1: target is the raw field; token spatial = (H/p)*(W/p), matching the VDM's 16x16 grid.
    p = int(token_patch)
    spatial = (int(target.shape[3]) // p) * (int(target.shape[4]) // p)
    t_lat = _compressed_frame_count(t_track, int(vae_rate))
    need = t_lat * spatial
    if vdm_features.shape[1] < need:
        raise ValueError(f"cached VDM tokens {vdm_features.shape[1]} < {need} latent tokens for {t_track} frames.")
    B, _, C = vdm_features.shape
    vdm_lat = vdm_features[:, :need].reshape(B, t_lat, spatial, C)
    m = str(mode or "causal_nearest").strip().lower()
    if m == "trilinear":
        # interpolate ONLY along time (per spatial,channel): (B,t_lat,spatial,C) -> (B, spatial*C, t_lat)
        x = vdm_lat.permute(0, 2, 3, 1).reshape(B, spatial * C, t_lat).float()
        x = torch.nn.functional.interpolate(x, size=t_track, mode="linear", align_corners=True)
        return x.reshape(B, spatial, C, t_track).permute(0, 3, 1, 2).reshape(B, t_track * spatial, C).to(vdm_features.dtype)
    if m != "causal_nearest":
        raise ValueError(f"unknown vdm temporal upsample mode '{mode}' (use causal_nearest|trilinear).")
    f2l = [0 if f == 0 else 1 + (f - 1) // int(vae_rate) for f in range(t_track)]
    idx = torch.tensor(f2l, device=vdm_features.device, dtype=torch.long)
    return vdm_lat.index_select(1, idx).reshape(B, t_track * spatial, C)


def _track_jit_local_rgb_input(
    inputs,
    *,
    enabled: bool,
    temporal_compression: int = 1,
    token_patch_size: int = 16,
    device=None,
    dtype=None,
    preprocess_video_fn=None,
) -> torch.Tensor | None:
    """Return RGB in the SAME token basis as the noised TrackMMJiT input.

    tc==1 keeps raw B,C,T,H,W and lets TrackMMJiT's Conv3d patchify with (1,p,p).
    tc>1 uses the same causal temporal+spatial packing as the track target, yielding
    B,(tc*p*p*3),T',H/p,W/p and TrackMMJiT patch=(1,1,1).
    """
    if not bool(enabled):
        return None
    if "input_video" not in inputs:
        raise KeyError("track_jit_use_local_rgb_vdm_condition=True requires inputs['input_video'].")
    rgb = inputs["input_video"]
    if not torch.is_tensor(rgb):
        if preprocess_video_fn is None:
            raise TypeError(
                "track_jit local RGB conditioning got non-tensor input_video and no preprocess_video_fn "
                f"(type={type(rgb)})."
            )
        if isinstance(rgb, (list, tuple)) and rgb and isinstance(rgb[0], (list, tuple)):
            rgb = torch.cat(
                [preprocess_video_fn(video, torch_dtype=dtype, device=device) for video in rgb],
                dim=0,
            )
        else:
            rgb = preprocess_video_fn(rgb, torch_dtype=dtype, device=device)
    if rgb.ndim == 4:
        rgb = rgb.unsqueeze(0)
    if rgb.ndim != 5 or int(rgb.shape[1]) != 3:
        raise ValueError(f"input_video must be B,3,T,H,W for local RGB conditioning, got {tuple(rgb.shape)}")
    if device is not None or dtype is not None:
        rgb = rgb.to(device=device if device is not None else rgb.device, dtype=dtype if dtype is not None else rgb.dtype)
    if int(temporal_compression) <= 1:
        return rgb
    from .track_pixel_tokens import _patchify_temporal_spatial
    return _patchify_temporal_spatial(
        rgb.float(), int(token_patch_size), int(temporal_compression)
    ).permute(0, 4, 1, 2, 3).contiguous().to(device=rgb.device, dtype=rgb.dtype)


def _umeyama_sim3(src_n3, dst_n3):
    """Closed-form similarity (Umeyama): return src aligned to dst as s*R*src + t (least-squares over the N
    points). Used for sim3-aligned (worldtrack 'sim3_closed') APD/EPE -- forgives a global pose/scale offset."""
    src = src_n3.double(); dst = dst_n3.double()
    n = src.shape[0]
    if n < 3:
        return src_n3
    sm = src.mean(0); dm = dst.mean(0)
    sc = src - sm; dc = dst - dm
    cov = (dc.t() @ sc) / n
    U, S, Vh = torch.linalg.svd(cov)
    D = torch.eye(3, dtype=torch.float64, device=src.device)
    if torch.det(U @ Vh) < 0:
        D[2, 2] = -1.0
    R = U @ D @ Vh
    var = (sc * sc).sum() / n
    s = (S * torch.diag(D)).sum() / var.clamp_min(1e-12)
    t = dm - s * (R @ sm)
    return (s * (src @ R.t()) + t).to(src_n3.dtype)


def _sim3_aligned_metrics(pred_bcthw, gt_bcthw, valid_b1thw, dyn_b1thw, thresholds=(0.1, 0.3, 0.5, 1.0)):
    """Per-sample sim3-aligned (Umeyama) APD/EPE over valid points; dyn_* over the dynamic subset. APD = mean
    over `thresholds` of fraction(dist<=t). Matches the README/worldtrack sim3_closed scheme (looser than raw)."""
    B = pred_bcthw.shape[0]
    out = {k: [] for k in ("epe_sim3", "apd_sim3", "epe_sim3_dyn", "apd_sim3_dyn")}
    for bi in range(B):
        vm = valid_b1thw[bi, 0].bool()                                   # (T,H,W)
        p = pred_bcthw[bi].permute(1, 2, 3, 0)[vm].float()               # (Nvalid,3)
        g = gt_bcthw[bi].permute(1, 2, 3, 0)[vm].float()
        if p.shape[0] < 3:
            continue
        d = (_umeyama_sim3(p, g) - g).norm(dim=-1)                       # aligned per-point distance
        dynm = dyn_b1thw[bi, 0].bool()[vm]                               # dynamic among valid
        out["epe_sim3"].append(d.mean())
        out["apd_sim3"].append(sum((d <= t).float().mean() for t in thresholds) / len(thresholds))
        if dynm.any():
            dd = d[dynm]
            out["epe_sim3_dyn"].append(dd.mean())
            out["apd_sim3_dyn"].append(sum((dd <= t).float().mean() for t in thresholds) / len(thresholds))
    return {k: (torch.stack(v).mean() if v else torch.tensor(float("nan"), device=pred_bcthw.device))
            for k, v in out.items()}


@torch.no_grad()
def FlowMatchTrackJiTSample(pipe, num_steps: int = 50, **inputs):
    """Reverse-diffusion SAMPLE a 3D track from the (trained) TrackJiT/TrackMMJiT predictor + cached VDM
    features, then decode the K-space signed-log-ratio prediction back to an absolute pointmap.

    Reuses the loss's exact target/decode-context prep (`_signed_log_ratio_target_and_decode_context`) and
    the loss decode (loss.py:1039-1040: `signed_expm1(pred/K + query_log) * scale`), so the K=18 inverse
    matches training. JiT/MiniT2I Euler sampler: x_0=noise -> x_1=data,
    v=(x0_pred - x_t)/(1-t).

    Returns dict: pred_abs / gt_abs (B,3,T,H,W absolute /common_scale), pred_ratio/gt_ratio (K-space),
    valid mask, and masked EPE (absolute). GPU-only (flash-attn).
    """
    from .loss import (
        _signed_log_ratio_target_and_decode_context, _coerce_bcthw, _coerce_mask_b1thw, _as_float, _signed_expm1,
    )
    from .track_pixel_tokens import _patchify_temporal_spatial, _unpatchify_temporal_spatial

    modality = str(inputs.get("track_jit_target_modality", "track") or "track").strip().lower()
    gt_track_scaled = _coerce_bcthw(inputs.get("track"), name="track").float().to(device=pipe.device)
    b, _c0, nf, h, w = gt_track_scaled.shape
    gt_valid = _coerce_mask_b1thw(inputs.get("track_valid_mask"), batch=b, t=nf, h=h, w=w).to(device=pipe.device)
    k = float(_as_float(inputs.get("residual_log_scale_factor"), 18.0))
    if modality == "track":
        gt_ratio, full_valid, xyz_query, query_log, scale = _signed_log_ratio_target_and_decode_context(
            gt_track_scaled=gt_track_scaled, gt_valid=gt_valid, inputs=inputs, k=k,
        )
        gt_field, ch = gt_ratio.float(), 3
    elif modality == "depth":
        # depth target = unit-mean-scaled + spatially-contracted cam1-Z (1ch [0,2]); decode = uncontract *
        # per-frame mean -> metric depth (the per-frame mean is the GT-derived decode context, as in training).
        xyz = _coerce_bcthw(inputs.get("xyz_video_cond"), name="xyz_video_cond").float().to(device=pipe.device)
        depth_valid = (_coerce_mask_b1thw(inputs.get("xyz_video_valid_mask"), batch=b, t=nf, h=h, w=w).to(device=pipe.device)
                       if inputs.get("xyz_video_valid_mask") is not None else gt_valid)
        gt_contracted, full_valid, dmean = _depth_target(xyz, depth_valid)
        gt_depth_abs = xyz[:, 2:3]
        gt_field, ch = gt_contracted.float(), 1
    else:
        raise ValueError(f"track_jit_target_modality must be 'track' or 'depth', got {modality!r}")
    tc = int(inputs.get("track_pixel_token_temporal_compression", 1))
    patch = int(inputs.get("track_pixel_token_patch_size", 16))
    if tc > 1:
        target = _patchify_temporal_spatial(gt_field.float(), patch, tc).permute(0, 4, 1, 2, 3).contiguous()
    else:
        target = gt_field.float()
    target = target.to(device=pipe.device, dtype=pipe.torch_dtype)

    vdm_features = _load_cached_vdm_features(pipe, inputs, batch=b)
    if vdm_features is None:
        if getattr(pipe, "vdm_feature_provider", None) is None:
            raise RuntimeError("sampling needs cached features or pipe.vdm_feature_provider")
        vdm_features = pipe.vdm_feature_provider.extract(
            inputs["input_video"], context=inputs.get("context", None)
        ).to(device=pipe.device, dtype=pipe.torch_dtype)
    vdm_features = _align_vdm_to_track(vdm_features, target, tc, token_patch=patch)
    local_rgb = _track_jit_local_rgb_input(
        inputs,
        enabled=bool(getattr(pipe.dit, "use_local_rgb_vdm_condition", False)
                     or int(getattr(pipe.dit, "query_local_rgb_patch", 0)) > 0),
        temporal_compression=tc,
        token_patch_size=patch,
        device=pipe.device,
        dtype=pipe.torch_dtype,
        preprocess_video_fn=pipe.preprocess_video,
    )
    _qjit_rgb = local_rgb if int(getattr(pipe.dit, "query_local_rgb_patch", 0)) > 0 else None
    _qjit_query_frame = int(inputs.get("query_frame", 0))
    def _qjit_precompute_cond(quv, vdm_feat, n_frames, *, rgb_patch_enabled: bool = True):
        return pipe.dit.precompute_cond(
            quv, vdm_feat, n_frames, rgb=_qjit_rgb, query_frame=_qjit_query_frame,
            rgb_patch_enabled=rgb_patch_enabled,
        )

    noise_scale = _as_float(inputs.get("track_noise_scale"), 1.0)
    ts = torch.linspace(0.0, 1.0, int(num_steps) + 1, device=pipe.device, dtype=torch.float32)
    sample_progress = bool(inputs.get("track_jit_sample_progress", False))
    _is_qjit = bool(getattr(pipe.dit, "is_query_model", False))
    regression_mode = bool(inputs["track_jit_regression"]) if _is_qjit else False
    sample_method = str(inputs.get("track_jit_sample_method", "euler") or "euler").lower()
    if sample_method not in ("euler", "heun"):
        raise ValueError(f"track_jit_sample_method must be 'euler' or 'heun', got {sample_method!r}")
    clamp_query_frame = bool(inputs.get("track_jit_sample_clamp_query_frame", False)) and _is_qjit and modality == "track"
    clamp_frame_idx = int(inputs.get("query_frame", 0))
    if clamp_query_frame and not (0 <= clamp_frame_idx < nf):
        raise ValueError(f"query_frame={clamp_frame_idx} is outside sampled frame range [0,{nf})")

    def _apply_query_frame_clamp(x, x_init, t_value: float):
        if not clamp_query_frame:
            return x
        # Track K-space residual is anchored at the query frame, so the known data value there is zero.
        # JiT convention is x_t=t*x0+(1-t)*noise; with x0=0 this is exactly (1-t)*initial_noise.
        x = x.clone()
        x[:, :, clamp_frame_idx] = (1.0 - float(t_value)) * x_init[:, :, clamp_frame_idx].to(x.dtype)
        return x

    def _denoise(x_init, dit_call, progress_label: str | None = None):
        x = _apply_query_frame_clamp(x_init, x_init, 0.0)
        bb = x_init.shape[0]
        for i in range(int(num_steps)):
            t_cur, t_next = float(ts[i]), float(ts[i + 1])
            t_b = torch.full((bb,), t_cur, device=pipe.device, dtype=pipe.torch_dtype)
            if sample_progress and progress_label:
                print(
                    f"[qjit sample] {progress_label}: step {i + 1}/{int(num_steps)} "
                    f"t={t_cur:.3f}->{t_next:.3f} method={sample_method}"
                    f"{' clamp_qf' if clamp_query_frame else ''}",
                    flush=True,
                )
            x_f = x.float()
            x0 = dit_call(x, t_b).float()
            v = (x0 - x_f) / max(1.0 - t_cur, 1e-3)        # JiT velocity toward data
            dt = t_next - t_cur
            if sample_method == "heun" and t_next < 1.0 - 1e-6:
                x_euler = _apply_query_frame_clamp(
                    (x_f + dt * v).to(dtype=pipe.torch_dtype),
                    x_init,
                    t_next,
                )
                t_nb = torch.full((bb,), t_next, device=pipe.device, dtype=pipe.torch_dtype)
                x0_next = dit_call(x_euler, t_nb).float()
                v_next = (x0_next - x_euler.float()) / max(1.0 - t_next, 1e-3)
                x = (x_f + dt * 0.5 * (v + v_next)).to(dtype=pipe.torch_dtype)
            else:
                x = (x_f + dt * v).to(dtype=pipe.torch_dtype)
            x = _apply_query_frame_clamp(x, x_init, t_next)
        return x.float()

    def _qjit_predict_query(cond, query_count: int, progress_label: str | None = None, batch_count: int = 1):
        """qjit query prediction. Diffusion checkpoints denoise from noise; regression probes use the exact
        train-time contract: zero x input at t=1, direct x0 readout from the condition."""
        bb = int(batch_count)
        if regression_mode:
            if sample_progress and progress_label:
                print(f"[qjit sample] {progress_label}: regression readout x=0,t=1", flush=True)
            _x0 = torch.zeros(bb, ch, nf, int(query_count), device=pipe.device, dtype=pipe.torch_dtype)
            _t1 = torch.ones((bb,), device=pipe.device, dtype=pipe.torch_dtype)
            return pipe.dit(_x0, _t1, cond=cond, use_gradient_checkpointing=False).float()
        _xi = torch.randn(bb, ch, nf, int(query_count), device=pipe.device, dtype=pipe.torch_dtype) * noise_scale
        return _denoise(
            _xi,
            lambda x, t_b: pipe.dit(x, t_b, cond=cond, use_gradient_checkpointing=False),
            progress_label=progress_label,
        )

    # Fixed-query overfit diagnostic: evaluate exactly the same deterministic 64 points used by the fixed64
    # launcher (32 selected moving-object pixels + 32 true-background pixels when hard_ratio=0.5).
    if _is_qjit and modality == "track" and bool(inputs.get("track_jit_fixed_query_points", False)):
        _qf = int(inputs.get("query_frame", 0))
        _thr = _as_float(inputs.get("track_dynamic_motion_threshold"), 0.05)
        _num_queries = int(inputs.get("track_jit_num_queries", 64))
        _hard_ratio = float(inputs.get("track_jit_hard_query_ratio", 0.5))
        _seg = _coerce_query_segm(inputs.get("track_query_segm", None), b, h, w, _qf, pipe.device)
        _obj = _largest_dynamic_object_mask(gt_field, full_valid, _qf, _thr, query_segm=_seg)
        if bool(_obj.any()):
            if _seg is not None:
                _static = full_valid[:, 0, _qf].bool() & (_seg == 0)
            else:
                _motion = gt_field.float().norm(dim=1).amax(dim=1)
                _static = full_valid[:, 0, _qf].bool() & (_motion <= float(_thr))
            _hard_mask, _easy_mask = _obj, _static
        else:
            _hard_mask = _motion_hard_mask(gt_field, full_valid, _qf, float(inputs.get("track_jit_hard_query_percentile", 0.9)))
            _easy_mask = full_valid[:, 0, _qf].bool() & (~_hard_mask.bool())

        _quv, _qr, _qc, _is_fg = _sample_fixed_query_points(
            pipe, inputs, full_valid, _num_queries, query_frame=_qf,
            hard_mask=_hard_mask, hard_ratio=_hard_ratio, easy_mask=_easy_mask,
            seed=int(inputs.get("track_jit_fixed_query_seed", 0)), return_is_hard=True,
        )
        _cond = _qjit_precompute_cond(_quv, vdm_features, nf)
        _pred = _qjit_predict_query(
            _cond, _num_queries,
            progress_label=f"fixed64 n_pts={_num_queries}",
            batch_count=b,
        ).float()                                                                   # (B,3,T,M)
        _gt = _gather_at_queries(gt_field.float(), _qr, _qc)                         # (B,3,T,M)
        _valid = _gather_at_queries(full_valid.float(), _qr, _qc)[:, 0].bool()        # (B,T,M)
        _ql = _gather_at_queries(query_log.float(), _qr, _qc)                         # (B,3,T,M)

        def _fixed_metrics(_name: str, _point_mask):
            _vm = _valid & _point_mask[:, None, :].bool()
            if not bool(_vm.any()):
                nan = torch.tensor(float("nan"), device=pipe.device)
                return {f"{_name}_n_pts": torch.tensor(0.0, device=pipe.device),
                        f"{_name}_resid_vs_zero": nan, f"{_name}_cos": nan,
                        f"{_name}_pred_k": nan, f"{_name}_abs_epe": nan,
                        f"{_name}_abs_vs_zero": nan}
            _err = (_pred - _gt).norm(dim=1)                                         # (B,T,M)
            _base = _gt.norm(dim=1)
            _rv = _err[_vm].mean() / _base[_vm].mean().clamp_min(1e-6)
            _pv = _pred.permute(0, 2, 3, 1).reshape(-1, 3)
            _gv = _gt.permute(0, 2, 3, 1).reshape(-1, 3)
            _vf = _vm.reshape(-1)
            _move = _vf & (_gv.norm(dim=-1) > 1e-6)
            _cos_all = (_pv * _gv).sum(-1) / (_pv.norm(dim=-1) * _gv.norm(dim=-1)).clamp_min(1e-6)
            _cos = _cos_all[_move].mean() if bool(_move.any()) else torch.tensor(float("nan"), device=pipe.device)
            _pred_abs = _signed_expm1((_pred / float(k)) + _ql)
            _gt_abs = _signed_expm1((_gt / float(k)) + _ql)
            _zero_abs = _signed_expm1(_ql)
            _abs_err = (_pred_abs - _gt_abs).norm(dim=1)
            _zero_err = (_zero_abs - _gt_abs).norm(dim=1)
            _abs_epe = _abs_err[_vm].mean()
            _abs0 = _abs_err[_vm].mean() / _zero_err[_vm].mean().clamp_min(1e-6)
            _pred_k = _pred.norm(dim=1)[_vm].mean()
            return {f"{_name}_n_pts": _point_mask.float().sum(),
                    f"{_name}_resid_vs_zero": _rv, f"{_name}_cos": _cos,
                    f"{_name}_pred_k": _pred_k, f"{_name}_abs_epe": _abs_epe,
                    f"{_name}_abs_vs_zero": _abs0}

        _fgm = _is_fg.bool()
        _bgm = ~_fgm
        _allm = torch.ones_like(_fgm, dtype=torch.bool)
        _metrics = {}
        _metrics.update(_fixed_metrics("fixed_all", _allm))
        _metrics.update(_fixed_metrics("fixed_fg", _fgm))
        _metrics.update(_fixed_metrics("fixed_bg", _bgm))
        _pred_dense = torch.zeros(b, ch, nf, h, w, device=pipe.device, dtype=_pred.dtype)
        _gt_dense = torch.zeros_like(_pred_dense)
        _valid_dense = torch.zeros(b, 1, nf, h, w, device=pipe.device, dtype=torch.bool)
        for _bi in range(b):
            _pred_dense[_bi, :, :, _qr[_bi], _qc[_bi]] = _pred[_bi]
            _gt_dense[_bi, :, :, _qr[_bi], _qc[_bi]] = _gt[_bi]
            _valid_dense[_bi, 0, :, _qr[_bi], _qc[_bi]] = _valid[_bi]
        if int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")) or "0") == 0:
            print(
                "[qjit sample] fixed64: "
                f"all_abs_epe={float(_metrics['fixed_all_abs_epe']):.4f} "
                f"fg_abs_epe={float(_metrics['fixed_fg_abs_epe']):.4f} "
                f"fg_resid_vs_zero={float(_metrics['fixed_fg_resid_vs_zero']):.3f} "
                f"fg_cos={float(_metrics['fixed_fg_cos']):.3f} "
                f"bg_pred_k={float(_metrics['fixed_bg_pred_k']):.4f} "
                f"bg_abs_epe={float(_metrics['fixed_bg_abs_epe']):.4f}",
                flush=True,
            )
        return {"pred_abs": None, "gt_abs": None,
                "pred_ratio": _pred_dense, "gt_ratio": _gt_dense, "valid": _valid_dense,
                "epe": _metrics["fixed_all_abs_epe"], "fixed_query": True, "dyn_only": False,
                "rgb": inputs.get("video", inputs.get("input_video", None)), **_metrics}

    # FAST diagnostic (track_jit_sample_dyn_only=1): query ONLY the selected dynamic foreground object's pixels
    # instead of the dense H*W grid. By default it caps at 1024 points and reports metrics only. With
    # track_jit_sample_dyn_all_fg=1 it queries ALL selected foreground pixels in chunks, scatters them back to a
    # dense field, and returns the normal strip-viz tensors.
    if _is_qjit and modality == "track" and bool(inputs.get("track_jit_sample_dyn_only", False)):
        import numpy as np
        _thr = _as_float(inputs.get("track_dynamic_motion_threshold"), 0.05)
        _qf = int(inputs.get("query_frame", 0))
        _all_fg = bool(inputs.get("track_jit_sample_dyn_all_fg", False))
        _teacher_ts = str(inputs.get("track_jit_sample_teacher_ts", "") or "").replace(",", " ").split()
        _rvs, _coss, _abses, _abs0s, _apds, _npts = [], [], [], [], [], []
        _fg_abs_frames, _fg_resid_frames, _fg_rvz_frames = [], [], []
        _bg_pred_ks, _bg_abses, _bg_npts = [], [], []
        _bg_sq_pred_ks, _bg_sq_abses, _bg_sq_resids, _bg_sq_apds, _bg_sq_npts = [], [], [], [], []
        _bg_sq_abs_frames, _bg_sq_resid_frames = [], []
        _bg_sq_pred_k_each, _bg_sq_abs_each, _bg_sq_resid_each, _bg_sq_apd_each, _bg_sq_npts_each = [], [], [], [], []
        _seg = _coerce_query_segm(inputs.get("track_query_segm", None), b, h, w, _qf, pipe.device)
        _obj_masks = _largest_dynamic_object_mask(gt_field, full_valid, _qf, _thr, query_segm=_seg)
        _want_bg_square = _all_fg and bool(inputs.get("track_jit_sample_bg_square", False))
        _bg_square_side = max(1, int(inputs.get("track_jit_sample_bg_square_size", 64)))
        _bg_square_count = max(1, int(inputs.get("track_jit_sample_bg_square_count", 1)))
        if _all_fg:
            x0_pred = torch.zeros(b, ch, nf, h * w, device=pipe.device, dtype=torch.float32)
            valid_dyn_dense = torch.zeros(b, 1, nf, h, w, device=pipe.device, dtype=torch.bool)
        for _bi in range(b):
            _qvalid = full_valid[_bi, 0, _qf].bool()
            _obj = (_obj_masks[_bi].bool() & _qvalid).detach().cpu().numpy()
            if not bool(_obj.any()):
                print(f"[qjit sample] dyn-only b={_bi}: no dynamic foreground object found; skipping", flush=True)
                continue
            _ys, _xs = np.where(_obj)
            _n_all = int(len(_ys))
            if (not _all_fg) and len(_ys) > 1024:                           # subsample to one query group
                _sel = np.random.RandomState(0).choice(len(_ys), 1024, replace=False); _ys, _xs = _ys[_sel], _xs[_sel]
            _quv = torch.tensor(np.stack([_xs / max(w - 1, 1), _ys / max(h - 1, 1)], 1)[None], device=pipe.device, dtype=pipe.torch_dtype)
            _ys_t = torch.as_tensor(_ys, device=pipe.device, dtype=torch.long)
            _xs_t = torch.as_tensor(_xs, device=pipe.device, dtype=torch.long)
            _gq = gt_field[_bi][:, :, _ys_t, _xs_t].float()                                                        # (3,nf,M)
            _vq = full_valid[_bi, 0, :, _ys_t, _xs_t].bool()                                                        # (nf,M)
            _qlq = query_log[_bi][:, :, _ys_t, _xs_t].float()                                                       # (3,nf,M)
            _cond = None if _all_fg else _qjit_precompute_cond(_quv, vdm_features[_bi:_bi + 1], nf)

            def _query_metrics(_pred, _gt, _valid, _query_log):
                _err = (_pred - _gt).norm(dim=0)
                _base = _gt.norm(dim=0)
                _rv = (_err[_valid].mean() / _base[_valid].mean().clamp_min(1e-6)) if bool(_valid.any()) else torch.zeros((), device=pipe.device)
                _pv, _gv = _pred.permute(1, 2, 0).reshape(-1, 3), _gt.permute(1, 2, 0).reshape(-1, 3)
                _valid_flat = _valid.reshape(-1)
                _move = _valid_flat & (_gv.norm(dim=-1) > 1e-6)  # exclude invalid/static frames; otherwise perfect cos is capped.
                _cos_all = (_pv * _gv).sum(-1) / (_pv.norm(dim=-1) * _gv.norm(dim=-1)).clamp_min(1e-6)
                _cos = _cos_all[_move].mean() if bool(_move.any()) else torch.zeros((), device=pipe.device)
                _pred_abs = _signed_expm1((_pred / float(k)) + _query_log)
                _gt_abs = _signed_expm1((_gt / float(k)) + _query_log)
                _zero_abs = _signed_expm1(_query_log)
                _abs_err = (_pred_abs - _gt_abs).norm(dim=0)
                _zero_err = (_zero_abs - _gt_abs).norm(dim=0)
                _abs_epe = _abs_err[_valid].mean() if bool(_valid.any()) else torch.zeros((), device=pipe.device)
                _abs_vs_zero = (
                    _abs_err[_valid].mean() / _zero_err[_valid].mean().clamp_min(1e-6)
                    if bool(_valid.any()) else torch.zeros((), device=pipe.device)
                )
                _apd = (sum((_abs_err[_valid] <= _t).float().mean() for _t in (0.1, 0.3, 0.5, 1.0)) / 4.0
                        if bool(_valid.any()) else torch.zeros((), device=pipe.device))
                _abs_pf, _resid_pf, _rvz_pf = [], [], []
                for _ti in range(_valid.shape[0]):
                    _vm = _valid[_ti]
                    if bool(_vm.any()):
                        _abs_pf.append(_abs_err[_ti][_vm].mean())
                        _resid_pf.append(_err[_ti][_vm].mean())
                        _rvz_pf.append(_err[_ti][_vm].mean() / _base[_ti][_vm].mean().clamp_min(1e-6))
                    else:
                        _nan = torch.tensor(float("nan"), device=pipe.device)
                        _abs_pf.append(_nan); _resid_pf.append(_nan); _rvz_pf.append(_nan)
                return {
                    "resid_vs_zero": _rv,
                    "cos": _cos,
                    "abs_epe": _abs_epe,
                    "abs_vs_zero": _abs_vs_zero,
                    "apd": _apd,
                    "abs_epe_frames": torch.stack(_abs_pf),
                    "resid_epe_frames": torch.stack(_resid_pf),
                    "resid_vs_zero_frames": torch.stack(_rvz_pf),
                }

            if regression_mode and _teacher_ts:
                print(
                    f"[qjit teacher] dyn-only b={_bi}: skipped TEACHER_TS for regression "
                    "(regression contract is x=0,t=1).",
                    flush=True,
                )
            elif _teacher_ts:
                # all-fg mode defers cond to per-chunk computation (_cond is None) and _quv can be tens of
                # thousands of points -> subsample the teacher diagnostic to one chunk and build its own cond.
                _tG = max(1, int(inputs.get("track_jit_eval_query_chunk", 1024)))
                if _quv.shape[1] > _tG:
                    _tsel = torch.as_tensor(
                        np.random.RandomState(0).choice(_quv.shape[1], _tG, replace=False),
                        device=pipe.device, dtype=torch.long,
                    )
                    _tquv, _tgq, _tvq, _tqlq = _quv[:, _tsel], _gq[:, :, _tsel], _vq[:, _tsel], _qlq[:, :, _tsel]
                else:
                    _tquv, _tgq, _tvq, _tqlq = _quv, _gq, _vq, _qlq
                _tcond = _cond if (_cond is not None and _tquv.shape[1] == _quv.shape[1]) \
                    else _qjit_precompute_cond(_tquv, vdm_features[_bi:_bi + 1], nf)
                for _tok in _teacher_ts:
                    _tt = float(_tok)
                    if not (0.0 <= _tt <= 1.0):
                        raise ValueError(f"track_jit_sample_teacher_ts values must be in [0,1], got {_tt}")
                    _noise = torch.randn(1, ch, nf, _tquv.shape[1], device=pipe.device, dtype=pipe.torch_dtype) * noise_scale
                    _x_t = (_tt * _tgq.unsqueeze(0).to(_noise.dtype) + (1.0 - _tt) * _noise).to(dtype=pipe.torch_dtype)
                    _tb = torch.full((1,), _tt, device=pipe.device, dtype=pipe.torch_dtype)
                    _tp = pipe.dit(_x_t, _tb, cond=_tcond, use_gradient_checkpointing=False)[0].float()
                    _tm = _query_metrics(_tp, _tgq, _tvq, _tqlq)
                    print(
                        f"[qjit teacher] dyn-only b={_bi} n_pts={_tquv.shape[1]} t={_tt:.3f}: "
                        f"resid_vs_zero={float(_tm['resid_vs_zero']):.3f} cos={float(_tm['cos']):.3f} "
                        f"abs_epe={float(_tm['abs_epe']):.4f} abs_vs_zero={float(_tm['abs_vs_zero']):.3f}",
                        flush=True,
                    )
            if _all_fg:
                _chunks = []
                _G = max(1, int(inputs.get("track_jit_eval_query_chunk", 1024)))
                for _c0 in range(0, _quv.shape[1], _G):
                    _qg = _quv[:, _c0:_c0 + _G].contiguous()
                    _cnd = _qjit_precompute_cond(_qg, vdm_features[_bi:_bi + 1], nf)
                    _chunks.append(_qjit_predict_query(
                        _cnd,
                        _qg.shape[1],
                        progress_label=f"dyn-all-fg b={_bi} pts={_c0}:{min(_c0 + _G, _quv.shape[1])}",
                    )[0])
                _pq = torch.cat(_chunks, dim=-1)  # (3,nf,M)
                _flat = (_ys_t * w + _xs_t).long()
                x0_pred[_bi, :, :, _flat] = _pq
                valid_dyn_dense[_bi, 0, :, _ys_t, _xs_t] = _vq
            else:
                _pq = _qjit_predict_query(_cond, _quv.shape[1], progress_label=f"dyn-only b={_bi} n_pts={_quv.shape[1]}")[0]  # (3,nf,M)
            _fm = _query_metrics(_pq, _gq, _vq, _qlq)
            print(
                f"[qjit sample] dyn-only b={_bi} n_pts={_quv.shape[1]} all_fg_pool={_n_all}: "
                f"resid_vs_zero={float(_fm['resid_vs_zero']):.3f} cos={float(_fm['cos']):.3f} "
                f"abs_epe={float(_fm['abs_epe']):.4f} abs_vs_zero={float(_fm['abs_vs_zero']):.3f} "
                f"apd={float(_fm['apd']):.4f}",
                flush=True,
            )
            _rvs.append(_fm["resid_vs_zero"]); _coss.append(_fm["cos"])
            _abses.append(_fm["abs_epe"]); _abs0s.append(_fm["abs_vs_zero"]); _apds.append(_fm["apd"])
            _fg_abs_frames.append(_fm["abs_epe_frames"]); _fg_resid_frames.append(_fm["resid_epe_frames"])
            _fg_rvz_frames.append(_fm["resid_vs_zero_frames"])
            _npts.append(float(_n_all if _all_fg else len(_ys)))
            if _all_fg:
                _bg_mask = (_qvalid & (_seg[_bi] == 0)) if _seg is not None else (_qvalid & (~_obj_masks[_bi].bool()))
                _bgy, _bgx = torch.where(_bg_mask)
                _bg_all = int(_bgy.numel())
                if _bg_all > 0:
                    _G = max(1, int(inputs.get("track_jit_eval_query_chunk", 1024)))
                    if _bgy.numel() > _G:
                        _sel = torch.randperm(_bgy.numel(), device=pipe.device)[:_G]
                        _bgy, _bgx = _bgy[_sel], _bgx[_sel]
                    _bg_quv = torch.stack([_bgx.float() / max(w - 1, 1), _bgy.float() / max(h - 1, 1)], dim=-1)[None].to(dtype=pipe.torch_dtype)
                    _bg_cond = _qjit_precompute_cond(_bg_quv, vdm_features[_bi:_bi + 1], nf)
                    _bg_pred = _qjit_predict_query(_bg_cond, _bg_quv.shape[1], progress_label=f"dyn-bg b={_bi} n_pts={_bg_quv.shape[1]}")[0]
                    _bg_gt = gt_field[_bi][:, :, _bgy, _bgx].float()
                    _bg_v = full_valid[_bi, 0, :, _bgy, _bgx].bool()
                    _bg_ql = query_log[_bi][:, :, _bgy, _bgx].float()
                    _bg_pred_k = _bg_pred.norm(dim=0)[_bg_v].mean() if bool(_bg_v.any()) else torch.zeros((), device=pipe.device)
                    _bg_abs = (_signed_expm1((_bg_pred / float(k)) + _bg_ql) - _signed_expm1((_bg_gt / float(k)) + _bg_ql)).norm(dim=0)
                    _bg_abs_epe = _bg_abs[_bg_v].mean() if bool(_bg_v.any()) else torch.zeros((), device=pipe.device)
                    print(
                        f"[qjit sample] dyn-bg b={_bi} n_pts={_bg_quv.shape[1]} bg_pool={_bg_all}: "
                        f"pred_k={float(_bg_pred_k):.4f} abs_epe={float(_bg_abs_epe):.4f}",
                        flush=True,
                    )
                    _bg_pred_ks.append(_bg_pred_k); _bg_abses.append(_bg_abs_epe); _bg_npts.append(float(_bg_all))
                if _want_bg_square and _bg_all > 0:
                    _sq_masks = _best_static_square_masks(_bg_mask[None], _bg_square_side, count=_bg_square_count)[0]
                    for _sq_i in range(int(_sq_masks.shape[0])):
                        _sq_mask = _sq_masks[_sq_i]
                        _sqy, _sqx = torch.where(_sq_mask)
                        if _sqy.numel() == 0:
                            continue
                        _sq_quv = torch.stack([_sqx.float() / max(w - 1, 1), _sqy.float() / max(h - 1, 1)], dim=-1)[None].to(dtype=pipe.torch_dtype)
                        _sq_chunks = []
                        _G = max(1, int(inputs.get("track_jit_eval_query_chunk", 1024)))
                        for _c0 in range(0, _sq_quv.shape[1], _G):
                            _qg = _sq_quv[:, _c0:_c0 + _G].contiguous()
                            _cnd = _qjit_precompute_cond(_qg, vdm_features[_bi:_bi + 1], nf)
                            _sq_chunks.append(_qjit_predict_query(
                                _cnd,
                                _qg.shape[1],
                                progress_label=f"dyn-bg-square{_sq_i} b={_bi} pts={_c0}:{min(_c0 + _G, _sq_quv.shape[1])}",
                            )[0])
                        _sq_pred = torch.cat(_sq_chunks, dim=-1)
                        _sq_gt = gt_field[_bi][:, :, _sqy, _sqx].float()
                        _sq_v = full_valid[_bi, 0, :, _sqy, _sqx].bool()
                        _sq_ql = query_log[_bi][:, :, _sqy, _sqx].float()
                        _sq_m = _query_metrics(_sq_pred, _sq_gt, _sq_v, _sq_ql)
                        _sq_flat = (_sqy * w + _sqx).long()
                        x0_pred[_bi, :, :, _sq_flat] = _sq_pred
                        valid_dyn_dense[_bi, 0, :, _sqy, _sqx] = _sq_v
                        _sq_pred_k = _sq_pred.norm(dim=0)[_sq_v].mean() if bool(_sq_v.any()) else torch.zeros((), device=pipe.device)
                        _sq_resid = _sq_m["resid_epe_frames"].nanmean()
                        _bg_sq_pred_ks.append(_sq_pred_k)
                        _bg_sq_abses.append(_sq_m["abs_epe"])
                        _bg_sq_resids.append(_sq_resid)
                        _bg_sq_apds.append(_sq_m["apd"])
                        _bg_sq_npts.append(float(_sqy.numel()))
                        _bg_sq_abs_frames.append(_sq_m["abs_epe_frames"])
                        _bg_sq_resid_frames.append(_sq_m["resid_epe_frames"])
                        _bg_sq_pred_k_each.append(_sq_pred_k.detach())
                        _bg_sq_abs_each.append(_sq_m["abs_epe"].detach())
                        _bg_sq_resid_each.append(_sq_resid.detach())
                        _bg_sq_apd_each.append(_sq_m["apd"].detach())
                        _bg_sq_npts_each.append(torch.tensor(float(_sqy.numel()), device=pipe.device))
                        print(
                            f"[qjit sample] dyn-bg-square b={_bi} idx={_sq_i} side={_bg_square_side} "
                            f"n_pts={int(_sqy.numel())} bg_pool={_bg_all}: "
                            f"pred_k={float(_sq_pred_k):.4f} resid_epe={float(_sq_resid):.4f} "
                            f"abs_epe={float(_sq_m['abs_epe']):.4f} apd={float(_sq_m['apd']):.4f}",
                            flush=True,
                        )
        if len(_rvs) == 0:
            raise ValueError("dyn_only: no dynamic foreground object found in any batch sample")
        _rv = torch.stack(_rvs).mean()
        _cos = torch.stack(_coss).mean()
        _abs = torch.stack(_abses).mean()
        _abs0 = torch.stack(_abs0s).mean()
        _apd = torch.stack(_apds).mean()
        _fg_abs_pf = torch.stack(_fg_abs_frames).mean(dim=0)
        _fg_resid_pf = torch.stack(_fg_resid_frames).mean(dim=0)
        _fg_rvz_pf = torch.stack(_fg_rvz_frames).mean(dim=0)
        _bg_pred_k = torch.stack(_bg_pred_ks).mean() if _bg_pred_ks else torch.tensor(float("nan"), device=pipe.device)
        _bg_abs = torch.stack(_bg_abses).mean() if _bg_abses else torch.tensor(float("nan"), device=pipe.device)
        _bg_count = torch.tensor(float(sum(_bg_npts)), device=pipe.device)
        _bg_sq_pred_k = torch.stack(_bg_sq_pred_ks).mean() if _bg_sq_pred_ks else torch.tensor(float("nan"), device=pipe.device)
        _bg_sq_abs = torch.stack(_bg_sq_abses).mean() if _bg_sq_abses else torch.tensor(float("nan"), device=pipe.device)
        _bg_sq_resid = torch.stack(_bg_sq_resids).mean() if _bg_sq_resids else torch.tensor(float("nan"), device=pipe.device)
        _bg_sq_apd = torch.stack(_bg_sq_apds).mean() if _bg_sq_apds else torch.tensor(float("nan"), device=pipe.device)
        _bg_sq_count = torch.tensor(float(sum(_bg_sq_npts)), device=pipe.device)
        _bg_sq_abs_pf = torch.stack(_bg_sq_abs_frames).mean(dim=0) if _bg_sq_abs_frames else torch.full((nf,), float("nan"), device=pipe.device)
        _bg_sq_resid_pf = torch.stack(_bg_sq_resid_frames).mean(dim=0) if _bg_sq_resid_frames else torch.full((nf,), float("nan"), device=pipe.device)
        _bg_sq_pred_k_each_t = torch.stack(_bg_sq_pred_k_each) if _bg_sq_pred_k_each else torch.empty(0, device=pipe.device)
        _bg_sq_abs_each_t = torch.stack(_bg_sq_abs_each) if _bg_sq_abs_each else torch.empty(0, device=pipe.device)
        _bg_sq_resid_each_t = torch.stack(_bg_sq_resid_each) if _bg_sq_resid_each else torch.empty(0, device=pipe.device)
        _bg_sq_apd_each_t = torch.stack(_bg_sq_apd_each) if _bg_sq_apd_each else torch.empty(0, device=pipe.device)
        _bg_sq_npts_each_t = torch.stack(_bg_sq_npts_each) if _bg_sq_npts_each else torch.empty(0, device=pipe.device)
        if _all_fg:
            pred_field = x0_pred.reshape(b, ch, nf, h, w)
            pred_abs = _signed_expm1(pred_field / k + query_log) * scale.to(pred_field.dtype)
            gt_abs = gt_track_scaled + xyz_query
            epe_map = torch.linalg.norm(pred_abs - gt_abs, dim=1, keepdim=True)
            vb = valid_dyn_dense.bool()
            _epe = torch.where(vb, epe_map, torch.zeros_like(epe_map)).sum() / vb.sum().clamp_min(1)
            return {"pred_abs": pred_abs, "gt_abs": gt_abs, "pred_ratio": pred_field, "gt_ratio": gt_field,
                    "valid": valid_dyn_dense, "epe": _epe,
                    "resid_vs_zero": _rv, "resid_cos_dyn": _cos,
                    "abs_epe_dyn": _abs, "abs_vs_zero_dyn": _abs0,
                    "fg_resid_vs_zero": _rv, "fg_cos": _cos,
                    "fg_abs_epe": _abs, "fg_apd": _apd, "fg_query_pool": torch.tensor(float(sum(_npts)), device=pipe.device),
                    "fg_abs_epe_frames": _fg_abs_pf,
                    "fg_resid_epe_frames": _fg_resid_pf,
                    "fg_resid_vs_zero_frames": _fg_rvz_pf,
                    "bg_pred_k": _bg_pred_k, "bg_abs_epe": _bg_abs, "bg_query_pool": _bg_count,
                    "bg_square_pred_k": _bg_sq_pred_k, "bg_square_abs_epe": _bg_sq_abs,
                    "bg_square_resid_epe": _bg_sq_resid, "bg_square_apd": _bg_sq_apd,
                    "bg_square_query_count": _bg_sq_count,
                    "bg_square_pred_k_each": _bg_sq_pred_k_each_t,
                    "bg_square_abs_epe_each": _bg_sq_abs_each_t,
                    "bg_square_resid_epe_each": _bg_sq_resid_each_t,
                    "bg_square_apd_each": _bg_sq_apd_each_t,
                    "bg_square_query_count_each": _bg_sq_npts_each_t,
                    "bg_square_abs_epe_frames": _bg_sq_abs_pf,
                    "bg_square_resid_epe_frames": _bg_sq_resid_pf,
                    "frac_dynamic": torch.tensor(float(sum(_npts)), device=pipe.device),
                    "dyn_only": True,
                    "xyz_cond": _coerce_bcthw(inputs.get("xyz_video_cond"), name="xyz_video_cond", expected_batch=b),
                    "rgb": inputs.get("video", inputs.get("input_video", None))}
        return {"pred_abs": None, "gt_abs": None, "pred_ratio": None, "gt_ratio": None, "valid": full_valid,
                "epe": _rv, "resid_vs_zero": _rv, "resid_cos_dyn": _cos,
                "abs_epe_dyn": _abs, "abs_vs_zero_dyn": _abs0,
                "bg_pred_k": _bg_pred_k, "bg_abs_epe": _bg_abs, "bg_query_pool": _bg_count,
                "frac_dynamic": torch.tensor(float(sum(_npts))), "dyn_only": True}
    if _is_qjit and modality == "track" and bool(inputs.get("track_jit_sample_sparse_valid", False)):
        # d4rt-style SPARSE eval: query ONLY the valid (GT/benchmark) query-frame points, scatter into a dense
        # (B,ch,T,H,W) field (rest=0). The ST4RTrack evaluator samples its query_uv from the dense field -> reads
        # the qjit's exact sparse prediction. Same paradigm as d4rt sample_features5d(queried_coords); far fewer
        # forwards than dense, no full-grid waste. Falls through to the SAME decode/metrics/dump.
        _qf = int(inputs.get("query_frame", 0)); _G = max(1, int(inputs.get("track_jit_eval_query_chunk", 1024)))
        HW = h * w
        x0_pred = torch.zeros(b, ch, nf, HW, device=pipe.device, dtype=torch.float32)
        for _bi in range(b):
            _idx = full_valid[_bi, 0, _qf].reshape(-1).bool().nonzero(as_tuple=False).squeeze(1)  # valid query pixels
            if _idx.numel() == 0:
                continue
            _quv = torch.stack([(_idx % w).float() / max(w - 1, 1), (_idx // w).float() / max(h - 1, 1)], -1)[None]
            _vdm1 = vdm_features[_bi:_bi + 1]
            for _c0 in range(0, _idx.numel(), _G):
                _qg = _quv[:, _c0:_c0 + _G].contiguous()
                _cnd = _qjit_precompute_cond(_qg, _vdm1, nf)
                x0_pred[_bi:_bi + 1, :, :, _idx[_c0:_c0 + _G]] = _qjit_predict_query(
                    _cnd,
                    _qg.shape[1],
                    progress_label=f"sparse-valid b={_bi} pts={_c0}:{min(_c0 + _G, _idx.numel())}",
                )
        print(f"[qjit sparse-eval] queried valid points only (scattered to dense for the evaluator)", flush=True)
    elif _is_qjit:
        # render DENSE by querying ALL H*W pixels (each its own continuous query -> seam-free), then reshape
        # to (B,ch,T,H,W). EFFICIENT: split pixels into groups of G (= the TRAINING query count) and fold the
        # groups onto the BATCH dim, so per-group spatial self-attn is over G (matches training, O(G^2) not
        # O(HW^2)) and many groups run in PARALLEL. Batch-chunk the groups to fit memory. query_uv row-major
        # == gather order, so the unfold reconstructs the dense field exactly.
        if tc > 1 or modality not in ("track", "depth"):
            raise ValueError("qjit sampling supports temporal_compression=1 and modality in {track,depth}.")
        gy, gx = torch.meshgrid(
            torch.arange(h, device=pipe.device).float() / max(h - 1, 1),
            torch.arange(w, device=pipe.device).float() / max(w - 1, 1), indexing="ij")
        query_uv_all = torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=-1).unsqueeze(0).expand(b, -1, -1)  # (B,HW,2)
        HW = h * w
        G = max(1, int(inputs.get("track_jit_eval_query_chunk", 1024)))   # spatial-attn group; default = training M (1024)
        pad = (-HW) % G
        if pad > 0:
            query_uv_all = torch.cat([query_uv_all, query_uv_all[:, HW - pad:HW]], dim=1)  # pad to multiple of G
        HWp = HW + pad
        ng = HWp // G                                                     # groups per scene
        quv_g = query_uv_all.reshape(b, ng, G, 2).reshape(b * ng, G, 2)   # (b*ng, G, 2), scene-major
        BB = b * ng
        scene_of = (torch.arange(BB, device=pipe.device) // ng)          # group -> scene index
        bchunk = max(1, int(inputs.get("track_jit_eval_batch_chunk", 32)))
        import time as _time
        _t0 = _time.time()
        x0_groups = torch.empty(BB, ch, nf, G, device=pipe.device, dtype=torch.float32)
        for bc0 in range(0, BB, bchunk):
            bc1 = min(bc0 + bchunk, BB)
            quv = quv_g[bc0:bc1].contiguous()                            # (bb, G, 2)
            vdm_bb = vdm_features[scene_of[bc0:bc1]]                      # (bb, S, C) per-group scene's VDM
            cond = _qjit_precompute_cond(quv, vdm_bb, nf)                # static cond cached across denoise steps
            if regression_mode:
                x0_groups[bc0:bc1] = _qjit_predict_query(cond, G, batch_count=bc1 - bc0)
            else:
                x_init = torch.randn(bc1 - bc0, ch, nf, G, device=pipe.device, dtype=pipe.torch_dtype) * noise_scale
                _cfg = _as_float(inputs.get("track_jit_sample_cfg_scale"), 1.0)   # classifier-free guidance scale (1=off)
                if _cfg != 1.0:                                              # CFG: guide x0 = uncond + s*(cond - uncond)
                    cond_null = _qjit_precompute_cond(
                        quv, torch.zeros_like(vdm_bb), nf, rgb_patch_enabled=False
                    )   # uncond = zeroed VDM; RGB patch explicitly dropped in the null branch
                    def _step(x, t_b, _c=cond, _u=cond_null, _s=_cfg):
                        pu = pipe.dit(x, t_b, cond=_u, use_gradient_checkpointing=False)
                        pc = pipe.dit(x, t_b, cond=_c, use_gradient_checkpointing=False)
                        return pu + _s * (pc - pu)
                else:
                    def _step(x, t_b, _c=cond):
                        return pipe.dit(x, t_b, cond=_c, use_gradient_checkpointing=False)
                x0_groups[bc0:bc1] = _denoise(x_init, _step)
            print(f"[qjit dense-eval] groups {bc1}/{BB} (G={G}, {_time.time() - _t0:.0f}s)", flush=True)
        # unfold groups -> dense: (b*ng, ch, T, G) -> (b, ch, T, ng*G) -> crop HW -> (b, ch, T, H, W)
        x0_pred = (x0_groups.reshape(b, ng, ch, nf, G).permute(0, 2, 3, 1, 4)
                   .reshape(b, ch, nf, HWp)[:, :, :, :HW])
    else:
        x0_pred = _denoise(
            torch.randn_like(target) * noise_scale,
            lambda x, t_b: pipe.dit(x, t_b, vdm_features, local_rgb=local_rgb, use_gradient_checkpointing=False))

    if _is_qjit:
        pred_field = x0_pred.reshape(b, ch, nf, h, w)        # (B,ch,T,H*W) -> dense, seam-free
    elif tc > 1:
        pred_field = _unpatchify_temporal_spatial(
            x0_pred.permute(0, 2, 3, 4, 1).contiguous(), patch, tc, num_frames=nf, channels=ch,
        )
    else:
        pred_field = x0_pred
    metrics = {}
    if modality == "track":
        pred_abs = _signed_expm1(pred_field / k + query_log) * scale.to(pred_field.dtype)  # absolute /common_scale
        gt_abs = gt_track_scaled + xyz_query                                               # residual + query
        epe_map = torch.linalg.norm(pred_abs - gt_abs, dim=1, keepdim=True)                # (B,1,T,H,W) per-pt dist
        vb = full_valid.bool()
        metrics["epe"] = torch.where(vb, epe_map, torch.zeros_like(epe_map)).sum() / vb.sum().clamp_min(1)
        # DYNAMIC points = peak-over-time residual motion (||gt - gt@query|| = ||gt_track_scaled||) > 0.05
        # (the v1.8 discriminator; all-point EPE is bg-dominated/static -> hides moving-point quality).
        _dyn_thr = _as_float(inputs.get("track_dynamic_motion_threshold"), 0.05)
        motion = torch.linalg.norm(gt_track_scaled, dim=1, keepdim=True)                   # (B,1,T,H,W)
        dyn = (motion.amax(dim=2, keepdim=True) > _dyn_thr) & vb                           # (B,1,T,H,W) point dynamic
        metrics["epe_dyn"] = torch.where(dyn, epe_map, torch.zeros_like(epe_map)).sum() / dyn.sum().clamp_min(1)
        metrics["frac_dynamic"] = dyn.float().sum() / vb.sum().clamp_min(1)
        # RAW APD = mean over thresholds {0.1,0.3,0.5,1.0} of fraction(dist<=t); for ALL and DYN points
        # (/common_scale units; NOT sim3-aligned -- the strict number).
        for _name, _m in (("apd", vb), ("apd_dyn", dyn)):
            _d = epe_map[_m]
            metrics[_name] = (sum((_d <= _t).float().mean() for _t in (0.1, 0.3, 0.5, 1.0)) / 4.0
                              if _d.numel() else torch.tensor(float("nan"), device=pred_field.device))
        # SIM3-ALIGNED (Umeyama) APD/EPE for all + dynamic points -- README/worldtrack 'sim3_closed' scheme,
        # comparable to the DPT-run numbers (looser than raw: forgives a global pose/scale offset).
        metrics.update(_sim3_aligned_metrics(pred_abs, gt_abs, full_valid, dyn))
        # HONEST RESIDUAL metrics (K-space). The absolute EPE/APD above are ANCHOR-DOMINATED and the residual
        # enters the decode as pred/K (K=18) -> they OVER-FLATTER: a smeared/noisy residual still scores ~APD0.9.
        # These score the RESIDUAL prediction itself, so a bad prediction reads as bad. (audit 2026-06-29)
        _pr = pred_field.float(); _gr = gt_field.float()                                   # (B,3,T,H,W) K-residual
        _rerr = torch.linalg.norm(_pr - _gr, dim=1, keepdim=True)                          # (B,1,T,H,W)
        _gmag = torch.linalg.norm(_gr, dim=1, keepdim=True)
        _nd = dyn.expand_as(_rerr).sum().clamp_min(1)
        metrics["epe_resid_k_dyn"] = (_rerr * dyn).sum() / _nd                             # K-space residual error
        _zero = (_gmag * dyn).sum() / _nd                                                  # predict-zero baseline
        metrics["resid_vs_zero"] = metrics["epe_resid_k_dyn"] / _zero.clamp_min(1e-6)      # <1 beats zero (lower=better)
        _dm = dyn[:, 0].bool()                                                             # (B,T,H,W)
        if _dm.any():
            _pv = _pr.permute(0, 2, 3, 4, 1)[_dm]; _gv = _gr.permute(0, 2, 3, 4, 1)[_dm]   # (Nd,3)
            metrics["resid_cos_dyn"] = ((_pv * _gv).sum(-1) /
                                        (_pv.norm(dim=-1) * _gv.norm(dim=-1)).clamp_min(1e-6)).mean()  # 1=dir match, 0=noise
        _stat = (motion.amax(dim=2, keepdim=True) <= _dyn_thr) & vb
        metrics["resid_bg_noise"] = (torch.linalg.norm(_pr, dim=1, keepdim=True) * _stat).sum() / _stat.sum().clamp_min(1)
    else:  # depth: uncontract * per-frame mean -> metric Z
        pred_abs = _spatial_uncontract(pred_field.clamp(0.0, 2.0)) * dmean[..., None, None]
        gt_abs = gt_depth_abs
        err = (pred_abs - gt_abs).abs()
        denom = full_valid.sum().clamp_min(1)
        metrics["epe"] = torch.where(full_valid, err, torch.zeros_like(err)).sum() / denom
        metrics["abs_rel"] = torch.where(full_valid, err / gt_abs.clamp_min(1e-6), torch.zeros_like(err)).sum() / denom
    xyz_cond = _coerce_bcthw(inputs.get("xyz_video_cond"), name="xyz_video_cond", expected_batch=b)
    return {"pred_abs": pred_abs, "gt_abs": gt_abs, "pred_ratio": pred_field, "gt_ratio": gt_field,
            "valid": full_valid, **metrics,
            "xyz_cond": xyz_cond,
            # Always provide RGB for the strip viz. Prefer raw `video`; `input_video` can be preprocessed/packed
            # in some configs where the mature strip writer expects TCHW/PIL frames.
            "rgb": inputs.get("video", inputs.get("input_video", None))}


def _spatial_contract(d):
    """Modality-forcing spatial contraction: unit-mean-scaled depth d>=0 -> [0,2). d<=1 stays; d>1 -> 2-1/d."""
    return torch.where(d <= 1.0, d, 2.0 - 1.0 / d.clamp_min(1e-6))


def _spatial_uncontract(y):
    """Inverse of _spatial_contract on [0,2): y<=1 stays; y>1 -> 1/(2-y)."""
    return torch.where(y <= 1.0, y, 1.0 / (2.0 - y).clamp_min(1e-6))


def _depth_target(xyz_video_cond_bcthw, valid_b1thw):
    """Depth modality target (modality-forcing recipe, flux_rgbd/depth/preprocess). depth = cam1-frame Z of
    the pointmap; scale to UNIT MEAN PER FRAME (per depth map: depth/depth.mean(), paper-faithful, not a
    single per-video mean), then SPATIAL CONTRACTION -> d in [0,2]. Returns (target B,1,T,H,W in [0,2],
    valid B,1,T,H,W, per-FRAME mean B,1,T for decode)."""
    z = xyz_video_cond_bcthw[:, 2:3].float()                       # (B,1,T,H,W) cam1 Z
    valid = valid_b1thw.bool() & torch.isfinite(z) & (z > 0)
    cnt = valid.flatten(3).sum(-1).clamp_min(1.0)                  # (B,1,T) valid pixels per frame
    mean = ((z * valid.float()).flatten(3).sum(-1) / cnt).clamp_min(1e-6)  # (B,1,T) per-frame mean
    d = (z / mean[..., None, None]).clamp_min(0.0)                 # broadcast the per-frame mean over H,W
    out = torch.where(valid, _spatial_contract(d), torch.zeros_like(z))
    return out, valid, mean


def _coerce_query_segm(query_segm, batch: int, h: int, w: int, query_frame: int, device):
    """Return query-frame instance segmentation as (B,H,W), or None if unavailable/mismatched.

    Dataset collation normally gives (B,H,W), but this accepts a few common layouts so old data paths can fall
    back cleanly instead of crashing.
    """
    if query_segm is None:
        return None
    seg = query_segm if torch.is_tensor(query_segm) else torch.as_tensor(query_segm)
    seg = seg.to(device=device)
    qf = int(query_frame)
    if seg.ndim == 4:
        if seg.shape[1] == 1:                         # (B,1,H,W)
            seg = seg[:, 0]
        else:                                         # (B,T,H,W)
            if qf >= int(seg.shape[1]):
                return None
            seg = seg[:, qf]
    elif seg.ndim == 3:
        if int(seg.shape[0]) != int(batch):
            if int(seg.shape[0]) > qf and int(batch) == 1:  # (T,H,W), single sample
                seg = seg[qf].unsqueeze(0)
            else:
                return None
    elif seg.ndim == 2:
        seg = seg.unsqueeze(0)
    else:
        return None
    if tuple(seg.shape[-2:]) != (int(h), int(w)):
        return None
    if int(seg.shape[0]) == 1 and int(batch) > 1:
        seg = seg.expand(batch, -1, -1)
    if int(seg.shape[0]) != int(batch):
        return None
    return seg.long()


def _largest_dynamic_object_mask(target_bcthw, full_valid, query_frame: int, thr: float, query_segm=None):
    """(B,H,W) bool mask of ONE dynamic object at the query frame.

    Preferred path: use the query-frame instance segmentation for clean object boundaries, then choose the
    single segm instance with the largest mean peak residual (segm ∩ motion). Raw ``segm>0`` includes many
    static foreground objects, so motion is only used to select the mover. Fallback: old largest connected
    motion component when no instance map is available.
    """
    import cv2, numpy as np
    B = target_bcthw.shape[0]
    H, W = int(target_bcthw.shape[-2]), int(target_bcthw.shape[-1])
    qf = int(query_frame)
    motion = target_bcthw.float().norm(dim=1).amax(dim=1)               # (B,H,W) peak-over-time residual magnitude
    qvalid = full_valid[:, 0, qf].bool()                               # (B,H,W)
    out = torch.zeros(B, H, W, dtype=torch.bool, device=target_bcthw.device)
    seg = _coerce_query_segm(query_segm, B, H, W, qf, target_bcthw.device)
    if seg is not None:
        for bi in range(B):
            dyn = qvalid[bi] & (motion[bi] > float(thr)) & (seg[bi] > 0)
            ids = torch.unique(seg[bi][dyn])
            if ids.numel() == 0:
                continue
            best_id = None
            best_score = None
            best_count = -1
            for sid in ids.tolist():
                inst_dyn = dyn & (seg[bi] == int(sid))
                count = int(inst_dyn.sum().item())
                if count <= 0:
                    continue
                score = float(motion[bi][inst_dyn].float().mean().item())
                if best_score is None or score > best_score or (score == best_score and count > best_count):
                    best_id = int(sid)
                    best_score = score
                    best_count = count
            if best_id is not None:
                out[bi] = qvalid[bi] & (seg[bi] == best_id) & (motion[bi] > float(thr))
        if bool(out.any()):
            return out

    for bi in range(B):
        dyn = ((motion[bi] > float(thr)) & qvalid[bi]).cpu().numpy().astype("uint8")
        n, lab, st, _ = cv2.connectedComponentsWithStats(dyn, 8)
        if n <= 1:
            continue                                                   # no dynamic object -> empty (caller falls back)
        big = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))            # largest non-bg component
        out[bi] = torch.as_tensor(lab == big, device=target_bcthw.device)
    return out


def _best_static_square_mask(static_mask, side: int):
    """Return a square-ish static background patch mask per batch.

    The square is selected on the query frame by maximizing the count of valid static pixels inside a
    side-by-side window. Pixels inside the selected window that are not static remain excluded, so the eval never
    silently scores foreground as background.
    """
    return _best_static_square_masks(static_mask, side, count=1)[:, 0]


def _best_static_square_masks(static_mask, side: int, count: int = 1):
    """Return up to ``count`` non-overlapping static background square masks per batch."""
    import torch.nn.functional as F

    B, H, W = static_mask.shape
    side = max(1, min(int(side), int(H), int(W)))
    count = max(1, int(count))
    out = torch.zeros(B, count, H, W, dtype=torch.bool, device=static_mask.device)
    remaining = static_mask.bool().clone()
    for si in range(count):
        sm = remaining.float().unsqueeze(1)
        counts = F.avg_pool2d(sm, kernel_size=side, stride=1, divisor_override=1)[:, 0]
        for bi in range(B):
            if not bool(remaining[bi].any()):
                continue
            flat = int(counts[bi].reshape(-1).argmax().item())
            best = float(counts[bi].reshape(-1)[flat].item())
            if best <= 0:
                continue
            y0 = flat // counts.shape[-1]
            x0 = flat % counts.shape[-1]
            win = remaining[bi, y0:y0 + side, x0:x0 + side]
            out[bi, si, y0:y0 + side, x0:x0 + side] = win
            remaining[bi, y0:y0 + side, x0:x0 + side] = False
    return out


def _sample_query_points(full_valid, num_queries: int, query_frame: int = 0,
                         hard_mask=None, hard_ratio: float = 0.0, easy_mask=None):
    """Sample M query pixels on the query frame (qjit), d4rt-style hard/easy split. full_valid: (B,>=1,T,H,W).
    `hard_ratio` of the M are drawn from HARD pixels (full_valid & hard_mask on the query frame), the rest from
    the EASY pool. Easy pool = all valid by default, or (valid & easy_mask) if easy_mask is given (used by
    train_dyn_only: hard=one dynamic object, easy=static bg). Without replacement when the pool is large enough.
    hard_mask / easy_mask: (B,H,W) bool or None.
    Returns query_uv (B,M,2) in [0,1] (align_corners: col/(W-1), row/(H-1)) + integer (rows,cols) (B,M)
    to gather the GT at the same pixels (no off-by-one)."""
    B = full_valid.shape[0]
    H, W = int(full_valid.shape[-2]), int(full_valid.shape[-1])
    dev = full_valid.device
    vf = full_valid[:, 0, int(query_frame)].bool()                        # (B,H,W)
    n_hard = int(round(num_queries * float(hard_ratio))) if (hard_mask is not None and hard_ratio > 0) else 0
    rows = torch.empty(B, num_queries, dtype=torch.long, device=dev)
    cols = torch.empty(B, num_queries, dtype=torch.long, device=dev)

    def _choice(pool, k):
        # d4rt-aligned: WITHOUT replacement (tap_kubric_delta.py:70 rng.choice(..., replace=False)) when the
        # valid pool is large enough; fall back to WITH replacement only if fewer valid pixels than queries.
        n = int(pool.numel())
        if n >= k:
            return pool[torch.randperm(n, device=dev)[:k]]
        return pool[torch.randint(0, n, (k,), device=dev)]

    for b in range(B):
        idx = vf[b].reshape(-1).nonzero(as_tuple=False).squeeze(1)        # valid flat pixel indices (easy pool)
        if easy_mask is not None:                                        # restrict easy pool (e.g. static bg)
            eidx = (vf[b] & easy_mask[b].bool()).reshape(-1).nonzero(as_tuple=False).squeeze(1)
            if eidx.numel() > 0:
                idx = eidx
        if idx.numel() == 0:
            idx = torch.arange(H * W, device=dev)                        # degenerate frame -> all pixels
        if n_hard > 0:
            hv = (vf[b] & hard_mask[b].bool()).reshape(-1).nonzero(as_tuple=False).squeeze(1)
            if hv.numel() == 0:
                hv = idx                                                  # no hard pixels -> fall back to valid
            sel = torch.cat([_choice(hv, n_hard), _choice(idx, num_queries - n_hard)], dim=0)
            sel = sel[torch.randperm(num_queries, device=dev)]
        else:
            sel = _choice(idx, num_queries)                              # d4rt-style: no-replacement when possible
        rows[b], cols[b] = sel // W, sel % W
    u = cols.float() / max(W - 1, 1)
    v = rows.float() / max(H - 1, 1)
    return torch.stack([u, v], dim=-1), rows, cols                        # (B,M,2), (B,M), (B,M)


def _fixed_query_scene_keys(inputs, batch: int):
    sample_info = inputs.get("sample_info", inputs.get("info-dataset_label_instance", ""))
    si_list = list(sample_info) if isinstance(sample_info, (list, tuple)) else [sample_info]
    if len(si_list) == 1 and batch > 1:
        si_list = si_list * batch
    if len(si_list) != batch:
        si_list = [f"batch_{i}" for i in range(batch)]
    out = []
    for i, si in enumerate(si_list):
        text = _string_scalar(si)
        try:
            out.append(_cached_feature_scene_key(text))
        except Exception:
            out.append(text or f"batch_{i}")
    return out


def _sample_fixed_query_points(pipe, inputs, full_valid, num_queries: int, query_frame: int = 0,
                               hard_mask=None, hard_ratio: float = 0.0, easy_mask=None, seed: int = 0,
                               return_is_hard: bool = False):
    """Fixed qjit query set for overfit diagnostics.

    Caches rows/cols per scene key on ``pipe.dit``. With train_dyn_only + hard_ratio=0.5 this gives a stable
    32 dynamic-object + 32 static-background set for num_queries=64, removing query-resampling as a variable.
    """
    B = full_valid.shape[0]
    H, W = int(full_valid.shape[-2]), int(full_valid.shape[-1])
    dev = full_valid.device
    vf = full_valid[:, 0, int(query_frame)].bool()
    n_hard = int(round(int(num_queries) * float(hard_ratio))) if (hard_mask is not None and hard_ratio > 0) else 0
    n_easy = int(num_queries) - n_hard
    cache = getattr(pipe.dit, "_track_jit_fixed_query_cache", None)
    if cache is None:
        cache = {}
        setattr(pipe.dit, "_track_jit_fixed_query_cache", cache)
    scene_keys = _fixed_query_scene_keys(inputs, B)
    rows = torch.empty(B, int(num_queries), dtype=torch.long, device=dev)
    cols = torch.empty(B, int(num_queries), dtype=torch.long, device=dev)
    is_hard = torch.zeros(B, int(num_queries), dtype=torch.bool, device=dev)

    def _choice(pool, k, gen):
        n = int(pool.numel())
        if n <= 0:
            raise ValueError("fixed qjit query sampling got an empty pool")
        if n >= k:
            return pool[torch.randperm(n, generator=gen, device=dev)[:k]]
        return pool[torch.randint(0, n, (k,), generator=gen, device=dev)]

    rank = int(os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")) or "0")
    for bi, scene_key in enumerate(scene_keys):
        key = (str(scene_key), int(query_frame), int(num_queries), int(H), int(W), int(n_hard), int(seed))
        if key not in cache:
            valid = vf[bi]
            easy = valid
            if easy_mask is not None:
                e = valid & easy_mask[bi].bool()
                if bool(e.any()):
                    easy = e
            easy_idx = easy.reshape(-1).nonzero(as_tuple=False).squeeze(1)
            if easy_idx.numel() == 0:
                easy_idx = valid.reshape(-1).nonzero(as_tuple=False).squeeze(1)
            if easy_idx.numel() == 0:
                easy_idx = torch.arange(H * W, device=dev)

            pieces = []
            hard_count = 0
            if n_hard > 0:
                hard = valid & hard_mask[bi].bool()
                hard_idx = hard.reshape(-1).nonzero(as_tuple=False).squeeze(1)
                if hard_idx.numel() == 0:
                    hard_idx = easy_idx
                hard_count = int(min(n_hard, hard_idx.numel()))
                digest = hashlib.blake2b(str(key).encode("utf-8"), digest_size=8).digest()
                gen = torch.Generator(device=dev).manual_seed((int(seed) + int.from_bytes(digest, "little")) % (2**63 - 1))
                hard_sel = _choice(hard_idx, n_hard, gen)
                easy_seed = (int(seed) + int.from_bytes(digest[::-1], "little") + 17) % (2**63 - 1)
                gen_easy = torch.Generator(device=dev).manual_seed(easy_seed)
                easy_sel = _choice(easy_idx, n_easy, gen_easy)
                pieces.extend([hard_sel, easy_sel])
                sel = torch.cat(pieces, dim=0)
                labels = torch.cat([
                    torch.ones(hard_sel.numel(), dtype=torch.bool, device=dev),
                    torch.zeros(easy_sel.numel(), dtype=torch.bool, device=dev),
                ], dim=0)
                order = torch.randperm(sel.numel(), generator=gen_easy, device=dev)
                sel = sel[order]
                labels = labels[order]
            else:
                digest = hashlib.blake2b(str(key).encode("utf-8"), digest_size=8).digest()
                gen = torch.Generator(device=dev).manual_seed((int(seed) + int.from_bytes(digest, "little")) % (2**63 - 1))
                sel = _choice(easy_idx, int(num_queries), gen)
                labels = torch.zeros(sel.numel(), dtype=torch.bool, device=dev)
            cache[key] = (sel.detach().cpu(), labels.detach().cpu(), int(hard_count), int(easy_idx.numel()))
            if rank == 0:
                print(
                    f"[qjit fixed queries] scene={scene_key} M={int(num_queries)} "
                    f"hard={int(n_hard)} easy={int(n_easy)} cache_key={len(cache)}",
                    flush=True,
                )
        item = cache[key]
        if len(item) == 4:
            sel_cpu, labels_cpu, _, _ = item
        else:
            sel_cpu, _, _ = item
            labels_cpu = torch.zeros_like(sel_cpu, dtype=torch.bool)
        sel = sel_cpu.to(device=dev, dtype=torch.long)
        lab = labels_cpu.to(device=dev, dtype=torch.bool)
        rows[bi], cols[bi] = sel // W, sel % W
        is_hard[bi] = lab
    u = cols.float() / max(W - 1, 1)
    v = rows.float() / max(H - 1, 1)
    query_uv = torch.stack([u, v], dim=-1)
    if return_is_hard:
        return query_uv, rows, cols, is_hard
    return query_uv, rows, cols


def _motion_hard_mask(target_bcthw, full_valid_b, query_frame: int, percentile: float):
    """qjit hard-query mask: a query-frame pixel is HARD if its PEAK-over-time K-space motion magnitude is
    >= the per-sample `percentile` quantile of valid-pixel motion (d4rt depth_boundary analog; for tracking
    the hard/important pixels are the MOVING ones). target: (B,3,T,H,W) K-space; returns (B,H,W) bool."""
    B, _C, _T, H, W = target_bcthw.shape
    motion = target_bcthw.float().norm(dim=1).amax(dim=1)                 # (B,H,W) peak ||residual|| over time
    vf = full_valid_b[:, 0, int(query_frame)].bool()                      # (B,H,W)
    hard = torch.zeros(B, H, W, dtype=torch.bool, device=target_bcthw.device)
    for b in range(B):
        mv = motion[b][vf[b]]
        if mv.numel() == 0:
            continue
        thr = torch.quantile(mv, float(percentile))
        # `& (motion>0)`: a STATIC pixel is never "hard". Needed because Kubric is ~86% static -> if fewer
        # than (1-percentile) of pixels move, the quantile is 0 and `>=0` would flag everything (incl. static).
        hard[b] = vf[b] & (motion[b] >= thr) & (motion[b] > 1e-6)
    return hard


def _gather_at_queries(dense_bcthw, rows, cols):
    """Gather a dense field (B,C,T,H,W) at the M query pixels (rows,cols)(B,M) -> (B,C,T,M)."""
    B, C, T, H, W = dense_bcthw.shape
    M = rows.shape[1]
    flat = (rows * W + cols).view(B, 1, 1, M).expand(B, C, T, M)
    return torch.gather(dense_bcthw.reshape(B, C, T, H * W), 3, flat)


def FlowMatchTrackJiTLoss(pipe, **inputs):
    from .loss import (
        _signed_log_ratio_target_and_decode_context,
        _coerce_bcthw,
        _coerce_mask_b1thw,
        _sample_timestep_id,
        _as_float,
    )
    from .track_pixel_tokens import _patchify_temporal_spatial

    # --- 1. K-space signed-log-ratio target (identical to the pixel-token path; no VAE, no clamp) ---
    gt_track_scaled = _coerce_bcthw(inputs.get("track"), name="track")
    if gt_track_scaled is None:
        raise ValueError("FlowMatchTrackJiTLoss requires inputs['track'] (scaled residual); enable --predict_track_residual.")
    gt_track_scaled = gt_track_scaled.float().to(device=pipe.device)
    b, _c, nf, h, w = gt_track_scaled.shape
    gt_valid = _coerce_mask_b1thw(inputs.get("track_valid_mask"), batch=b, t=nf, h=h, w=w).to(device=pipe.device)
    modality = str(inputs.get("track_jit_target_modality", "track") or "track").strip().lower()
    if modality == "depth":
        # Modality-forcing: predict DEPTH (1ch, [0,2]) instead of the 3D track, SAME JiT x-pred + v-loss.
        # depth = unit-mean-scaled + spatially-contracted cam1-Z of the pointmap; tests if the track
        # modality itself is the hard part.
        xyz = _coerce_bcthw(inputs.get("xyz_video_cond"), name="xyz_video_cond").float().to(device=pipe.device)
        # Depth supervision uses the DEPTH/XYZ validity, not tracking visibility (occlusion rules would mask
        # out perfectly-valid depth pixels). Fall back to track validity only if xyz validity is absent.
        depth_valid = (
            _coerce_mask_b1thw(inputs.get("xyz_video_valid_mask"), batch=b, t=nf, h=h, w=w).to(device=pipe.device)
            if inputs.get("xyz_video_valid_mask") is not None else gt_valid
        )
        gt_ratio, full_valid, _depth_mean = _depth_target(xyz, depth_valid)
        gt_ratio = gt_ratio.to(dtype=pipe.torch_dtype)
    elif modality == "track":
        k = float(_as_float(inputs.get("residual_log_scale_factor"), 18.0))
        # supervise ALL pixels (bg static -> residual 0): use xyz-valid, not the fg track-visibility mask.
        _tv = gt_valid
        if bool(inputs.get("track_jit_supervise_all_pixels", False)) and inputs.get("xyz_video_valid_mask") is not None:
            _tv = _coerce_mask_b1thw(inputs.get("xyz_video_valid_mask"), batch=b, t=nf, h=h, w=w).to(device=pipe.device).bool()
        gt_ratio, full_valid, _xq, _ql, _scale = _signed_log_ratio_target_and_decode_context(
            gt_track_scaled=gt_track_scaled, gt_valid=_tv, inputs=inputs, k=k,
        )
        gt_ratio = gt_ratio.to(dtype=pipe.torch_dtype)
        valid_bc = full_valid.expand(-1, gt_ratio.shape[1], -1, -1, -1)
        gt_ratio = torch.where(valid_bc, gt_ratio, torch.zeros_like(gt_ratio))
    elif modality == "joint":
        # JOINT depth(1) + track(3): one 4-ch target. depth on xyz-valid; track on ALL pixels (background is
        # static -> residual 0 -> K-space 0, so supervise it). Per-channel mask (depth/track differ).
        if int(inputs.get("track_pixel_token_temporal_compression", 1)) > 1:
            raise ValueError("joint modality currently supports temporal_compression=1 only (per-channel mask).")
        k = float(_as_float(inputs.get("residual_log_scale_factor"), 18.0))
        xyz = _coerce_bcthw(inputs.get("xyz_video_cond"), name="xyz_video_cond").float().to(device=pipe.device)
        all_valid = (_coerce_mask_b1thw(inputs.get("xyz_video_valid_mask"), batch=b, t=nf, h=h, w=w).to(device=pipe.device)
                     if inputs.get("xyz_video_valid_mask") is not None else gt_valid)
        depth_c, dvalid, _dmean = _depth_target(xyz, all_valid)              # (B,1,T,H,W), depth valid
        track_K, tvalid, _xq, _ql, _scale = _signed_log_ratio_target_and_decode_context(
            gt_track_scaled=gt_track_scaled, gt_valid=all_valid.bool(), inputs=inputs, k=k)  # ALL-pixel -> bg=0
        track_K = torch.where(tvalid.expand_as(track_K), track_K, torch.zeros_like(track_K))
        gt_ratio = torch.cat([depth_c, track_K], dim=1).to(dtype=pipe.torch_dtype)          # (B,4,T,H,W)
        full_valid = torch.cat([dvalid.float(), tvalid.float().expand(-1, 3, -1, -1, -1)], dim=1)  # (B,4) per-ch mask
    else:
        raise ValueError(f"track_jit_target_modality must be 'track'|'depth'|'joint', got {modality!r}")

    temporal_compression = int(inputs.get("track_pixel_token_temporal_compression", 1))
    token_patch_size = int(inputs.get("track_pixel_token_patch_size", 16))
    if temporal_compression > 1:
        target = _patchify_temporal_spatial(
            gt_ratio.float(), token_patch_size, temporal_compression
        ).permute(0, 4, 1, 2, 3).contiguous()
        mask = _patchify_temporal_spatial(
            full_valid.float(), token_patch_size, temporal_compression
        ).permute(0, 4, 1, 2, 3).contiguous()
        mask = mask.repeat_interleave(gt_ratio.shape[1], dim=1).to(dtype=torch.float32)
        target = target.to(device=pipe.device, dtype=pipe.torch_dtype)
    else:
        target = gt_ratio
        mask = full_valid.expand(-1, gt_ratio.shape[1], -1, -1, -1).to(dtype=torch.float32)

    # --- 2. Frozen VDM features (DIFT-style mid-layer, raw timestep t~0.25 by default) as context ---
    vdm_features = _load_cached_vdm_features(pipe, inputs, batch=b)
    if vdm_features is None:
        if getattr(pipe, "vdm_feature_provider", None) is None:
            raise RuntimeError("FlowMatchTrackJiTLoss requires pipe.vdm_feature_provider (install via the trackjit seam).")
        if "input_video" not in inputs:
            raise KeyError("FlowMatchTrackJiTLoss requires inputs['input_video'] (raw RGB frames for the VDM featurizer).")
        vdm_features = pipe.vdm_feature_provider.extract(
            inputs["input_video"],
            context=inputs.get("context", None),
        ).to(device=pipe.device, dtype=pipe.torch_dtype)

    # Guard: the VDM feature channel must match TrackJiT's cross-attn input (vdm_feature_dim).
    _exp_c = int(getattr(pipe.dit, "vdm_feature_dim", vdm_features.shape[-1]))
    if int(vdm_features.shape[-1]) != _exp_c:
        raise ValueError(
            f"VDM feature dim {int(vdm_features.shape[-1])} != TrackJiT vdm_feature_dim {_exp_c} "
            "(cached features were likely extracted from a different Wan model than --track_jit_vdm_feature_dim)."
        )
    # Align cached VDM tokens to the track grid for joint attention + shared 3D RoPE (slice for tc>1;
    # causal per-frame temporal-gather for tc=1, so VDM(f,h,w) sits at the track's (f,h,w) position).
    vdm_features = _align_vdm_to_track(vdm_features, target, temporal_compression, token_patch=token_patch_size)
    # CFG dropout: per-sample, zero the VDM condition with prob p so the model also learns the UNCONDITIONAL
    # p(x|0) -> enables classifier-free guidance at sampling. Zeroing vdm nulls BOTH the cross-attn memory and
    # the qjit local-VDM cue (both derive from vdm_features). Training only (skip on validation).
    _cfg_drop = _as_float(inputs.get("track_jit_cfg_dropout_prob"), 0.0)
    if _cfg_drop > 0.0 and not bool(inputs.get("__track4d_is_validation", False)):
        keep = (torch.rand(vdm_features.shape[0], device=vdm_features.device) >= _cfg_drop)
        vdm_features = vdm_features * keep.view(-1, *([1] * (vdm_features.ndim - 1))).to(vdm_features.dtype)
    local_rgb = _track_jit_local_rgb_input(
        inputs,
        enabled=bool(getattr(pipe.dit, "use_local_rgb_vdm_condition", False)),
        temporal_compression=temporal_compression,
        token_patch_size=token_patch_size,
        device=pipe.device,
        dtype=pipe.torch_dtype,
        preprocess_video_fn=pipe.preprocess_video,
    )

    # --- 2b. qjit: replace the DENSE (B,C,T,H,W) target with M SPARSE query points (per-query linear
    # head -> no checkerboard). Sample valid pixels on the query frame; gather the dense target/mask at
    # those pixels. The model grid_samples VDM at (u,v) + cross-attends to the full aligned VDM. ---
    _is_qjit = bool(getattr(pipe.dit, "is_query_model", False))
    query_uv = None
    if _is_qjit:
        if "track_jit_regression" not in inputs:
            raise KeyError("qjit loss requires inputs['track_jit_regression'] from the launcher/parser contract.")
        if temporal_compression > 1 or modality not in ("track", "depth"):
            raise ValueError("qjit currently supports temporal_compression=1 and modality in {track,depth}.")
        num_queries = int(inputs.get("track_jit_num_queries", 1024))
        query_frame = int(inputs.get("query_frame", 0))
        # d4rt-style hard/easy split: oversample HIGH-MOTION (moving) query-frame pixels. Motion-hard only
        # makes sense for the TRACK target (depth has no temporal motion signal -> uniform-valid for depth).
        hard_ratio = float(inputs.get("track_jit_hard_query_ratio", 0.0)) if modality == "track" else 0.0
        easy_mask = None
        # ISOLATION TEST (track_jit_train_dyn_only): split the M queries hard_ratio (0.5) on ONE moving segm
        # instance (segm ∩ motion) + the rest on TRUE background (segm==0). If segmentation is unavailable,
        # fall back to the old motion-component/static-motion split.
        # Answers BOTH: (1) can one dynamic foreground object be learned? (cos_dyn on the object half), and
        # (2) can the static background be learned? (bg_noise/resid on the static half).
        if bool(inputs.get("track_jit_train_dyn_only", False)) and modality == "track":
            _thr = _as_float(inputs.get("track_dynamic_motion_threshold"), 0.05)
            _seg = _coerce_query_segm(inputs.get("track_query_segm", None), b, h, w, query_frame, pipe.device)
            _obj = _largest_dynamic_object_mask(target, full_valid, query_frame, _thr, query_segm=_seg)  # (B,H,W)
            if bool(_obj.any()):
                if _seg is not None:
                    _static = full_valid[:, 0, query_frame].bool() & (_seg == 0)                  # true bg only
                else:
                    _motion = target.float().norm(dim=1).amax(dim=1)                              # (B,H,W) peak residual
                    _static = full_valid[:, 0, query_frame].bool() & (_motion <= float(_thr))     # fallback static pool
                hard_mask = _obj                                                                  # hard half = the object
                easy_mask = _static                                                               # easy half = static bg
                if hard_ratio <= 0.0:
                    hard_ratio = 0.5
        if easy_mask is None:                                                                     # normal training path
            hard_mask = (_motion_hard_mask(target, full_valid, query_frame,
                                           float(inputs.get("track_jit_hard_query_percentile", 0.9)))
                         if hard_ratio > 0 else None)
        if bool(inputs.get("track_jit_fixed_query_points", False)):
            query_uv, _qr, _qc = _sample_fixed_query_points(
                pipe, inputs, full_valid, num_queries, query_frame=query_frame,
                hard_mask=hard_mask, hard_ratio=hard_ratio, easy_mask=easy_mask,
                seed=int(inputs.get("track_jit_fixed_query_seed", 0)),
            )
        else:
            query_uv, _qr, _qc = _sample_query_points(full_valid, num_queries, query_frame=query_frame,
                                                      hard_mask=hard_mask, hard_ratio=hard_ratio, easy_mask=easy_mask)
        target = _gather_at_queries(target, _qr, _qc).to(device=pipe.device, dtype=pipe.torch_dtype)  # (B,3,T,M)
        mask = _gather_at_queries(mask.to(device=pipe.device), _qr, _qc)                              # (B,3,T,M)

    # --- 3. Flow-matching: x-prediction, with JiT/MiniT2I induced v-loss in K-space ---
    regression_mode = bool(inputs["track_jit_regression"]) if _is_qjit else False
    track_noise_scale = _as_float(inputs.get("track_noise_scale"), 1.0)
    _schedule = str(inputs.get("track_jit_schedule", "wan") or "wan").strip().lower()
    if regression_mode:
        # Pure feature-readout probe: predict x0 directly from the VDM condition and query positions. The
        # diffusion input is zero so the GT target cannot leak through x_t. This isolates "does the condition
        # contain the correspondence?" from the separate denoising objective.
        timestep_b = torch.ones((b,), device=pipe.device, dtype=pipe.torch_dtype)
        noised = torch.zeros_like(target)
        sigma = None
        timestep = None
    elif _schedule == "jit":
        # MiniT2I/JiT: PER-SAMPLE logit-normal t = sigmoid(randn*sigma + mu), rectified flow, x-pred.
        from .jit_schedule import JiTSchedule
        _sched = JiTSchedule(
            t_lognorm_mu=_as_float(inputs.get("track_jit_t_lognorm_mu"), -0.8),
            t_lognorm_sigma=_as_float(inputs.get("track_jit_t_lognorm_sigma"), 0.8),
            noise_scale=track_noise_scale,
            zero_t_prob=_as_float(inputs.get("track_jit_zero_t_prob"), 0.0),
        )
        sigma = _sched.sample_t(b, device=pipe.device, dtype=torch.float32)      # JiT t: 0=noise, 1=data
        timestep_b = sigma.to(dtype=pipe.torch_dtype)                            # continuous t in [0,1]
        noise = torch.randn_like(target) * _sched.noise_scale
        s = sigma.to(dtype=target.dtype).reshape(b, *([1] * (target.ndim - 1)))
        if bool(inputs.get("track_jit_modality_forcing", False)):
            # MODALITY FORCING: noise depth(ch0) and track(ch1:4) at INDEPENDENT timesteps; pass the (t_d,t_t)
            # pair to the model (per-branch adaLN). Per-channel s + per-channel sigma for the v-weight.
            if modality != "joint":
                raise ValueError("track_jit_modality_forcing requires track_jit_target_modality=joint (4ch).")
            from ..modality_forcing.schedule import MFScheduleConfig, sample_train_timesteps
            _cfg = MFScheduleConfig(train_t_mu=_as_float(inputs.get("track_jit_t_lognorm_mu"), -0.8),
                                    train_t_sigma=_as_float(inputs.get("track_jit_t_lognorm_sigma"), 0.8))
            t_d, t_t = sample_train_timesteps(b, _cfg, device=pipe.device, dtype=torch.float32)
            per_ch = torch.stack([t_d, t_t, t_t, t_t], dim=1).reshape(b, 4, 1, 1, 1)  # depth1 + track3
            sigma = per_ch.to(torch.float32)                                     # per-channel for v-weight
            s = per_ch.to(dtype=target.dtype)
            timestep_b = torch.stack([t_d, t_t], dim=-1).to(dtype=pipe.torch_dtype)   # (B,2) -> model splits
    else:
        timestep_id = _sample_timestep_id(pipe, inputs)
        timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
        sigma = pipe.scheduler.sigmas[timestep_id].to(device=pipe.device, dtype=torch.float32)
        timestep_b = timestep.reshape(1).expand(b) if timestep.ndim == 0 else timestep
        noise = torch.randn_like(target) * track_noise_scale
        s = sigma.to(dtype=target.dtype)
    if regression_mode:
        pass
    elif _schedule == "jit":
        noised = s * target + (1.0 - s) * noise  # JiT/MiniT2I: t=0 noise, t=1 data
    else:
        noised = (1.0 - s) * target + s * noise  # Wan sigma convention: sigma=0 data, sigma=1 noise

    if _is_qjit:
        pred = pipe.dit(
            noised, timestep_b, vdm_features, query_uv=query_uv,
            local_rgb=local_rgb, query_frame=int(inputs.get("query_frame", 0)),
            use_gradient_checkpointing=bool(inputs.get("use_gradient_checkpointing", False)),
        )
    else:
        pred = pipe.dit(
            noised, timestep_b, vdm_features,
            local_rgb=local_rgb,
            use_gradient_checkpointing=bool(inputs.get("use_gradient_checkpointing", False)),
        )

    mask = mask.to(device=pred.device, dtype=torch.float32)
    sq = (pred.float() - target.float()).pow(2) * mask

    # Timestep weighting. The model predicts x0, but velocity-equivalent loss is the v-space loss induced
    # by that x0 prediction. JiT/MiniT2I uses v=(x0-x_t)/(1-t), so weight=1/(1-t)^2. Wan's sigma
    # convention uses v=(x_t-x0)/sigma, so weight=1/sigma^2 (optionally scheduler-weighted).
    weight_mode = str(inputs.get("explicit_motion_loss_timestep_weight_mode", "snr") or "snr").strip().lower()
    if regression_mode:
        pass
    elif weight_mode in ("velocity_equiv", "velocity_pure"):
        eps = _as_float(inputs.get("explicit_motion_loss_velocity_equiv_eps"), 0.05)
        if _schedule == "jit":
            denom = (1.0 - sigma).clamp_min(eps).to(device=pred.device, dtype=torch.float32)
            weight = 1.0 / (denom * denom)
        else:
            sig = sigma.clamp_min(eps).to(device=pred.device, dtype=torch.float32)
            training_weight = pipe.scheduler.training_weight(timestep).to(device=pred.device, dtype=torch.float32)
            weight = (1.0 / (sig * sig)) if weight_mode == "velocity_pure" else (training_weight / (sig * sig))
        # MF: weight may already be per-channel (B,C,1,1,1) -> use as-is; else per-sample (b,) -> reshape.
        sq = sq * (weight if weight.ndim == sq.ndim else weight.reshape(b, *([1] * (sq.ndim - 1))))
    elif _schedule != "jit":
        training_weight = pipe.scheduler.training_weight(timestep).to(device=pred.device, dtype=torch.float32)
        sq = sq * training_weight.reshape(b, *([1] * (sq.ndim - 1)))

    # DYNAMIC-point loss UPWEIGHT (track3r moving_weight_mask, losses.py:1840-1876, EXACT form): upweight
    # high-motion points so static-easy points don't drown moving-point error. track3r:
    #   bonus = (disp / max_disp)^2 ;  weight = 1 + clamp(bonus * 20, max=W)   [normalize by per-sample MAX,
    # QUADRATIC bonus -> only the fastest points hit the ~W cap]. W=track_jit_motion_loss_weight (0=off).
    _mw = _as_float(inputs.get("track_jit_motion_loss_weight"), 0.0)
    if _mw > 0 and modality == "track":
        motion = torch.linalg.norm(target.float(), dim=1, keepdim=True)         # (B,1,T,M) or (B,1,T,H,W)
        motion = motion.amax(dim=2, keepdim=True).expand_as(motion)             # peak-over-time disp per point
        _flat = (motion * (mask[:, :1] > 0)).flatten(1)
        mmax = _flat.amax(dim=1).view(-1, *([1] * (motion.ndim - 1))).clamp_min(1e-3)  # per-sample max disp
        bonus = (motion / mmax).pow(2.0)
        mweight = 1.0 + torch.clamp(bonus * 20.0, max=float(_mw))               # (B,1,T,·)
        sq = sq * mweight                                                       # broadcast over channels

    if modality == "joint":
        # balance the two modalities: track is 3ch, depth 1ch -> a single sum/mask.sum() weights track ~3:1
        # and starves depth (observed: joint depth AbsRel 0.34 vs depth-only 0.05 at matched steps). Normalize
        # each modality by its OWN valid count, then average (equal depth/track weight).
        ld = sq[:, 0:1].sum() / mask[:, 0:1].sum().clamp_min(1.0)
        lt = sq[:, 1:4].sum() / mask[:, 1:4].sum().clamp_min(1.0)
        loss = 0.5 * ld + 0.5 * lt
    else:
        loss = sq.sum() / mask.sum().clamp_min(1.0)

    # TEMPORAL-CONSISTENCY loss (track3r temporal_matching, losses_vggt.py:484-495): match frame-to-frame
    # deltas of the predicted track to GT -> supervises VELOCITY (not just position), sharpening moving points.
    # Per (point) over the T axis; works for qjit (B,3,T,M) and dense (B,3,T,H,W). track only.
    _tw = _as_float(inputs.get("track_jit_temporal_loss_weight"), 0.0)
    if _tw > 0 and modality == "track" and target.shape[2] > 1:
        pd = pred.float()[:, :, 1:] - pred.float()[:, :, :-1]                    # (B,3,T-1,·) predicted velocity
        gd = target.float()[:, :, 1:] - target.float()[:, :, :-1]               # GT velocity
        vm = (mask[:, :, 1:] * mask[:, :, :-1])                                 # both frames valid
        tdiff = ((pd - gd).pow(2) * vm).sum() / vm.sum().clamp_min(1.0)
        loss = loss + float(_tw) * tdiff
    return loss
