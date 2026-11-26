"""Modality-forcing inference sampler for the joint depth+track JiT (TrackJointJiT).

ONE trained model -> three tasks by holding a modality clean (t=1) via per-modality rollout schedules:
  joint -> denoise depth + track together
  d2t   -> depth clean (GT) -> sample track     (depth->track)
  t2d   -> track clean (GT) -> sample depth      (track->depth)

Reuses the loss's target/decode builders (so decode matches training exactly) and the VDM align/local-cond
helpers. Returns metrics: depth AbsRel (median-free, GT-mean decode) + track absolute EPE.
GPU-only (flash-attn).
"""
from __future__ import annotations

import torch


@torch.no_grad()
def FlowMatchJointSample(pipe, num_steps: int = 50, mode: str = "joint", log2_alpha: float | None = None,
                         **inputs):
    from ..diffusion.track_jit_loss import (
        _load_cached_vdm_features, _align_vdm_to_track, _track_jit_local_rgb_input,
        _depth_target, _spatial_uncontract,
    )
    from ..diffusion.loss import (
        _signed_log_ratio_target_and_decode_context, _coerce_bcthw, _coerce_mask_b1thw, _as_float, _signed_expm1,
    )
    from .schedule import MFScheduleConfig, rollout_timesteps

    dev = pipe.device
    gt_track_scaled = _coerce_bcthw(inputs.get("track"), name="track").float().to(dev)
    b, _c, nf, h, w = gt_track_scaled.shape
    gt_valid = _coerce_mask_b1thw(inputs.get("track_valid_mask"), batch=b, t=nf, h=h, w=w).to(dev)
    k = float(_as_float(inputs.get("residual_log_scale_factor"), 18.0))
    xyz = _coerce_bcthw(inputs.get("xyz_video_cond"), name="xyz_video_cond").float().to(dev)
    all_valid = (_coerce_mask_b1thw(inputs.get("xyz_video_valid_mask"), batch=b, t=nf, h=h, w=w).to(dev)
                 if inputs.get("xyz_video_valid_mask") is not None else gt_valid)

    # GT targets / decode context (the held-clean modality + the metrics use these)
    depth_c, dvalid, dmean = _depth_target(xyz, all_valid)                     # (B,1,T,H,W) contracted, mean
    track_K, tvalid, xyz_q, qlog, scale = _signed_log_ratio_target_and_decode_context(
        gt_track_scaled=gt_track_scaled, gt_valid=all_valid.bool(), inputs=inputs, k=k)
    gt_depth_abs = xyz[:, 2:3]
    gt_track_abs = gt_track_scaled + xyz_q
    target = torch.cat([depth_c.float(), track_K.float()], dim=1)              # (B,4,T,H,W) clean data x1

    # VDM condition (aligned to the track grid) + optional local RGB
    patch = int(inputs.get("track_pixel_token_patch_size", 16))
    vdm = _load_cached_vdm_features(pipe, inputs, batch=b)
    if vdm is None:
        raise RuntimeError("FlowMatchJointSample needs cached VDM features.")
    vdm = _align_vdm_to_track(vdm, target.to(pipe.torch_dtype), 1, token_patch=patch)
    local_rgb = _track_jit_local_rgb_input(
        inputs, enabled=bool(getattr(pipe.dit, "use_local_rgb_vdm_condition", False)),
        temporal_compression=1, token_patch_size=patch, device=dev, dtype=pipe.torch_dtype,
        preprocess_video_fn=pipe.preprocess_video,
    )

    # per-modality rollout (JiT t: 0=noise -> 1=data); held-clean modality pinned at t=1
    cfg = MFScheduleConfig()
    t_d_sched, t_t_sched = rollout_timesteps(cfg, num_steps, mode=mode, log2_alpha=log2_alpha, device=dev)
    x = torch.randn_like(target) * _as_float(inputs.get("track_noise_scale"), 1.0)
    if mode == "d2t":
        x[:, 0:1] = target[:, 0:1]                          # depth held clean (GT)
    elif mode == "t2d":
        x[:, 1:4] = target[:, 1:4]                          # track held clean (GT)
    for i in range(int(num_steps)):
        td0, tt0 = float(t_d_sched[i]), float(t_t_sched[i])
        td1, tt1 = float(t_d_sched[i + 1]), float(t_t_sched[i + 1])
        t_pair = torch.tensor([[td0, tt0]], device=dev, dtype=pipe.torch_dtype).expand(b, 2)
        x0 = pipe.dit(x.to(pipe.torch_dtype), t_pair, vdm, local_rgb=local_rgb).float()  # (B,4,T,H,W)
        # per-modality Euler step toward data; v=(x0-x)/(1-t)
        for ch, t0, t1 in ((slice(0, 1), td0, td1), (slice(1, 4), tt0, tt1)):
            v = (x0[:, ch] - x[:, ch]) / max(1.0 - t0, 1e-3)
            x[:, ch] = x[:, ch] + (t1 - t0) * v
        if mode == "d2t":
            x[:, 0:1] = target[:, 0:1]
        elif mode == "t2d":
            x[:, 1:4] = target[:, 1:4]

    # decode both modalities -> metrics
    pred_depth = _spatial_uncontract(x[:, 0:1].clamp(0.0, 2.0)) * dmean[..., None, None]
    pred_track = _signed_expm1(x[:, 1:4] / k + qlog) * scale.to(x.dtype)
    d_err = (pred_depth - gt_depth_abs).abs()
    d_den = dvalid.sum().clamp_min(1)
    abs_rel = float((torch.where(dvalid, d_err / gt_depth_abs.clamp_min(1e-6), torch.zeros_like(d_err)).sum() / d_den))
    t_epe_map = torch.linalg.norm(pred_track - gt_track_abs, dim=1, keepdim=True)
    epe = float((torch.where(tvalid, t_epe_map, torch.zeros_like(t_epe_map)).sum() / tvalid.sum().clamp_min(1)))
    # all-pixel EPE (above) is BG-dominated (static bg=0). Also report FG/visible EPE on the track-visibility
    # mask (gt_valid) -> the discriminating tracking-quality metric (GPT review). NaN if no fg pixels.
    fg = gt_valid.bool() & tvalid.bool()
    epe_fg = float((torch.where(fg, t_epe_map, torch.zeros_like(t_epe_map)).sum() / fg.sum().clamp_min(1))) if fg.any() else float("nan")
    return {"mode": mode, "depth_abs_rel": abs_rel, "track_epe": epe, "track_epe_fg": epe_fg,
            "pred_depth": pred_depth, "gt_depth": gt_depth_abs,
            "pred_track": pred_track, "gt_track": gt_track_abs,
            "pred_track_resid": x[:, 1:4], "gt_track_resid": track_K,   # K-space residual for residual_diag viz
            "depth_valid": dvalid, "track_valid": tvalid,
            "track_valid_fg": fg.float(),                                # FG/visible mask (GPT review: viz on fg, not bg-dominated all-pixel)
            "rgb": inputs.get("input_video", None)}
