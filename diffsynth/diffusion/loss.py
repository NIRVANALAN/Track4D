from .base_pipeline import BasePipeline
from .v2v_target_latents import make_v2v_target_latents
from .flow_match import add_noise_with_first_frame_offset
import os
import torch
from torch.utils.checkpoint import checkpoint
from ..utils.geometry import compute_signed_log_quantiles, denormalize_residual_asinh_fixed_range, denormalize_track_signed_log


def _as_bool(value, default=False) -> bool:
    if value is None:
        return bool(default)
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise ValueError(f"Expected scalar tensor for bool conversion, got shape={tuple(value.shape)}")
        return bool(value.detach().cpu().item())
    return bool(value)


def _as_float(value, default=0.0) -> float:
    if value is None:
        return float(default)
    if isinstance(value, (int, float)):
        return float(value)
    if torch.is_tensor(value):
        if value.numel() != 1:
            raise ValueError(f"Expected scalar tensor for float conversion, got shape={tuple(value.shape)}")
        return float(value.detach().cpu().item())
    return float(value)


def _coerce_sample_weight_vector(
    value,
    *,
    batch: int,
    device: torch.device,
    dtype: torch.dtype,
    default: float = 1.0,
) -> torch.Tensor:
    if value is None:
        return torch.full((batch,), float(default), device=device, dtype=dtype)
    if not torch.is_tensor(value):
        value = torch.as_tensor(value, device=device, dtype=dtype)
    else:
        value = value.to(device=device, dtype=dtype)
    if value.ndim == 0:
        value = value.reshape(1).expand(batch)
    else:
        value = value.reshape(-1)
        if int(value.numel()) == 1 and batch > 1:
            value = value.expand(batch)
    if int(value.numel()) != int(batch):
        raise ValueError(f"Expected sample-weight vector with B={batch}, got shape={tuple(value.shape)}")
    return value


def _coerce_bcthw(x: torch.Tensor | None, *, name: str, expected_batch: int | None = None) -> torch.Tensor | None:
    if x is None:
        return None
    if not torch.is_tensor(x):
        raise TypeError(f"{name} must be torch.Tensor, got {type(x)}")
    if x.ndim == 4:  # (C,T,H,W)
        x = x.unsqueeze(0)  # (1,C,T,H,W)
    elif x.ndim != 5:
        raise ValueError(f"{name} must be (C,T,H,W) or (B,C,T,H,W), got shape={tuple(x.shape)}")
    if expected_batch is not None and int(x.shape[0]) == 1 and int(expected_batch) > 1:
        x = x.expand(int(expected_batch), -1, -1, -1, -1)
    if expected_batch is not None and int(x.shape[0]) != int(expected_batch):
        raise ValueError(f"{name} batch mismatch: expected B={expected_batch}, got shape={tuple(x.shape)}")
    return x


def _coerce_mask_b1thw(mask: torch.Tensor | None, *, batch: int, t: int, h: int, w: int) -> torch.Tensor:
    if mask is None:
        return torch.ones((batch, 1, t, h, w), dtype=torch.bool)
    if not torch.is_tensor(mask):
        raise TypeError(f"track valid mask must be torch.Tensor, got {type(mask)}")

    # Accepted:
    # - (T,H,W)
    # - (1,T,H,W)
    # - (B,T,H,W)
    # - (B,1,T,H,W)
    # - (1,1,T,H,W)
    if mask.ndim == 3:
        mask = mask.unsqueeze(0).unsqueeze(0)
    elif mask.ndim == 4:
        if int(mask.shape[0]) == batch:
            mask = mask.unsqueeze(1)  # (B,1,T,H,W)
        else:
            mask = mask.unsqueeze(0)  # (1,1,T,H,W) for (1,T,H,W)
    elif mask.ndim == 5:
        pass
    else:
        raise ValueError(f"Invalid valid-mask shape: {tuple(mask.shape)}")

    if int(mask.shape[1]) != 1:
        raise ValueError(f"Expected valid-mask channel dim=1, got shape={tuple(mask.shape)}")
    if int(mask.shape[0]) == 1 and batch > 1:
        mask = mask.expand(batch, -1, -1, -1, -1)
    if tuple(mask.shape[2:]) != (t, h, w):
        raise ValueError(
            f"Valid-mask spatial/temporal mismatch: expected {(t, h, w)}, got {tuple(mask.shape[2:])}"
        )
    if int(mask.shape[0]) != batch:
        raise ValueError(f"Valid-mask batch mismatch: expected B={batch}, got shape={tuple(mask.shape)}")
    return mask.to(dtype=torch.bool)


def _motion_target_slice(*, v2v_concat_mode: str, input_latents: torch.Tensor, num_domains: int):
    if v2v_concat_mode in {"none", "rgb_only"}:
        return (slice(None), slice(None), slice(None), slice(None), slice(None))
    if v2v_concat_mode == "channel":
        return (slice(None), slice(None), slice(None), slice(None), slice(None))
    if v2v_concat_mode == "frame":
        split = input_latents.shape[2] // num_domains
        if num_domains == 3:
            return (slice(None), slice(None), slice(split, 2 * split), slice(None), slice(None))
        return (slice(None), slice(None), slice(split, None), slice(None), slice(None))
    if v2v_concat_mode == "width":
        split = input_latents.shape[4] // num_domains
        if num_domains == 3:
            return (slice(None), slice(None), slice(None), slice(None), slice(split, 2 * split))
        return (slice(None), slice(None), slice(None), slice(None), slice(split, None))
    raise ValueError(f"Unsupported v2v_concat_mode={v2v_concat_mode!r}")


def _denormalize_pred_motion_to_scaled(
    pred_norm_bcthw: torch.Tensor,
    stats_source_bcthw: torch.Tensor,
    stats_valid_b1thw: torch.Tensor,
    *,
    track_xyz_normalization: str,
    track_xyz_quantile_low: float,
    track_xyz_quantile_high: float,
    zero_center: bool,
    residual_linear_normalization: bool,
    residual_asinh_normalization: bool,
    residual_asinh_tau: float,
    residual_asinh_range: float,
    residual_log_scale_factor: float,
) -> torch.Tensor:
    """
    Invert track normalization to recover predictions in /common_scale 3D space.
    """
    mode = str(track_xyz_normalization or "minmax")
    b, c, t, h, w = pred_norm_bcthw.shape
    if c != 3:
        raise ValueError(f"Explicit motion loss expects decoded C=3 track tensor, got shape={tuple(pred_norm_bcthw.shape)}")

    if bool(residual_linear_normalization):
        if bool(residual_asinh_normalization):
            raise ValueError("residual_linear_normalization and residual_asinh_normalization are mutually exclusive")
        k = float(residual_log_scale_factor)
        if not (k > 0.0):
            k = 1.0
        return pred_norm_bcthw.float() / k

    if bool(residual_asinh_normalization):
        return denormalize_residual_asinh_fixed_range(
            pred_norm_bcthw,
            tau=float(residual_asinh_tau),
            residual_range=float(residual_asinh_range),
        )

    if mode == "minmax":
        pred_scaled = torch.zeros_like(pred_norm_bcthw, dtype=torch.float32)
        for bi in range(b):
            valid_thw = stats_valid_b1thw[bi, 0]
            for ch in range(c):
                vals = stats_source_bcthw[bi, ch][valid_thw]
                if vals.numel() == 0:
                    lo = torch.tensor(0.0, device=pred_norm_bcthw.device, dtype=torch.float32)
                    hi = torch.tensor(1.0, device=pred_norm_bcthw.device, dtype=torch.float32)
                else:
                    lo = vals.min().float()
                    hi = vals.max().float()
                if (hi - lo).abs() < 1e-6:
                    hi = lo + 1e-6
                if bool(zero_center):
                    scale = torch.maximum(lo.abs(), hi.abs()).clamp_min(1e-6)
                    pred_scaled[bi, ch] = pred_norm_bcthw[bi, ch].float() * scale
                else:
                    pred_scaled[bi, ch] = ((pred_norm_bcthw[bi, ch].float() + 1.0) * 0.5) * (hi - lo) + lo
        return pred_scaled

    if mode in ("signed_log_p2_p98", "signed_log_p0_p100"):
        pred_scaled = torch.zeros_like(pred_norm_bcthw, dtype=torch.float32)
        q_low = 0.0 if mode == "signed_log_p0_p100" else float(track_xyz_quantile_low)
        q_high = 1.0 if mode == "signed_log_p0_p100" else float(track_xyz_quantile_high)
        for bi in range(b):
            if bool(zero_center):
                ql = torch.tensor([-1.0, -1.0, -1.0], device=pred_norm_bcthw.device, dtype=torch.float32)
                qh = torch.tensor([1.0, 1.0, 1.0], device=pred_norm_bcthw.device, dtype=torch.float32)
            else:
                stats_thwc = stats_source_bcthw[bi].permute(1, 2, 3, 0).contiguous().float()
                valid_thw = stats_valid_b1thw[bi, 0]
                ql, qh = compute_signed_log_quantiles(
                    stats_thwc,
                    valid_thw,
                    q_low=q_low,
                    q_high=q_high,
                )
                ql = ql.to(device=pred_norm_bcthw.device, dtype=torch.float32)
                qh = qh.to(device=pred_norm_bcthw.device, dtype=torch.float32)

            params = {
                "ql": ql.detach().cpu().tolist(),
                "qh": qh.detach().cpu().tolist(),
                "q_low": q_low,
                "q_high": q_high,
                "zero_center": bool(zero_center),
                "post_scale": float(residual_log_scale_factor) if bool(zero_center) else 1.0,
            }
            pred_thwc = pred_norm_bcthw[bi].permute(1, 2, 3, 0).contiguous().float()
            pred_scaled_thwc = denormalize_track_signed_log(pred_thwc, params)
            pred_scaled[bi] = pred_scaled_thwc.permute(3, 0, 1, 2).contiguous()
        return pred_scaled

    raise ValueError(f"Unsupported track_xyz_normalization={mode!r} for explicit motion loss")


def _masked_abs_stats(x: torch.Tensor, valid_bc: torch.Tensor) -> dict[str, torch.Tensor]:
    vals = x.detach().abs()[valid_bc]
    if vals.numel() == 0:
        z = torch.tensor(0.0, device=x.device, dtype=torch.float32)
        return {"mean": z, "p95": z, "p99": z}
    vals = vals.float()
    return {
        "mean": vals.mean(),
        "p95": torch.quantile(vals, 0.95),
        "p99": torch.quantile(vals, 0.99),
    }


def _common_scale_b1111(value, *, batch: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
    if value is None:
        return None
    if not torch.is_tensor(value):
        value = torch.as_tensor(value, device=device, dtype=dtype)
    else:
        value = value.to(device=device, dtype=dtype)
    if value.ndim == 0:
        value = value.reshape(1).expand(batch)
    else:
        value = value.reshape(-1)
        if int(value.numel()) == 1 and batch > 1:
            value = value.expand(batch)
    if int(value.numel()) != int(batch):
        return None
    return value.reshape(batch, 1, 1, 1, 1)


def _signed_log1p(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.log1p(torch.abs(x))


def _signed_expm1(x: torch.Tensor) -> torch.Tensor:
    return torch.sign(x) * torch.expm1(torch.abs(x))


def _sample_weighted_mean(
    values_b: torch.Tensor,
    denom_b: torch.Tensor,
    inputs: dict,
    *,
    key: str = "loss_weight",
) -> tuple[torch.Tensor, torch.Tensor]:
    """TrackCraft3r-style per-sample weighted reduction.

    `values_b` is already the mean loss for each sample; `denom_b` is the
    corresponding valid element count. The default sample weight is 1, so old
    loaders and latent-diffusion runs remain unchanged.
    """
    b = int(values_b.shape[0])
    weights = _coerce_sample_weight_vector(
        inputs.get(key),
        batch=b,
        device=values_b.device,
        dtype=values_b.dtype,
        default=1.0,
    ).clamp_min(0.0)
    weighted_denom = (weights * denom_b.to(dtype=values_b.dtype)).clamp_min(0.0)
    total = weighted_denom.sum().clamp_min(1e-6)
    return (values_b * weighted_denom).sum() / total, weights


def _dense_sample_indices(inputs: dict, *, batch: int, device: torch.device) -> torch.Tensor:
    """Dense clips get LPIPS; sparse curated-track clips skip it.

    If the dataloader does not provide `is_dense`, keep backward compatibility by
    treating every sample as dense.
    """
    raw = inputs.get("is_dense", None)
    if raw is None:
        return torch.arange(batch, device=device, dtype=torch.long)
    if not torch.is_tensor(raw):
        raw = torch.as_tensor(raw, device=device, dtype=torch.float32)
    else:
        raw = raw.to(device=device, dtype=torch.float32)
    raw = raw.reshape(-1)
    if int(raw.numel()) == 1 and batch > 1:
        raw = raw.expand(batch)
    if int(raw.numel()) != int(batch):
        raise ValueError(f"Expected is_dense vector with B={batch}, got shape={tuple(raw.shape)}")
    return (raw > 0.5).nonzero(as_tuple=False).flatten().to(dtype=torch.long)


def _masked_epe_apd_stats(
    pred_scaled: torch.Tensor,
    gt_track_scaled: torch.Tensor,
    gt_valid: torch.Tensor,
    inputs: dict,
) -> dict[str, torch.Tensor]:
    diff = pred_scaled.detach().float() - gt_track_scaled.detach().float()
    dist_scaled = torch.linalg.norm(diff, dim=1, keepdim=True)
    vals_scaled = dist_scaled[gt_valid]
    if vals_scaled.numel() == 0:
        z = torch.tensor(0.0, device=pred_scaled.device, dtype=torch.float32)
        return {
            "motion_epe_scaled_metric": z,
            "motion_apd_scaled_0p02": z,
            "motion_apd_scaled_0p05": z,
            "motion_apd_scaled_0p10": z,
            "motion_apd_scaled_0p20": z,
            "motion_apd_scaled_mean": z,
        }

    vals_scaled = vals_scaled.float()
    stats = {
        "motion_epe_scaled_metric": vals_scaled.mean(),
        "motion_apd_scaled_0p02": (vals_scaled < 0.02).float().mean(),
        "motion_apd_scaled_0p05": (vals_scaled < 0.05).float().mean(),
        "motion_apd_scaled_0p10": (vals_scaled < 0.10).float().mean(),
        "motion_apd_scaled_0p20": (vals_scaled < 0.20).float().mean(),
    }
    stats["motion_apd_scaled_mean"] = torch.stack([
        stats["motion_apd_scaled_0p02"],
        stats["motion_apd_scaled_0p05"],
        stats["motion_apd_scaled_0p10"],
        stats["motion_apd_scaled_0p20"],
    ]).mean()

    common_scale = _common_scale_b1111(
        inputs.get("common_scale"),
        batch=int(pred_scaled.shape[0]),
        device=pred_scaled.device,
        dtype=pred_scaled.dtype,
    )
    if common_scale is not None:
        vals_metric = (dist_scaled * common_scale)[gt_valid].float()
        stats.update({
            "motion_epe_metric": vals_metric.mean(),
            "motion_apd_metric_0p10": (vals_metric < 0.10).float().mean(),
            "motion_apd_metric_0p30": (vals_metric < 0.30).float().mean(),
            "motion_apd_metric_0p50": (vals_metric < 0.50).float().mean(),
            "motion_apd_metric_1p00": (vals_metric < 1.00).float().mean(),
        })
        stats["motion_apd_metric_mean"] = torch.stack([
            stats["motion_apd_metric_0p10"],
            stats["motion_apd_metric_0p30"],
            stats["motion_apd_metric_0p50"],
            stats["motion_apd_metric_1p00"],
        ]).mean()

    return stats


def _query_indices(inputs: dict, *, batch: int, t: int) -> list[int]:
    raw = inputs.get("track_query_idx", 0)
    if torch.is_tensor(raw):
        flat = raw.detach().to(device="cpu").reshape(-1).tolist()
        if len(flat) == 1:
            flat = flat * batch
        return [max(0, min(t - 1, int(x))) for x in flat[:batch]]
    return [max(0, min(t - 1, int(raw)))] * batch


def _signed_log_ratio_target_and_decode_context(
    *,
    gt_track_scaled: torch.Tensor,
    gt_valid: torch.Tensor,
    inputs: dict,
    k: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build TrackCraft3r signed_log_ratio target in /common_scale space.

    Target:
        (L(P_t / s) - L(P_q / s)) * K

    where s is the median distance-to-origin over z-inlier absolute pointmaps
    and P_q is the query-frame pointmap. No centering is applied.
    """
    xyz_video_cond = _coerce_bcthw(
        inputs.get("xyz_video_cond"),
        name="xyz_video_cond",
        expected_batch=gt_track_scaled.shape[0],
    )
    if xyz_video_cond is None:
        raise ValueError(
            "explicit_motion_loss_space='signed_log_ratio' requires xyz_video_cond "
            "(enable --use_xyz_video_condition)."
        )
    xyz_video_cond = xyz_video_cond.float().to(device=gt_track_scaled.device)

    b, c, t, h, w = gt_track_scaled.shape
    if tuple(xyz_video_cond.shape) != (b, 3, t, h, w):
        raise ValueError(
            "signed_log_ratio requires xyz_video_cond to match prediction shape "
            f"(B,3,T,H,W)={(b, 3, t, h, w)}, got {tuple(xyz_video_cond.shape)}"
        )
    xyz_valid = _coerce_mask_b1thw(
        inputs.get("xyz_video_valid_mask"),
        batch=b,
        t=t,
        h=h,
        w=w,
    ).to(device=gt_track_scaled.device)
    qidx = _query_indices(inputs, batch=b, t=t)
    q_low = float(_as_float(inputs.get("track_xyz_quantile_low"), 0.02))
    q_high = float(_as_float(inputs.get("track_xyz_quantile_high"), 0.98))

    scales = []
    xyz_query = torch.empty_like(xyz_video_cond)
    query_valid = torch.empty_like(xyz_valid)
    with torch.no_grad():
        for bi, qi in enumerate(qidx):
            pts = xyz_video_cond[bi].permute(1, 2, 3, 0).reshape(-1, 3).float()
            valid = xyz_valid[bi, 0].reshape(-1).bool() & torch.isfinite(pts).all(dim=-1)
            pts = pts[valid]
            if pts.numel() > 0:
                z = pts[:, 2]
                lo = torch.quantile(z, q_low)
                hi = torch.quantile(z, q_high)
                pts_in = pts[(z >= lo) & (z <= hi)]
            else:
                pts_in = pts
            if pts_in.numel() == 0:
                scale = torch.tensor(1.0, device=gt_track_scaled.device, dtype=torch.float32)
            else:
                scale = torch.linalg.norm(pts_in, dim=-1).float().median().clamp_min(1e-6)
            scales.append(scale)
            xyz_query[bi] = xyz_video_cond[bi, :, qi:qi + 1].expand(-1, t, -1, -1)
            query_valid[bi] = xyz_valid[bi, :, qi:qi + 1].expand(-1, t, -1, -1)

    scale_b1111 = torch.stack(scales).reshape(b, 1, 1, 1, 1).to(
        device=gt_track_scaled.device,
        dtype=gt_track_scaled.dtype,
    )
    full_valid = gt_valid & query_valid
    gt_abs_scaled = xyz_query + gt_track_scaled
    gt_abs_norm = gt_abs_scaled / scale_b1111.clamp_min(1e-6)
    query_norm = xyz_query / scale_b1111.clamp_min(1e-6)
    query_log = _signed_log1p(query_norm)
    gt_log = _signed_log1p(gt_abs_norm)
    target = (gt_log - query_log) * float(k)
    # Historical clean-GT anchors define the query frame and therefore use an
    # exact zero target.  A deliberately perturbed/deployment-style anchor is
    # different: P_query - A_query is the correction signal the model must
    # learn, so zeroing it would destroy the matched-anchor experiment.
    query_target_zero = _as_bool(inputs.get("signed_log_ratio_query_target_zero"), True)
    if query_target_zero:
        for bi, qi in enumerate(qidx):
            target[bi, :, int(qi)] = 0.0
    return target, full_valid, xyz_query, query_log, scale_b1111


def _condition_query_radius_scale(
    xyz_video_cond_bcthw: torch.Tensor,
    xyz_valid_b1thw: torch.Tensor,
    inputs: dict,
    *,
    multiplier: float,
    quantile: float,
    min_scale: float,
    max_scale: float,
) -> torch.Tensor:
    b, c, t, _, _ = xyz_video_cond_bcthw.shape
    if c != 3:
        raise ValueError(f"xyz_video_cond must have C=3 for condition-scale loss, got {tuple(xyz_video_cond_bcthw.shape)}")
    qidx = _query_indices(inputs, batch=b, t=t)
    scales = []
    with torch.no_grad():
        for bi, qi in enumerate(qidx):
            pts_chw = xyz_video_cond_bcthw[bi, :, qi].float()
            valid_hw = xyz_valid_b1thw[bi, 0, qi].bool()
            pts = pts_chw.permute(1, 2, 0).reshape(-1, 3)
            pts = pts[valid_hw.reshape(-1)]
            if pts.numel() == 0:
                scale = torch.tensor(float(min_scale), device=xyz_video_cond_bcthw.device, dtype=torch.float32)
            else:
                center = pts.median(dim=0).values
                radius = torch.linalg.norm(pts - center, dim=-1)
                raw = torch.quantile(radius, float(quantile)).float() * float(multiplier)
                scale = raw.clamp(min=float(min_scale), max=float(max_scale))
            scales.append(scale)
    return torch.stack(scales).reshape(b, 1, 1, 1, 1).to(device=xyz_video_cond_bcthw.device, dtype=torch.float32)


def _direct_residual_target_scale(
    xyz_video_cond_bcthw: torch.Tensor | None,
    xyz_valid_b1thw: torch.Tensor | None,
    inputs: dict,
    *,
    mode: str,
    batch: int,
    t: int,
) -> torch.Tensor:
    """Compute an invertible residual target scale in /common_scale units."""
    mode = str(mode or "none").strip().lower()
    if mode == "metric_constant":
        common_scale = _common_scale_b1111(
            inputs.get("common_scale"),
            batch=batch,
            device=xyz_video_cond_bcthw.device if xyz_video_cond_bcthw is not None else torch.device("cpu"),
            dtype=torch.float32,
        )
        if common_scale is None:
            raise ValueError("explicit_motion_loss_target_scale_mode='metric_constant' requires common_scale")
        metric_scale_m = _as_float(inputs.get("explicit_motion_loss_target_metric_scale_m"), 0.1)
        if not (metric_scale_m > 0.0):
            raise ValueError(f"explicit_motion_loss_target_metric_scale_m must be > 0, got {metric_scale_m}")
        return (float(metric_scale_m) / common_scale.float().clamp_min(1e-6)).to(dtype=torch.float32)
    if mode in {"", "none", "identity"}:
        return torch.ones((batch, 1, 1, 1, 1), device=xyz_video_cond_bcthw.device if xyz_video_cond_bcthw is not None else None)
    if xyz_video_cond_bcthw is None:
        raise ValueError(f"explicit_motion_loss_target_scale_mode={mode!r} requires xyz_video_cond")
    if xyz_valid_b1thw is None:
        raise ValueError(f"explicit_motion_loss_target_scale_mode={mode!r} requires xyz_video_valid_mask")
    if int(xyz_video_cond_bcthw.shape[1]) != 3:
        raise ValueError(f"xyz_video_cond must have C=3 for residual target scale, got {tuple(xyz_video_cond_bcthw.shape)}")

    qidx = _query_indices(inputs, batch=batch, t=t)
    scales = []
    with torch.no_grad():
        for bi, qi in enumerate(qidx):
            if mode.startswith("query_"):
                pts_chw = xyz_video_cond_bcthw[bi, :, qi].float()
                valid_hw = xyz_valid_b1thw[bi, 0, qi].bool()
                pts = pts_chw.permute(1, 2, 0)[valid_hw]
            elif mode.startswith("seq_"):
                pts = xyz_video_cond_bcthw[bi].permute(1, 2, 3, 0).reshape(-1, 3).float()
                valid = xyz_valid_b1thw[bi, 0].reshape(-1).bool()
                pts = pts[valid]
            else:
                raise ValueError(
                    f"Unsupported explicit_motion_loss_target_scale_mode={mode!r}; "
                    "expected none, metric_constant, query_center_mean, query_center_p60, "
                    "seq_center_mean, seq_zinlier_mean, or seq_zinlier_max."
                )
            pts = pts[torch.isfinite(pts).all(dim=-1)]
            if pts.numel() == 0:
                scales.append(torch.tensor(1.0, device=xyz_video_cond_bcthw.device, dtype=torch.float32))
                continue
            if mode.startswith("seq_zinlier") and int(pts.shape[0]) > 4:
                z = pts[:, 2]
                lo = torch.quantile(z.float(), 0.02)
                hi = torch.quantile(z.float(), 0.98)
                keep = (z >= lo) & (z <= hi)
                if bool(keep.any()):
                    pts = pts[keep]
            center = pts.mean(dim=0)
            dist = torch.linalg.norm(pts - center[None], dim=-1)
            if mode.endswith("_mean"):
                scale = dist.mean()
            elif mode.endswith("_p60"):
                scale = torch.quantile(dist.float(), 0.60)
            elif mode.endswith("_max"):
                scale = dist.max()
            else:
                raise ValueError(f"Unsupported explicit_motion_loss_target_scale_mode={mode!r}")
            scales.append(scale.float().clamp_min(1e-6))
    return torch.stack(scales).reshape(batch, 1, 1, 1, 1).to(device=xyz_video_cond_bcthw.device, dtype=torch.float32)


def _compute_condition_scaled_normalized_delta_loss(
    pred_motion_norm: torch.Tensor,
    gt_track_scaled: torch.Tensor,
    gt_valid: torch.Tensor,
    inputs: dict,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    xyz_video_cond = _coerce_bcthw(
        inputs.get("xyz_video_cond"),
        name="xyz_video_cond",
        expected_batch=pred_motion_norm.shape[0],
    )
    if xyz_video_cond is None:
        raise ValueError(
            "explicit_motion_loss_space='normalized_delta' requires xyz_video_cond "
            "(enable --use_xyz_video_condition and keep it in the dataloader sample)."
        )
    xyz_video_cond = xyz_video_cond.float().to(device=pred_motion_norm.device)
    b, _, t, h, w = pred_motion_norm.shape
    xyz_valid = _coerce_mask_b1thw(
        inputs.get("xyz_video_valid_mask"),
        batch=b,
        t=t,
        h=h,
        w=w,
    ).to(device=pred_motion_norm.device)

    mode = str(inputs.get("explicit_motion_loss_condition_scale_mode", "xyz_query_radius") or "xyz_query_radius")
    quantile = _as_float(inputs.get("explicit_motion_loss_condition_scale_quantile"), 0.95)
    multiplier = _as_float(inputs.get("explicit_motion_loss_condition_scale_multiplier"), 0.01)
    min_scale = _as_float(inputs.get("explicit_motion_loss_condition_scale_min"), 1e-4)
    max_scale = _as_float(inputs.get("explicit_motion_loss_condition_scale_max"), 1.0)
    if mode == "xyz_query_radius":
        scale = _condition_query_radius_scale(
            xyz_video_cond,
            xyz_valid,
            inputs,
            multiplier=multiplier,
            quantile=quantile,
            min_scale=min_scale,
            max_scale=max_scale,
        )
    elif mode in {"seq_zinlier_max", "trackcrafter_seq_zinlier_max"}:
        scales = []
        for bi in range(b):
            pts = xyz_video_cond[bi].permute(1, 2, 3, 0).reshape(-1, 3).float()
            valid = xyz_valid[bi, 0].reshape(-1).bool()
            pts = pts[valid]
            pts = pts[torch.isfinite(pts).all(dim=-1)]
            if pts.numel() == 0:
                scales.append(torch.tensor(1.0, device=pred_motion_norm.device, dtype=torch.float32))
                continue
            if int(pts.shape[0]) > 4:
                z = pts[:, 2]
                lo = torch.quantile(z.float(), 0.02)
                hi = torch.quantile(z.float(), 0.98)
                keep = (z >= lo) & (z <= hi)
                if bool(keep.any()):
                    pts = pts[keep]
            center = pts.mean(dim=0)
            dist = torch.linalg.norm(pts - center[None], dim=-1)
            scene_scale = dist.max() if dist.numel() else torch.tensor(1.0, device=pred_motion_norm.device)
            scales.append((scene_scale.float() * float(multiplier)).clamp(min=float(min_scale), max=float(max_scale)))
        scale = torch.stack(scales).reshape(b, 1, 1, 1, 1).to(device=pred_motion_norm.device, dtype=torch.float32)
    elif mode == "constant":
        scale = torch.full((b, 1, 1, 1, 1), float(multiplier), device=pred_motion_norm.device, dtype=torch.float32)
        scale = scale.clamp(min=float(min_scale), max=float(max_scale))
    else:
        raise ValueError(
            f"Unsupported explicit_motion_loss_condition_scale_mode={mode!r}. "
            "Expected 'xyz_query_radius', 'seq_zinlier_max', or 'constant'."
        )

    target_norm = gt_track_scaled.float() / scale
    clip_target = _as_bool(inputs.get("explicit_motion_loss_normalized_delta_clip_target"), True)
    target_for_loss = target_norm.clamp(-1.0, 1.0) if clip_target else target_norm

    valid_bc = gt_valid.expand(-1, pred_motion_norm.shape[1], -1, -1, -1)
    norm_sq_err = (pred_motion_norm.float() - target_for_loss).pow(2)
    motion_weight, motion_weight_stats = _build_explicit_motion_loss_weight(
        inputs=inputs,
        gt_track_scaled=gt_track_scaled,
        gt_valid=gt_valid,
        channels=pred_motion_norm.shape[1],
    )
    if motion_weight is not None:
        norm_sq_err = norm_sq_err * motion_weight.to(device=norm_sq_err.device, dtype=norm_sq_err.dtype)
    norm_sq_err = torch.where(valid_bc, norm_sq_err, torch.zeros_like(norm_sq_err))
    denom = valid_bc.sum().clamp_min(1).to(dtype=norm_sq_err.dtype)
    normalized_delta_loss = norm_sq_err.sum() / denom

    # Common validation/reporting metric: residual-space MSE in /common_scale
    # units. This makes validation comparable to direct/scaled loss spaces and
    # to the overfit residual-motion eval, while leaving the training objective
    # in normalized_delta space unless explicitly overridden for validation.
    pred_scaled_for_metric = pred_motion_norm.float() * scale
    scaled_sq_err = (pred_scaled_for_metric - gt_track_scaled.float()).pow(2)
    if motion_weight is not None:
        scaled_sq_err = scaled_sq_err * motion_weight.to(device=scaled_sq_err.device, dtype=scaled_sq_err.dtype)
    scaled_sq_err = torch.where(valid_bc, scaled_sq_err, torch.zeros_like(scaled_sq_err))
    scaled_metric_loss = scaled_sq_err.sum() / denom

    target_stats = _masked_abs_stats(target_norm, valid_bc)
    pred_stats = _masked_abs_stats(pred_motion_norm, valid_bc)
    pred_scaled_stats = _masked_abs_stats(pred_scaled_for_metric, valid_bc)
    if valid_bc.any():
        clip_frac = (target_norm.detach().abs() > 1.0)[valid_bc].float().mean()
    else:
        clip_frac = torch.tensor(0.0, device=pred_motion_norm.device)
    stats = {
        "motion_condition_scale_mean": scale.detach().float().mean(),
        "motion_condition_scale_min": scale.detach().float().min(),
        "motion_condition_scale_max": scale.detach().float().max(),
        "motion_target_norm_abs_mean": target_stats["mean"],
        "motion_target_norm_abs_p95": target_stats["p95"],
        "motion_target_norm_abs_p99": target_stats["p99"],
        "motion_pred_norm_abs_mean": pred_stats["mean"],
        "motion_pred_norm_abs_p95": pred_stats["p95"],
        "motion_pred_norm_abs_p99": pred_stats["p99"],
        "motion_pred_scaled_abs_mean": pred_scaled_stats["mean"],
        "motion_pred_scaled_abs_p95": pred_scaled_stats["p95"],
        "motion_pred_scaled_abs_p99": pred_scaled_stats["p99"],
        "motion_l2_scaled_metric": scaled_metric_loss.detach(),
        "motion_l2_normalized_delta": normalized_delta_loss.detach(),
        "motion_target_norm_clip_frac": clip_frac.detach(),
        **_masked_epe_apd_stats(pred_scaled_for_metric, gt_track_scaled, gt_valid, inputs),
    }
    stats.update(motion_weight_stats)
    if _as_bool(inputs.get("explicit_motion_loss_force_scaled_metric"), False):
        return scaled_metric_loss, stats
    return normalized_delta_loss, stats


def _compute_relative_full_track_loss(
    *,
    pred_motion_norm: torch.Tensor,
    gt_track_scaled: torch.Tensor,
    gt_valid: torch.Tensor,
    inputs: dict,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """4RC/Track3R-style relative-track objective without confidence.

    The decoder still predicts a residual in /common_scale coordinates. For the
    loss, add the residual back to the query-frame pointmap and compare the
    reconstructed full track:

        pred_full[t] = xyz_query + pred_residual[t]
        gt_full[t]   = xyz_query + gt_residual[t]

    This matches the key 4RC relative-track design choice: optimize full
    scene-normalized geometry instead of a standalone bare-residual target.
    """

    xyz_video_cond = _coerce_bcthw(
        inputs.get("xyz_video_cond"),
        name="xyz_video_cond",
        expected_batch=pred_motion_norm.shape[0],
    )
    if xyz_video_cond is None:
        raise ValueError(
            "explicit_motion_loss_space='relative_full_track' requires xyz_video_cond "
            "(enable --use_xyz_video_condition and keep it in the dataloader sample)."
        )
    xyz_video_cond = xyz_video_cond.float().to(device=pred_motion_norm.device)

    b, c, t, h, w = pred_motion_norm.shape
    if c != 3:
        raise ValueError(f"relative_full_track expects C=3 residual predictions, got shape={tuple(pred_motion_norm.shape)}")
    if tuple(xyz_video_cond.shape) != (b, 3, t, h, w):
        raise ValueError(
            "relative_full_track requires xyz_video_cond to match prediction shape "
            f"(B,3,T,H,W)={(b, 3, t, h, w)}, got {tuple(xyz_video_cond.shape)}"
        )

    xyz_valid = _coerce_mask_b1thw(
        inputs.get("xyz_video_valid_mask"),
        batch=b,
        t=t,
        h=h,
        w=w,
    ).to(device=pred_motion_norm.device)
    qidx = _query_indices(inputs, batch=b, t=t)
    xyz_query = torch.empty_like(xyz_video_cond)
    query_valid = torch.empty_like(xyz_valid)
    for bi, qi in enumerate(qidx):
        xyz_query[bi] = xyz_video_cond[bi, :, qi:qi + 1].expand(-1, t, -1, -1)
        query_valid[bi] = xyz_valid[bi, :, qi:qi + 1].expand(-1, t, -1, -1)

    full_valid = gt_valid & query_valid
    pred_residual_scaled = pred_motion_norm.float()
    gt_residual_scaled = gt_track_scaled.float()
    pred_full_scaled = xyz_query + pred_residual_scaled
    gt_full_scaled = xyz_query + gt_residual_scaled

    motion_weight, motion_weight_stats = _build_explicit_motion_loss_weight(
        inputs=inputs,
        gt_track_scaled=gt_residual_scaled,
        gt_valid=full_valid,
        channels=3,
    )
    valid_bc = full_valid.expand(-1, 3, -1, -1, -1)
    sq_err_full = (pred_full_scaled - gt_full_scaled).pow(2)
    l21_full_map = torch.linalg.norm(pred_full_scaled - gt_full_scaled, dim=1, keepdim=True)
    if motion_weight is not None:
        channel_weight = motion_weight.to(device=sq_err_full.device, dtype=sq_err_full.dtype)
        point_weight = motion_weight[:, :1].to(device=l21_full_map.device, dtype=l21_full_map.dtype)
        sq_err_full = sq_err_full * channel_weight
        l21_full_map = l21_full_map * point_weight

    sq_err_full = torch.where(valid_bc, sq_err_full, torch.zeros_like(sq_err_full))
    l21_full_map = torch.where(full_valid, l21_full_map, torch.zeros_like(l21_full_map))
    denom_channels = valid_bc.sum().clamp_min(1).to(dtype=sq_err_full.dtype)
    denom_points = full_valid.sum().clamp_min(1).to(dtype=l21_full_map.dtype)

    mse_full_loss = sq_err_full.sum() / denom_channels
    l21_full_loss = l21_full_map.sum() / denom_points
    loss_type = str(inputs.get("explicit_motion_loss_type", "l21") or "l21").strip().lower()
    if loss_type not in {"mse", "l21"}:
        raise ValueError(f"Unsupported explicit_motion_loss_type={loss_type!r}. Expected 'mse' or 'l21'.")
    selected_loss = l21_full_loss if loss_type == "l21" else mse_full_loss

    pred_stats = _masked_abs_stats(pred_residual_scaled, valid_bc)
    residual_l21_map = torch.linalg.norm(pred_residual_scaled - gt_residual_scaled, dim=1, keepdim=True)
    residual_l21 = torch.where(full_valid, residual_l21_map, torch.zeros_like(residual_l21_map)).sum() / denom_points
    return selected_loss, {
        "motion_pred_abs_mean": pred_stats["mean"],
        "motion_pred_abs_p95": pred_stats["p95"],
        "motion_pred_abs_p99": pred_stats["p99"],
        "motion_l2_scaled_metric": mse_full_loss.detach(),
        "motion_l21_scaled_metric": residual_l21.detach(),
        "motion_l2_full_track_scaled": mse_full_loss.detach(),
        "motion_l21_full_track_scaled": l21_full_loss.detach(),
        "motion_target_gain": torch.tensor(1.0, device=pred_motion_norm.device),
        "motion_target_scale_mean": torch.tensor(1.0, device=pred_motion_norm.device),
        "motion_target_metric_scale_m": torch.tensor(0.0, device=pred_motion_norm.device),
        "motion_loss_type": torch.tensor(1.0 if loss_type == "l21" else 0.0, device=pred_motion_norm.device),
        **_masked_epe_apd_stats(pred_residual_scaled, gt_residual_scaled, full_valid, inputs),
        **motion_weight_stats,
    }


_EXPLICIT_LPIPS_NET = None


def _explicit_lpips_norm_image_loss(
    pred_norm: torch.Tensor,
    gt_norm: torch.Tensor,
    gt_valid: torch.Tensor,
    chunk: int = 16,
) -> torch.Tensor:
    """LPIPS-VGG on the bounded signed-log residual treated as a 3ch [-1,1] image.

    Feature-space gradient that does not vanish at 0: on the flat-zero BG target it
    suppresses texture/speckle, on FG it sharpens structure (TrackCraft3r-proven,
    weight 0.5 with the trainable-decoder recipe). Lazy frozen singleton; chunked
    over frames to bound VGG activation memory at 49f.
    """
    global _EXPLICIT_LPIPS_NET
    if _EXPLICIT_LPIPS_NET is None:
        import lpips
        net = lpips.LPIPS(net="vgg", verbose=False)
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        _EXPLICIT_LPIPS_NET = net
    net = _EXPLICIT_LPIPS_NET.to(pred_norm.device)
    vm = gt_valid.float()  # (B,1,T,H,W)
    b, c, t, h, w = pred_norm.shape
    pi = (pred_norm * vm).clamp(-1.0, 1.0).permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    gi = (gt_norm * vm).clamp(-1.0, 1.0).permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    total = pred_norm.new_zeros(())
    for i in range(0, b * t, max(int(chunk), 1)):
        total = total + net(pi[i:i + chunk].float(), gi[i:i + chunk].float()).flatten().sum()
    return total / float(b * t)


def _compute_signed_log_norm_loss(
    *,
    pred_motion_norm: torch.Tensor,
    gt_track_scaled: torch.Tensor,
    gt_valid: torch.Tensor,
    inputs: dict,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Explicit loss in the old README bounded residual target space.

    This is the explicit-loss equivalent of the diffusion target:

        target = clamp(signed_log1p(residual / common_scale) * K, -1, 1)

    The target is guaranteed to be in [-1, 1]. This loss intentionally does not
    invert signed-log; all returned stats are in the bounded signed-log target
    space. Metric-space EPE is a separate checkpoint evaluation concern.
    """

    mode = str(inputs.get("track_xyz_normalization", "signed_log_p0_p100") or "signed_log_p0_p100")
    zero_center = _as_bool(inputs.get("residual_zero_center_normalization"), False)
    if mode not in {"signed_log_p0_p100", "signed_log_p2_p98"} or not zero_center:
        raise ValueError(
            "explicit_motion_loss_space='signed_log_norm' requires signed_log_* "
            "normalization with residual_zero_center_normalization=True."
        )

    k = _as_float(inputs.get("residual_log_scale_factor"), 1.0)
    gt_norm = torch.sign(gt_track_scaled.float()) * torch.log1p(torch.abs(gt_track_scaled.float()))
    gt_norm = (gt_norm * float(k)).clamp(-1.0, 1.0)

    valid_bc = gt_valid.expand(-1, pred_motion_norm.shape[1], -1, -1, -1)
    gt_norm = torch.where(valid_bc, gt_norm, torch.zeros_like(gt_norm))

    sq_err = (pred_motion_norm.float() - gt_norm).pow(2)
    l21_map = torch.linalg.norm(pred_motion_norm.float() - gt_norm, dim=1, keepdim=True)
    # smooth_l1 (coordinate-wise Huber): unlike MSE, its gradient does NOT vanish near 0, so
    # static-BG residual is driven to EXACT zero (clean) instead of MSE-tolerated speckle while
    # FG stays sharp. Matches the TrackCraft3r normalized-space recipe.
    _sl1_beta = _as_float(inputs.get("explicit_motion_smooth_l1_beta"), 0.1)
    sl1_err = torch.nn.functional.smooth_l1_loss(
        pred_motion_norm.float(), gt_norm, reduction="none", beta=float(_sl1_beta))
    motion_weight, motion_weight_stats = _build_explicit_motion_loss_weight(
        inputs=inputs,
        gt_track_scaled=gt_track_scaled,
        gt_valid=gt_valid,
        channels=pred_motion_norm.shape[1],
    )
    if motion_weight is not None:
        sq_err = sq_err * motion_weight.to(device=sq_err.device, dtype=sq_err.dtype)
        sl1_err = sl1_err * motion_weight.to(device=sl1_err.device, dtype=sl1_err.dtype)
        l21_map = l21_map * motion_weight[:, :1].to(device=l21_map.device, dtype=l21_map.dtype)

    sq_err = torch.where(valid_bc, sq_err, torch.zeros_like(sq_err))
    sl1_err = torch.where(valid_bc, sl1_err, torch.zeros_like(sl1_err))
    l21_map = torch.where(gt_valid, l21_map, torch.zeros_like(l21_map))
    denom_channels = valid_bc.sum().clamp_min(1).to(dtype=sq_err.dtype)
    denom_points = gt_valid.sum().clamp_min(1).to(dtype=l21_map.dtype)
    mse_norm_loss = sq_err.sum() / denom_channels
    sl1_norm_loss = sl1_err.sum() / denom_channels
    l21_norm_loss = l21_map.sum() / denom_points

    loss_type = str(inputs.get("explicit_motion_loss_type", "l21") or "l21").strip().lower()
    if loss_type not in {"mse", "l21", "smooth_l1"}:
        raise ValueError(
            f"Unsupported explicit_motion_loss_type={loss_type!r}. Expected 'mse', 'l21', or 'smooth_l1'.")
    selected_loss = {"l21": l21_norm_loss, "mse": mse_norm_loss, "smooth_l1": sl1_norm_loss}[loss_type]

    # Optional LPIPS-VGG term on the same bounded residual image (TrackCraft3r recipe).
    lpips_w = _as_float(inputs.get("explicit_motion_lpips_weight"), 0.0)
    lpips_loss = pred_motion_norm.new_zeros(())
    if lpips_w > 0:
        lpips_loss = _explicit_lpips_norm_image_loss(pred_motion_norm.float(), gt_norm, gt_valid)
        selected_loss = selected_loss + float(lpips_w) * lpips_loss

    target_stats = _masked_abs_stats(gt_norm, valid_bc)
    pred_stats = _masked_abs_stats(pred_motion_norm.float(), valid_bc)
    norm_epe_map = torch.linalg.norm(pred_motion_norm.float() - gt_norm, dim=1, keepdim=True)
    norm_epe = torch.where(gt_valid, norm_epe_map, torch.zeros_like(norm_epe_map)).sum() / denom_points
    return selected_loss, {
        "motion_l2_signed_log_norm": mse_norm_loss.detach(),
        "motion_smooth_l1_signed_log_norm": sl1_norm_loss.detach(),
        "motion_lpips_signed_log_norm": lpips_loss.detach(),
        "motion_lpips_weighted_signed_log_norm": (float(lpips_w) * lpips_loss).detach(),
        "motion_l21_signed_log_norm": l21_norm_loss.detach(),
        "motion_epe_signed_log_norm": norm_epe.detach(),
        "motion_target_norm_abs_mean": target_stats["mean"],
        "motion_target_norm_abs_p95": target_stats["p95"],
        "motion_target_norm_abs_p99": target_stats["p99"],
        "motion_pred_norm_abs_mean": pred_stats["mean"],
        "motion_pred_norm_abs_p95": pred_stats["p95"],
        "motion_pred_norm_abs_p99": pred_stats["p99"],
        "motion_target_norm_min": gt_norm.detach()[valid_bc].amin() if bool(valid_bc.any()) else torch.tensor(0.0, device=gt_norm.device),
        "motion_target_norm_max": gt_norm.detach()[valid_bc].amax() if bool(valid_bc.any()) else torch.tensor(0.0, device=gt_norm.device),
        "motion_loss_type": torch.tensor(1.0 if loss_type == "l21" else 0.0, device=pred_motion_norm.device),
        **motion_weight_stats,
    }


def _compute_signed_log_ratio_loss(
    *,
    pred_motion_norm: torch.Tensor,
    gt_track_scaled: torch.Tensor,
    gt_valid: torch.Tensor,
    inputs: dict,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """TrackCraft3r signed_log_ratio explicit loss.

    This is difference-of-logs on absolute pointmaps, not log-of-difference:

        target = (L(P_t / s) - L(P_q / s)) * K

    with no centering and `s = median(||P||)` over z-inlier sequence points.
    The decoder output is supervised directly in this ratio/log space. Metrics
    are decoded back to residual /common_scale space for EPE/APD logging.
    """
    if pred_motion_norm.shape[1] != 3:
        raise ValueError(f"signed_log_ratio expects C=3 predictions, got {tuple(pred_motion_norm.shape)}")

    k = _as_float(inputs.get("residual_log_scale_factor"), 6.0)
    if not (k > 0.0):
        raise ValueError(f"signed_log_ratio requires residual_log_scale_factor K > 0, got {k}")
    gt_ratio, full_valid, xyz_query, query_log, scale_b1111 = _signed_log_ratio_target_and_decode_context(
        gt_track_scaled=gt_track_scaled.float(),
        gt_valid=gt_valid,
        inputs=inputs,
        k=float(k),
    )
    clamp_val = _as_float(inputs.get("explicit_motion_signed_log_clamp"), 0.0)
    if clamp_val > 0:
        gt_ratio = gt_ratio.clamp(-float(clamp_val), float(clamp_val))

    valid_bc = full_valid.expand(-1, pred_motion_norm.shape[1], -1, -1, -1)
    pred = pred_motion_norm.float()
    gt_ratio = torch.where(valid_bc, gt_ratio, torch.zeros_like(gt_ratio))

    sq_err = (pred - gt_ratio).pow(2)
    sl1_err = torch.nn.functional.smooth_l1_loss(
        pred,
        gt_ratio,
        reduction="none",
        beta=float(_as_float(inputs.get("explicit_motion_smooth_l1_beta"), 0.1)),
    )
    l21_map = torch.linalg.norm(pred - gt_ratio, dim=1, keepdim=True)

    motion_weight, motion_weight_stats = _build_explicit_motion_loss_weight(
        inputs=inputs,
        gt_track_scaled=gt_track_scaled,
        gt_valid=full_valid,
        channels=pred_motion_norm.shape[1],
    )
    if motion_weight is not None:
        sq_err = sq_err * motion_weight.to(device=sq_err.device, dtype=sq_err.dtype)
        sl1_err = sl1_err * motion_weight.to(device=sl1_err.device, dtype=sl1_err.dtype)
        l21_map = l21_map * motion_weight[:, :1].to(device=l21_map.device, dtype=l21_map.dtype)

    sq_err = torch.where(valid_bc, sq_err, torch.zeros_like(sq_err))
    sl1_err = torch.where(valid_bc, sl1_err, torch.zeros_like(sl1_err))
    l21_map = torch.where(full_valid, l21_map, torch.zeros_like(l21_map))

    b = int(pred.shape[0])
    denom_channels_b = valid_bc.reshape(b, -1).sum(dim=1).clamp_min(1).to(dtype=sq_err.dtype)
    denom_points_b = full_valid.reshape(b, -1).sum(dim=1).clamp_min(1).to(dtype=l21_map.dtype)
    mse_b = sq_err.reshape(b, -1).sum(dim=1) / denom_channels_b
    sl1_b = sl1_err.reshape(b, -1).sum(dim=1) / denom_channels_b
    l21_b = l21_map.reshape(b, -1).sum(dim=1) / denom_points_b

    mse_loss, sample_weights = _sample_weighted_mean(mse_b, denom_channels_b, inputs)
    sl1_loss, _ = _sample_weighted_mean(sl1_b, denom_channels_b, inputs)
    l21_loss, _ = _sample_weighted_mean(l21_b, denom_points_b, inputs)

    loss_type = str(inputs.get("explicit_motion_loss_type", "smooth_l1") or "smooth_l1").strip().lower()
    if loss_type not in {"mse", "l21", "smooth_l1"}:
        raise ValueError(
            f"Unsupported explicit_motion_loss_type={loss_type!r}. Expected 'mse', 'l21', or 'smooth_l1'.")
    selected_loss = {"mse": mse_loss, "l21": l21_loss, "smooth_l1": sl1_loss}[loss_type]

    lpips_w = _as_float(inputs.get("explicit_motion_lpips_weight"), 0.0)
    lpips_loss = pred.new_zeros(())
    dense_idx = _dense_sample_indices(inputs, batch=b, device=pred.device)
    if lpips_w > 0 and int(dense_idx.numel()) > 0:
        lpips_loss = _explicit_lpips_norm_image_loss(
            pred[dense_idx].float(),
            gt_ratio[dense_idx].float(),
            full_valid[dense_idx],
            chunk=int(_as_float(inputs.get("explicit_motion_lpips_chunk_size"), 16)),
        )
        selected_loss = selected_loss + float(lpips_w) * lpips_loss

    pred_abs_norm = _signed_expm1((pred / float(k)) + query_log)
    pred_residual_scaled = pred_abs_norm * scale_b1111.to(dtype=pred.dtype) - xyz_query

    target_stats = _masked_abs_stats(gt_ratio, valid_bc)
    pred_stats = _masked_abs_stats(pred, valid_bc)
    ratio_epe_map = torch.linalg.norm(pred - gt_ratio, dim=1, keepdim=True)
    ratio_epe = torch.where(full_valid, ratio_epe_map, torch.zeros_like(ratio_epe_map)).sum() / denom_points_b.sum()
    return selected_loss, {
        "motion_l2_signed_log_ratio": mse_loss.detach(),
        "motion_smooth_l1_signed_log_ratio": sl1_loss.detach(),
        "motion_l21_signed_log_ratio": l21_loss.detach(),
        "motion_lpips_signed_log_ratio": lpips_loss.detach(),
        "motion_lpips_weighted_signed_log_ratio": (float(lpips_w) * lpips_loss).detach(),
        "motion_epe_signed_log_ratio": ratio_epe.detach(),
        "motion_signed_log_ratio_k": torch.tensor(float(k), device=pred.device),
        "motion_signed_log_ratio_scale_mean": scale_b1111.float().mean().detach(),
        "motion_signed_log_ratio_scale_min": scale_b1111.float().amin().detach(),
        "motion_signed_log_ratio_scale_max": scale_b1111.float().amax().detach(),
        "motion_sample_loss_weight_mean": sample_weights.float().mean().detach(),
        "motion_dense_sample_frac": (dense_idx.numel() / max(b, 1)) * torch.ones((), device=pred.device),
        "motion_target_norm_abs_mean": target_stats["mean"],
        "motion_target_norm_abs_p95": target_stats["p95"],
        "motion_target_norm_abs_p99": target_stats["p99"],
        "motion_pred_norm_abs_mean": pred_stats["mean"],
        "motion_pred_norm_abs_p95": pred_stats["p95"],
        "motion_pred_norm_abs_p99": pred_stats["p99"],
        "motion_target_norm_min": gt_ratio.detach()[valid_bc].amin() if bool(valid_bc.any()) else torch.tensor(0.0, device=gt_ratio.device),
        "motion_target_norm_max": gt_ratio.detach()[valid_bc].amax() if bool(valid_bc.any()) else torch.tensor(0.0, device=gt_ratio.device),
        "motion_loss_type": torch.tensor(
            2.0 if loss_type == "smooth_l1" else (1.0 if loss_type == "l21" else 0.0),
            device=pred.device,
        ),
        **_masked_epe_apd_stats(pred_residual_scaled, gt_track_scaled, full_valid, inputs),
        **motion_weight_stats,
    }


def _coerce_motion_weight_b1thw(
    value,
    *,
    batch: int,
    t: int,
    h: int,
    w: int,
    device: torch.device,
) -> torch.Tensor | None:
    if value is None:
        return None
    if not torch.is_tensor(value):
        value = torch.as_tensor(value)
    value = value.to(device=device, dtype=torch.float32)
    if value.ndim == 2:
        value = value.unsqueeze(0).unsqueeze(0).unsqueeze(0)
    elif value.ndim == 3:
        value = value.unsqueeze(0).unsqueeze(0)
    elif value.ndim == 4:
        if int(value.shape[0]) == batch:
            value = value.unsqueeze(1)
        else:
            value = value.unsqueeze(0)
    elif value.ndim == 5:
        pass
    else:
        raise ValueError(f"Invalid motion-weight mask shape: {tuple(value.shape)}")
    if int(value.shape[1]) != 1:
        raise ValueError(f"Expected motion-weight channel dim=1, got shape={tuple(value.shape)}")
    if int(value.shape[0]) == 1 and batch > 1:
        value = value.expand(batch, -1, -1, -1, -1)
    if tuple(value.shape[2:]) != (t, h, w):
        raise ValueError(f"Motion-weight spatial/temporal mismatch: expected {(t, h, w)}, got {tuple(value.shape[2:])}")
    if int(value.shape[0]) != batch:
        raise ValueError(f"Motion-weight batch mismatch: expected B={batch}, got shape={tuple(value.shape)}")
    return value


def _build_explicit_motion_loss_weight(
    *,
    inputs: dict,
    gt_track_scaled: torch.Tensor,
    gt_valid: torch.Tensor,
    channels: int,
) -> tuple[torch.Tensor | None, dict[str, torch.Tensor]]:
    mode = str(inputs.get("explicit_motion_loss_motion_weight_mode", "none") or "none").strip().lower()
    if mode in {"", "none", "off", "false"}:
        return None, {}
    if mode != "track_motion":
        raise ValueError(
            f"Unsupported explicit_motion_loss_motion_weight_mode={mode!r}. "
            "Expected 'none' or 'track_motion'."
        )

    b, _c, t, h, w = gt_track_scaled.shape
    scale = _as_float(inputs.get("explicit_motion_loss_motion_weight_scale"), 20.0)
    max_bonus = _as_float(inputs.get("explicit_motion_loss_motion_weight_max"), 20.0)
    power = _as_float(inputs.get("explicit_motion_loss_motion_weight_power"), 2.0)
    norm_stat = str(inputs.get("explicit_motion_loss_motion_weight_norm_stat", "max") or "max").strip().lower()
    if norm_stat not in {"max", "p95", "p99"}:
        raise ValueError(
            "explicit_motion_loss_motion_weight_norm_stat must be one of "
            f"'max', 'p95', or 'p99'; got {norm_stat!r}"
        )
    device = gt_track_scaled.device

    score = _coerce_motion_weight_b1thw(
        inputs.get("track_motion_score"),
        batch=b,
        t=t,
        h=h,
        w=w,
        device=device,
    )
    if score is None:
        preset = _coerce_motion_weight_b1thw(
            inputs.get("track_motion_weight_mask"),
            batch=b,
            t=t,
            h=h,
            w=w,
            device=device,
        )
        if preset is not None:
            base_weight = preset.float().clamp_min(0.0)
        else:
            qidx = _query_indices(inputs, batch=b, t=t)
            disp = torch.zeros((b, 1, t, h, w), device=device, dtype=torch.float32)
            with torch.no_grad():
                gt_thwc = gt_track_scaled.detach().float().permute(0, 2, 3, 4, 1).contiguous()
                valid_bthw = gt_valid[:, 0].bool()
                for bi, qi in enumerate(qidx):
                    ref = gt_thwc[bi, qi].unsqueeze(0)
                    bi_disp = torch.linalg.norm(gt_thwc[bi] - ref, dim=-1)
                    bi_disp = torch.where(valid_bthw[bi], bi_disp, torch.zeros_like(bi_disp))
                    vals = bi_disp[valid_bthw[bi]]
                    if vals.numel():
                        if norm_stat == "p95":
                            denom = torch.quantile(vals.float(), 0.95)
                        elif norm_stat == "p99":
                            denom = torch.quantile(vals.float(), 0.99)
                        else:
                            denom = vals.max()
                        denom = denom.clamp_min(1e-3)
                    else:
                        denom = torch.tensor(1e-3, device=device)
                    disp[bi, 0] = (bi_disp / denom).clamp(0.0, 1.0)
            base_weight = 1.0 + torch.clamp(disp.pow(float(power)) * float(scale), max=float(max_bonus))
    else:
        valid_score = torch.where(gt_valid.bool(), score.float().clamp_min(0.0), torch.zeros_like(score.float()))
        qidx = _query_indices(inputs, batch=b, t=t)
        norm_score = torch.zeros_like(valid_score)
        for bi, _qi in enumerate(qidx):
            vals = valid_score[bi][gt_valid[bi].bool()]
            if vals.numel():
                if norm_stat == "p95":
                    denom = torch.quantile(vals.float(), 0.95)
                elif norm_stat == "p99":
                    denom = torch.quantile(vals.float(), 0.99)
                else:
                    denom = vals.max()
                denom = denom.clamp_min(1e-3)
            else:
                denom = torch.tensor(1e-3, device=device)
            norm_score[bi] = (valid_score[bi] / denom).clamp(0.0, 1.0)
        base_weight = 1.0 + torch.clamp(norm_score.pow(float(power)) * float(scale), max=float(max_bonus))

    weight = base_weight.expand(-1, int(channels), -1, -1, -1).contiguous()
    valid_weight = weight.detach()[gt_valid.expand(-1, int(channels), -1, -1, -1)]
    if valid_weight.numel() == 0:
        z = torch.tensor(1.0, device=device, dtype=torch.float32)
        stats = {"motion_point_weight_mean": z, "motion_point_weight_max": z}
    else:
        stats = {
            "motion_point_weight_mean": valid_weight.float().mean(),
            "motion_point_weight_max": valid_weight.float().max(),
        }
        if norm_stat == "max":
            stats["motion_point_weight_norm_stat_id"] = torch.tensor(0.0, device=device, dtype=torch.float32)
        elif norm_stat == "p95":
            stats["motion_point_weight_norm_stat_id"] = torch.tensor(95.0, device=device, dtype=torch.float32)
        else:
            stats["motion_point_weight_norm_stat_id"] = torch.tensor(99.0, device=device, dtype=torch.float32)
    return weight, stats


def _compute_explicit_motion_l2_loss(
    pipe: BasePipeline,
    pred_motion_latents: torch.Tensor,
    inputs: dict,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """
    Decode x0_hat target motion latents, denormalize to 3D track/residual space, and compare to GT via L2.

    Stream3R adapter already divides GT track/residual by `common_scale`, so this loss is
    computed directly in that shared /common_scale space (no extra common_scale multiply).
    """
    gt_track_scaled = _coerce_bcthw(inputs.get("track"), name="track")
    if gt_track_scaled is None:
        raise ValueError("explicit_motion_loss_weight>0 requires `track` in inputs (add `track` to --extra_inputs)")
    gt_track_scaled = gt_track_scaled.float().to(device=pred_motion_latents.device)

    # Decode denoised target x0_hat to normalized 3-channel motion prediction.
    # For training stability/memory, explicit-motion branch defaults to activation checkpointing.
    pred_motion_norm = _decode_motion_latents_for_explicit_loss(
        pipe=pipe,
        pred_motion_latents=pred_motion_latents,
        inputs=inputs,
    ).float()

    b, c, t, h, w = pred_motion_norm.shape
    confidence_mode = str(inputs.get("explicit_motion_loss_confidence_mode", "none") or "none").strip().lower()
    if c == 4:
        if confidence_mode != "track3r":
            raise ValueError(
                "Decoded explicit-motion prediction has 4 channels, but "
                f"explicit_motion_loss_confidence_mode={confidence_mode!r}. "
                "Use --explicit_motion_loss_confidence_mode track3r or a 3-channel head."
            )
        pred_conf_logit = pred_motion_norm[:, 3:4].float()
        pred_motion_norm = pred_motion_norm[:, :3]
        c = 3
    else:
        pred_conf_logit = None
    if c != 3:
        raise ValueError(
            f"explicit motion loss expects decoded prediction channels=3 or 4, got shape={tuple(pred_motion_norm.shape)}"
        )
    if gt_track_scaled.shape != pred_motion_norm.shape:
        raise ValueError(
            f"GT track shape {tuple(gt_track_scaled.shape)} does not match decoded prediction {tuple(pred_motion_norm.shape)}"
        )

    gt_valid = _coerce_mask_b1thw(
        inputs.get("track_valid_mask"),
        batch=b,
        t=t,
        h=h,
        w=w,
    ).to(device=pred_motion_norm.device)

    loss_space = str(inputs.get("explicit_motion_loss_space", "scaled") or "scaled")
    if confidence_mode == "track3r" and loss_space != "direct":
        raise ValueError(
            "explicit_motion_loss_confidence_mode=track3r is currently defined for "
            "explicit_motion_loss_space=direct only, matching Track3R-style metric-space regression."
        )
    if loss_space == "normalized_delta":
        return _compute_condition_scaled_normalized_delta_loss(
            pred_motion_norm=pred_motion_norm,
            gt_track_scaled=gt_track_scaled,
            gt_valid=gt_valid,
            inputs=inputs,
        )
    if loss_space in {"relative_full_track", "full_track", "4rc_relative"}:
        if confidence_mode != "none":
            raise ValueError(
                "relative_full_track is the no-confidence 4RC-style objective; "
                f"got explicit_motion_loss_confidence_mode={confidence_mode!r}."
            )
        return _compute_relative_full_track_loss(
            pred_motion_norm=pred_motion_norm,
            gt_track_scaled=gt_track_scaled,
            gt_valid=gt_valid,
            inputs=inputs,
        )
    if loss_space in {"signed_log_norm", "vae_norm", "normalized_signed_log"}:
        if confidence_mode != "none":
            raise ValueError(
                "signed_log_norm is the no-confidence bounded residual objective; "
                f"got explicit_motion_loss_confidence_mode={confidence_mode!r}."
            )
        return _compute_signed_log_norm_loss(
            pred_motion_norm=pred_motion_norm,
            gt_track_scaled=gt_track_scaled,
            gt_valid=gt_valid,
            inputs=inputs,
        )
    if loss_space in {"signed_log_ratio", "4rc_ratio", "trackcraft3r_ratio"}:
        if confidence_mode != "none":
            raise ValueError(
                "signed_log_ratio is the no-confidence TrackCraft3r difference-of-logs objective; "
                f"got explicit_motion_loss_confidence_mode={confidence_mode!r}."
            )
        return _compute_signed_log_ratio_loss(
            pred_motion_norm=pred_motion_norm,
            gt_track_scaled=gt_track_scaled,
            gt_valid=gt_valid,
            inputs=inputs,
        )
    if loss_space == "direct":
        # The decoded head output is ALREADY the metric residual (/common_scale),
        # e.g. from a track3r-style exp_norm head. Compare directly: no
        # denormalization, no clamp (pair with --explicit_motion_loss_skip_decode_clamp).
        target_scale_mode = str(inputs.get("explicit_motion_loss_target_scale_mode", "none") or "none")
        xyz_video_cond = _coerce_bcthw(
            inputs.get("xyz_video_cond"),
            name="xyz_video_cond",
            expected_batch=b,
        )
        xyz_valid = None
        if xyz_video_cond is not None:
            xyz_video_cond = xyz_video_cond.float().to(device=pred_motion_norm.device)
            xyz_valid = _coerce_mask_b1thw(
                inputs.get("xyz_video_valid_mask"),
                batch=b,
                t=t,
                h=h,
                w=w,
            ).to(device=pred_motion_norm.device)
        target_scale = _direct_residual_target_scale(
            xyz_video_cond,
            xyz_valid,
            inputs,
            mode=target_scale_mode,
            batch=b,
            t=t,
        ).to(device=pred_motion_norm.device, dtype=pred_motion_norm.dtype)
        target_gain = _as_float(inputs.get("explicit_motion_loss_target_gain"), 1.0)
        if not (target_gain > 0.0):
            raise ValueError(f"explicit_motion_loss_target_gain must be > 0, got {target_gain}")
        target_metric_scale_m = _as_float(inputs.get("explicit_motion_loss_target_metric_scale_m"), 0.1)
        pred_loss_space = pred_motion_norm.float()
        gt_loss_space = (gt_track_scaled / target_scale.to(dtype=gt_track_scaled.dtype)) * float(target_gain)
        pred_scaled = (pred_loss_space / float(target_gain)) * target_scale.to(dtype=pred_loss_space.dtype)
        valid_bc = gt_valid.expand(-1, pred_scaled.shape[1], -1, -1, -1)
        sq_err_metric = (pred_scaled - gt_track_scaled).pow(2)
        sq_err_loss = (pred_loss_space - gt_loss_space).pow(2)
        l21_metric_map = torch.linalg.norm(pred_scaled - gt_track_scaled, dim=1, keepdim=True)
        l21_loss_map = torch.linalg.norm(pred_loss_space - gt_loss_space, dim=1, keepdim=True)
        motion_weight, motion_weight_stats = _build_explicit_motion_loss_weight(
            inputs=inputs,
            gt_track_scaled=gt_track_scaled,
            gt_valid=gt_valid,
            channels=pred_scaled.shape[1],
        )
        if confidence_mode == "track3r":
            if pred_conf_logit is None:
                raise ValueError(
                    "explicit_motion_loss_confidence_mode=track3r requires a 4-channel decoder head "
                    "(XYZ/residual + confidence logit)."
                )
            if motion_weight is not None:
                point_weight = motion_weight[:, :1].to(device=sq_err_loss.device, dtype=sq_err_loss.dtype)
            else:
                point_weight = None
            l21_err = torch.linalg.norm(pred_loss_space - gt_loss_space, dim=1, keepdim=True)
            if point_weight is not None:
                l21_err = l21_err * point_weight
            conf = 1.0 + torch.exp(pred_conf_logit.float())
            log_conf = torch.log(conf)
            alpha = _as_float(inputs.get("explicit_motion_loss_confidence_alpha"), 1.0)
            conf_loss_map = (l21_err * conf) - (float(alpha) * log_conf)
            conf_loss_valid = conf_loss_map[gt_valid]
            valid_range = _as_float(inputs.get("explicit_motion_loss_confidence_valid_range"), -1.0)
            hard_max = _as_float(inputs.get("explicit_motion_loss_confidence_hard_max"), 100.0)
            retained_frac = torch.tensor(1.0, device=conf_loss_map.device, dtype=torch.float32)
            if conf_loss_valid.numel() > 0:
                conf_loss_valid = conf_loss_valid.clamp(max=float(hard_max))
                if 0.0 < float(valid_range) < 1.0 and conf_loss_valid.numel() > 1000:
                    thresh = torch.quantile(conf_loss_valid.detach().float(), float(valid_range))
                    thresh = torch.minimum(
                        thresh,
                        torch.tensor(float(hard_max), device=thresh.device, dtype=thresh.dtype),
                    )
                    keep = conf_loss_valid < thresh.to(device=conf_loss_valid.device, dtype=conf_loss_valid.dtype)
                    if int(keep.sum().item()) > 1000:
                        retained_frac = keep.float().mean().detach()
                        conf_loss_valid = conf_loss_valid[keep]
                track3r_conf_loss = conf_loss_valid.mean()
            else:
                track3r_conf_loss = conf_loss_map.sum() * 0.0
            l21_metric_map = torch.linalg.norm(pred_scaled - gt_track_scaled, dim=1, keepdim=True)
            if point_weight is not None:
                l21_metric_map = l21_metric_map * point_weight.to(device=l21_metric_map.device, dtype=l21_metric_map.dtype)
            denom_points = gt_valid.sum().clamp_min(1).to(dtype=conf_loss_map.dtype)
            l21_metric = torch.where(gt_valid, l21_metric_map, torch.zeros_like(l21_metric_map)).sum() / denom_points
            if motion_weight is not None:
                sq_err_loss = sq_err_loss * motion_weight.to(device=sq_err_loss.device, dtype=sq_err_loss.dtype)
                sq_err_metric = sq_err_metric * motion_weight.to(device=sq_err_metric.device, dtype=sq_err_metric.dtype)
            sq_err_loss_masked = torch.where(valid_bc, sq_err_loss, torch.zeros_like(sq_err_loss))
            sq_err_metric_masked = torch.where(valid_bc, sq_err_metric, torch.zeros_like(sq_err_metric))
            denom = valid_bc.sum().clamp_min(1).to(dtype=sq_err_loss.dtype)
            target_gain_loss = sq_err_loss_masked.sum() / denom
            scaled_metric_loss = sq_err_metric_masked.sum() / denom.to(dtype=sq_err_metric.dtype)
            pred_stats = _masked_abs_stats(pred_scaled, valid_bc)
            conf_valid = conf.detach()[gt_valid]
            if conf_valid.numel() > 0:
                conf_mean = conf_valid.float().mean()
                conf_p95 = torch.quantile(conf_valid.float(), 0.95)
            else:
                conf_mean = torch.tensor(0.0, device=conf.device)
                conf_p95 = torch.tensor(0.0, device=conf.device)
            stats = {
                "motion_pred_abs_mean": pred_stats["mean"],
                "motion_pred_abs_p95": pred_stats["p95"],
                "motion_pred_abs_p99": pred_stats["p99"],
                "motion_l2_scaled_metric": scaled_metric_loss.detach(),
                "motion_l2_target_gain_space": target_gain_loss.detach(),
                "motion_target_gain": torch.tensor(float(target_gain), device=pred_scaled.device),
                "motion_target_scale_mean": target_scale.float().mean().detach(),
                "motion_target_metric_scale_m": torch.tensor(float(target_metric_scale_m), device=pred_scaled.device),
                "motion_l21_scaled_metric": l21_metric.detach(),
                "motion_track3r_conf_loss": track3r_conf_loss.detach(),
                "motion_track3r_conf_valid_range": torch.tensor(float(valid_range), device=conf.device),
                "motion_track3r_conf_retained_frac": retained_frac.detach(),
                "motion_track3r_conf_mean": conf_mean.detach(),
                "motion_track3r_conf_p95": conf_p95.detach(),
                **_masked_epe_apd_stats(pred_scaled, gt_track_scaled, gt_valid, inputs),
                **motion_weight_stats,
            }
            if _as_bool(inputs.get("explicit_motion_loss_force_scaled_metric"), False):
                return target_gain_loss, stats
            return track3r_conf_loss, stats
        loss_type = str(inputs.get("explicit_motion_loss_type", "mse") or "mse").strip().lower()
        if loss_type not in {"mse", "l21"}:
            raise ValueError(f"Unsupported explicit_motion_loss_type={loss_type!r}. Expected 'mse' or 'l21'.")
        if motion_weight is not None:
            channel_weight = motion_weight.to(device=sq_err_loss.device, dtype=sq_err_loss.dtype)
            point_weight = motion_weight[:, :1].to(device=l21_loss_map.device, dtype=l21_loss_map.dtype)
            sq_err_loss = sq_err_loss * channel_weight
            sq_err_metric = sq_err_metric * channel_weight.to(device=sq_err_metric.device, dtype=sq_err_metric.dtype)
            l21_loss_map = l21_loss_map * point_weight
            l21_metric_map = l21_metric_map * point_weight.to(device=l21_metric_map.device, dtype=l21_metric_map.dtype)
        sq_err_loss = torch.where(valid_bc, sq_err_loss, torch.zeros_like(sq_err_loss))
        sq_err_metric = torch.where(valid_bc, sq_err_metric, torch.zeros_like(sq_err_metric))
        denom = valid_bc.sum().clamp_min(1).to(dtype=sq_err_loss.dtype)
        denom_points = gt_valid.sum().clamp_min(1).to(dtype=l21_loss_map.dtype)
        pred_stats = _masked_abs_stats(pred_scaled, valid_bc)
        target_gain_loss = sq_err_loss.sum() / denom
        scaled_metric_loss = sq_err_metric.sum() / denom.to(dtype=sq_err_metric.dtype)
        l21_target_gain_loss = torch.where(gt_valid, l21_loss_map, torch.zeros_like(l21_loss_map)).sum() / denom_points
        l21_metric_loss = torch.where(gt_valid, l21_metric_map, torch.zeros_like(l21_metric_map)).sum() / denom_points
        selected_loss = l21_target_gain_loss if loss_type == "l21" else target_gain_loss
        if _as_bool(inputs.get("explicit_motion_loss_force_scaled_metric"), False):
            selected_loss = l21_metric_loss if loss_type == "l21" else scaled_metric_loss
        return selected_loss, {
            "motion_pred_abs_mean": pred_stats["mean"],
            "motion_pred_abs_p95": pred_stats["p95"],
            "motion_pred_abs_p99": pred_stats["p99"],
            "motion_l2_scaled_metric": scaled_metric_loss.detach(),
            "motion_l2_target_gain_space": target_gain_loss.detach(),
            "motion_l21_scaled_metric": l21_metric_loss.detach(),
            "motion_l21_target_gain_space": l21_target_gain_loss.detach(),
            "motion_target_gain": torch.tensor(float(target_gain), device=pred_scaled.device),
            "motion_target_scale_mean": target_scale.float().mean().detach(),
            "motion_target_metric_scale_m": torch.tensor(float(target_metric_scale_m), device=pred_scaled.device),
            "motion_loss_type": torch.tensor(1.0 if loss_type == "l21" else 0.0, device=pred_scaled.device),
            **_masked_epe_apd_stats(pred_scaled, gt_track_scaled, gt_valid, inputs),
            **motion_weight_stats,
        }
    if loss_space != "scaled":
        raise ValueError(
            f"Unsupported explicit_motion_loss_space={loss_space!r}. "
            "Expected 'scaled', 'normalized_delta', 'relative_full_track', "
            "'signed_log_norm', 'signed_log_ratio', or 'direct'."
        )

    use_xyz_stats = _as_bool(inputs.get("normalize_track_with_xyz_cond_stats"), False) and (inputs.get("xyz_video_cond") is not None)
    if use_xyz_stats:
        stats_source = _coerce_bcthw(inputs.get("xyz_video_cond"), name="xyz_video_cond", expected_batch=b)
        stats_source = stats_source.float().to(device=pred_motion_norm.device)
        stats_valid = _coerce_mask_b1thw(
            inputs.get("xyz_video_valid_mask"),
            batch=b,
            t=t,
            h=h,
            w=w,
        ).to(device=pred_motion_norm.device)
    else:
        stats_source = gt_track_scaled
        stats_valid = gt_valid

    pred_scaled = _denormalize_pred_motion_to_scaled(
        pred_motion_norm,
        stats_source,
        stats_valid,
        track_xyz_normalization=str(inputs.get("track_xyz_normalization", "minmax")),
        track_xyz_quantile_low=_as_float(inputs.get("track_xyz_quantile_low"), 0.02),
        track_xyz_quantile_high=_as_float(inputs.get("track_xyz_quantile_high"), 0.98),
        zero_center=_as_bool(inputs.get("residual_zero_center_normalization"), False),
        residual_linear_normalization=_as_bool(inputs.get("residual_linear_normalization"), False),
        residual_asinh_normalization=_as_bool(inputs.get("residual_asinh_normalization"), False),
        residual_asinh_tau=_as_float(inputs.get("residual_asinh_tau"), 0.05),
        residual_asinh_range=_as_float(inputs.get("residual_asinh_range"), 4.0),
        residual_log_scale_factor=_as_float(inputs.get("residual_log_scale_factor"), 1.0),
    )

    valid_bc = gt_valid.expand(-1, pred_scaled.shape[1], -1, -1, -1)
    sq_err = (pred_scaled - gt_track_scaled).pow(2)
    motion_weight, motion_weight_stats = _build_explicit_motion_loss_weight(
        inputs=inputs,
        gt_track_scaled=gt_track_scaled,
        gt_valid=gt_valid,
        channels=pred_scaled.shape[1],
    )
    if motion_weight is not None:
        sq_err = sq_err * motion_weight.to(device=sq_err.device, dtype=sq_err.dtype)
    sq_err = torch.where(valid_bc, sq_err, torch.zeros_like(sq_err))
    denom = valid_bc.sum().clamp_min(1).to(dtype=sq_err.dtype)
    scaled_metric_loss = sq_err.sum() / denom
    return scaled_metric_loss, {
        "motion_l2_scaled_metric": scaled_metric_loss.detach(),
        **_masked_epe_apd_stats(pred_scaled, gt_track_scaled, gt_valid, inputs),
        **motion_weight_stats,
    }


def _decode_motion_latents_for_explicit_loss(
    *,
    pipe: BasePipeline,
    pred_motion_latents: torch.Tensor,
    inputs: dict,
) -> torch.Tensor:
    """
    Decode motion latents with memory-aware defaults for explicit motion supervision.

    Priority path:
    - decode with `pipe.vae.model.decode` in micro-batches,
    - apply activation checkpointing (default on) to reduce peak VRAM.
    Fallback path:
    - use `pipe.vae.decode` with optional tiled decode flags.
    """
    decode_chunk_cfg = int(_as_float(inputs.get("explicit_motion_loss_decode_chunk_size"), 0))
    use_decode_checkpoint = _as_bool(inputs.get("explicit_motion_loss_decode_checkpoint"), False)
    frame_independent_vae = _as_bool(inputs.get("frame_independent_vae"), False)
    # Track3R/VGGT-style unbounded output: skip the [-1,1] clamp on the decoded
    # track output so a trainable head can represent large offsets (expm1-expanded
    # by the scaled/signed_log loss space). Default False -> original bounded path.
    skip_decode_clamp = _as_bool(inputs.get("explicit_motion_loss_skip_decode_clamp"), False)
    decoder_type = str(inputs.get("explicit_motion_loss_decoder_type", "vae") or "vae").strip().lower()
    if decoder_type == "track_pixel_attention":
        detokenizer = getattr(getattr(pipe, "dit", None), "track_pixel_detokenizer", None)
        if detokenizer is None:
            raise ValueError(
                "explicit_motion_loss_decoder_type='track_pixel_attention' requires "
                "pipe.dit.track_pixel_detokenizer. Use the matching training launcher/parser flag."
            )
        gt_track = _coerce_bcthw(inputs.get("track"), name="track")
        output_size = None
        if gt_track is not None:
            output_size = (int(gt_track.shape[-2]), int(gt_track.shape[-1]))
        return detokenizer(pred_motion_latents.to(device=pipe.device), output_size=output_size)
    if decoder_type != "vae":
        raise ValueError(f"Unsupported explicit_motion_loss_decoder_type={decoder_type!r}")

    if frame_independent_vae:
        b, c, t, h, w = pred_motion_latents.shape
        flat = pred_motion_latents.permute(0, 2, 1, 3, 4).reshape(b * t, c, 1, h, w).contiguous()
        tiled = _as_bool(inputs.get("tiled"), False)
        tile_size = tuple(int(x) for x in (inputs.get("tile_size") or (30, 52)))
        tile_stride = tuple(int(x) for x in (inputs.get("tile_stride") or (15, 26)))

        vae_model = getattr(pipe.vae, "model", None)
        vae_scale = getattr(pipe.vae, "scale", None)
        decode_chunk = int(decode_chunk_cfg) if int(decode_chunk_cfg) > 0 else int(flat.shape[0])
        decode_chunk = max(1, decode_chunk)
        chunks = []
        for start in range(0, int(flat.shape[0]), decode_chunk):
            latents_chunk = flat[start:start + decode_chunk].to(device=pipe.device)
            if vae_model is not None and vae_scale is not None and hasattr(vae_model, "decode"):
                if use_decode_checkpoint and latents_chunk.requires_grad:
                    def _decode_fn(z):
                        return vae_model.decode(z, vae_scale)
                    decoded_chunk = checkpoint(_decode_fn, latents_chunk, use_reentrant=False)
                else:
                    decoded_chunk = vae_model.decode(latents_chunk, vae_scale)
                if not skip_decode_clamp:
                    decoded_chunk = decoded_chunk.clamp(-1, 1)
            else:
                decoded_chunk = pipe.vae.decode(
                    latents_chunk,
                    device=pipe.device,
                    tiled=tiled,
                    tile_size=tile_size,
                    tile_stride=tile_stride,
                )
            chunks.append(decoded_chunk)

        decoded = torch.cat(chunks, dim=0)
        if int(decoded.shape[2]) != 1:
            raise ValueError(
                "frame_independent_vae explicit motion decode expects one decoded frame per latent frame, "
                f"but VAE returned T={int(decoded.shape[2])}."
            )
        out_c, out_h, out_w = int(decoded.shape[1]), int(decoded.shape[3]), int(decoded.shape[4])
        return decoded.reshape(b, t, out_c, 1, out_h, out_w).squeeze(3).permute(0, 2, 1, 3, 4).contiguous()

    # Default behavior: preserve original decode path exactly.
    # Optimized path only activates when explicitly requested.
    if (not use_decode_checkpoint) and decode_chunk_cfg <= 0:
        tiled = _as_bool(inputs.get("tiled"), False)
        tile_size = tuple(int(x) for x in (inputs.get("tile_size") or (30, 52)))
        tile_stride = tuple(int(x) for x in (inputs.get("tile_stride") or (15, 26)))
        return pipe.vae.decode(
            pred_motion_latents,
            device=pipe.device,
            tiled=tiled,
            tile_size=tile_size,
            tile_stride=tile_stride,
        )

    vae_model = getattr(pipe.vae, "model", None)
    vae_scale = getattr(pipe.vae, "scale", None)
    if vae_model is not None and vae_scale is not None and hasattr(vae_model, "decode"):
        chunks = []
        batch = int(pred_motion_latents.shape[0])
        decode_chunk = batch if decode_chunk_cfg <= 0 else max(1, decode_chunk_cfg)
        for start in range(0, batch, decode_chunk):
            end = min(batch, start + decode_chunk)
            latents_chunk = pred_motion_latents[start:end].to(device=pipe.device)
            if use_decode_checkpoint and latents_chunk.requires_grad:
                def _decode_fn(z):
                    return vae_model.decode(z, vae_scale)
                decoded_chunk = checkpoint(_decode_fn, latents_chunk, use_reentrant=False)
            else:
                decoded_chunk = vae_model.decode(latents_chunk, vae_scale)
            chunks.append(decoded_chunk if skip_decode_clamp else decoded_chunk.clamp(-1, 1))
        return torch.cat(chunks, dim=0)

    # Backward-compatible fallback for VAE wrappers without direct `.model.decode`.
    tiled = _as_bool(inputs.get("tiled"), False)
    tile_size = tuple(int(x) for x in (inputs.get("tile_size") or (30, 52)))
    tile_stride = tuple(int(x) for x in (inputs.get("tile_stride") or (15, 26)))
    return pipe.vae.decode(
        pred_motion_latents,
        device=pipe.device,
        tiled=tiled,
        tile_size=tile_size,
        tile_stride=tile_stride,
    )


def _apply_explicit_motion_loss_if_enabled(
    diffusion_loss: torch.Tensor,
    *,
    pipe: BasePipeline,
    inputs: dict,
    timestep_id: torch.Tensor,
    noisy_latents: torch.Tensor,
    noise_pred: torch.Tensor,
    motion_slice,
):
    explicit_motion_loss_weight = _as_float(inputs.get("explicit_motion_loss_weight"), 0.0)
    if explicit_motion_loss_weight <= 0.0:
        return diffusion_loss

    latent_source = str(inputs.get("explicit_motion_loss_latent_source", "x0_hat") or "x0_hat").strip().lower()
    if latent_source == "model_output":
        pred_motion_latents = noise_pred[motion_slice]
    elif latent_source == "x0_hat":
        sigma = pipe.scheduler.sigmas[timestep_id].to(device=noisy_latents.device, dtype=noisy_latents.dtype)
        sigma = sigma.reshape(1, 1, 1, 1, 1)
        x0_hat = noisy_latents - sigma * noise_pred
        pred_motion_latents = x0_hat[motion_slice]
    else:
        raise ValueError(f"Unsupported explicit_motion_loss_latent_source={latent_source!r}")

    motion_loss_raw, motion_loss_stats = _compute_explicit_motion_l2_loss(
        pipe=pipe,
        pred_motion_latents=pred_motion_latents,
        inputs=inputs,
    )

    # SNR for FM parameterization:
    # x_t = (1 - sigma) * x0 + sigma * eps  => alpha = 1 - sigma
    # snr = alpha^2 / sigma^2.
    sigma_scalar = pipe.scheduler.sigmas[timestep_id].to(device=noisy_latents.device, dtype=torch.float32)
    timestep_scalar = pipe.scheduler.timesteps[timestep_id].to(device=noisy_latents.device, dtype=torch.float32)
    alpha_scalar = (1.0 - sigma_scalar).clamp_min(1e-8)
    snr = (alpha_scalar * alpha_scalar) / (sigma_scalar * sigma_scalar + 1e-8)
    log_snr = torch.log(snr + 1e-12)
    snr_sigmoid_a = _as_float(inputs.get("explicit_motion_loss_snr_sigmoid_a"), 1.0)
    snr_sigmoid_b = _as_float(inputs.get("explicit_motion_loss_snr_sigmoid_b"), -5.0)
    use_snr_weight = _as_bool(inputs.get("explicit_motion_loss_snr_weight"), True)
    timestep_weight_mode = str(inputs.get("explicit_motion_loss_timestep_weight_mode", "snr") or "snr")
    if timestep_weight_mode == "velocity_equiv":
        sigma_eps = _as_float(inputs.get("explicit_motion_loss_velocity_equiv_eps"), 1e-8)
        training_weight = pipe.scheduler.training_weight(timestep_scalar).to(
            device=noisy_latents.device,
            dtype=torch.float32,
        )
        # JiT t_eps: CLAMP sigma at the floor, then square (= 1/max(sigma,eps)^2) --
        # JiT's (1-t).clamp_min(eps) semantics. NOT sigma^2 + eps (additive, much weaker
        # and not a clamp). With eps=0.05 the low-sigma weight is capped at 1/0.0025=400x.
        snr_weight = training_weight / sigma_scalar.clamp_min(sigma_eps).square()
    elif timestep_weight_mode == "snr" and use_snr_weight:
        use_sigmoid_snr = _as_bool(inputs.get("explicit_motion_loss_snr_sigmoid"), True)
        if use_sigmoid_snr:
            snr_weight = torch.sigmoid(snr_sigmoid_a * (log_snr - snr_sigmoid_b))
        else:
            # Legacy weighting for ablation/backward-compat.
            snr_weight = snr / (snr + 1.0)
    elif timestep_weight_mode == "snr" or timestep_weight_mode == "none":
        snr_weight = torch.ones_like(snr)
    else:
        raise ValueError(
            f"Unsupported explicit_motion_loss_timestep_weight_mode={timestep_weight_mode!r}. "
            "Expected 'snr', 'velocity_equiv', or 'none'."
        )

    motion_loss_weighted = motion_loss_raw * snr_weight
    total_loss = diffusion_loss + (explicit_motion_loss_weight * motion_loss_weighted)

    metrics = {
        "loss_diffusion": diffusion_loss.detach(),
        "loss_diffusion_weight": torch.tensor(
            float(_as_float(inputs.get("latent_diffusion_loss_weight"), 1.0)),
            device=diffusion_loss.device,
        ),
        "loss_motion_l2_raw": motion_loss_raw.detach(),
        "loss_motion_l2_weighted": motion_loss_weighted.detach(),
        "loss_motion_raw": motion_loss_raw.detach(),
        "loss_motion_weighted": motion_loss_weighted.detach(),
        "loss_motion_weight": torch.tensor(float(explicit_motion_loss_weight), device=diffusion_loss.device),
        "motion_snr": snr.detach(),
        "motion_log_snr": log_snr.detach(),
        "motion_snr_weight": snr_weight.detach(),
        "motion_timestep_weight_mode": torch.tensor(
            1.0 if timestep_weight_mode == "velocity_equiv" else (0.0 if timestep_weight_mode == "none" else -1.0),
            device=diffusion_loss.device,
        ),
        "motion_sigma": sigma_scalar.detach(),
        "motion_timestep": timestep_scalar.detach(),
        "motion_snr_sigmoid_a": torch.tensor(float(snr_sigmoid_a), device=diffusion_loss.device),
        "motion_snr_sigmoid_b": torch.tensor(float(snr_sigmoid_b), device=diffusion_loss.device),
        "loss_total": total_loss.detach(),
    }
    metrics.update({k: v.detach() for k, v in motion_loss_stats.items()})
    channel_condition_stats = inputs.get("channel_condition_stats") or {}
    if isinstance(channel_condition_stats, dict):
        metrics.update({k: v.detach() for k, v in channel_condition_stats.items() if torch.is_tensor(v)})
    return total_loss, metrics


def _apply_latent_diffusion_loss_weight(diffusion_loss: torch.Tensor, inputs: dict) -> torch.Tensor:
    return diffusion_loss * _as_float(inputs.get("latent_diffusion_loss_weight"), 1.0)


def _sample_timestep_id(pipe: BasePipeline, inputs: dict) -> torch.Tensor:
    override = inputs.get("timestep_id_override", None)
    if override is not None:
        timestep_id = int(override)
        timestep_id = max(0, min(timestep_id, len(pipe.scheduler.timesteps) - 1))
        return torch.tensor([timestep_id], dtype=torch.long)

    max_timestep_boundary = int(inputs.get("max_timestep_boundary", 1) * len(pipe.scheduler.timesteps))
    min_timestep_boundary = int(inputs.get("min_timestep_boundary", 0) * len(pipe.scheduler.timesteps))
    return torch.randint(min_timestep_boundary, max_timestep_boundary, (1,))


def FlowMatchSFTLoss(pipe: BasePipeline, **inputs):
    timestep_id = _sample_timestep_id(pipe, inputs)
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)

    noise = torch.randn_like(inputs["input_latents"])
    inputs["latents"] = pipe.scheduler.add_noise(inputs["input_latents"], noise, timestep)
    training_target = pipe.scheduler.training_target(inputs["input_latents"], noise, timestep)

    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep)

    loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
    loss = loss * pipe.scheduler.training_weight(timestep)
    return loss


def _noise_input_video_latents(pipe, latents, strength, random_max=500):
    """VidFM3D-style noising of a CLEAN condition latent during TRAINING.

    Mirrors WanVideoUnit_InputVideoNoise (the inference-time path) so the same
    --input_video_noise_strength semantics apply at train time: the pretrained Wan
    backbone yields its in-distribution features on NOISY latents (their geometry
    probe extracts at t~0.75 -> strength 0.75). strength==0 returns the latent
    unchanged (clean, default). strength in [0,1) -> timestep = strength*1000;
    strength>=1 -> literal timestep; strength<0 -> random in [0, random_max].
    """
    import random as _random
    if latents is None or strength == 0:
        return latents
    ntt = int(getattr(pipe.scheduler, "num_train_timesteps", 1000))
    if strength < 0:
        nt = _random.randint(0, max(0, int(random_max)))
    elif strength >= 1.0:
        nt = int(strength)
    else:
        nt = int(strength * ntt)
    nt = max(0, min(int(nt), ntt))
    tt = torch.tensor([float(nt)], dtype=torch.float32, device=latents.device)
    return pipe.scheduler.add_noise(latents, torch.randn_like(latents), tt)


def FlowMatchTrackTokenDiffusionLoss(pipe: BasePipeline, **inputs):
    """A (faithful pixel-token dual-stream / modality-forcing depth branch).

    RGB is a CLEAN Wan VAE-latent condition; the track is diffused as pixel
    TOKENS (no VAE) jointly with RGB through `dit.forward_dual_stream`.

    The diffusion target is the TrackCraft3r difference-of-logs
    (signed_log_ratio) K-scaled track. It is built HERE -- not in the track unit
    -- from inputs["track"] (the scaled residual (track - xyz_query)/common_scale)
    and the absolute query pointmap in xyz_video_cond, via the SAME
    `_signed_log_ratio_target_and_decode_context` helper the proven explicit path
    uses (difference-of-logs, NOT signed-log of the linear residual). It is then
    patchified into pixel tokens (no VAE). The loss is x-prediction: masked MSE
    between predicted and GT clean tokens in ratio-K space, with the explicit
    velocity_equiv timestep weighting.

    NOT YET GPU-RUN: opt-in path; needs a 5B GPU smoke. The pieces most likely to
    need a first-run fix are (a) scheduler.add_noise on the 768-ch token tensor,
    (b) the forward_dual_stream RoPE/grid composition at real resolution.
    """
    from .track_pixel_tokens import (
        TrackPixelConfig,
        decode_temporal_compressed_track_token_target,
        decode_track_token_target,
        encode_temporal_compressed_track_token_target,
        encode_track_token_target,
    )

    # Track timestep. Optional pixel-space Wan sigma-shift gives the track stream
    # its OWN density, independent of the RGB/latent schedule (modality-forcing /
    # pixel-perfect-depth / JointDiT precedent). RGB is the clean condition (t=0),
    # so the scheduler serves the track stream only -> a track-specific shift here
    # is safe. 0 = scheduler default. Larger shift -> more high-sigma mass.
    track_shift = _as_float(inputs.get("track_timestep_shift"), 0.0)
    use_track_shift = track_shift > 0.0 and inputs.get("timestep_id_override", None) is None
    if use_track_shift:
        n = len(pipe.scheduler.timesteps)
        lin = torch.linspace(1.0, 0.0, n + 1, device=pipe.device)[:-1]
        track_sigmas = track_shift * lin / (1.0 + (track_shift - 1.0) * lin)
        tid = int(torch.randint(0, n, (1,)).item())
        sigma_scalar = track_sigmas[tid].to(device=pipe.device, dtype=torch.float32)
        timestep = (sigma_scalar * 1000.0).reshape(1).to(dtype=pipe.torch_dtype, device=pipe.device)
    else:
        timestep_id = _sample_timestep_id(pipe, inputs)
        timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)
        sigma_scalar = pipe.scheduler.sigmas[timestep_id].to(device=pipe.device, dtype=torch.float32)

    rgb_latents = inputs["input_latents"]            # clean RGB VAE latent (condition)
    context = inputs["context"]

    # Optional: noise the RGB CONDITION latent (VidFM3D-style — the pretrained Wan backbone yields its
    # in-distribution features on NOISY latents; their geometry probe extracts at t~0.75 -> set
    # --input_video_noise_strength 0.75). 0.0 = clean (default, unchanged). Same knob as the single-stream
    # width-concat path, via scheduler.add_noise at the derived timestep. Affects track-latent + track-token.
    rgb_latents = _noise_input_video_latents(
        pipe, rgb_latents,
        _as_float(inputs.get("input_video_noise_strength"), 0.0),
        inputs.get("input_video_noise_random_max", 500),
    )

    # --- difference-of-logs (signed_log_ratio K) target, identical to the
    # explicit path: inputs["track"] is the scaled residual; xyz_video_cond is the
    # absolute query pointmap (requires --predict_track_residual + xyz cond). ---
    gt_track_scaled = _coerce_bcthw(inputs.get("track"), name="track")
    if gt_track_scaled is None:
        raise ValueError(
            "track_pixel_token_diffusion requires inputs['track'] (the scaled residual "
            "track); enable --predict_track_residual."
        )
    gt_track_scaled = gt_track_scaled.float().to(device=pipe.device)
    b, _c, t, h, w = gt_track_scaled.shape
    gt_valid = _coerce_mask_b1thw(
        inputs.get("track_valid_mask"), batch=b, t=t, h=h, w=w,
    ).to(device=pipe.device)

    k = float(_as_float(inputs.get("residual_log_scale_factor"), 6.0))
    gt_ratio, full_valid, _xyz_query, _query_log, _scale = _signed_log_ratio_target_and_decode_context(
        gt_track_scaled=gt_track_scaled, gt_valid=gt_valid, inputs=inputs, k=k,
    )
    valid_bc = full_valid.expand(-1, gt_ratio.shape[1], -1, -1, -1)
    gt_ratio = torch.where(valid_bc, gt_ratio, torch.zeros_like(gt_ratio))

    # Debug: measure the REAL target distribution (current DIFFERENCE-OF-LOGS transform, real data)
    # so K-for-std=1 is data-driven, not a magic number. gt_ratio = signed_log_ratio * k, std ∝ k,
    # so K_for_std1 = k / std. Run a few steps of any kubric run with TRACK_DEBUG_TARGET_STD=1.
    if os.environ.get("TRACK_DEBUG_TARGET_STD"):
        with torch.no_grad():
            v = gt_ratio[valid_bc]
            if v.numel() > 1:
                s = float(v.std()); mu = float(v.mean())
                nz = v[v.abs() > 1e-6]
                s_mov = float(nz.std()) if nz.numel() > 1 else float("nan")
                print(f"[target_std] diff_of_logs k={k:.2f} | ALL std={s:.4f} mean={mu:.4f} "
                      f"K_for_std1={k/max(s,1e-9):.1f} | MOVING std={s_mov:.4f} "
                      f"K_for_std1={k/max(s_mov,1e-9):.1f} | mov%={100*nz.numel()/v.numel():.1f} n={v.numel()}",
                      flush=True)

    track_latent = bool(getattr(pipe.dit, "track_latent_diffusion", False))
    if track_latent:
        # LATENT-space track diffusion: VAE-encode the K-space residual field and diffuse it as a
        # SECOND Wan latent stream (reusing the pretrained patch_embedding + head, mmdit cloned
        # blocks + LoRA). Loss = flow-matching MSE on the latent. Dense data only -> no per-point
        # mask (the VAE mixes spatial info, so a pixel mask is invalid). VAE input must be ~[-1,1].
        gt_clamped = gt_ratio.clamp(-1.0, 1.0).to(dtype=pipe.torch_dtype)
        # Encode frame-independently (image-per-frame) when frame_independent_vae, so the track latent
        # has T frames matching the RGB latent (temporal VAE T->T/4 would blur tracks AND mismatch the
        # RGB grid). Mirrors the frame-independent decode reshape (loss.py ~1583).
        if _as_bool(inputs.get("frame_independent_vae"), False):
            _b, _c, _t, _h, _w = gt_clamped.shape
            flat = gt_clamped.permute(0, 2, 1, 3, 4).reshape(_b * _t, _c, 1, _h, _w).contiguous()
            enc = pipe.vae.encode(flat, device=pipe.device)
            _z = enc.shape[1]
            track_target = enc.reshape(_b, _t, _z, enc.shape[-2], enc.shape[-1]).permute(0, 2, 1, 3, 4).contiguous()
            track_target = track_target.to(dtype=pipe.torch_dtype, device=pipe.device)
        else:
            track_target = pipe.vae.encode(gt_clamped, device=pipe.device).to(dtype=pipe.torch_dtype, device=pipe.device)
        track_noise_scale = _as_float(inputs.get("track_noise_scale"), 1.0)
        noise = torch.randn_like(track_target) * track_noise_scale
        if use_track_shift:
            s = sigma_scalar.to(dtype=track_target.dtype)
            noised = (1.0 - s) * track_target + s * noise
        else:
            noised = pipe.scheduler.add_noise(track_target, noise, timestep)
        track_pred = pipe.dit.forward_dual_stream(
            rgb_latents, noised, timestep, context,
            use_gradient_checkpointing=bool(inputs.get("use_gradient_checkpointing", False)),
        )
        loss = (track_pred.float() - track_target.float()).pow(2).mean()
        weight_mode = str(inputs.get("explicit_motion_loss_timestep_weight_mode", "snr") or "snr").strip().lower()
        training_weight = pipe.scheduler.training_weight(timestep)
        if weight_mode in ("velocity_equiv", "velocity_pure"):
            sigma_eps = _as_float(inputs.get("explicit_motion_loss_velocity_equiv_eps"), 1e-8)
            sig = sigma_scalar.to(device=track_pred.device, dtype=torch.float32).clamp_min(sigma_eps)
            loss = loss * ((1.0 / (sig * sig)) if weight_mode == "velocity_pure" else (training_weight / (sig * sig)))
        else:
            loss = loss * training_weight
        return loss

    patch_size = int(_as_float(inputs.get("track_pixel_token_patch_size"), 16))
    temporal_compression = int(_as_float(inputs.get("track_pixel_token_temporal_compression"), 1))
    if temporal_compression <= 0:
        raise ValueError(f"track_pixel_token_temporal_compression must be > 0, got {temporal_compression}")
    # gt_ratio is ALREADY in ratio-K space -> patchify only (no further norm).
    cfg = TrackPixelConfig(normalize_mode=("none",), patch_size=patch_size)
    if temporal_compression > 1:
        track_target = encode_temporal_compressed_track_token_target(
            gt_ratio.to(dtype=pipe.torch_dtype),
            cfg,
            temporal_compression=temporal_compression,
        )
    else:
        track_target = encode_track_token_target(gt_ratio.to(dtype=pipe.torch_dtype), cfg)

    # JiT/MiniT2I pixel-space noise scaling: track is bounded [-1,1] residual-pixel space,
    # so scaling the noise std (>1) shifts the SNR toward more noise-dominance (helps pixel
    # denoising). 1.0 = standard. Only the track noise is scaled; RGB stays clean (Wan-native),
    # and x0/velocity are unchanged (s is absorbed into x_t).
    track_noise_scale = _as_float(inputs.get("track_noise_scale"), 1.0)
    noise = torch.randn_like(track_target) * track_noise_scale
    if use_track_shift:
        s = sigma_scalar.to(dtype=track_target.dtype)
        noised = (1.0 - s) * track_target + s * noise   # same form as scheduler.add_noise
    else:
        noised = pipe.scheduler.add_noise(track_target, noise, timestep)

    # x-prediction: track_head outputs the clean track tokens directly.
    track_pred = pipe.dit.forward_dual_stream(
        rgb_latents, noised, timestep, context,
        use_gradient_checkpointing=bool(inputs.get("use_gradient_checkpointing", False)),
    )

    # Masked x0 loss in ratio-K space (unpatchify only; no un-normalization).
    if temporal_compression > 1:
        pred_px = decode_temporal_compressed_track_token_target(
            track_pred.float(),
            cfg,
            num_frames=t,
            temporal_compression=temporal_compression,
            undo_normalization=False,
        )
        gt_px = decode_temporal_compressed_track_token_target(
            track_target.float(),
            cfg,
            num_frames=t,
            temporal_compression=temporal_compression,
            undo_normalization=False,
        )
    else:
        pred_px = decode_track_token_target(track_pred.float(), cfg, undo_normalization=False)
        gt_px = decode_track_token_target(track_target.float(), cfg, undo_normalization=False)

    mask = full_valid.to(device=pred_px.device, dtype=torch.float32)  # (B,1,T,H,W)
    sq = (pred_px - gt_px).pow(2) * mask
    denom = mask.sum().clamp_min(1.0) * float(pred_px.shape[1])  # mask 1ch, err C-ch
    loss = sq.sum() / denom

    # Timestep weighting: match the explicit velocity_equiv x0 weighting
    # (training_weight / sigma^2); otherwise raw scheduler training_weight.
    weight_mode = str(inputs.get("explicit_motion_loss_timestep_weight_mode", "snr") or "snr").strip().lower()
    training_weight = pipe.scheduler.training_weight(timestep)
    if weight_mode in ("velocity_equiv", "velocity_pure"):
        # JiT t_eps: CLAMP sigma at the floor then square = 1/max(sigma,eps)^2
        # (JiT's (1-t).clamp_min(eps)). NOT sigma^2 + eps (additive, weaker, not a clamp).
        # eps=0.05 caps the low-sigma weight at 1/0.0025=400x; eps=1e-8 ~ unbounded.
        sigma_eps = _as_float(inputs.get("explicit_motion_loss_velocity_equiv_eps"), 1e-8)
        sig = sigma_scalar.to(device=pred_px.device, dtype=torch.float32).clamp_min(sigma_eps)
        if weight_mode == "velocity_pure":
            # PURE JiT/MiniT2I v-loss: 1/sigma^2 only, NO Wan bsmntw training_weight factor.
            # (velocity_equiv = this x bsmntw, which is Wan-prior-aligned; velocity_pure is the
            # from-scratch JiT objective for verifying their design.)
            loss = loss * (1.0 / (sig * sig))
        else:
            loss = loss * (training_weight / (sig * sig))
    else:
        loss = loss * training_weight
    return loss


def FlowMatchV2VLoss(pipe: BasePipeline, **inputs):
    # A (opt-in): faithful pixel-token dual-stream path. Leaves the default
    # VAE-latent V2V path below completely untouched.
    if "track_pixel_token_diffusion" not in inputs:
        raise KeyError(
            "FlowMatchV2VLoss requires inputs['track_pixel_token_diffusion']. "
            "This flag must be provided by WanTrainingModule/Hydra config; do not rely on implicit defaults."
        )
    if _as_bool(inputs["track_pixel_token_diffusion"]):
        return FlowMatchTrackTokenDiffusionLoss(pipe, **inputs)

    timestep_id = _sample_timestep_id(pipe, inputs)
    timestep = pipe.scheduler.timesteps[timestep_id].to(dtype=pipe.torch_dtype, device=pipe.device)

    input_latents = inputs["input_latents"]
    v2v_concat_mode = str(inputs.get("v2v_concat_mode", "frame") or "none").strip().lower()
    multimodality_nvs = inputs.get("multimodality_nvs", False)
    multimodality_tracking = inputs.get("multimodality_tracking", False)
    multimodality_track_depth = inputs.get("multimodality_track_depth", False)

    active_multi_modes = int(bool(multimodality_nvs)) + int(bool(multimodality_tracking)) + int(bool(multimodality_track_depth))
    if active_multi_modes > 1:
        raise ValueError("Only one of multimodality_nvs, multimodality_tracking, or multimodality_track_depth can be enabled.")
    if (bool(multimodality_tracking) or bool(multimodality_track_depth)) and v2v_concat_mode == "frame":
        raise NotImplementedError(
            "multimodality tracking modes with frame-wise concat are not implemented. Use v2v_concat_mode='width'."
        )

    if v2v_concat_mode not in ("frame", "width", "channel", "none", "rgb_only"):
        raise ValueError(f"Invalid v2v_concat_mode: {v2v_concat_mode}")

    if v2v_concat_mode in {"none", "rgb_only"}:
        if active_multi_modes:
            raise ValueError("v2v_concat_mode=none is only defined for the single RGB-only regression ablation.")
        noisy_latents = input_latents
        inputs_model = dict(inputs)
        inputs_model["latents"] = noisy_latents
        inputs_model["v2v_concat_mode"] = "none"
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        noise_pred = pipe.model_fn(**models, **inputs_model, timestep=timestep)
        diffusion_loss = noise_pred.float().sum() * 0.0
        motion_slice = _motion_target_slice(
            v2v_concat_mode="none",
            input_latents=input_latents,
            num_domains=1,
        )
        return _apply_explicit_motion_loss_if_enabled(
            diffusion_loss,
            pipe=pipe,
            inputs=inputs,
            timestep_id=timestep_id,
            noisy_latents=noisy_latents,
            noise_pred=noise_pred,
            motion_slice=motion_slice,
        )

    if v2v_concat_mode == "channel":
        cond_latents = inputs.get("cond_latents")
        if cond_latents is None:
            raise ValueError("Channel concat mode requires `cond_latents` (clean conditioning latents).")
        if int(cond_latents.shape[0]) != int(input_latents.shape[0]) or tuple(cond_latents.shape[2:]) != tuple(input_latents.shape[2:]):
            raise ValueError(
                f"Channel concat expects cond_latents and input_latents to share B,T,H,W. "
                f"Got cond_latents={tuple(cond_latents.shape)}, input_latents={tuple(input_latents.shape)}."
            )
        if int(cond_latents.shape[1]) % int(input_latents.shape[1]) != 0:
            raise ValueError(
                "Channel concat expects cond_latents channel count to be an integer multiple of target latent channels. "
                f"Got cond_C={int(cond_latents.shape[1])}, target_C={int(input_latents.shape[1])}."
            )

        noise = make_v2v_target_latents(
            getattr(pipe, "dit", None),
            input_latents,
            mode=inputs.get("v2v_target_latent_init_mode", "gaussian"),
            init_std=_as_float(inputs.get("v2v_target_latent_init_std"), 0.02),
            noise_std=_as_float(inputs.get("v2v_target_latent_noise_std"), 0.0),
        )
        noisy_latents = add_noise_with_first_frame_offset(
            pipe.scheduler,
            input_latents,
            noise,
            timestep,
            first_frame_noise_offset_steps=int(inputs.get("v2v_first_frame_noise_offset_steps", 0)),
        )
        training_target = pipe.scheduler.training_target(input_latents, noise, timestep)

        inputs["latents"] = noisy_latents
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep)

        diffusion_loss = torch.nn.functional.mse_loss(noise_pred.float(), training_target.float())
        # Skip the Gaussian scheduler.training_weight when the timestep range is collapsed
        # to pure noise (max_timestep_boundary ≤ 0.01). That weighting is designed for
        # standard multi-step training; at sigma≈1 it evaluates to 0, zeroing the loss.
        # For full-range diffusion training the weighting is preserved as before.
        _max_tb = float(inputs.get("max_timestep_boundary", 1.0))
        if _max_tb > 0.01:
            diffusion_loss = diffusion_loss * pipe.scheduler.training_weight(timestep)
        diffusion_loss = _apply_latent_diffusion_loss_weight(diffusion_loss, inputs)
        motion_slice = _motion_target_slice(
            v2v_concat_mode=v2v_concat_mode,
            input_latents=input_latents,
            num_domains=1,
        )
        return _apply_explicit_motion_loss_if_enabled(
            diffusion_loss,
            pipe=pipe,
            inputs=inputs,
            timestep_id=timestep_id,
            noisy_latents=noisy_latents,
            noise_pred=noise_pred,
            motion_slice=motion_slice,
        )

    noise = make_v2v_target_latents(
        getattr(pipe, "dit", None),
        input_latents,
        mode=inputs.get("v2v_target_latent_init_mode", "gaussian"),
        init_std=_as_float(inputs.get("v2v_target_latent_init_std"), 0.02),
        noise_std=_as_float(inputs.get("v2v_target_latent_noise_std"), 0.0),
    )
    noisy_latents = add_noise_with_first_frame_offset(
        pipe.scheduler,
        input_latents,
        noise,
        timestep,
        first_frame_noise_offset_steps=int(inputs.get("v2v_first_frame_noise_offset_steps", 0)),
    )
    training_target = pipe.scheduler.training_target(input_latents, noise, timestep)

    # Determine number of domains based on multi-modality mode
    num_domains = 4 if bool(multimodality_track_depth) else (3 if (multimodality_nvs or multimodality_tracking) else 2)

    # RGB condition: clean by default. --input_video_noise_strength > 0 noises it VidFM3D-style
    # (scheduler.add_noise at the derived timestep; 0.75 -> t~750, their geometry-probe regime) so the
    # pretrained Wan backbone sees its in-distribution noisy-latent input. 0.0 returns input_latents
    # unchanged (byte-identical to the old clean path). Same knob as the dual-stream track-token path.
    rgb_cond = _noise_input_video_latents(
        pipe, input_latents,
        _as_float(inputs.get("input_video_noise_strength"), 0.0),
        inputs.get("input_video_noise_random_max", 500),
    )
    # Keep conditioning (source RGB) clean and compute loss on targets
    if v2v_concat_mode == "frame":
        if noisy_latents.shape[2] % num_domains != 0:
            raise ValueError(f"V2V frame mode with {num_domains} domains expects frame length divisible by {num_domains}, got T={noisy_latents.shape[2]}.")
        split = noisy_latents.shape[2] // num_domains
        # Restore source RGB (clean, or noised per --input_video_noise_strength)
        noisy_latents[:, :, :split] = rgb_cond[:, :, :split]
        # Compute loss on target domains (remaining)
        pred_slice = (slice(None), slice(None), slice(split, None), Ellipsis)
    else:  # width mode
        if noisy_latents.shape[4] % num_domains != 0:
            raise ValueError(f"V2V width mode with {num_domains} domains expects width divisible by {num_domains}, got W={noisy_latents.shape[4]}.")
        split = noisy_latents.shape[4] // num_domains
        # Restore source RGB (clean, or noised per --input_video_noise_strength)
        noisy_latents[:, :, :, :, :split] = rgb_cond[:, :, :, :, :split]
        # Compute loss on target domains (remaining)
        if num_domains == 3:
            # 3 domains: [source | target_1 | target_2]
            # Loss on both target domains (middle 1/3 + right 1/3)
            pred_slice = (slice(None), slice(None), slice(None), slice(None), slice(split, None))
        else:
            # 2 domains: [source_rgb | target_rgb]
            # Loss on target_rgb only (right half)
            pred_slice = (slice(None), slice(None), slice(None), slice(None), slice(split, None))

    inputs["latents"] = noisy_latents
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep)
    pred_target = noise_pred[pred_slice].float()
    gt_target = training_target[pred_slice].float()
    # --- Channel-concat multi-modal loss: per-modality channel masking ---
    _channel_concat = bool(inputs.get("channel_concat", False))
    _channel_modalities = inputs.get("channel_modalities") or []
    _num_channel_modalities = int(inputs.get("num_channel_modalities", 0))
    _needs_channel_modality_masking = (
        _channel_concat
        and _num_channel_modalities >= 2
        and v2v_concat_mode == "width"
    )
    if _needs_channel_modality_masking:
        # Target half: (B, N*C_vae, T', H', W')
        # Split channels into per-modality groups of C_vae each.
        c_vae = pred_target.shape[1] // _num_channel_modalities
        loss_weights = torch.ones_like(pred_target)

        for m_idx, mod_name in enumerate(_channel_modalities):
            ch_start = m_idx * c_vae
            ch_end = (m_idx + 1) * c_vae
            if mod_name == "rgb":
                pass  # weight=1.0, always supervised
            elif mod_name == "depth":
                depth_loss_mask = _coerce_sample_weight_vector(
                    inputs.get("depth_loss_mask"),
                    batch=int(pred_target.shape[0]),
                    device=pred_target.device,
                    dtype=pred_target.dtype,
                    default=1.0,
                )
                loss_weights[:, ch_start:ch_end] = depth_loss_mask.view(-1, 1, 1, 1, 1)
            elif mod_name == "residual_track":
                track_video_loss_mask = _coerce_sample_weight_vector(
                    inputs.get("track_video_loss_mask"),
                    batch=int(pred_target.shape[0]),
                    device=pred_target.device,
                    dtype=pred_target.dtype,
                    default=1.0,
                )
                loss_weights[:, ch_start:ch_end] = track_video_loss_mask.view(-1, 1, 1, 1, 1)

        sq_err = (pred_target - gt_target) ** 2
        diffusion_loss = sq_err.mul(loss_weights).sum() / loss_weights.sum().clamp_min(1.0)
        diffusion_loss = diffusion_loss * pipe.scheduler.training_weight(timestep)
        diffusion_loss = _apply_latent_diffusion_loss_weight(diffusion_loss, inputs)

        # Log per-modality losses for diagnostics
        metrics = {}
        for m_idx, mod_name in enumerate(_channel_modalities):
            ch_start = m_idx * c_vae
            ch_end = (m_idx + 1) * c_vae
            mod_loss = sq_err[:, ch_start:ch_end].mean().item()
            metrics[f"loss/{mod_name}"] = mod_loss

        motion_slice = _motion_target_slice(
            v2v_concat_mode=v2v_concat_mode,
            input_latents=input_latents,
            num_domains=num_domains,
        )
        base_result = _apply_explicit_motion_loss_if_enabled(
            diffusion_loss,
            pipe=pipe,
            inputs=inputs,
            timestep_id=timestep_id,
            noisy_latents=noisy_latents,
            noise_pred=noise_pred,
            motion_slice=motion_slice,
        )
        if isinstance(base_result, tuple):
            loss, existing_metrics = base_result
            existing_metrics.update(metrics)
            return loss, existing_metrics
        return base_result, metrics

    # --- Legacy width-concat multi-domain loss ---
    _needs_domain_masking = (
        v2v_concat_mode == "width"
        and num_domains >= 3
        and (multimodality_nvs or multimodality_tracking or multimodality_track_depth)
    )
    if _needs_domain_masking:
        track_video_loss_mask = _coerce_sample_weight_vector(
            inputs.get("track_video_loss_mask"),
            batch=int(pred_target.shape[0]),
            device=pred_target.device,
            dtype=pred_target.dtype,
            default=1.0,
        )
        track_loss_mask = _coerce_sample_weight_vector(
            inputs.get("track_loss_mask"),
            batch=int(pred_target.shape[0]),
            device=pred_target.device,
            dtype=pred_target.dtype,
            default=1.0,
        )
        loss_weights = torch.ones_like(pred_target)
        # pred_target covers domains 1..N (source excluded).
        if multimodality_nvs and num_domains == 3:
            # 3-domain NVS: [target_rgb | target_depth]
            # Domain 1 (target_rgb): always supervised → weight=1
            # Domain 2 (target_depth): use depth_loss_mask (has_depth flag)
            depth_loss_mask = _coerce_sample_weight_vector(
                inputs.get("depth_loss_mask"),
                batch=int(pred_target.shape[0]),
                device=pred_target.device,
                dtype=pred_target.dtype,
                default=1.0,
            )
            loss_weights[..., split:] = depth_loss_mask.view(-1, 1, 1, 1, 1)
        elif (multimodality_tracking or multimodality_track_depth) and num_domains == 3:
            # 3-domain tracking: [target_rgb | target_track]
            loss_weights[..., :split] = track_loss_mask.view(-1, 1, 1, 1, 1)
            loss_weights[..., split:] = track_video_loss_mask.view(-1, 1, 1, 1, 1)
        elif num_domains == 4:
            # 4-domain target: [target_rgb | target_track | target_depth]
            # Each domain is split-wide in the width dimension
            w_total = pred_target.shape[-1]
            w_third = w_total // 3
            # Domain 1 (target_rgb): always supervised → weight=1
            # Domain 2 (target_track): use track_video_loss_mask
            loss_weights[..., w_third:2*w_third] = track_video_loss_mask.view(-1, 1, 1, 1, 1)
            # Domain 3 (target_depth): use depth_loss_mask (has_depth flag)
            depth_loss_mask = _coerce_sample_weight_vector(
                inputs.get("depth_loss_mask"),
                batch=int(pred_target.shape[0]),
                device=pred_target.device,
                dtype=pred_target.dtype,
                default=1.0,
            )
            loss_weights[..., 2*w_third:] = depth_loss_mask.view(-1, 1, 1, 1, 1)
        sq_err = (pred_target - gt_target) ** 2
        diffusion_loss = sq_err.mul(loss_weights).sum() / loss_weights.sum().clamp_min(1.0)
    else:
        diffusion_loss = torch.nn.functional.mse_loss(pred_target, gt_target)
    diffusion_loss = diffusion_loss * pipe.scheduler.training_weight(timestep)
    diffusion_loss = _apply_latent_diffusion_loss_weight(diffusion_loss, inputs)
    motion_slice = _motion_target_slice(
        v2v_concat_mode=v2v_concat_mode,
        input_latents=input_latents,
        num_domains=num_domains,
    )
    return _apply_explicit_motion_loss_if_enabled(
        diffusion_loss,
        pipe=pipe,
        inputs=inputs,
        timestep_id=timestep_id,
        noisy_latents=noisy_latents,
        noise_pred=noise_pred,
        motion_slice=motion_slice,
    )


def DirectDistillLoss(pipe: BasePipeline, **inputs):
    pipe.scheduler.set_timesteps(inputs["num_inference_steps"])
    pipe.scheduler.training = True
    models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
    for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
        timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
        noise_pred = pipe.model_fn(**models, **inputs, timestep=timestep, progress_id=progress_id)
        inputs["latents"] = pipe.step(pipe.scheduler, progress_id=progress_id, noise_pred=noise_pred, **inputs)
    loss = torch.nn.functional.mse_loss(inputs["latents"].float(), inputs["input_latents"].float())
    return loss


class TrajectoryImitationLoss(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.initialized = False

    def initialize(self, device):
        import lpips # TODO: remove it
        self.loss_fn = lpips.LPIPS(net='alex').to(device)
        self.initialized = True

    def fetch_trajectory(self, pipe: BasePipeline, timesteps_student, inputs_shared, inputs_posi, inputs_nega, num_inference_steps, cfg_scale):
        trajectory = [inputs_shared["latents"].clone()]

        pipe.scheduler.set_timesteps(num_inference_steps, target_timesteps=timesteps_student)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
            noise_pred = pipe.cfg_guided_model_fn(
                pipe.model_fn, cfg_scale,
                inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id
            )
            inputs_shared["latents"] = pipe.step(pipe.scheduler, progress_id=progress_id, noise_pred=noise_pred.detach(), **inputs_shared)

            trajectory.append(inputs_shared["latents"].clone())
        return pipe.scheduler.timesteps, trajectory

    def align_trajectory(self, pipe: BasePipeline, timesteps_teacher, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, num_inference_steps, cfg_scale):
        loss = 0
        pipe.scheduler.set_timesteps(num_inference_steps, training=True)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)

            progress_id_teacher = torch.argmin((timesteps_teacher - timestep).abs())
            inputs_shared["latents"] = trajectory_teacher[progress_id_teacher]

            noise_pred = pipe.cfg_guided_model_fn(
                pipe.model_fn, cfg_scale,
                inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id
            )

            sigma = pipe.scheduler.sigmas[progress_id]
            sigma_ = 0 if progress_id + 1 >= len(pipe.scheduler.timesteps) else pipe.scheduler.sigmas[progress_id + 1]
            if progress_id + 1 >= len(pipe.scheduler.timesteps):
                latents_ = trajectory_teacher[-1]
            else:
                progress_id_teacher = torch.argmin((timesteps_teacher - pipe.scheduler.timesteps[progress_id + 1]).abs())
                latents_ = trajectory_teacher[progress_id_teacher]

            target = (latents_ - inputs_shared["latents"]) / (sigma_ - sigma)
            loss = loss + torch.nn.functional.mse_loss(noise_pred.float(), target.float()) * pipe.scheduler.training_weight(timestep)
        return loss

    def compute_regularization(self, pipe: BasePipeline, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, num_inference_steps, cfg_scale):
        inputs_shared["latents"] = trajectory_teacher[0]
        pipe.scheduler.set_timesteps(num_inference_steps)
        models = {name: getattr(pipe, name) for name in pipe.in_iteration_models}
        for progress_id, timestep in enumerate(pipe.scheduler.timesteps):
            timestep = timestep.unsqueeze(0).to(dtype=pipe.torch_dtype, device=pipe.device)
            noise_pred = pipe.cfg_guided_model_fn(
                pipe.model_fn, cfg_scale,
                inputs_shared, inputs_posi, inputs_nega,
                **models, timestep=timestep, progress_id=progress_id
            )
            inputs_shared["latents"] = pipe.step(pipe.scheduler, progress_id=progress_id, noise_pred=noise_pred.detach(), **inputs_shared)

        image_pred = pipe.vae_decoder(inputs_shared["latents"])
        image_real = pipe.vae_decoder(trajectory_teacher[-1])
        loss = self.loss_fn(image_pred.float(), image_real.float())
        return loss

    def forward(self, pipe: BasePipeline, inputs_shared, inputs_posi, inputs_nega):
        if not self.initialized:
            self.initialize(pipe.device)
        with torch.no_grad():
            pipe.scheduler.set_timesteps(8)
            timesteps_teacher, trajectory_teacher = self.fetch_trajectory(inputs_shared["teacher"], pipe.scheduler.timesteps, inputs_shared, inputs_posi, inputs_nega, 50, 2)
            timesteps_teacher = timesteps_teacher.to(dtype=pipe.torch_dtype, device=pipe.device)
        loss_1 = self.align_trajectory(pipe, timesteps_teacher, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, 8, 1)
        loss_2 = self.compute_regularization(pipe, trajectory_teacher, inputs_shared, inputs_posi, inputs_nega, 8, 1)
        loss = loss_1 + loss_2
        return loss
