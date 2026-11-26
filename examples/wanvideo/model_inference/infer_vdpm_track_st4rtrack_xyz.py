"""
Run VDPM dense tracking inference on St4RTrack benchmark videos.

Default backbone is Wan2.2-TI2V-5B; can be overridden via
--model_paths / --model_id_with_origin_paths.

This script:
1) Loads RGB + Stream3R-predicted xyz_video_cond (world points / common_scale).
2) Runs the VDPM tracking model to predict a dense query-anchored track field.
3) Denormalizes the predicted track to metric (world) XYZ using xyz_video_cond stats (no GT leakage).
4) Saves predictions as:
     <output_root>/<data_type>/<video_name>.npz  with key `pred_track` (T,H,W,3)

The output is compatible with:
  bash scripts/eval/common/eval_st4rtrack_benchmark_from_npz.sh <output_root>
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Iterable

os.environ.setdefault("TRACK4D_FLASH_ATTN_PROVIDER", "fa2")
os.environ.setdefault("DISABLE_FLASH_ATTN_3", "1")

from scripts.train.attention_provider import configure_attention_provider

configure_attention_provider()

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

from diffsynth.core import ModelConfig
from diffsynth.core.data.stream3r_adapter import Stream3RDatasetAdapter
from diffsynth.diffusion.v2v_target_latents import ensure_v2v_target_latent_token
from diffsynth.pipelines.wan_video_v2v import WanVideoPipeline
from diffsynth.utils.geometry import (
    compute_signed_log_quantiles,
    denormalize_residual_asinh_fixed_range,
    denormalize_track_signed_log,
    normalize_track_signed_log,
)
from diffsynth.utils.data import save_video
from diffsynth.models.wan_video_camera_controller import initialize_camera_control_adapter

from inference_defaults import (
    DEFAULT_NEGATIVE_PROMPT,
    CFG_SCALE,
    NUM_INFERENCE_STEPS,
    SIGMA_SHIFT,
    DENOISING_STRENGTH,
    TILED,
    V2V_CONCAT_MODE_VDPM,
    V2V_CHANNEL_PATCH_EMBED_MODE_VDPM,
)
from inference_utils import add_lora_arguments, load_lora_checkpoint, parse_model_configs
from track4d.seeding import index_replay_videos, scoped_video_seed


def _map_to_closest_resolution(
    orig_w: int, orig_h: int, supported: list[tuple[int, int]]
) -> tuple[int, int]:
    """Find the closest supported (W,H) by aspect ratio, then size."""
    orig_aspect = float(orig_w) / max(float(orig_h), 1.0)
    orig_area = float(orig_w * orig_h)
    best, best_score = supported[0], (float("inf"), float("inf"), float("inf"))
    for sw, sh in supported:
        aspect = float(sw) / max(float(sh), 1.0)
        aspect_err = abs(np.log(aspect / orig_aspect))
        area_err = abs(np.log(float(sw * sh) / max(orig_area, 1.0)))
        dim_err = (orig_w - sw) ** 2 + (orig_h - sh) ** 2
        score = (aspect_err, area_err, dim_err)
        if score < best_score:
            best, best_score = (sw, sh), score
    return best


def _iter_gt_videos(st4rtrack_root: Path, data_types: Iterable[str]) -> list[tuple[str, str, Path]]:
    out: list[tuple[str, str, Path]] = []
    for dt in data_types:
        dt_dir = st4rtrack_root / dt
        if not dt_dir.is_dir():
            continue
        for p in sorted(dt_dir.glob("*.npz")):
            out.append((dt, p.stem, p))
    return out


def _compute_stream3r_common_scale_from_world_points(
    world_points_thw3: np.ndarray,
    world_points_conf_thw: np.ndarray | None,
    *,
    scale_stat: str,
    query_idx: int,
) -> tuple[float, np.ndarray, np.ndarray]:
    world_points = torch.from_numpy(np.asarray(world_points_thw3)).float()
    valid_mask = torch.isfinite(world_points).all(dim=-1)
    if world_points_conf_thw is not None:
        conf = torch.from_numpy(np.asarray(world_points_conf_thw)).float()
        valid_mask = valid_mask & torch.isfinite(conf) & (conf >= 0.0)

    if str(scale_stat) in {"dynamic_mean", "dynamic_q60"}:
        # Oracle dynamic_mean at inference: approximate the dynamic mask from
        # the per-frame world_points trajectory.  This is not identical to the
        # GT-track-based mask used during training (camera parallax leaks in),
        # but it is the best proxy available without GT tracks.
        from diffsynth.utils.geometry import compute_dynamic_mask, compute_dynamic_common_scale
        qidx = int(max(0, min(int(query_idx), int(world_points.shape[0]) - 1)))
        dyn_mask = compute_dynamic_mask(world_points, threshold=0.01)
        dynamic_reduce_stat = "query_p60" if str(scale_stat) == "dynamic_q60" else "mean"
        common_scale = compute_dynamic_common_scale(
            world_points[qidx], valid_mask[qidx], dyn_mask, reduce_stat=dynamic_reduce_stat,
        )
    elif str(scale_stat).startswith("query_"):
        qidx = int(max(0, min(int(query_idx), int(world_points.shape[0]) - 1)))
        pts_list = [world_points[qidx:qidx + 1]]
        valid_list = [valid_mask[qidx:qidx + 1]]
        common_scale = Stream3RDatasetAdapter._compute_common_scale_from_points(
            pts_list, valid_list, scale_stat=str(scale_stat),
        )
    else:
        pts_list = [world_points]
        valid_list = [valid_mask]
        common_scale = Stream3RDatasetAdapter._compute_common_scale_from_points(
            pts_list, valid_list, scale_stat=str(scale_stat),
        )

    common_scale = float(common_scale) if float(common_scale) > 0 else 1.0
    xyz_cthw = (world_points / float(common_scale)).permute(3, 0, 1, 2).contiguous().cpu().numpy().astype(np.float32)
    valid_1thw = valid_mask.unsqueeze(0).contiguous().cpu().numpy().astype(np.uint8)
    return common_scale, xyz_cthw, valid_1thw


def _images_np_to_video_tensor_cthw(
    images_tchw: np.ndarray,
    *,
    height: int,
    width: int,
    device: str,
) -> torch.Tensor:
    """
    Convert Stream3R `images` (T,3,H,W) float in [0,1] to a WanVideoPipeline-compatible
    tensor input_video (3,T,H,W) in [-1,1], resized by simple bilinear resize (no crop).

    Important: Passing a tensor avoids WanVideoPipeline's list-input preprocessing which
    does resize-to-cover + center-crop. The St4RTrack evaluator assumes a pure resize
    (separate x/y scaling) from the GT image grid, so we must not crop.
    """
    arr = np.asarray(images_tchw)
    if arr.ndim != 4 or arr.shape[1] != 3:
        raise ValueError(f"Expected images (T,3,H,W), got {arr.shape}")
    vid_tchw = torch.from_numpy(arr).to(device=device, dtype=torch.float32)
    vid_tchw = vid_tchw.clamp(0.0, 1.0)
    if tuple(vid_tchw.shape[2:]) != (int(height), int(width)):
        vid_tchw = F.interpolate(vid_tchw, size=(int(height), int(width)), mode="bilinear", align_corners=False)
    vid_tchw = vid_tchw * 2.0 - 1.0  # [-1,1]
    return vid_tchw.permute(1, 0, 2, 3).contiguous()  # (3,T,H,W)


def _resize_xyz_and_mask(
    xyz_cthw: torch.Tensor,
    mask_1thw: torch.Tensor | None,
    *,
    height: int,
    width: int,
    xyz_resize_mode: str = "bilinear",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    if xyz_cthw.ndim != 4 or xyz_cthw.shape[0] != 3:
        raise ValueError(f"Expected xyz (3,T,H,W), got {tuple(xyz_cthw.shape)}")
    _c, t, h, w = xyz_cthw.shape
    if (h, w) == (int(height), int(width)):
        return xyz_cthw, mask_1thw

    xyz_tchw = xyz_cthw.permute(1, 0, 2, 3).contiguous()  # (T,3,H,W)
    # Default to bilinear to match DavisStream3RPred preprocessing.
    xyz_mode = str(xyz_resize_mode or "bilinear")
    if xyz_mode == "nearest":
        xyz_tchw = F.interpolate(xyz_tchw, size=(int(height), int(width)), mode="nearest")
    else:
        xyz_tchw = F.interpolate(xyz_tchw, size=(int(height), int(width)), mode="bilinear", align_corners=False)
    xyz_cthw_resized = xyz_tchw.permute(1, 0, 2, 3).contiguous()

    mask_resized = None
    if mask_1thw is not None:
        if mask_1thw.ndim != 4 or mask_1thw.shape[0] != 1 or mask_1thw.shape[1] != t:
            raise ValueError(f"Expected mask (1,T,H,W), got {tuple(mask_1thw.shape)}")
        mask_t1hw = mask_1thw.permute(1, 0, 2, 3).float().contiguous()  # (T,1,H,W)
        mask_t1hw = F.interpolate(mask_t1hw, size=(int(height), int(width)), mode="nearest")
        mask_resized = (mask_t1hw > 0.5).to(dtype=torch.bool).permute(1, 0, 2, 3).contiguous()  # (1,T,h,w)

        # Zero invalid xyz to avoid propagating NaNs through quantile/statistics.
        mask_cthw = mask_resized.expand(3, -1, -1, -1)
        xyz_cthw_resized = torch.where(mask_cthw, xyz_cthw_resized, torch.zeros_like(xyz_cthw_resized))

    return xyz_cthw_resized, mask_resized


def _coerce_intrinsics_to_k(intrinsics: np.ndarray, *, width: int, height: int) -> np.ndarray:
    intr = np.asarray(intrinsics, dtype=np.float32)
    if intr.shape == (3, 3):
        return intr
    if intr.shape == (4,):
        fx, fy, cx, cy = [float(v) for v in intr]
        return np.array(
            [
                [fx, 0.0, cx],
                [0.0, fy, cy],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
    if intr.ndim == 3 and intr.shape[1:] == (3, 3):
        return np.asarray(intr[0], dtype=np.float32)
    if intr.ndim == 2 and intr.shape[1] == 4:
        return _coerce_intrinsics_to_k(intr[0], width=width, height=height)
    # Fallback: principal point at center with focal ~= max side length
    f = float(max(int(width), int(height)))
    cx = float(width) * 0.5
    cy = float(height) * 0.5
    return np.array(
        [
            [f, 0.0, cx],
            [0.0, f, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )


def _scale_camera_translation_t44(c2w_t44: np.ndarray, scale: float) -> np.ndarray:
    """Scale only translation column of a (T,4,4) camera trajectory."""
    out = np.asarray(c2w_t44, dtype=np.float32).copy()
    if out.ndim != 3 or out.shape[1:] != (4, 4):
        raise ValueError(f"Expected camera trajectory (T,4,4), got {tuple(out.shape)}")
    out[:, :3, 3] = out[:, :3, 3] * float(scale)
    return out


def _extract_camera_trajectory_from_stream3r_npz(
    data: np.lib.npyio.NpzFile,
    *,
    t_use: int,
    width: int,
    height: int,
    common_scale_override: float | None = None,
) -> dict:
    c2w = None
    c2w_key = None
    camera_key_candidates = (
        ("c2w_opencv_scaled", True),
        ("cam2world_scaled", True),
        ("cam2world_common_scale", True),
        ("c2w_opencv", False),
        ("cam2world", False),
        ("cam2world_pred", False),
    )
    for key, _already_scaled in camera_key_candidates:
        if key in data.files and data[key] is not None:
            c2w = np.asarray(data[key], dtype=np.float32)
            c2w_key = key
            break
    # Fallback: decode from compact pose_enc (absT_quaR format: [tx,ty,tz, qw,qx,qy,qz, ...])
    if c2w is None and "pose_enc" in data.files:
        pe = np.asarray(data["pose_enc"], dtype=np.float32)
        if pe.ndim == 2 and pe.shape[1] >= 7:
            import torch
            from diffsynth.data.stream3r.dust3r.utils.camera import pose_encoding_to_camera
            pe_7 = torch.from_numpy(pe[:, :7]).float()
            c2w = pose_encoding_to_camera(pe_7, pose_encoding_type="absT_quaR").numpy()
            c2w_key = "pose_enc"

    if c2w is None:
        raise KeyError(
            "Missing camera trajectory in NPZ. Tried keys: "
            "c2w_opencv_scaled/cam2world_scaled/cam2world_common_scale/c2w_opencv/cam2world/cam2world_pred/pose_enc. "
            f"Available: {data.files}"
        )

    if c2w.ndim == 2 and c2w.shape == (4, 4):
        c2w = np.repeat(c2w[None], int(t_use), axis=0)
    if c2w.ndim != 3 or c2w.shape[1:] != (4, 4):
        raise ValueError(f"Camera trajectory must be (T,4,4), got {tuple(c2w.shape)}")
    if int(c2w.shape[0]) < int(t_use):
        c2w = np.concatenate([c2w, np.repeat(c2w[-1:,:,:], int(t_use) - int(c2w.shape[0]), axis=0)], axis=0)
    c2w = c2w[: int(t_use)]

    # Ensure camera translation scale matches xyz_video_cond's /common_scale space.
    # If a scaled camera key was not found, scale unscaled trajectory using either:
    # 1) explicit camera_translation_scale_factor, or 2) fallback 1/common_scale.
    scaled_key_set = {"c2w_opencv_scaled", "cam2world_scaled", "cam2world_common_scale"}
    if c2w_key not in scaled_key_set:
        scale_factor = None
        if "camera_translation_scale_factor" in data.files:
            try:
                sf = float(np.array(data["camera_translation_scale_factor"]).reshape(()))
                if np.isfinite(sf) and sf > 0:
                    scale_factor = sf
            except Exception:
                pass
        if scale_factor is None and common_scale_override is not None:
            try:
                cs = float(common_scale_override)
                if np.isfinite(cs) and cs > 0:
                    scale_factor = 1.0 / cs
            except Exception:
                pass
        if scale_factor is None and "common_scale" in data.files:
            try:
                cs = float(np.array(data["common_scale"]).reshape(()))
                if np.isfinite(cs) and cs > 0:
                    scale_factor = 1.0 / cs
            except Exception:
                pass
        if scale_factor is not None and abs(float(scale_factor) - 1.0) > 1e-8:
            c2w = _scale_camera_translation_t44(c2w, float(scale_factor))

    intr = None
    for key in ("intrinsics", "intrinsics_pred", "camera_intrinsics"):
        if key in data.files and data[key] is not None:
            intr = np.asarray(data[key], dtype=np.float32)
            break
    if intr is not None:
        K = _coerce_intrinsics_to_k(intr, width=width, height=height)
    else:
        K = _coerce_intrinsics_to_k(np.array([], dtype=np.float32), width=width, height=height)

    return {
        "c2w_opencv": c2w.astype(np.float32),
        "intrinsics": K.astype(np.float32),
    }


def _zero_module_output(value):
    """Forward-hook helper: replace module output with zeros (preserve structure/dtype/device)."""
    if torch.is_tensor(value):
        return torch.zeros_like(value)
    if isinstance(value, tuple):
        return tuple(_zero_module_output(v) for v in value)
    if isinstance(value, list):
        return [_zero_module_output(v) for v in value]
    if isinstance(value, dict):
        return {k: _zero_module_output(v) for k, v in value.items()}
    return value


def _install_zero_control_patch_embedding_hooks(pipe) -> int:
    """Ablation: zero out dit.control_patch_embedding output without changing architecture."""
    num_hooks = 0
    hook_handles = []
    for name in ("dit", "dit2"):
        model = getattr(pipe, name, None)
        if model is None:
            continue
        module = getattr(model, "control_patch_embedding", None)
        if module is None:
            continue

        def _hook(_module, _inputs, output):
            return _zero_module_output(output)

        hook_handles.append(module.register_forward_hook(_hook))
        num_hooks += 1
        print(f"✓ Ablation enabled: zeroing {name}.control_patch_embedding output")
    if num_hooks > 0:
        setattr(pipe, "_zero_control_patch_embedding_hook_handles", hook_handles)
    return num_hooks




def _track_norm_to_vis_range(track_norm_cthw: torch.Tensor, *, track_xyz_normalization: str, zero_center: bool) -> torch.Tensor:
    """Map training normalized track space to a symmetric [-1,1] range for RGB visualization."""
    norm = str(track_xyz_normalization or "minmax")
    if norm == "minmax" or bool(zero_center):
        return track_norm_cthw.clamp(-1.0, 1.0)
    if norm in ("signed_log_p2_p98", "signed_log_p0_p100"):
        # Map [-1.0, 0.5] -> [-1.0, 1.0]
        return ((track_norm_cthw + 0.25) / 0.75).clamp(-1.0, 1.0)
    return track_norm_cthw.clamp(-1.0, 1.0)


def _xyz_to_rgb_frames(track_norm_cthw: torch.Tensor, valid_mask_thw: torch.Tensor | None, *, track_xyz_normalization: str, zero_center: bool):
    """Visualize normalized XYZ as RGB frames."""
    if track_norm_cthw.ndim != 4 or track_norm_cthw.shape[0] != 3:
        raise ValueError(f"Expected track_norm (3,T,H,W), got {tuple(track_norm_cthw.shape)}")
    _c, t, h, w = track_norm_cthw.shape
    if valid_mask_thw is not None:
        valid_mask_thw = valid_mask_thw.to(dtype=torch.bool)
        if valid_mask_thw.shape != (t, h, w):
            raise ValueError(f"Expected valid_mask (T,H,W)={(t,h,w)}, got {tuple(valid_mask_thw.shape)}")

    frames = []
    for ti in range(int(t)):
        xyz = track_norm_cthw[:, ti]  # (3,H,W)
        xyz_vis = _track_norm_to_vis_range(
            xyz,
            track_xyz_normalization=str(track_xyz_normalization or "minmax"),
            zero_center=bool(zero_center),
        )
        rgb = ((xyz_vis + 1.0) * 127.5).clamp(0, 255).byte()  # (3,H,W)
        rgb_np = rgb.permute(1, 2, 0).cpu().numpy()
        if valid_mask_thw is not None:
            invalid = (~valid_mask_thw[ti]).cpu().numpy()
            rgb_np[invalid] = 0
        from PIL import Image
        frames.append(Image.fromarray(rgb_np))
    return frames


def _video_cthw_to_rgb_frames(video_cthw: torch.Tensor):
    """Convert input_video tensor (3,T,H,W) in [-1,1] to PIL frames."""
    if video_cthw.ndim != 4 or int(video_cthw.shape[0]) != 3:
        raise ValueError(f"Expected video (3,T,H,W), got {tuple(video_cthw.shape)}")
    vid = (video_cthw.permute(1, 2, 3, 0).detach().float() + 1.0) / 2.0
    vid = vid.clamp(0.0, 1.0)
    frames = []
    for ti in range(int(vid.shape[0])):
        arr = (vid[ti].cpu().numpy() * 255.0 + 0.5).astype('uint8')
        frames.append(Image.fromarray(arr))
    return frames


def _compose_labeled_strip_frame(parts: list[Image.Image], labels: list[str]) -> Image.Image:
    if len(parts) != len(labels):
        raise ValueError(f"parts/labels mismatch: {len(parts)} vs {len(labels)}")
    ws = [im.width for im in parts]
    hs = [im.height for im in parts]
    body_w = sum(ws)
    body_h = max(hs)
    footer_h = max(20, min(40, body_h // 9))
    canvas = Image.new("RGB", (body_w, body_h + footer_h), color=(0, 0, 0))
    x0 = 0
    for im in parts:
        canvas.paste(im, (x0, 0))
        x0 += im.width

    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default()
    def _text_size(text: str) -> tuple[int, int]:
        if hasattr(draw, "textbbox"):
            bbox = draw.textbbox((0, 0), text, font=font)
            return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])
        return draw.textsize(text, font=font)
    x0 = 0
    for i, (im, raw_label) in enumerate(zip(parts, labels)):
        col_w = int(im.width)
        x1 = x0 + col_w
        if i > 0:
            draw.line([(x0, body_h), (x0, body_h + footer_h)], fill=(80, 80, 80), width=1)
        text = str(raw_label).replace("_", " ")
        max_text_w = max(12, col_w - 8)
        while len(text) > 3:
            tw, _th = _text_size(text)
            if tw <= max_text_w:
                break
            text = text[:-4] + "..."
        tw, th = _text_size(text)
        tx = x0 + max(2, (col_w - tw) // 2)
        ty = body_h + max(1, (footer_h - th) // 2)
        draw.text((tx, ty), text, fill=(230, 230, 230), font=font)
        x0 = x1
    return canvas


def _condition_query_radius_scale_for_decode(
    *,
    xyz_cthw: torch.Tensor,
    valid_mask_1thw: torch.Tensor | None,
    residual_query_idx: int,
    mode: str,
    quantile: float,
    multiplier: float,
    min_scale: float,
    max_scale: float,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Match training's normalized-delta condition scale for inference decode."""
    if xyz_cthw.ndim != 4 or xyz_cthw.shape[0] != 3:
        raise ValueError(f"Expected xyz_cthw (3,T,H,W), got {tuple(xyz_cthw.shape)}")
    device = xyz_cthw.device
    mode = str(mode or "xyz_query_radius")
    min_scale = float(min_scale)
    max_scale = float(max_scale)
    if mode == "constant":
        return torch.tensor(float(multiplier), device=device, dtype=dtype).clamp(min=min_scale, max=max_scale)
    if mode in {"trackcrafter_seq_zinlier_max", "trackcraft3r_seq_zinlier_max", "seq_zinlier_max"}:
        pts = xyz_cthw.permute(1, 2, 3, 0).reshape(-1, 3).float()
        if valid_mask_1thw is not None:
            valid = valid_mask_1thw[0].reshape(-1).to(device=device, dtype=torch.bool)
            pts = pts[valid]
        pts = pts[torch.isfinite(pts).all(dim=-1)]
        if pts.numel() == 0:
            return torch.tensor(min_scale, device=device, dtype=dtype)
        if int(pts.shape[0]) > 4:
            z = pts[:, 2]
            lo = torch.quantile(z.float(), 0.02)
            hi = torch.quantile(z.float(), 0.98)
            keep = (z >= lo) & (z <= hi)
            if bool(keep.any()):
                pts = pts[keep]
        center = pts.mean(dim=0)
        dist = torch.linalg.norm(pts - center[None], dim=-1)
        scale = dist.max() * float(multiplier)
        return scale.to(device=device, dtype=dtype).clamp(min=min_scale, max=max_scale)
    if mode != "xyz_query_radius":
        raise ValueError(f"Unsupported residual_condition_scale_mode={mode!r}")

    t = int(xyz_cthw.shape[1])
    qidx = int(residual_query_idx)
    if qidx < 0 or qidx >= t:
        raise ValueError(f"residual_query_idx out of range: {qidx} (T={t})")

    xyz_q_hw3 = xyz_cthw[:, qidx].permute(1, 2, 0).contiguous().float()
    if valid_mask_1thw is not None:
        valid_hw = valid_mask_1thw[0, qidx].to(device=device, dtype=torch.bool)
    else:
        valid_hw = torch.isfinite(xyz_q_hw3).all(dim=-1)
    pts = xyz_q_hw3[valid_hw]
    if pts.numel() == 0:
        return torch.tensor(min_scale, device=device, dtype=dtype)
    center = pts.median(dim=0).values
    radius = torch.linalg.norm(pts - center[None, :], dim=-1)
    q = min(max(float(quantile), 0.0), 1.0)
    scale = torch.quantile(radius.float(), q) * float(multiplier)
    return scale.to(device=device, dtype=dtype).clamp(min=min_scale, max=max_scale)


def _direct_residual_target_scale_for_decode(
    *,
    xyz_cthw: torch.Tensor,
    valid_mask_1thw: torch.Tensor | None,
    residual_query_idx: int,
    mode: str,
    dtype: torch.dtype,
    common_scale: float | None = None,
    metric_scale_m: float = 0.1,
) -> torch.Tensor:
    """Match training's direct residual target scale for inference decode."""
    if xyz_cthw.ndim != 4 or xyz_cthw.shape[0] != 3:
        raise ValueError(f"Expected xyz_cthw (3,T,H,W), got {tuple(xyz_cthw.shape)}")
    device = xyz_cthw.device
    mode = str(mode or "none").strip().lower()
    if mode == "metric_constant":
        if common_scale is None or not (float(common_scale) > 0.0):
            raise ValueError("explicit_motion_loss_target_scale_mode='metric_constant' requires common_scale")
        if not (float(metric_scale_m) > 0.0):
            raise ValueError(f"explicit_motion_loss_target_metric_scale_m must be > 0, got {metric_scale_m}")
        return torch.tensor(float(metric_scale_m) / float(common_scale), device=device, dtype=dtype).clamp_min(1e-6)
    if mode in {"", "none", "identity"}:
        return torch.tensor(1.0, device=device, dtype=dtype)
    t = int(xyz_cthw.shape[1])
    qidx = int(residual_query_idx)
    if qidx < 0 or qidx >= t:
        raise ValueError(f"residual_query_idx out of range: {qidx} (T={t})")

    if mode.startswith("query_"):
        pts_hw3 = xyz_cthw[:, qidx].permute(1, 2, 0).contiguous().float()
        if valid_mask_1thw is not None:
            valid = valid_mask_1thw[0, qidx].to(device=device, dtype=torch.bool)
        else:
            valid = torch.isfinite(pts_hw3).all(dim=-1)
        pts = pts_hw3[valid]
    elif mode.startswith("seq_"):
        pts = xyz_cthw.permute(1, 2, 3, 0).reshape(-1, 3).float()
        if valid_mask_1thw is not None:
            valid = valid_mask_1thw[0].reshape(-1).to(device=device, dtype=torch.bool)
            pts = pts[valid]
    else:
        raise ValueError(
            f"Unsupported explicit_motion_loss_target_scale_mode={mode!r}; "
            "expected none, metric_constant, query_center_mean, query_center_p60, "
            "seq_center_mean, seq_zinlier_mean, or seq_zinlier_max."
        )
    pts = pts[torch.isfinite(pts).all(dim=-1)]
    if pts.numel() == 0:
        return torch.tensor(1.0, device=device, dtype=dtype)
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
    return scale.to(device=device, dtype=dtype).clamp_min(1e-6)


def _residual_norm_to_absolute_scaled_cthw(
    *,
    residual_norm_cthw: torch.Tensor,
    xyz_cthw: torch.Tensor,
    residual_query_idx: int,
    residual_zero_center_normalization: bool,
    residual_linear_normalization: bool,
    residual_asinh_normalization: bool,
    residual_asinh_tau: float,
    residual_asinh_range: float,
    residual_log_scale_factor: float,
    xyz_valid_mask_1thw: torch.Tensor | None = None,
    residual_decode_space: str = "legacy",
    track_xyz_quantile_low: float = 0.02,
    track_xyz_quantile_high: float = 0.98,
    residual_condition_scale_mode: str = "xyz_query_radius",
    residual_condition_scale_quantile: float = 0.95,
    residual_condition_scale_multiplier: float = 0.01,
    residual_condition_scale_min: float = 1e-4,
    residual_condition_scale_max: float = 1.0,
    explicit_motion_loss_target_gain: float = 1.0,
    explicit_motion_loss_target_scale_mode: str = "none",
    explicit_motion_loss_target_metric_scale_m: float = 0.1,
    common_scale: float | None = None,
) -> torch.Tensor:
    """
    Convert normalized residual prediction back to absolute track in /common_scale space.
    Formula matches training/inference residual mode: absolute = xyz_query + residual.
    """
    if residual_norm_cthw.ndim != 4 or residual_norm_cthw.shape[0] != 3:
        raise ValueError(f"Expected residual_norm_cthw (3,T,H,W), got {tuple(residual_norm_cthw.shape)}")
    if xyz_cthw.ndim != 4 or xyz_cthw.shape[0] != 3:
        raise ValueError(f"Expected xyz_cthw (3,T,H,W), got {tuple(xyz_cthw.shape)}")
    t = int(xyz_cthw.shape[1])
    qidx = int(residual_query_idx)
    if qidx < 0 or qidx >= t:
        raise ValueError(f"residual_query_idx out of range: {qidx} (T={t})")

    residual_norm_cthw = residual_norm_cthw.float()
    residual_norm_thwc = residual_norm_cthw.permute(1, 2, 3, 0).contiguous()
    decode_space = str(residual_decode_space or "legacy")
    if decode_space == "direct":
        # Track3R-style head output is ALREADY the metric residual (/common_scale).
        # If training expanded the direct residual target with a fixed gain,
        # divide it back here before adding the query pointmap.
        target_gain = float(explicit_motion_loss_target_gain)
        if not (target_gain > 0.0):
            raise ValueError(f"explicit_motion_loss_target_gain must be > 0, got {target_gain}")
        target_scale = _direct_residual_target_scale_for_decode(
            xyz_cthw=xyz_cthw,
            valid_mask_1thw=xyz_valid_mask_1thw,
            residual_query_idx=qidx,
            mode=str(explicit_motion_loss_target_scale_mode),
            dtype=residual_norm_cthw.dtype,
            common_scale=common_scale,
            metric_scale_m=float(explicit_motion_loss_target_metric_scale_m),
        )
        residual_scaled_thwc = (residual_norm_thwc / target_gain) * target_scale
    elif decode_space == "normalized_delta":
        condition_scale = _condition_query_radius_scale_for_decode(
            xyz_cthw=xyz_cthw,
            valid_mask_1thw=xyz_valid_mask_1thw,
            residual_query_idx=qidx,
            mode=str(residual_condition_scale_mode),
            quantile=float(residual_condition_scale_quantile),
            multiplier=float(residual_condition_scale_multiplier),
            min_scale=float(residual_condition_scale_min),
            max_scale=float(residual_condition_scale_max),
            dtype=residual_norm_cthw.dtype,
        )
        residual_scaled_thwc = residual_norm_thwc * condition_scale
    elif decode_space == "signed_log_ratio":
        # Invert the TrackCraft3r difference-of-logs target (explicit_motion_loss_space=
        # signed_log_ratio). Reuse the EXACT training decode context so scale `s` (median
        # ||P|| over z-inlier xyz_cond points) and the query pointmap P_q match training
        # bit-for-bit. Decode (loss.py:1033-1034):
        #   P_abs/s = signed_expm1(pred/K + signed_log(P_q/s)) ; residual = P_abs - P_q.
        from diffsynth.diffusion.loss import (
            _signed_log_ratio_target_and_decode_context as _slr_ctx,
            _signed_expm1,
        )
        k = float(residual_log_scale_factor)
        if not (k > 0.0):
            raise ValueError(f"signed_log_ratio decode requires residual_log_scale_factor>0, got {k}")
        pred_bcthw = residual_norm_cthw.unsqueeze(0)            # (1,3,T,H,W)
        xyz_bcthw = xyz_cthw.unsqueeze(0).float()              # (1,3,T,H,W)
        if xyz_valid_mask_1thw is not None:
            valid_b1thw = xyz_valid_mask_1thw.unsqueeze(0) if xyz_valid_mask_1thw.ndim == 4 else xyz_valid_mask_1thw
        else:
            valid_b1thw = None
        ctx_inputs = {
            "xyz_video_cond": xyz_bcthw,
            "xyz_video_valid_mask": valid_b1thw,
            "track_query_idx": int(qidx),
            "track_xyz_quantile_low": float(track_xyz_quantile_low),
            "track_xyz_quantile_high": float(track_xyz_quantile_high),
        }
        ones_valid = torch.ones(
            (1, 1, t, xyz_cthw.shape[2], xyz_cthw.shape[3]), dtype=torch.bool, device=pred_bcthw.device
        )
        _tgt, _fv, xyz_query, query_log, scale_b1111 = _slr_ctx(
            gt_track_scaled=torch.zeros_like(pred_bcthw),
            gt_valid=ones_valid,
            inputs=ctx_inputs,
            k=k,
        )
        pred_abs_norm = _signed_expm1((pred_bcthw / k) + query_log)
        # residual in /common_scale space; the +xyz_query below restores the absolute track.
        residual_scaled_bcthw = pred_abs_norm * scale_b1111.to(dtype=pred_bcthw.dtype) - xyz_query
        residual_scaled_thwc = residual_scaled_bcthw[0].permute(1, 2, 3, 0).contiguous()
    else:
        if decode_space != "legacy":
            raise ValueError(f"Unsupported residual_decode_space={decode_space!r}")
        k = float(residual_log_scale_factor)
        if bool(residual_linear_normalization) and bool(residual_asinh_normalization):
            raise ValueError("residual_linear_normalization and residual_asinh_normalization are mutually exclusive")
        if bool(residual_linear_normalization):
            if not (k > 0.0):
                k = 1.0
            residual_scaled_thwc = residual_norm_thwc / k
        elif bool(residual_asinh_normalization):
            residual_scaled_thwc = denormalize_residual_asinh_fixed_range(
                residual_norm_thwc,
                tau=float(residual_asinh_tau),
                residual_range=float(residual_asinh_range),
            )
        else:
            zero_center = bool(residual_zero_center_normalization)
            if bool(zero_center):
                # Exact inverse of the README residual target used by
                # signed_log_norm explicit supervision:
                #   target = clamp(sign(r) * log1p(abs(r)) * K, -1, 1)
                # Do not route this through the generic quantile inverse: with
                # ql=-1/qh=1 it introduces an extra 1/2 scale factor.
                k = float(k if k > 0 else 1.0)
                y = residual_norm_thwc / k
                residual_scaled_thwc = torch.sign(y) * torch.expm1(torch.abs(y))
            else:
                params = {
                    "ql": [-1.0, -1.0, -1.0],
                    "qh": [1.0, 1.0, 1.0],
                    "q_low": 0.0,
                    "q_high": 1.0,
                    "zero_center": False,
                    "post_scale": 1.0,
                }
                residual_scaled_thwc = denormalize_track_signed_log(residual_norm_thwc, params)  # (/common_scale)
    xyz_query_scaled_hw3 = xyz_cthw[:, qidx].permute(1, 2, 0).contiguous().float()
    absolute_scaled_thwc = residual_scaled_thwc + xyz_query_scaled_hw3[None, ...]
    return absolute_scaled_thwc.permute(3, 0, 1, 2).contiguous()  # (3,T,H,W)


def _denormalize_pred_with_xyz_stats(
    *,
    pred_norm_cthw: torch.Tensor,  # (3,T,H,W)
    xyz_stats_cthw: torch.Tensor,  # (3,T,H,W) in /common_scale
    valid_mask_1thw: torch.Tensor | None,
    common_scale: float,
    track_xyz_normalization: str,
    track_xyz_quantile_low: float,
    track_xyz_quantile_high: float,
) -> np.ndarray:
    if pred_norm_cthw.ndim != 4 or pred_norm_cthw.shape[0] != 3:
        raise ValueError(f"Expected pred_norm (3,T,H,W), got {tuple(pred_norm_cthw.shape)}")
    if xyz_stats_cthw.ndim != 4 or xyz_stats_cthw.shape[0] != 3:
        raise ValueError(f"Expected xyz_stats (3,T,H,W), got {tuple(xyz_stats_cthw.shape)}")

    mode = str(track_xyz_normalization or "minmax")
    common_scale = float(common_scale) if common_scale and float(common_scale) > 0 else 1.0

    pred_thwc = pred_norm_cthw.permute(1, 2, 3, 0).contiguous().float()

    if valid_mask_1thw is not None:
        valid_thw = valid_mask_1thw[0].to(dtype=torch.bool, device=pred_thwc.device)
    else:
        valid_thw = torch.ones(pred_thwc.shape[:3], dtype=torch.bool, device=pred_thwc.device)

    if mode == "minmax":
        mins = []
        maxs = []
        stats = xyz_stats_cthw.permute(1, 2, 3, 0).contiguous()
        for ch in range(3):
            vals = stats[..., ch][valid_thw]
            if vals.numel() == 0:
                lo, hi = 0.0, 1.0
            else:
                lo = float(vals.amin().item())
                hi = float(vals.amax().item())
            if hi - lo < 1e-6:
                hi = lo + 1e-6
            mins.append(lo)
            maxs.append(hi)
        mins_t = torch.tensor(mins, device=pred_thwc.device, dtype=pred_thwc.dtype).view(1, 1, 1, 3)
        maxs_t = torch.tensor(maxs, device=pred_thwc.device, dtype=pred_thwc.dtype).view(1, 1, 1, 3)
        pred_scaled_thwc = (pred_thwc + 1.0) / 2.0 * (maxs_t - mins_t) + mins_t
    elif mode in ("signed_log_p2_p98", "signed_log_p0_p100"):
        q_low = 0.0 if mode == "signed_log_p0_p100" else float(track_xyz_quantile_low)
        q_high = 1.0 if mode == "signed_log_p0_p100" else float(track_xyz_quantile_high)
        stats_thwc = xyz_stats_cthw.permute(1, 2, 3, 0).contiguous().float()
        ql, qh = compute_signed_log_quantiles(stats_thwc, valid_thw, q_low=q_low, q_high=q_high)
        params = {
            "ql": ql.detach().cpu().tolist(),
            "qh": qh.detach().cpu().tolist(),
            "q_low": q_low,
            "q_high": q_high,
            "zero_center": False,
            "post_scale": 1.0,
        }
        pred_scaled_thwc = denormalize_track_signed_log(pred_thwc, params)
    else:
        raise ValueError(f"Unknown track_xyz_normalization={mode!r}")

    pred_metric_thwc = (pred_scaled_thwc * common_scale).detach().cpu().numpy().astype(np.float32)
    return pred_metric_thwc


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description="VDPM St4RTrack inference (XYZ->track, 256x256x49)")

    parser.add_argument(
        "--st4rtrack_root",
        type=str,
        required=True,
        help="GT root containing {adt_mini,po_mini,pstudio_mini,ds_mini,...}/*.npz (worldtrack_release).",
    )
    parser.add_argument(
        "--stream3r_pred_root",
        type=str,
        required=True,
        help="Stream3R prediction root produced by scripts/stream3r/run_stream3r_st4rtrack.py",
    )
    parser.add_argument(
        "--output_root",
        type=str,
        required=True,
        help="Output root for predictions: <output_root>/<data_type>/<video_name>.npz",
    )
    parser.add_argument(
        "--data_types",
        type=str,
        nargs="+",
        default=["adt_mini", "po_mini", "pstudio_mini", "ds_mini"],
        help="Which St4RTrack subsets to run (trajectory subsets).",
    )

    parser.add_argument("--resolution", type=int, nargs=2, default=[256, 256], help="(W H) output resolution.")
    parser.add_argument("--diverse_resolution", action="store_true", help="Auto-detect per-video resolution from stream3r NPZ and map to closest supported resolution. When set, --resolution is ignored.")
    parser.add_argument(
        "--require_native_resolution_match",
        action="store_true",
        help=(
            "Fail instead of resizing when a Stream3R NPZ grid differs from the target. "
            "Enable this for exact scorecard replay with the square-256 scaffold."
        ),
    )
    parser.add_argument("--supported_resolutions", type=str, nargs="+", default=["256,256"], help="Supported W,H pairs (e.g. '256,256 480,256 352,256'). Only used with --diverse_resolution.")
    parser.add_argument("--num_frames", type=int, default=49, help="Number of frames to run (default: 49).")

    parser.add_argument("--prompt", type=str, default="Generate dense 3D point tracking for this video showing where each pixel's 3D point moves over time.", help="Prompt (typically unused for tracking).")
    parser.add_argument("--negative_prompt", type=str, default="")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--seed_scope",
        choices=["global", "per_dataset"],
        default="global",
        help=(
            "Apply --seed + global video index (legacy) or restart the index for each "
            "dataset. Use per_dataset to reproduce independently launched benchmark subsets."
        ),
    )

    parser.add_argument("--cfg_scale", type=float, default=float(CFG_SCALE))
    parser.add_argument("--v2v_source_cfg_scale", type=float, default=1.0, help="Source-only CFG scale; zero-source branch, text context remains fixed.")
    parser.add_argument("--num_inference_steps", type=int, default=int(NUM_INFERENCE_STEPS))
    parser.add_argument("--sigma_shift", type=float, default=float(SIGMA_SHIFT))
    parser.add_argument("--denoising_strength", type=float, default=float(DENOISING_STRENGTH))

    parser.add_argument("--xyz_resize_mode", type=str, default="bilinear", choices=["nearest", "bilinear"])
    parser.add_argument("--save_videos", action="store_true")
    parser.add_argument("--video_fps", type=int, default=16)
    parser.add_argument("--video_quality", type=int, default=6)
    parser.add_argument(
        "--strip_video_quality",
        type=int,
        default=None,
        help="Quality for width-concatenated inspection strip video. Defaults to --video_quality.",
    )
    parser.add_argument(
        "--track_video_quality",
        type=int,
        default=None,
        help="Quality for predicted tracking video(s). Defaults to --video_quality.",
    )
    parser.add_argument("--video_out_dir", type=str, default="")

    parser.add_argument(
        "--track_xyz_normalization",
        type=str,
        default="signed_log_p2_p98",
        choices=["minmax", "signed_log_p2_p98", "signed_log_p0_p100"],
        help="Must match training.",
    )
    parser.add_argument("--track_xyz_quantile_low", type=float, default=0.02)
    parser.add_argument("--track_xyz_quantile_high", type=float, default=0.98)
    parser.add_argument(
        "--stream3r_common_scale_stat",
        type=str,
        default="mean",
        choices=[
            "mean", "avg_dis", "avg_dist", "average_distance",
            "median", "q02_q98_mean", "q02_q98_median",
            "query_p60", "dynamic_mean", "dynamic_q60",
        ],
        help=(
            "How to recompute Stream3R common_scale from raw world_points before building xyz_video_cond. "
            "'avg_dis'/'avg_dist'/'average_distance' are aliases for 'mean', matching the training adapter."
        ),
    )
    parser.add_argument("--xyz_video_condition_scale", type=float, default=1.0)
    parser.add_argument(
        "--xyz_video_condition_mode",
        type=str,
        default="xyz",
        choices=["xyz", "depth", "none"],
        help="Conditioning mode: 'xyz' (full pointmap), 'depth' (Z-only), 'none' (skip conditioning).",
    )
    parser.add_argument(
        "--v2v_concat_mode",
        type=str,
        default=V2V_CONCAT_MODE_VDPM,
        choices=["frame", "width", "channel"],
        help="V2V latent concat mode. Defaults to the legacy inference default.",
    )
    parser.add_argument(
        "--v2v_channel_patch_embed_mode",
        type=str,
        default=V2V_CHANNEL_PATCH_EMBED_MODE_VDPM,
        choices=["add", "cat"],
        help="Patch embedding mode for channel-concat V2V.",
    )
    parser.add_argument(
        "--v2v_channel_condition_source",
        type=str,
        default="rgb",
        choices=["rgb", "xyz"],
        help="Condition source for channel-concat V2V.",
    )
    parser.add_argument(
        "--v2v_target_latent_init_mode",
        type=str,
        default="gaussian",
        choices=["gaussian", "learned"],
        help="Target latent initialization for V2V inference; must match learned-token checkpoints.",
    )
    parser.add_argument("--v2v_target_latent_init_std", type=float, default=0.02)
    parser.add_argument("--v2v_target_latent_noise_std", type=float, default=0.0)
    parser.add_argument(
        "--frame_independent_vae",
        action="store_true",
        help="Encode/decode each video frame independently so latent T equals RGB T.",
    )
    parser.add_argument(
        "--zero_control_patch_embedding",
        action="store_true",
        help=(
            "Ablation: keep xyz control path/architecture enabled but zero out "
            "dit.control_patch_embedding output via a forward hook."
        ),
    )

    # Residual prediction mode (must match training when enabled)
    parser.add_argument("--predict_track_residual", action="store_true", help="If set, model predicts residual = track - xyz_query (query frame).")
    parser.add_argument("--residual_zero_center_normalization", action="store_true", help="If set with residual mode, uses zero-centered signed-log normalization.")
    parser.add_argument("--residual_linear_normalization", action="store_true", help="If set with residual mode, uses fixed zero-preserving linear normalization (clamp(residual*K,[-1,1])) and inverse by /K.")
    parser.add_argument("--residual_asinh_normalization", action="store_true", help="If set with residual mode, uses fixed zero-preserving asinh normalization. Must match training.")
    parser.add_argument("--residual_asinh_tau", type=float, default=0.05, help="Tau parameter for --residual_asinh_normalization.")
    parser.add_argument("--residual_asinh_range", type=float, default=4.0, help="Residual range parameter for --residual_asinh_normalization.")
    parser.add_argument("--residual_log_scale_factor", type=float, default=1.0, help="Post-log scale factor K for residual mode (y_norm = clamp(signed_log1p(residual_scaled)*K)).")
    parser.add_argument("--residual_query_idx", type=int, default=0, help="Query frame index used for residual definition (default: 0).")
    parser.add_argument(
        "--explicit_motion_loss_target_gain",
        type=float,
        default=1.0,
        help=(
            "Target gain used during direct explicit-motion training. In direct residual "
            "decode, predictions are divided by this value before adding xyz_query."
        ),
    )
    parser.add_argument(
        "--explicit_motion_loss_target_scale_mode",
        type=str,
        default="none",
        choices=[
            "none",
            "query_center_mean",
            "query_center_p60",
            "seq_center_mean",
            "seq_zinlier_mean",
            "seq_zinlier_max",
            "metric_constant",
        ],
        help=(
            "Target scale mode used during direct explicit-motion training. "
            "In direct residual decode, predictions are multiplied by this scale "
            "before adding xyz_query."
        ),
    )
    parser.add_argument(
        "--explicit_motion_loss_target_metric_scale_m",
        type=float,
        default=0.1,
        help="Metric residual unit in meters for --explicit_motion_loss_target_scale_mode metric_constant.",
    )
    parser.add_argument(
        "--residual_decode_space",
        type=str,
        default="legacy",
        choices=["legacy", "normalized_delta", "direct"],
        help=(
            "How to decode residual predictions at inference. 'legacy' uses the "
            "signed-log/linear/asinh inverse. 'normalized_delta' matches "
            "explicit_motion_loss_space=normalized_delta training. 'direct' takes the "
            "decoded head output as the metric residual directly (track3r-style exp_norm "
            "head; pair with --wan_track_decoder_head_output_activation)."
        ),
    )
    parser.add_argument(
        "--wan_track_decoder_head_output_activation",
        type=str,
        default="",
        choices=["", "none", "exp_norm", "signed_expm1"],
        help=(
            "Override the track decoder head output activation after auto-install "
            "(cannot be inferred from the checkpoint — no params). Set exp_norm for "
            "unbounded track3r-style runs; the decode clamp is then auto-skipped."
        ),
    )
    parser.add_argument("--residual_condition_scale_mode", type=str, default="xyz_query_radius",
                        choices=["xyz_query_radius", "constant"])
    parser.add_argument("--residual_condition_scale_quantile", type=float, default=0.95)
    parser.add_argument("--residual_condition_scale_multiplier", type=float, default=0.01)
    parser.add_argument("--residual_condition_scale_min", type=float, default=1e-4)
    parser.add_argument("--residual_condition_scale_max", type=float, default=1.0)
    parser.add_argument(
        "--use_query_frame_impulse_condition",
        action="store_true",
        help="Enable query-frame impulse conditioning (binary impulse video encoded by VAE and concatenated to xyz control latents).",
    )
    parser.add_argument(
        "--use_camera_motion_condition",
        action="store_true",
        help="Enable camera trajectory conditioning from Stream3R NPZ camera trajectory (OpenCV camera space).",
    )
    parser.add_argument(
        "--camera_condition_scale",
        type=float,
        default=1.0,
        help="Scale for camera trajectory conditioning features.",
    )
    parser.add_argument(
        "--multimodality_tracking",
        action="store_true",
        help="Enable joint multimodality tracking diffusion [source_rgb | target_track | target_track_video] (width concat only).",
    )

    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing predictions.")
    parser.add_argument("--limit", type=int, default=0, help="If >0, limit number of videos (debug).")
    parser.add_argument(
        "--start_index",
        type=int,
        default=0,
        help="First video index to process (inclusive), preserving the unsliced replay seed.",
    )
    parser.add_argument(
        "--end_index",
        type=int,
        default=0,
        help="Last video index to process (exclusive); 0 processes through the end.",
    )
    parser.add_argument(
        "--print_resize_info",
        dest="print_resize_info",
        action="store_true",
        help="Print one-time info about Stream3R (H,W)->target resizing (RGB/XYZ/mask). Default: on.",
    )
    parser.add_argument(
        "--no_print_resize_info",
        dest="print_resize_info",
        action="store_false",
        help="Disable one-time Stream3R->target resize info print.",
    )
    parser.set_defaults(print_resize_info=True)

    add_lora_arguments(parser)
    parser.add_argument(
        "--model_paths",
        type=str,
        default=None,
        help="Paths to load models (JSON list). Overrides default model configs.",
    )
    parser.add_argument(
        "--model_id_with_origin_paths",
        type=str,
        default=None,
        help=(
            "Model ID with origin paths, e.g. "
            "Wan-AI/Wan2.1-I2V-14B-480P:diffusion_pytorch_model*.safetensors,... "
            "Comma-separated."
        ),
    )
    parser.add_argument(
        "--tokenizer_path",
        type=str,
        default="",
        help="Local UMT5 tokenizer directory; recommended for local-only inference.",
    )
    parser.add_argument(
        "--redirect_common_files",
        type=int,
        choices=(0, 1),
        default=1,
        help="Set to 0 for a self-contained local Wan model directory.",
    )

    parser.add_argument("--parse_args_only", action="store_true")

    args = parser.parse_args()
    if args.parse_args_only:
        print("[parse-only] RTV inference arguments validated")
        return
    args.stream3r_common_scale_stat = Stream3RDatasetAdapter._canonical_common_scale_stat(
        args.stream3r_common_scale_stat
    )

    st4rtrack_root = Path(args.st4rtrack_root).expanduser()
    stream3r_root = Path(args.stream3r_pred_root).expanduser()
    out_root = Path(args.output_root).expanduser()

    if bool(args.multimodality_tracking) and str(args.v2v_concat_mode) != "width":
        raise NotImplementedError(
            "multimodality_tracking inference is width-concat only. "
            f"Got v2v_concat_mode={args.v2v_concat_mode!r}."
        )

    if not st4rtrack_root.is_dir():
        raise FileNotFoundError(f"--st4rtrack_root not found: {st4rtrack_root}")
    if not stream3r_root.is_dir():
        raise FileNotFoundError(f"--stream3r_pred_root not found: {stream3r_root}")
    out_root.mkdir(parents=True, exist_ok=True)

    diverse_resolution = bool(getattr(args, "diverse_resolution", False))
    supported_resolutions: list[tuple[int, int]] = []
    if diverse_resolution:
        for s in args.supported_resolutions:
            parts = s.split(",")
            if len(parts) != 2:
                raise ValueError(f"Invalid supported_resolutions entry: {s!r}. Expected 'W,H'.")
            supported_resolutions.append((int(parts[0]), int(parts[1])))
        # width/height will be set per-video; use first supported as default for logging
        width, height = supported_resolutions[0]
    else:
        width, height = int(args.resolution[0]), int(args.resolution[1])
    num_frames = int(args.num_frames)

    # Pipeline
    model_configs = None
    if args.model_paths or args.model_id_with_origin_paths:
        model_configs = parse_model_configs(
            model_paths=args.model_paths,
            model_id_with_origin_paths=args.model_id_with_origin_paths,
            device=args.device,
        )
    if not model_configs:
        model_configs = [
            ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="diffusion_pytorch_model*.safetensors"),
            ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth"),
            ModelConfig(model_id="Wan-AI/Wan2.2-TI2V-5B", origin_file_pattern="Wan2.2_VAE.pth"),
        ]
    tokenizer_config = ModelConfig(path=args.tokenizer_path) if args.tokenizer_path else None
    pipe = WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=args.device,
        model_configs=model_configs,
        tokenizer_config=tokenizer_config,
        audio_processor_config=None,
        redirect_common_files=bool(args.redirect_common_files),
    )
    # Ensure control patch embedding exists before loading LoRA (xyz control).
    # Skip when mode="none" — no control latents are produced, so embedding is unused.
    xyz_cond_mode = str(args.xyz_video_condition_mode)
    uses_channel_v2v_condition = str(args.v2v_concat_mode) == "channel"
    if (not uses_channel_v2v_condition) and (
        xyz_cond_mode != "none" or bool(args.use_query_frame_impulse_condition)
    ):
        for name in ("dit", "dit2"):
            model = getattr(pipe, name, None)
            if model is not None and hasattr(model, "ensure_control_patch_embedding"):
                n_controls = int(xyz_cond_mode != "none") + int(bool(args.use_query_frame_impulse_condition))
                vae_z = int(getattr(getattr(getattr(pipe, "vae", None), "model", None), "z_dim", 16))
                dit_in = int(getattr(model, "in_dim", vae_z))
                control_c = max(int(dit_in), int(vae_z) * max(1, n_controls))
                model.ensure_control_patch_embedding(in_channels=control_c)
    if str(args.v2v_target_latent_init_mode or "gaussian").strip().lower() in {"learned", "learned_token"}:
        vae_z = int(getattr(getattr(getattr(pipe, "vae", None), "model", None), "z_dim", 16))
        token = ensure_v2v_target_latent_token(
            pipe.dit,
            channels=vae_z,
            init_std=float(args.v2v_target_latent_init_std),
        )
        print(f"[v2v-target] installed learned target latent token shape={tuple(token.shape)} before checkpoint load")
    if bool(getattr(args, "use_camera_motion_condition", False)):
        for name in ("dit", "dit2"):
            model = getattr(pipe, name, None)
            if model is None:
                continue
            initialize_camera_control_adapter(model, vae=pipe.vae, in_dim_control_adapter=24)
        print("✓ Camera trajectory conditioning adapter initialized (SimpleAdapter)")

    if args.lora_checkpoint:
        if not os.path.isfile(args.lora_checkpoint):
            raise FileNotFoundError(f"--lora_checkpoint not found: {args.lora_checkpoint}")
        load_lora_checkpoint(
            pipe,
            lora_checkpoint_path=args.lora_checkpoint,
            lora_rank=int(args.lora_rank),
            lora_alpha=float(args.lora_alpha),
            require_control_patch_embedding=(xyz_cond_mode != "none" and not uses_channel_v2v_condition),
        )
        # output_activation has no params -> not inferable from the checkpoint;
        # override it here for unbounded (track3r-style) runs so decode applies
        # exp_norm and auto-skips the [-1,1] clamp.
        _head_act = str(getattr(args, "wan_track_decoder_head_output_activation", "") or "")
        if _head_act not in ("", "none"):
            _decoder = getattr(getattr(getattr(pipe, "vae", None), "model", None), "decoder", None)
            _head = getattr(_decoder, "head", None)
            if _decoder is not None and _head is not None and hasattr(_head, "output_activation"):
                _head.output_activation = _head_act
                _decoder.track_decoder_head_output_activation = _head_act
                print(f"[track-head] overrode output_activation={_head_act} (unbounded decode, clamp skipped)")
            else:
                print(f"[track-head][WARN] requested output_activation={_head_act} but no dpt_lite head found")
    else:
        raise ValueError("This script expects --lora_checkpoint (LoRA finetune).")

    if bool(getattr(args, "zero_control_patch_embedding", False)):
        n_zero_hooks = _install_zero_control_patch_embedding_hooks(pipe)
        if n_zero_hooks == 0:
            print("⚠ WARNING: --zero_control_patch_embedding set, but no control_patch_embedding module was found.")

    videos = _iter_gt_videos(st4rtrack_root, args.data_types)
    indexed_videos = index_replay_videos(videos)

    start_index = int(args.start_index)
    end_index = int(args.end_index)
    if start_index < 0:
        raise ValueError(f"--start_index must be >= 0, got {start_index}")
    if end_index < 0:
        raise ValueError(f"--end_index must be >= 0, got {end_index}")
    if end_index > 0 and end_index < start_index:
        raise ValueError(
            f"--end_index must be 0 or >= --start_index, got {end_index} < {start_index}"
        )
    indexed_videos = indexed_videos[start_index : end_index or None]
    if int(args.limit) > 0:
        indexed_videos = indexed_videos[: int(args.limit)]

    print("==========================================")
    print("VDPM St4RTrack inference (XYZ->track)")
    print("==========================================")
    print(f"st4rtrack_root:      {st4rtrack_root}")
    print(f"stream3r_pred_root:  {stream3r_root}")
    print(f"output_root:         {out_root}")
    print(f"data_types:          {list(args.data_types)}")
    if diverse_resolution:
        print(f"resolution:          diverse (supported: {supported_resolutions})")
    else:
        print(f"resolution:          {width}x{height}")
    print(f"num_frames:          {num_frames}")
    print(f"track_norm:          {args.track_xyz_normalization} ({args.track_xyz_quantile_low},{args.track_xyz_quantile_high})")
    print(f"stream3r_scale_stat: {args.stream3r_common_scale_stat}")
    print(f"xyz_scale:           {float(args.xyz_video_condition_scale)}")
    if bool(args.predict_track_residual):
        print(f"residual_decode:     {args.residual_decode_space}")
        if str(args.residual_decode_space) == "normalized_delta":
            print(
                "condition_scale:     "
                f"{args.residual_condition_scale_mode} "
                f"q={args.residual_condition_scale_quantile} "
                f"x={args.residual_condition_scale_multiplier} "
                f"clamp=[{args.residual_condition_scale_min},{args.residual_condition_scale_max}]"
            )
    print(f"zero_ctrl_patch:     {bool(getattr(args, 'zero_control_patch_embedding', False))}")
    print(f"cfg_scale:           {float(args.cfg_scale)}")
    print(f"num_inference_steps: {int(args.num_inference_steps)}")
    print(f"sigma_shift:         {float(args.sigma_shift)}")
    print(f"denoising_strength:  {float(args.denoising_strength)}")
    print(f"seed_scope:          {args.seed_scope} (base={int(args.seed)})")
    print(f"camera_trajectory:   {bool(getattr(args, 'use_camera_motion_condition', False))}")
    print(f"multimodal_track:    {bool(getattr(args, 'multimodality_tracking', False))}")
    print(f"video_index_range:   [{start_index}, {end_index or 'end'})")
    print(f"videos:              {len(indexed_videos)}")
    print("==========================================")

    printed_resize = False
    for video_idx, dataset_video_idx, video in tqdm(indexed_videos, desc="St4RTrack videos"):
        data_type, video_name, _gt_path = video
        video_seed = scoped_video_seed(
            args.seed,
            global_video_index=video_idx,
            dataset_video_index=dataset_video_idx,
            seed_scope=args.seed_scope,
        )
        pred_path = out_root / data_type / f"{video_name}.npz"
        pred_path.parent.mkdir(parents=True, exist_ok=True)
        if pred_path.exists() and (not bool(args.overwrite)):
            continue

        stream_path = stream3r_root / data_type / f"{video_name}.npz"
        if not stream_path.is_file():
            print(f"[WARN] Missing Stream3R NPZ, skipping: {stream_path}")
            continue

        d = np.load(str(stream_path), allow_pickle=True)
        if "xyz_video_cond" not in d.files or "images" not in d.files or "common_scale" not in d.files:
            print(f"[WARN] Stream3R NPZ missing required keys, skipping: {stream_path} keys={d.files}")
            continue

        images_np = d["images"]  # (T,3,H,W) float in [0,1]
        if "world_points" in d.files:
            common_scale, xyz_np, mask_np = _compute_stream3r_common_scale_from_world_points(
                d["world_points"],
                d["world_points_conf"] if "world_points_conf" in d.files else None,
                scale_stat=str(args.stream3r_common_scale_stat),
                query_idx=int(getattr(args, "residual_query_idx", 0)),
            )
        else:
            xyz_np = d["xyz_video_cond"]  # (3,T,H,W) in /common_scale space
            common_scale = float(np.array(d["common_scale"]).reshape(()))
            mask_np = d["xyz_video_valid_mask"] if "xyz_video_valid_mask" in d.files else None

        # Per-video diverse resolution: detect native size and map to closest supported.
        if diverse_resolution:
            native_h, native_w = int(images_np.shape[2]), int(images_np.shape[3])
            width, height = _map_to_closest_resolution(native_w, native_h, supported_resolutions)
            print(f"[DiverseReso] {data_type}/{video_name}: native {native_w}x{native_h} -> target {width}x{height}")

        native_h, native_w = int(images_np.shape[2]), int(images_np.shape[3])
        if bool(args.require_native_resolution_match) and (
            native_h != int(height) or native_w != int(width)
        ):
            raise ValueError(
                "Stream3R input-grid mismatch for exact replay: "
                f"{stream_path} has {native_w}x{native_h}, expected {int(width)}x{int(height)}. "
                "Use the scaffold computed directly from square-256 benchmark videos; "
                "post-resizing the short-side cache is not equivalent."
            )

        # Trim to requested T
        t_avail = int(min(images_np.shape[0], xyz_np.shape[1]))
        t_use = int(min(num_frames, t_avail))
        images_np = images_np[:t_use]
        xyz_np = xyz_np[:, :t_use]
        if mask_np is not None:
            mask_np = mask_np[:, :t_use] if mask_np.ndim == 4 else mask_np[:t_use]

        # One-time resize info print (Stream3R grid -> target grid).
        if bool(getattr(args, "print_resize_info", True)) and (not printed_resize):
            hs, ws = int(images_np.shape[2]), int(images_np.shape[3])
            if (hs, ws) != (int(height), int(width)):
                print(
                    f"[Resize] Stream3R grid {hs}x{ws} -> target {int(height)}x{int(width)} "
                    f"(rgb=bilinear, xyz={str(args.xyz_resize_mode)}, mask=nearest)"
                )
            else:
                print(f"[Resize] Stream3R grid already matches target: {hs}x{ws}")
            printed_resize = True

        # RGB conditioning video tensor (3,T,H,W) in [-1,1] (no crop)
        video_cthw = _images_np_to_video_tensor_cthw(images_np, height=height, width=width, device=args.device)

        # xyz + mask tensors
        xyz_cthw = torch.from_numpy(np.asarray(xyz_np)).to(device=args.device, dtype=torch.float32)
        if mask_np is None:
            mask_1thw = None
        else:
            mask_arr = np.asarray(mask_np)
            if mask_arr.ndim == 4:
                mask_1thw = torch.from_numpy(mask_arr.astype(np.uint8)).to(device=args.device) > 0
            elif mask_arr.ndim == 3:
                mask_1thw = (torch.from_numpy(mask_arr.astype(np.uint8)).to(device=args.device) > 0).unsqueeze(0)
            else:
                raise ValueError(f"Unexpected xyz_video_valid_mask shape: {mask_arr.shape}")

        xyz_cthw, mask_1thw = _resize_xyz_and_mask(
            xyz_cthw,
            mask_1thw,
            height=height,
            width=width,
            xyz_resize_mode=str(args.xyz_resize_mode),
        )

        source_camera = None
        target_camera = None
        if bool(getattr(args, "use_camera_motion_condition", False)):
            camera_dict = _extract_camera_trajectory_from_stream3r_npz(
                d,
                t_use=int(t_use),
                width=int(width),
                height=int(height),
                common_scale_override=float(common_scale),
            )
            source_camera = dict(camera_dict)
            target_camera = dict(camera_dict)

        # Inference
        pipe_output = pipe(
            prompt=str(args.prompt),
            negative_prompt=str(args.negative_prompt),
            input_video=video_cthw,
            use_xyz_video_condition=True,
            xyz_video_cond=xyz_cthw,
            xyz_video_valid_mask=mask_1thw,
            xyz_video_condition_scale=float(args.xyz_video_condition_scale),
            xyz_video_condition_mode=str(args.xyz_video_condition_mode),
            use_query_frame_impulse_condition=bool(args.use_query_frame_impulse_condition),
            track_query_idx=int(args.residual_query_idx),
            track_xyz_normalization=str(args.track_xyz_normalization),
            track_xyz_quantile_low=float(args.track_xyz_quantile_low),
            track_xyz_quantile_high=float(args.track_xyz_quantile_high),
            predict_track_residual=bool(args.predict_track_residual),
            residual_zero_center_normalization=bool(args.residual_zero_center_normalization),
            residual_linear_normalization=bool(args.residual_linear_normalization),
            residual_asinh_normalization=bool(args.residual_asinh_normalization),
            residual_asinh_tau=float(args.residual_asinh_tau),
            residual_asinh_range=float(args.residual_asinh_range),
            residual_log_scale_factor=float(args.residual_log_scale_factor),
            xyz_video_ref_track=xyz_cthw,
            xyz_video_ref_valid_mask=(mask_1thw if mask_1thw is not None else None),
            v2v_concat_mode=str(args.v2v_concat_mode),
            v2v_channel_patch_embed_mode=str(args.v2v_channel_patch_embed_mode),
            v2v_channel_condition_source=str(args.v2v_channel_condition_source),
            v2v_target_latent_init_mode=str(args.v2v_target_latent_init_mode),
            v2v_target_latent_init_std=float(args.v2v_target_latent_init_std),
            v2v_target_latent_noise_std=float(args.v2v_target_latent_noise_std),
            frame_independent_vae=bool(args.frame_independent_vae),
            denoising_strength=float(args.denoising_strength),
            seed=video_seed,
            rand_device="cpu",
            height=int(height),
            width=int(width),
            num_frames=int(t_use),
            cfg_scale=float(args.cfg_scale),
            v2v_source_cfg_scale=float(args.v2v_source_cfg_scale),
            num_inference_steps=int(args.num_inference_steps),
            sigma_shift=float(args.sigma_shift),
            tiled=TILED,
            tile_size=(30, 52),
            tile_stride=(15, 26),
            source_camera=source_camera,
            target_camera=target_camera,
            camera_injection_mode="projector",
            camera_plucker_encoder_mode="control_adapter",
            camera_condition_scale=float(getattr(args, "camera_condition_scale", 1.0)),
            multimodality_tracking=bool(getattr(args, "multimodality_tracking", False)),
            return_decoded_tensor=True,
        )
        pred_track_video_norm_cthw = None
        if bool(getattr(args, "multimodality_tracking", False)):
            if not isinstance(pipe_output, dict):
                raise RuntimeError("Expected dict output for multimodality_tracking inference.")
            if "track_tensor" not in pipe_output:
                raise RuntimeError("multimodality_tracking output is missing `track_tensor`.")
            pred_tensor = pipe_output["track_tensor"]
            pred_track_video_tensor = pipe_output.get("track_video_tensor", None)
            if pred_track_video_tensor is not None:
                pred_track_video_norm_cthw = pred_track_video_tensor[0].to(device=args.device)
        else:
            _gen_frames, pred_tensor = pipe_output
        pred_norm_cthw = pred_tensor[0].to(device=args.device)  # (3,T,H,W)

        pred_med = float(pred_norm_cthw.detach().float().median().item())
        if pred_med <= -0.95:
            print(f"[WARN] Pred seems saturated (median={pred_med:.3f}) for {data_type}/{video_name}.")


        final_scaled_main_cthw = None
        final_scaled_trackvideo_cthw = None
        if bool(getattr(args, "save_videos", False)):
            # Determine output directory for MP4s
            if str(getattr(args, "video_out_dir", "")).strip():
                vid_dir = Path(str(args.video_out_dir)).expanduser() / str(data_type)
            else:
                vid_dir = pred_path.parent / "_videos"
            vid_dir.mkdir(parents=True, exist_ok=True)
            strip_quality = int(args.strip_video_quality) if getattr(args, "strip_video_quality", None) is not None else int(args.video_quality)
            track_quality = int(args.track_video_quality) if getattr(args, "track_video_quality", None) is not None else int(args.video_quality)

            # Save ONE merged debug MP4 per sequence:
            #   non-residual: <video>_strip_rgb_xyz_pred.mp4  = [RGB | XYZ_cond(vis) | Pred_track(vis)]
            #   residual:     <video>_strip_rgb_xyz_pred.mp4  = [RGB | XYZ_cond(vis) | Residual(vis) | Final_track(vis)]

            rgb_frames = _video_cthw_to_rgb_frames(video_cthw)

            # Prepare xyz stats used for visualization & final-track normalization.
            xyz_thwc = xyz_cthw.permute(1, 2, 3, 0).contiguous().float()
            if mask_1thw is not None:
                valid_thw = mask_1thw[0].to(dtype=torch.bool, device=xyz_thwc.device)
            else:
                valid_thw = torch.ones(xyz_thwc.shape[:3], dtype=torch.bool, device=xyz_thwc.device)
            q_low = 0.0 if str(args.track_xyz_normalization) == "signed_log_p0_p100" else float(args.track_xyz_quantile_low)
            q_high = 1.0 if str(args.track_xyz_normalization) == "signed_log_p0_p100" else float(args.track_xyz_quantile_high)
            ql = None
            qh = None

            xyz_frames = None
            try:
                ql, qh = compute_signed_log_quantiles(xyz_thwc, valid_thw, q_low=q_low, q_high=q_high)
                xyz_norm_thwc, _ = normalize_track_signed_log(
                    xyz_thwc,
                    valid_mask=valid_thw,
                    ql=ql,
                    qh=qh,
                    q_low=q_low,
                    q_high=q_high,
                    zero_center=False,
                    post_scale=1.0,
                )
                xyz_norm_cthw = xyz_norm_thwc.permute(3, 0, 1, 2).contiguous()
                xyz_frames = _xyz_to_rgb_frames(
                    xyz_norm_cthw,
                    valid_thw,
                    track_xyz_normalization=str(args.track_xyz_normalization),
                    zero_center=False,
                )
            except Exception as e:
                print(f"[WARN] Failed to build xyz frames for {data_type}/{video_name}: {e}")

            # Valid mask for pred visualizations
            if mask_1thw is not None:
                pred_valid_thw = mask_1thw[0].to(dtype=torch.bool, device=pred_norm_cthw.device)
            else:
                pred_valid_thw = None
            pred_valid_thw_cpu = pred_valid_thw.detach().cpu() if pred_valid_thw is not None else None

            is_residual = bool(getattr(args, "predict_track_residual", False))
            cols = []
            primary_track_frames_for_save = None
            secondary_track_frames_for_save = None

            if not is_residual:
                pred_frames = None
                try:
                    pred_frames = _xyz_to_rgb_frames(
                        pred_norm_cthw.detach().float().cpu(),
                        pred_valid_thw_cpu,
                        track_xyz_normalization=str(args.track_xyz_normalization),
                        zero_center=False,
                    )
                except Exception as e:
                    print(f"[WARN] Failed to build pred frames for {data_type}/{video_name}: {e}")
                pred_trackvideo_frames = None
                if pred_track_video_norm_cthw is not None:
                    try:
                        pred_trackvideo_frames = _xyz_to_rgb_frames(
                            pred_track_video_norm_cthw.detach().float().cpu(),
                            None,
                            track_xyz_normalization=str(args.track_xyz_normalization),
                            zero_center=False,
                        )
                    except Exception as e:
                        print(f"[WARN] Failed to build pred track-video frames for {data_type}/{video_name}: {e}")
                cols = [("rgb", rgb_frames), ("xyz", xyz_frames), ("pred", pred_frames)]
                if pred_trackvideo_frames is not None:
                    cols.append(("pred_trackvideo", pred_trackvideo_frames))
                primary_track_frames_for_save = pred_frames
                secondary_track_frames_for_save = pred_trackvideo_frames
            else:
                # Residual visualization: pred_norm_cthw is residual_norm in [-1,1].
                residual_frames = None
                residual_vis_zero_center = bool(
                    getattr(args, "residual_zero_center_normalization", False)
                    or getattr(args, "residual_linear_normalization", False)
                )
                try:
                    residual_frames = _xyz_to_rgb_frames(
                        pred_norm_cthw.detach().float().cpu(),
                        pred_valid_thw_cpu,
                        track_xyz_normalization="minmax",
                        zero_center=residual_vis_zero_center,
                    )
                except Exception as e:
                    print(f"[WARN] Failed to build residual frames for {data_type}/{video_name}: {e}")

                # Final track visualization: final = xyz_query + residual (in /common_scale space).
                final_frames = None
                try:
                    final_scaled_main_cthw = _residual_norm_to_absolute_scaled_cthw(
                        residual_norm_cthw=pred_norm_cthw,
                        xyz_cthw=xyz_cthw,
                        residual_query_idx=int(getattr(args, "residual_query_idx", 0)),
                        residual_zero_center_normalization=bool(getattr(args, "residual_zero_center_normalization", False)),
                        residual_linear_normalization=bool(getattr(args, "residual_linear_normalization", False)),
                        residual_asinh_normalization=bool(getattr(args, "residual_asinh_normalization", False)),
                        residual_asinh_tau=float(getattr(args, "residual_asinh_tau", 0.05)),
                        residual_asinh_range=float(getattr(args, "residual_asinh_range", 4.0)),
                        residual_log_scale_factor=float(getattr(args, "residual_log_scale_factor", 1.0)),
                        xyz_valid_mask_1thw=mask_1thw,
                        residual_decode_space=str(getattr(args, "residual_decode_space", "legacy")),
                        residual_condition_scale_mode=str(getattr(args, "residual_condition_scale_mode", "xyz_query_radius")),
                        residual_condition_scale_quantile=float(getattr(args, "residual_condition_scale_quantile", 0.95)),
                        residual_condition_scale_multiplier=float(getattr(args, "residual_condition_scale_multiplier", 0.01)),
                        residual_condition_scale_min=float(getattr(args, "residual_condition_scale_min", 1e-4)),
                        residual_condition_scale_max=float(getattr(args, "residual_condition_scale_max", 1.0)),
                        explicit_motion_loss_target_gain=float(getattr(args, "explicit_motion_loss_target_gain", 1.0)),
                        explicit_motion_loss_target_scale_mode=str(getattr(args, "explicit_motion_loss_target_scale_mode", "none")),
                        explicit_motion_loss_target_metric_scale_m=float(getattr(args, "explicit_motion_loss_target_metric_scale_m", 0.1)),
                        common_scale=float(common_scale),
                    )
                    final_scaled_thwc = final_scaled_main_cthw.permute(1, 2, 3, 0).contiguous()

                    # Normalize final_scaled_thwc with the same signed-log stats used for XYZ vis (so colors comparable).
                    if ql is None or qh is None:
                        ql, qh = compute_signed_log_quantiles(xyz_thwc, valid_thw, q_low=q_low, q_high=q_high)
                    final_norm_thwc, _ = normalize_track_signed_log(
                        final_scaled_thwc,
                        valid_mask=(valid_thw if valid_thw is not None else None),
                        ql=ql,
                        qh=qh,
                        q_low=q_low,
                        q_high=q_high,
                        zero_center=False,
                        post_scale=1.0,
                    )
                    final_norm_cthw = final_norm_thwc.permute(3, 0, 1, 2).contiguous().detach().cpu()
                    final_frames = _xyz_to_rgb_frames(
                        final_norm_cthw,
                        (valid_thw.detach().cpu() if valid_thw is not None else None),
                        track_xyz_normalization=str(args.track_xyz_normalization),
                        zero_center=False,
                    )
                except Exception as e:
                    print(f"[WARN] Failed to build final frames for {data_type}/{video_name}: {e}")

                pred_trackvideo_frames = None
                if pred_track_video_norm_cthw is not None:
                    try:
                        pred_trackvideo_frames = _xyz_to_rgb_frames(
                            pred_track_video_norm_cthw.detach().float().cpu(),
                            None,
                            track_xyz_normalization=str(args.track_xyz_normalization),
                            zero_center=False,
                        )
                    except Exception as e:
                        print(f"[WARN] Failed to build predicted track-video frames for {data_type}/{video_name}: {e}")

                cols = [("rgb", rgb_frames), ("xyz", xyz_frames), ("residual", residual_frames), ("final", final_frames)]
                if pred_trackvideo_frames is not None:
                    cols.append(("pred_trackvideo", pred_trackvideo_frames))
                primary_track_frames_for_save = final_frames
                # Save and visualize the independent TrackVid branch directly.
                secondary_track_frames_for_save = pred_trackvideo_frames

            # Save merged strip
            try:
                if any(frames is None for _name, frames in cols):
                    missing = [name for name, frames in cols if frames is None]
                    raise RuntimeError(f"Missing frames for columns: {missing}")
                col_labels = [name for name, _frames in cols]
                strip = []
                for frames_per_t in zip(*[frames for _name, frames in cols]):
                    strip.append(_compose_labeled_strip_frame(list(frames_per_t), col_labels))
                if strip:
                    save_video(
                        strip,
                        str(vid_dir / f"{video_name}_strip_rgb_xyz_pred.mp4"),
                        fps=int(args.video_fps),
                        quality=int(strip_quality),
                    )
                if primary_track_frames_for_save is not None:
                    save_video(
                        primary_track_frames_for_save,
                        str(vid_dir / f"{video_name}_pred_track.mp4"),
                        fps=int(args.video_fps),
                        quality=int(track_quality),
                    )
                if secondary_track_frames_for_save is not None:
                    try:
                        save_video(
                            secondary_track_frames_for_save,
                            str(vid_dir / f"{video_name}_pred_trackvideo.mp4"),
                            fps=int(args.video_fps),
                            quality=int(track_quality),
                        )
                    except Exception as e:
                        print(f"[WARN] Failed to save predicted track-video for {data_type}/{video_name}: {e}")
            except Exception as e:
                print(f"[WARN] Failed to save strip video for {data_type}/{video_name}: {e}")
        # Denormalize to metric world XYZ
        if bool(getattr(args, "predict_track_residual", False)):
            # Residual mode: decoded tensor is residual_norm in [-1,1].
            # Invert residual normalization (linear or signed-log, depending on flags), then add xyz_query.
            if final_scaled_main_cthw is None:
                final_scaled_main_cthw = _residual_norm_to_absolute_scaled_cthw(
                    residual_norm_cthw=pred_norm_cthw,
                    xyz_cthw=xyz_cthw,
                    residual_query_idx=int(getattr(args, "residual_query_idx", 0)),
                    residual_zero_center_normalization=bool(getattr(args, "residual_zero_center_normalization", False)),
                    residual_linear_normalization=bool(getattr(args, "residual_linear_normalization", False)),
                    residual_asinh_normalization=bool(getattr(args, "residual_asinh_normalization", False)),
                    residual_asinh_tau=float(getattr(args, "residual_asinh_tau", 0.05)),
                    residual_asinh_range=float(getattr(args, "residual_asinh_range", 4.0)),
                    residual_log_scale_factor=float(getattr(args, "residual_log_scale_factor", 1.0)),
                    xyz_valid_mask_1thw=mask_1thw,
                    residual_decode_space=str(getattr(args, "residual_decode_space", "legacy")),
                    residual_condition_scale_mode=str(getattr(args, "residual_condition_scale_mode", "xyz_query_radius")),
                    residual_condition_scale_quantile=float(getattr(args, "residual_condition_scale_quantile", 0.95)),
                    residual_condition_scale_multiplier=float(getattr(args, "residual_condition_scale_multiplier", 0.01)),
                    residual_condition_scale_min=float(getattr(args, "residual_condition_scale_min", 1e-4)),
                    residual_condition_scale_max=float(getattr(args, "residual_condition_scale_max", 1.0)),
                    explicit_motion_loss_target_gain=float(getattr(args, "explicit_motion_loss_target_gain", 1.0)),
                    explicit_motion_loss_target_scale_mode=str(getattr(args, "explicit_motion_loss_target_scale_mode", "none")),
                    explicit_motion_loss_target_metric_scale_m=float(getattr(args, "explicit_motion_loss_target_metric_scale_m", 0.1)),
                    common_scale=float(common_scale),
                )
            pred_metric_thwc = (
                final_scaled_main_cthw.permute(1, 2, 3, 0).detach().cpu().numpy().astype(np.float32) * float(common_scale)
            )
        else:
            pred_metric_thwc = _denormalize_pred_with_xyz_stats(
                pred_norm_cthw=pred_norm_cthw,
                xyz_stats_cthw=xyz_cthw,
                valid_mask_1thw=mask_1thw,
                common_scale=common_scale,
                track_xyz_normalization=str(args.track_xyz_normalization),
                track_xyz_quantile_low=float(args.track_xyz_quantile_low),
                track_xyz_quantile_high=float(args.track_xyz_quantile_high),
            )
        npz_extra = {}
        if pred_track_video_norm_cthw is not None:
            npz_extra["pred_track_video_norm"] = pred_track_video_norm_cthw.detach().cpu().to(dtype=torch.float16).numpy()
            try:
                if not bool(getattr(args, "predict_track_residual", False)):
                    npz_extra["pred_track_video"] = _denormalize_pred_with_xyz_stats(
                        pred_norm_cthw=pred_track_video_norm_cthw,
                        xyz_stats_cthw=xyz_cthw,
                        valid_mask_1thw=mask_1thw,
                        common_scale=common_scale,
                        track_xyz_normalization=str(args.track_xyz_normalization),
                        track_xyz_quantile_low=float(args.track_xyz_quantile_low),
                        track_xyz_quantile_high=float(args.track_xyz_quantile_high),
                    )
            except Exception as e:
                print(f"[WARN] Failed to denormalize predicted track-video for {data_type}/{video_name}: {e}")
        np.savez_compressed(
            str(pred_path),
            pred_track=pred_metric_thwc,
            pred_track_norm=pred_norm_cthw.detach().cpu().to(dtype=torch.float16).numpy(),
            common_scale=np.array(common_scale, dtype=np.float32),
            track_xyz_normalization=np.array(str(args.track_xyz_normalization), dtype=object),
            track_xyz_quantile_low=np.array(float(args.track_xyz_quantile_low), dtype=np.float32),
            track_xyz_quantile_high=np.array(float(args.track_xyz_quantile_high), dtype=np.float32),
            resolution=np.array([int(width), int(height)], dtype=np.int32),
            num_frames=np.array(int(t_use), dtype=np.int32),
            stream3r_npz=np.array(str(stream_path), dtype=object),
            **npz_extra,
        )


if __name__ == "__main__":
    main()
