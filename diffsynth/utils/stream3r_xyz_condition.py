from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class Stream3RPrediction:
    images: torch.Tensor  # (T,3,H,W) in [0,1]
    world_points: torch.Tensor  # (T,H,W,3)
    world_points_conf: torch.Tensor  # (T,H,W)
    depth: Optional[torch.Tensor]  # (T,H,W,1)
    depth_conf: Optional[torch.Tensor]  # (T,H,W)
    pose_enc: Optional[torch.Tensor]  # (T,9)
    cam2world: Optional[torch.Tensor]  # (T,4,4)
    world2cam: Optional[torch.Tensor]  # (T,4,4)
    focals: Optional[torch.Tensor]  # (T,) or (T,2)


def _import_stream3r_repo(stream3r_repo: str) -> None:
    repo = Path(stream3r_repo).expanduser().resolve()
    if not repo.exists():
        raise FileNotFoundError(f"STream3R repo not found: {repo}")
    pkg_dir = repo / "stream3r"
    if not pkg_dir.exists():
        raise FileNotFoundError(f"STream3R repo missing stream3r/ package: {pkg_dir}")
    sys.path.insert(0, str(repo))


@torch.no_grad()
def run_stream3r_inference(
    image_paths: list[str],
    *,
    stream3r_repo: str,
    model_dir: str = "yslan/STream3R",
    device: str = "cuda",
    mode: str = "causal",
    preprocess_mode: str = "crop",
    use_stream_session: bool = False,
) -> Stream3RPrediction:
    """
    Run STream3R inference and return tensors on CPU.

    Notes:
    - `model_dir` is passed to `STream3R.from_pretrained()` and can be either:
      - a Hugging Face repo id (e.g. "yslan/STream3R") if cached / network available, or
      - a local directory containing the HF snapshot.
    - STream3R internally resizes inputs via `load_and_preprocess_images()` (default width=518).
    """
    if len(image_paths) == 0:
        raise ValueError("image_paths is empty")
    _import_stream3r_repo(stream3r_repo)

    from stream3r.models.stream3r import STream3R  # type: ignore
    from stream3r.models.components.utils.load_fn import load_and_preprocess_images  # type: ignore

    dev = torch.device(device)
    model = STream3R.from_pretrained(model_dir).to(dev)
    model.eval()

    images_schw = load_and_preprocess_images(image_paths, mode=str(preprocess_mode)).to(dev)  # (S,3,H,W)
    if use_stream_session:
        from stream3r.stream_session import StreamSession  # type: ignore

        session = StreamSession(model, mode=str(mode))
        pred = None
        for i in range(int(images_schw.shape[0])):
            pred = session.forward_stream(images_schw[i : i + 1])
        if pred is None:
            raise RuntimeError("StreamSession produced no predictions.")
    else:
        pred = model(images_schw, mode=str(mode))

    def _take_first_batch(x: torch.Tensor) -> torch.Tensor:
        if x.shape[0] == 1:
            return x[0]
        return x

    images = _take_first_batch(pred["images"]).detach().to("cpu", dtype=torch.float32)  # (S,3,H,W)
    world_points = _take_first_batch(pred["world_points"]).detach().to("cpu", dtype=torch.float32)  # (S,H,W,3)
    world_points_conf = _take_first_batch(pred["world_points_conf"]).detach().to("cpu", dtype=torch.float32)  # (S,H,W)

    depth = None
    if "depth" in pred and isinstance(pred["depth"], torch.Tensor):
        depth = _take_first_batch(pred["depth"]).detach().to("cpu", dtype=torch.float32)  # (S,H,W,1)

    depth_conf = None
    if "depth_conf" in pred and isinstance(pred["depth_conf"], torch.Tensor):
        depth_conf = _take_first_batch(pred["depth_conf"]).detach().to("cpu", dtype=torch.float32)  # (S,H,W)

    pose_enc = None
    if "pose_enc" in pred and isinstance(pred["pose_enc"], torch.Tensor):
        pose_enc = _take_first_batch(pred["pose_enc"]).detach().to("cpu", dtype=torch.float32)  # (S,9)

    cam2world = None
    if "cam2world" in pred and isinstance(pred["cam2world"], torch.Tensor):
        cam2world = _take_first_batch(pred["cam2world"]).detach().to("cpu", dtype=torch.float32)  # (S,4,4)

    world2cam = None
    if "world2cam" in pred and isinstance(pred["world2cam"], torch.Tensor):
        world2cam = _take_first_batch(pred["world2cam"]).detach().to("cpu", dtype=torch.float32)  # (S,4,4)

    focals = None
    if "focals" in pred and isinstance(pred["focals"], torch.Tensor):
        focals = _take_first_batch(pred["focals"]).detach().to("cpu", dtype=torch.float32)

    return Stream3RPrediction(
        images=images,
        world_points=world_points,
        world_points_conf=world_points_conf,
        depth=depth,
        depth_conf=depth_conf,
        pose_enc=pose_enc,
        cam2world=cam2world,
        world2cam=world2cam,
        focals=focals,
    )


def _crop_resize_cover_tensor_chw(
    x: torch.Tensor,
    *,
    target_h: int,
    target_w: int,
    mode: str,
) -> torch.Tensor:
    """
    Apply "cover resize" + center crop like `examples/wanvideo/model_inference/inference_utils.py:crop_and_resize`,
    but for a tensor shaped (...,C,H,W).
    """
    if x.ndim < 3:
        raise ValueError(f"Expected tensor with (...,H,W), got {tuple(x.shape)}")
    h0 = int(x.shape[-2])
    w0 = int(x.shape[-1])
    scale = max(float(target_w) / float(w0), float(target_h) / float(h0))
    new_h = int(round(float(h0) * scale))
    new_w = int(round(float(w0) * scale))

    x_ = x.reshape(-1, x.shape[-3], h0, w0)  # (N,C,H,W)
    x_ = F.interpolate(x_, size=(new_h, new_w), mode=mode, align_corners=False if mode in ("bilinear", "bicubic") else None)
    top = max(0, (new_h - int(target_h)) // 2)
    left = max(0, (new_w - int(target_w)) // 2)
    x_ = x_[..., top : top + int(target_h), left : left + int(target_w)]
    return x_.reshape(*x.shape[:-2], int(target_h), int(target_w))


def crop_resize_stream3r_outputs(
    pred: Stream3RPrediction,
    *,
    target_h: int,
    target_w: int,
) -> Stream3RPrediction:
    """
    Resize+crop stream3r outputs (images + pointmaps) to match Wan resolution.

    This keeps image/xyz alignment by applying the same geometric transform to both.
    """
    images = _crop_resize_cover_tensor_chw(pred.images, target_h=target_h, target_w=target_w, mode="bilinear")

    pts = pred.world_points.permute(0, 3, 1, 2)  # (T,3,H,W)
    pts = _crop_resize_cover_tensor_chw(pts, target_h=target_h, target_w=target_w, mode="bilinear")
    world_points = pts.permute(0, 2, 3, 1).contiguous()  # (T,H,W,3)

    conf = pred.world_points_conf.unsqueeze(1)  # (T,1,H,W)
    conf = _crop_resize_cover_tensor_chw(conf, target_h=target_h, target_w=target_w, mode="bilinear")[:, 0]

    depth = None
    if pred.depth is not None:
        d = pred.depth.permute(0, 3, 1, 2)  # (T,1,H,W)
        d = _crop_resize_cover_tensor_chw(d, target_h=target_h, target_w=target_w, mode="bilinear")
        depth = d.permute(0, 2, 3, 1).contiguous()

    depth_conf = None
    if pred.depth_conf is not None:
        dc = pred.depth_conf.unsqueeze(1)
        dc = _crop_resize_cover_tensor_chw(dc, target_h=target_h, target_w=target_w, mode="bilinear")[:, 0]
        depth_conf = dc

    return Stream3RPrediction(
        images=images.contiguous(),
        world_points=world_points.contiguous(),
        world_points_conf=conf.contiguous(),
        depth=None if depth is None else depth.contiguous(),
        depth_conf=None if depth_conf is None else depth_conf.contiguous(),
        pose_enc=pred.pose_enc,
        cam2world=pred.cam2world,
        world2cam=pred.world2cam,
        focals=pred.focals,
    )


def compute_valid_mask(
    world_points: torch.Tensor,
    world_points_conf: torch.Tensor,
    *,
    conf_threshold: float = 0.0,
) -> torch.Tensor:
    """
    Returns (T,H,W) bool mask.
    """
    pts = world_points
    conf = world_points_conf
    if pts.ndim != 4 or pts.shape[-1] != 3:
        raise ValueError(f"world_points must be (T,H,W,3), got {tuple(pts.shape)}")
    if conf.shape != pts.shape[:3]:
        raise ValueError(f"world_points_conf must be (T,H,W) matching pts, got {tuple(conf.shape)} vs {tuple(pts.shape[:3])}")
    valid = torch.isfinite(pts).all(dim=-1) & torch.isfinite(conf) & (conf >= float(conf_threshold))
    return valid


def compute_common_scale_from_points(world_points: torch.Tensor, valid_thw: torch.Tensor) -> float:
    """
    Common scale = mean L2 norm of valid points, matching `diffsynth/core/data/stream3r_adapter.py`.
    """
    pts = world_points
    valid = valid_thw
    if pts.ndim != 4 or pts.shape[-1] != 3:
        raise ValueError(f"world_points must be (T,H,W,3), got {tuple(pts.shape)}")
    if valid.shape != pts.shape[:3]:
        raise ValueError(f"valid must be (T,H,W) matching pts, got {tuple(valid.shape)} vs {tuple(pts.shape[:3])}")
    pts_valid = pts[valid]
    if pts_valid.numel() == 0:
        return 1.0
    norms = torch.linalg.norm(pts_valid.to(dtype=torch.float32), dim=-1)
    s = float(norms.mean().item())
    return s if s > 0 else 1.0


def to_wan_xyz_video_condition(
    world_points: torch.Tensor,
    valid_thw: torch.Tensor,
    *,
    common_scale: Optional[float] = None,
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """
    Convert stream3r world_points (already aligned to camera_0) to Wan conditioning tensors:
      - xyz_video_cond: (3,T,H,W) float32, cam0-aligned, /common_scale
      - xyz_video_valid_mask: (1,T,H,W) bool
      - common_scale: float
    """
    pts = world_points.to(dtype=torch.float32)
    valid = valid_thw.to(dtype=torch.bool)
    if common_scale is None:
        common_scale = compute_common_scale_from_points(pts, valid)
    common_scale = float(common_scale) if float(common_scale) > 0 else 1.0
    pts_scaled = pts / float(common_scale)
    xyz_cthw = pts_scaled.permute(3, 0, 1, 2).contiguous()
    valid_1thw = valid.unsqueeze(0).contiguous()
    return xyz_cthw, valid_1thw, common_scale
