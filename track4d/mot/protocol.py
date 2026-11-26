"""The current 49-frame MoT inference protocol, separate from model weights."""
import numpy as np
import torch
from PIL import Image
from torch.nn import functional as F


def windows(frames=49, stride=5):
    if frames != 49 or stride != 5:
        raise ValueError("the released MoT contract is exactly 49 frames / stride 5")
    return [list(range(0, frames, stride)) if i == 0
            else [0]+list(range(i, frames, stride)) for i in range(stride)]


def normalize(points, max_depth):
    p = points.permute(1, 2, 3, 0).float().clone()
    if not torch.isfinite(p).all():
        raise ValueError("nonfinite supplied geometry")
    p[..., 2].clamp_(1e-6, max_depth)
    lo, hi = torch.quantile(p[..., 2].reshape(-1), torch.tensor([.02, .98], device=p.device))
    keep = (p[..., 2] >= lo) & (p[..., 2] <= hi)
    mean = p[keep].mean(0)
    radius = (p[keep]-mean).norm(dim=-1).max()+1e-6
    if not torch.isfinite(radius) or radius <= 1e-6:
        raise ValueError("degenerate supplied geometry")
    return ((p-mean)/radius).permute(3, 0, 1, 2).unsqueeze(0), mean, radius


def load_cache(path, resolution):
    with np.load(path, allow_pickle=False) as data:
        rgb = torch.from_numpy(data["images"]).float()
        xyz = torch.from_numpy(data["xyz_video_cond"]).float()
        valid = torch.from_numpy(data["xyz_video_valid_mask"]).float()
        common_scale = float(data["common_scale"])
    if rgb.shape[0] != 49 or xyz.shape[1] != 49 or valid.shape[1] != 49:
        raise ValueError("cache must contain exactly 49 frames")
    if common_scale <= 0 or not np.isfinite(common_scale):
        raise ValueError("invalid cache common_scale")
    rgb = F.interpolate(rgb, size=resolution, mode="bilinear", align_corners=False)
    numerator = F.interpolate((xyz*valid).permute(1, 0, 2, 3), size=resolution,
                              mode="bilinear", align_corners=False)
    weight = F.interpolate(valid.permute(1, 0, 2, 3), size=resolution,
                           mode="bilinear", align_corners=False)
    xyz = (numerator/weight.clamp_min(1e-6)).permute(1, 0, 2, 3)
    valid = F.interpolate(valid.permute(1, 0, 2, 3), size=resolution,
                          mode="nearest").permute(1, 0, 2, 3) > .5
    xyz = torch.where(valid.expand_as(xyz), xyz, torch.zeros_like(xyz))
    if not torch.isfinite(rgb).all() or not torch.isfinite(xyz).all() or not valid.any():
        raise ValueError("nonfinite RGB/geometry or empty valid support")
    return rgb, xyz.contiguous(), valid.contiguous(), common_scale


@torch.no_grad()
def predict(model, rgb, xyz, common_scale):
    if model.null_context is None:
        raise RuntimeError("call prepare_inference() before predict()")
    frames, _, h, w = rgb.shape
    result, counts = torch.zeros(3, frames, h, w), torch.zeros(frames)
    for ids in windows(frames):
        pil = [Image.fromarray((rgb[i].permute(1, 2, 0).numpy()*255).clip(0, 255).round().astype(np.uint8)) for i in ids]
        video = model.pipe.preprocess_video(pil).to("cuda", dtype=torch.bfloat16)
        flat = video.transpose(1, 2).reshape(len(ids), 3, 1, h, w)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            latent = model.pipe.vae.encode(flat, device="cuda", tiled=False)
            latent = latent.reshape(1, len(ids), latent.shape[1], *latent.shape[-2:]).transpose(1, 2)
            maps, mean, radius = normalize((xyz[:, ids]*common_scale).cuda(), model.max_depth)
            residual = model(latent, maps, model.null_context)["residual"][0]
            prediction = (residual+maps[0, :, :1])*radius+mean[:, None, None, None]
        if not torch.isfinite(prediction).all():
            raise RuntimeError("nonfinite MoT prediction")
        result[:, ids] += prediction.cpu()
        counts[ids] += 1
    expected = torch.tensor([5]+[1]*48)
    if not torch.equal(counts, expected):
        raise RuntimeError("incorrect 49-frame merge membership")
    return result/counts[None, :, None, None]
