"""
Geometry visualization utilities for point clouds and ray maps.

Provides PLY export and visualization functions for 3D geometry data.
"""

import os
import numpy as np
import torch
from PIL import Image
from typing import Optional, Union
import json


def write_ply_ascii(path: str, vertices: np.ndarray, colors: Optional[np.ndarray] = None) -> None:
    """
    Write point cloud to PLY file in ASCII format.

    Args:
        path: Output file path
        vertices: (N, 3) float array of point coordinates
        colors: (N, 3) uint8 array of RGB colors (optional)

    Reference: Based on VGGT demo_viser.py visualization approach
    """
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError(f"Expected vertices shape (N,3), got {vertices.shape}")

    if colors is not None:
        if colors.shape != (vertices.shape[0], 3):
            raise ValueError(f"colors shape {colors.shape} must match vertices {(vertices.shape[0], 3)}")
        if colors.dtype != np.uint8:
            colors = colors.astype(np.uint8)

    # Ensure parent directory exists
    os.makedirs(os.path.dirname(path), exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {vertices.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        if colors is not None:
            f.write("property uchar red\n")
            f.write("property uchar green\n")
            f.write("property uchar blue\n")
        f.write("end_header\n")

        if colors is None:
            for x, y, z in vertices:
                f.write(f"{float(x)} {float(y)} {float(z)}\n")
        else:
            for (x, y, z), (r, g, b) in zip(vertices, colors):
                f.write(f"{float(x)} {float(y)} {float(z)} {int(r)} {int(g)} {int(b)}\n")


def export_pointmap_as_ply(
    pointmap: torch.Tensor,
    output_path: str,
    valid_mask: Optional[torch.Tensor] = None,
    rgb_image: Optional[Union[Image.Image, np.ndarray]] = None,
    spatial_stride: int = 1,
) -> None:
    """
    Export a single frame of pointmap to PLY file.

    Args:
        pointmap: (3, H, W) tensor with (x, y, z) coordinates
        output_path: Output PLY file path
        valid_mask: (H, W) boolean mask of valid points (optional)
        rgb_image: PIL Image or (H, W, 3) array for point colors (optional)
        spatial_stride: Spatial downsampling stride (1 = no downsampling)
    """
    if pointmap.ndim != 3 or pointmap.shape[0] != 3:
        raise ValueError(f"Expected pointmap shape (3, H, W), got {pointmap.shape}")

    # Convert to numpy and downsample
    pts = pointmap.detach().cpu()[::, ::spatial_stride, ::spatial_stride]  # (3, H', W')
    pts = pts.permute(1, 2, 0).reshape(-1, 3).numpy()  # (N, 3)

    # Apply valid mask
    if valid_mask is not None:
        mask = valid_mask.detach().cpu()[::spatial_stride, ::spatial_stride].reshape(-1).numpy().astype(bool)
    else:
        mask = np.ones((pts.shape[0],), dtype=bool)

    pts = pts[mask]

    # Extract colors if RGB image is provided
    colors = None
    if rgb_image is not None:
        if isinstance(rgb_image, Image.Image):
            rgb = np.array(rgb_image.convert("RGB"))
        else:
            rgb = rgb_image

        rgb = rgb[::spatial_stride, ::spatial_stride, :].reshape(-1, 3)
        rgb = rgb[mask]
        colors = rgb.astype(np.uint8)

    write_ply_ascii(output_path, pts.astype(np.float32), colors=colors)


def export_pointmap_sequence(
    pointmap: torch.Tensor,
    output_dir: str,
    prefix: str = "pointmap",
    valid_mask: Optional[torch.Tensor] = None,
    rgb_frames: Optional[list] = None,
    num_frames: int = 0,
    spatial_stride: int = 1,
) -> list:
    """
    Export a sequence of pointmaps as PLY files.

    Args:
        pointmap: (3, T, H, W) tensor with (x, y, z) coordinates
        output_dir: Output directory
        prefix: Filename prefix (default: "pointmap")
        valid_mask: (1, T, H, W) boolean mask of valid points (optional)
        rgb_frames: List of PIL Images for point colors (optional)
        num_frames: Number of frames to export (0 = all)
        spatial_stride: Spatial downsampling stride

    Returns:
        List of output PLY file paths
    """
    if pointmap.ndim != 4 or pointmap.shape[0] != 3:
        raise ValueError(f"Expected pointmap shape (3, T, H, W), got {pointmap.shape}")

    _, T, H, W = pointmap.shape
    n_save = T if num_frames == 0 else min(T, num_frames)

    os.makedirs(output_dir, exist_ok=True)
    output_paths = []

    for t in range(n_save):
        pts_t = pointmap[:, t, :, :]  # (3, H, W)
        mask_t = valid_mask[0, t, :, :] if valid_mask is not None else None
        rgb_t = rgb_frames[t] if rgb_frames and t < len(rgb_frames) else None

        ply_path = os.path.join(output_dir, f"{prefix}_t{t:03d}.ply")
        export_pointmap_as_ply(pts_t, ply_path, mask_t, rgb_t, spatial_stride)
        output_paths.append(ply_path)

    return output_paths


def save_raymap_as_npz(
    raymap: torch.Tensor,
    output_path: str,
    s_ret: Optional[float] = None,
    t_ret: Optional[float] = None,
    spatial_stride: int = 1,
) -> None:
    """
    Save raymap tensor as compressed NPZ file.

    Args:
        raymap: (6, T, H, W) tensor with Plücker ray coordinates
        output_path: Output NPZ file path
        s_ret: Scale parameter from normalization (optional)
        t_ret: Shift parameter from normalization (optional)
        spatial_stride: Spatial downsampling stride
    """
    if raymap.ndim != 4 or raymap.shape[0] != 6:
        raise ValueError(f"Expected raymap shape (6, T, H, W), got {raymap.shape}")

    rm = raymap.detach().cpu()[:, :, ::spatial_stride, ::spatial_stride].to(torch.float16).numpy()

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    np.savez_compressed(
        output_path,
        raymap=rm,
        s_ret=np.array(s_ret, dtype=np.float32) if s_ret is not None else np.array(np.nan, dtype=np.float32),
        t_ret=np.array(t_ret, dtype=np.float32) if t_ret is not None else np.array(np.nan, dtype=np.float32),
    )


def analyze_pointmap_stats(pointmap: torch.Tensor, valid_mask: Optional[torch.Tensor] = None) -> dict:
    """
    Analyze statistics of normalized pointmap tensor.

    Args:
        pointmap: (3, T, H, W) or (3, H, W) tensor
        valid_mask: Boolean mask of valid points (optional)

    Returns:
        Dictionary with statistics
    """
    if pointmap.ndim == 3:
        pointmap = pointmap.unsqueeze(1)  # (3, 1, H, W)

    if pointmap.ndim != 4 or pointmap.shape[0] != 3:
        raise ValueError(f"Expected pointmap shape (3, T, H, W), got {pointmap.shape}")

    pts = pointmap.detach().cpu()

    if valid_mask is not None:
        if valid_mask.ndim == 3:
            valid_mask = valid_mask.unsqueeze(0)  # (1, T, H, W)
        mask = valid_mask.detach().cpu()[0]  # (T, H, W)
    else:
        mask = torch.ones_like(pts[0]).bool()

    stats = {}
    coord_names = ['x', 'y', 'z']

    for i, name in enumerate(coord_names):
        coord = pts[i][mask]
        if coord.numel() > 0:
            stats[name] = {
                'min': float(coord.min()),
                'max': float(coord.max()),
                'mean': float(coord.mean()),
                'std': float(coord.std()),
            }
        else:
            stats[name] = {'min': 0, 'max': 0, 'mean': 0, 'std': 0}

    # Overall statistics
    all_coords = pts[:, mask].flatten()
    stats['overall'] = {
        'min': float(all_coords.min()) if all_coords.numel() > 0 else 0,
        'max': float(all_coords.max()) if all_coords.numel() > 0 else 0,
        'mean': float(all_coords.mean()) if all_coords.numel() > 0 else 0,
        'std': float(all_coords.std()) if all_coords.numel() > 0 else 0,
        'num_valid_points': int(mask.sum()),
        'total_points': int(mask.numel()),
    }

    return stats


def print_pointmap_stats(stats: dict, prefix: str = "") -> None:
    """Print pointmap statistics in a formatted way."""
    if prefix:
        print(f"{prefix}:")
    else:
        print("Pointmap statistics:")

    for coord in ['x', 'y', 'z']:
        if coord in stats:
            s = stats[coord]
            print(f"  {coord.upper()}: min={s['min']:+.4f}, max={s['max']:+.4f}, mean={s['mean']:+.4f}, std={s['std']:.4f}")

    if 'overall' in stats:
        o = stats['overall']
        print(f"  Overall: min={o['min']:+.4f}, max={o['max']:+.4f}, mean={o['mean']:+.4f}, std={o['std']:.4f}")
        print(f"  Valid points: {o['num_valid_points']} / {o['total_points']} ({100*o['num_valid_points']/o['total_points']:.1f}%)")
