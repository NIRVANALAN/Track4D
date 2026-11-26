"""
Camera control utilities for novel view synthesis (NVS) training.

This module provides functions to compute relative camera poses and Plücker ray embeddings
for video-to-video training with camera conditioning.
"""

import torch
import numpy as np
from typing import Dict, Tuple, Optional
from einops import rearrange


def compute_relative_camera_pose(
    source_c2w: np.ndarray,
    target_c2w: np.ndarray
) -> np.ndarray:
    """
    Compute relative camera pose from source to target.

    Args:
        source_c2w: (4, 4) camera-to-world matrix for source camera
        target_c2w: (4, 4) camera-to-world matrix for target camera

    Returns:
        (4, 4) relative pose matrix that transforms from source camera frame to target camera frame
    """
    # Compute world-to-camera for source
    source_w2c = np.linalg.inv(source_c2w)

    # Relative pose: target_c2w @ source_w2c
    # This gives the transformation from source camera frame to target camera frame
    relative_pose = target_c2w @ source_w2c

    return relative_pose.astype(np.float32)


def custom_meshgrid(*args):
    """Helper for creating meshgrid with 'ij' indexing (torch>=2.0.0)."""
    return torch.meshgrid(*args, indexing='ij')


def compute_plucker_rays(
    c2w: torch.Tensor,
    intrinsics: torch.Tensor,
    height: int,
    width: int,
    device: str = "cpu"
) -> torch.Tensor:
    """
    Compute Plücker ray coordinates for a camera.

    Args:
        c2w: (B, T, 4, 4) camera-to-world matrices
        intrinsics: (B, T, 4) camera intrinsics [fx, fy, cx, cy]
        height: Image height
        width: Image width
        device: Device for computation

    Returns:
        (B, T, H, W, 6) Plücker coordinates [ray_direction x ray_origin, ray_direction]
    """
    calc_dtype = torch.float32
    device_type = "cuda" if "cuda" in device else "cpu"

    with torch.autocast(device_type=device_type, enabled=False):
        # Force computations to float32 because torch.linalg.cross does not support bfloat16.
        c2w = c2w.to(device=device, dtype=calc_dtype)
        intrinsics = intrinsics.to(device=device, dtype=calc_dtype)

        B = c2w.shape[0]
        T = c2w.shape[1]

        # Create pixel grid
        j, i = custom_meshgrid(
            torch.linspace(0, height - 1, height, device=device, dtype=calc_dtype),
            torch.linspace(0, width - 1, width, device=device, dtype=calc_dtype),
        )
        i = i.reshape([1, 1, height * width]).expand([B, T, height * width]) + 0.5  # [B, T, HxW]
        j = j.reshape([1, 1, height * width]).expand([B, T, height * width]) + 0.5  # [B, T, HxW]

        # Extract intrinsic parameters
        fx, fy, cx, cy = intrinsics.chunk(4, dim=-1)  # B, T, 1

        # Compute ray directions in camera space
        zs = torch.ones_like(i, dtype=calc_dtype)  # [B, T, HxW]
        xs = (i - cx) / fx * zs
        ys = (j - cy) / fy * zs
        zs = zs.expand_as(ys)

        directions = torch.stack((xs, ys, zs), dim=-1)  # B, T, HW, 3
        directions = directions / directions.norm(dim=-1, keepdim=True)  # B, T, HW, 3

        # Transform ray directions to world space
        rays_d = directions @ c2w[..., :3, :3].transpose(-1, -2)  # B, T, HW, 3

        # Ray origins in world space
        rays_o = c2w[..., :3, 3]  # B, T, 3
        rays_o = rays_o[..., None, :].expand_as(rays_d)  # B, T, HW, 3

        # Compute Plücker coordinates: [rays_o × rays_d, rays_d]
        rays_dxo = torch.linalg.cross(rays_o, rays_d)
        plucker = torch.cat([rays_dxo, rays_d], dim=-1)  # B, T, HW, 6
        plucker = plucker.reshape(B, T, height, width, 6)  # B, T, H, W, 6

    return plucker


def process_camera_pair_to_plucker(
    source_camera: Dict,
    target_camera: Dict,
    height: int,
    width: int,
    num_frames: int,
    device: str = "cpu",
) -> torch.Tensor:
    """
    Process a pair of source and target cameras to generate relative Plücker ray embeddings.

    This function:
    1. Computes relative pose from the *source reference frame* to target camera
    2. Generates Plücker ray coordinates for the relative camera view
    3. Formats the output for use with SimpleAdapter

    Args:
        source_camera: Dict with 'c2w_opencv' (T, 4, 4) and 'intrinsics' (3, 3)
        target_camera: Dict with 'c2w_opencv' (T, 4, 4) and 'intrinsics' (3, 3)
        height: Video frame height
        width: Video frame width
        num_frames: Number of frames in the video
        device: Device for computation

    Returns:
        (T, H, W, 6) Plücker embedding for the relative camera motion
    """
    # Get camera matrices - always (T, 4, 4) per-frame
    source_c2w = source_camera['c2w_opencv']  # (T, 4, 4)
    target_c2w = target_camera['c2w_opencv']  # (T, 4, 4)
    target_intrinsics = target_camera['intrinsics']  # (3, 3) - stays the same for all frames

    T = source_c2w.shape[0]
    assert T == num_frames, f"Camera frames {T} must match video frames {num_frames}"
    assert len(source_c2w.shape) == 3, f"Expected c2w_opencv shape (T, 4, 4), got {source_c2w.shape}"
    assert len(target_intrinsics.shape) == 2, f"Expected intrinsics shape (3, 3), got {target_intrinsics.shape}"

    # ! Compute relative poses in ReCamMaster convention:
    # !   rel_t = inv(source_c2w[0]) @ target_c2w[t]
    # ! i.e. express each target camera in the coordinate system of the source camera at frame 0.
    source0_w2c = np.linalg.inv(source_c2w[0]).astype(np.float32)  # (4, 4)
    relative_c2w = source0_w2c[None, :, :] @ target_c2w  # (T, 4, 4)

    # Extract intrinsics once (intrinsics is (3, 3) and stays constant)
    fx = target_intrinsics[0, 0]  # scalar
    fy = target_intrinsics[1, 1]  # scalar
    cx = target_intrinsics[0, 2]  # scalar
    cy = target_intrinsics[1, 2]  # scalar
    intrinsics_array = np.array([fx, fy, cx, cy])  # (4,)
    intrinsics_array = np.tile(intrinsics_array, (T, 1))  # (T, 4) - repeat for all frames

    # Convert to torch with batch dim for compute_plucker_rays
    relative_c2w_batch = torch.from_numpy(relative_c2w).to(device).unsqueeze(0)  # (1, T, 4, 4)
    intrinsics_batch = torch.from_numpy(intrinsics_array).to(device).unsqueeze(0)  # (1, T, 4)

    # Compute Plücker rays
    plucker_embedding = compute_plucker_rays(
        relative_c2w_batch,
        intrinsics_batch,
        height,
        width,
        device=device
    )  # (1, T, H, W, 6)

    # Remove batch dimension
    plucker_embedding = plucker_embedding[0]  # (T, H, W, 6)

    return plucker_embedding


def prepare_camera_control_latents(
    plucker_embedding: torch.Tensor,
    num_frames: int,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """
    Prepare camera control latents for input to SimpleAdapter.

    This function converts Plücker embeddings to the format expected by SimpleAdapter:
    - Rearranges dimensions from (T, H, W, 6) to (1, 24, T, H, W)
    - The factor of 4 (6->24) comes from unpacking to match VAE latent resolution

    Args:
        plucker_embedding: (T, H, W, 6) Plücker coordinates
        num_frames: Number of frames (should match T)
        dtype: Target dtype for the latents

    Returns:
        (1, 24, T, H, W) control latents ready for SimpleAdapter
    """
    assert plucker_embedding.ndim == 4, f"Expected plucker_embedding shape (T, H, W, 6), got {plucker_embedding.shape}"

    # Rearrange from (T, H, W, 6) to (1, 6, T, H, W)
    control_camera_video = plucker_embedding.permute(3, 0, 1, 2).unsqueeze(0)  # (1, 6, T, H, W)

    # Prepare for VAE latent matching (repeat first frame 4x + rest of frames)
    # This matches the temporal packing used in Wan Video (4x first frame for reference)
    control_camera_latents = torch.cat(
        [
            torch.repeat_interleave(control_camera_video[:, :, 0:1], repeats=4, dim=2),
            control_camera_video[:, :, 1:]
        ],
        dim=2
    ).transpose(1, 2)  # (1, T+3, 6, H, W)

    # Reshape to pack temporal dimension (matching VAE latent packing)
    b, f, c, h, w = control_camera_latents.shape
    control_camera_latents = control_camera_latents.contiguous().view(b, f // 4, 4, c, h, w).transpose(2, 3)
    control_camera_latents = control_camera_latents.contiguous().view(b, f // 4, c * 4, h, w).transpose(1, 2)
    # Result: (1, 24, num_frames, H, W)

    return control_camera_latents.to(dtype=dtype)


def prepare_camera_control_pose_latents(
    relative_pose_rt: torch.Tensor,
    num_frames: int,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """
    Pack relative pose (R|t) per original frame into latent-time features.

    We follow the same temporal packing used for video latents and Plücker control:
    - Repeat the first frame 4x, then append the remaining frames (T+3 frames total)
    - Group by 4 to match VAE temporal compression (length = (T-1)//4 + 1)

    Input:
        relative_pose_rt: (T, 12) where 12 = [R(3x3) flattened | t(3)]
        num_frames: T

    Output:
        (1, 48, F, 1, 1) where 48 = 12 * 4 and F = (T-1)//4 + 1
        This is intended for ReCamMaster-style per-layer pose encoders (Linear(48, dim)).
    """
    if not isinstance(relative_pose_rt, torch.Tensor):
        raise TypeError(f"relative_pose_rt must be a torch.Tensor, got {type(relative_pose_rt)}")
    if relative_pose_rt.ndim != 2 or int(relative_pose_rt.shape[1]) != 12:
        raise ValueError(f"Expected relative_pose_rt shape (T, 12), got {tuple(relative_pose_rt.shape)}")
    if int(relative_pose_rt.shape[0]) != int(num_frames):
        raise ValueError(f"Pose T={int(relative_pose_rt.shape[0])} does not match num_frames={int(num_frames)}")

    # (T+3, 12): repeat first frame 4x, then append remaining frames 1..T-1
    packed_seq = torch.cat(
        [relative_pose_rt[0:1].repeat(4, 1), relative_pose_rt[1:]],
        dim=0,
    )
    if packed_seq.shape[0] % 4 != 0:
        raise ValueError(f"Packed pose length must be divisible by 4, got {int(packed_seq.shape[0])}")

    f = int(packed_seq.shape[0] // 4)
    packed = packed_seq.view(f, 4, 12).reshape(f, 48)  # (F, 48)

    # (1, 48, F, 1, 1)
    out = packed.transpose(0, 1).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
    return out.to(dtype=dtype)


def prepare_camera_control_pose_latents_raw(
    relative_pose_rt: torch.Tensor,
    dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """
    Prepare raw RT pose features for ReCamMaster-style conditioning without temporal packing.

    Input:
        relative_pose_rt: (F, 12) where F is the latent-time length (e.g., 21 for 81-frame videos)

    Output:
        (1, 12, F, 1, 1)
    """
    if not isinstance(relative_pose_rt, torch.Tensor):
        raise TypeError(f"relative_pose_rt must be a torch.Tensor, got {type(relative_pose_rt)}")
    if relative_pose_rt.ndim != 2 or int(relative_pose_rt.shape[1]) != 12:
        raise ValueError(f"Expected relative_pose_rt shape (F, 12), got {tuple(relative_pose_rt.shape)}")

    out = relative_pose_rt.transpose(0, 1).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
    return out.to(dtype=dtype)
