import io
import os
from typing import Optional, Tuple

import numpy as np
from PIL import Image


def _decode_image_size_from_jpeg_bytes(jpeg_bytes: bytes) -> Tuple[int, int]:
    with Image.open(io.BytesIO(jpeg_bytes)) as img:
        w, h = img.size
    return int(h), int(w)


def project_points_to_video_frame(
    camera_pov_points3d: np.ndarray,
    camera_intrinsics: np.ndarray,
    height: int,
    width: int,
):
    """Project 3D camera points to 2D image plane.

    Args:
        camera_pov_points3d: (...,3) in camera coordinates.
        camera_intrinsics: (4,) [fx, fy, cx, cy].
        height, width: image size.
    Returns:
        uv: (...,2) float
        masks: (...) bool (in front of camera and within bounds)
    """
    u_d = camera_pov_points3d[..., 0] / (camera_pov_points3d[..., 2] + 1e-8)
    v_d = camera_pov_points3d[..., 1] / (camera_pov_points3d[..., 2] + 1e-8)
    f_u, f_v, c_u, c_v = camera_intrinsics
    u_d = u_d * f_u + c_u
    v_d = v_d * f_v + c_v
    masks = camera_pov_points3d[..., 2] >= 1.0
    masks = masks & (u_d >= 0) & (u_d < width) & (v_d >= 0) & (v_d < height)
    return np.stack([u_d, v_d], axis=-1), masks


def load_tapvid3d_tracks_npz(
    npz_path: str,
    num_frames: Optional[int] = None,
    normalize_cam: bool = True,
):
    """Load a TapVid3D-style trajectory benchmark NPZ (used by St4RTrack).

    Expected keys:
      - images_jpeg_bytes: list length T, each item bytes
      - tracks_XYZ: (T,N,3) camera-space tracks
      - fx_fy_cx_cy: (4,)
      - visibility: (T,N) bool
      - extrinsics_w2c: optional (T,4,4)
    """
    in_npz = np.load(npz_path, allow_pickle=True)
    images_jpeg_bytes = in_npz["images_jpeg_bytes"]
    tracks_xyz_cam = in_npz["tracks_XYZ"]
    intrinsics = in_npz["fx_fy_cx_cy"]
    visibility = in_npz["visibility"]
    extrinsics_w2c = in_npz["extrinsics_w2c"] if "extrinsics_w2c" in in_npz.files else None

    T = len(images_jpeg_bytes)
    if num_frames is not None:
        T = min(T, int(num_frames))
        images_jpeg_bytes = images_jpeg_bytes[:T]
        tracks_xyz_cam = tracks_xyz_cam[:T]
        visibility = visibility[:T]
        if extrinsics_w2c is not None:
            extrinsics_w2c = extrinsics_w2c[:T]

    h, w = _decode_image_size_from_jpeg_bytes(images_jpeg_bytes[0])
    tracks_uv, _ = project_points_to_video_frame(tracks_xyz_cam, intrinsics, h, w)

    if normalize_cam and extrinsics_w2c is not None:
        first_inv = np.linalg.inv(extrinsics_w2c[0])
        extrinsics_w2c = extrinsics_w2c.copy()
        for i in range(extrinsics_w2c.shape[0]):
            extrinsics_w2c[i] = extrinsics_w2c[i] @ first_inv

    if extrinsics_w2c is not None:
        extrinsics_c2w = np.linalg.inv(extrinsics_w2c)
        tracks_xyz_world = np.zeros_like(tracks_xyz_cam)
        for i in range(tracks_xyz_cam.shape[0]):
            R = extrinsics_c2w[i, :3, :3]
            t = extrinsics_c2w[i, :3, 3]
            tracks_xyz_world[i] = (R @ tracks_xyz_cam[i].T).T + t
    else:
        tracks_xyz_world = tracks_xyz_cam
        extrinsics_w2c = np.tile(np.eye(4), (T, 1, 1))

    video_name = os.path.splitext(os.path.basename(npz_path))[0]
    return {
        "video_name": video_name,
        "num_frames": int(T),
        "image_hw": (int(h), int(w)),
        "intrinsics": intrinsics.astype(np.float32),
        "tracks_xyz_cam": tracks_xyz_cam.astype(np.float32),
        "tracks_xyz_world": tracks_xyz_world.astype(np.float32),
        "tracks_uv": tracks_uv.astype(np.float32),
        "visibility": visibility.astype(np.bool_),
        "extrinsics_w2c": extrinsics_w2c.astype(np.float32) if extrinsics_w2c is not None else None,
    }


def load_tapvid3d_recon_npz(
    npz_path: str,
    num_frames: Optional[int] = None,
    normalize_cam: bool = True,
):
    """Load a TapVid3D-style reconstruction benchmark NPZ (used by St4RTrack).

    Expected keys:
      - images_jpeg_bytes: list length T
      - depth_map: (T,H,W)
      - fx_fy_cx_cy: (4,)
      - visibility: (T,H,W) bool
      - extrinsics_w2c: (T,4,4)
    """
    in_npz = np.load(npz_path, allow_pickle=True)
    images_jpeg_bytes = in_npz["images_jpeg_bytes"]
    depth_map = np.asarray(in_npz["depth_map"], dtype=np.float32)
    intrinsics = np.asarray(in_npz["fx_fy_cx_cy"], dtype=np.float32)
    visibility = np.asarray(in_npz["visibility"], dtype=np.bool_)
    extrinsics_w2c = in_npz["extrinsics_w2c"] if "extrinsics_w2c" in in_npz.files else None

    T = len(images_jpeg_bytes)
    if num_frames is None:
        num_frames = T
    T = min(T, int(num_frames))

    images_jpeg_bytes = images_jpeg_bytes[:T]
    depth_map = depth_map[:T]
    visibility = visibility[:T]
    if extrinsics_w2c is not None:
        extrinsics_w2c = extrinsics_w2c[:T]

    h, w = _decode_image_size_from_jpeg_bytes(images_jpeg_bytes[0])

    if normalize_cam and extrinsics_w2c is not None:
        first_inv = np.linalg.inv(extrinsics_w2c[0])
        extrinsics_w2c = extrinsics_w2c.copy()
        for i in range(extrinsics_w2c.shape[0]):
            extrinsics_w2c[i] = extrinsics_w2c[i] @ first_inv

    if extrinsics_w2c is None:
        extrinsics_w2c = np.tile(np.eye(4, dtype=np.float32), (T, 1, 1))

    extrinsics_c2w = np.linalg.inv(extrinsics_w2c)
    u, v = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    z = depth_map  # (T,H,W)
    x = (u[None] - intrinsics[2]) * z / intrinsics[0]
    y = (v[None] - intrinsics[3]) * z / intrinsics[1]
    recon_xyz_cam = np.stack([x, y, z], axis=-1).astype(np.float32)  # (T,H,W,3)

    recon_xyz_world = np.zeros_like(recon_xyz_cam)
    for i in range(T):
        R = extrinsics_c2w[i, :3, :3].astype(np.float32)
        t = extrinsics_c2w[i, :3, 3].astype(np.float32)
        recon_xyz_world_flat = (R @ recon_xyz_cam[i].reshape(-1, 3).T).T + t
        recon_xyz_world[i] = recon_xyz_world_flat.reshape(h, w, 3)

    video_name = os.path.splitext(os.path.basename(npz_path))[0]
    return {
        "video_name": video_name,
        "num_frames": int(T),
        "image_hw": (int(h), int(w)),
        "intrinsics": intrinsics.astype(np.float32),
        "depth_map": depth_map.astype(np.float32),
        "visibility": visibility.astype(np.bool_),
        "recon_xyz_world": recon_xyz_world.astype(np.float32),
        "extrinsics_w2c": extrinsics_w2c.astype(np.float32),
    }
