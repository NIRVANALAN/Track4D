"""Native-camera 2D trail demos; no GT alignment or benchmark scoring.

Projection support means finite, positive depth and inside the image. It is
not learned visibility and does not suppress points occluded by foreground.
"""
from pathlib import Path

import cv2
import imageio.v2 as imageio
import numpy as np


def project_tracks(tracks, intrinsics, cameras, image_hw):
    """Project [T,N,3] world tracks through [T,4,4] camera-to-world poses."""
    tracks = np.asarray(tracks)
    frames, queries, _ = tracks.shape
    if tracks.shape[-1] != 3 or intrinsics.shape != (frames, 3, 3):
        raise ValueError("expected XYZ tracks and one 3x3 intrinsic matrix per frame")
    if cameras.shape != (frames, 4, 4):
        raise ValueError("expected one 4x4 camera-to-world pose per frame")
    if not np.isfinite(intrinsics).all() or not np.isfinite(cameras).all():
        raise ValueError("camera matrices must be finite")
    h, w = image_hw
    uv = np.zeros((frames, queries, 2), np.float32)
    support = np.zeros((frames, queries), bool)
    for t in range(frames):
        inverse = np.linalg.inv(cameras[t])
        points = tracks[t] @ inverse[:3, :3].T + inverse[:3, 3]
        z = points[:, 2]
        k = intrinsics[t]
        uv[t, :, 0] = k[0, 0]*points[:, 0]/np.maximum(z, 1e-8)+k[0, 2]
        uv[t, :, 1] = k[1, 1]*points[:, 1]/np.maximum(z, 1e-8)+k[1, 2]
        support[t] = (np.isfinite(points).all(-1) & (z > 1e-6)
            & (uv[t, :, 0] >= 0) & (uv[t, :, 0] < w)
            & (uv[t, :, 1] >= 0) & (uv[t, :, 1] < h))
    return uv, support


def render_video(rgb, uv, support, query_xy, destination, *, fps=12, trail=12):
    """Write RGB | colored tracks MP4 and a five-frame PNG contact sheet."""
    destination = Path(destination)
    if destination.exists() or destination.with_suffix(".png").exists():
        raise FileExistsError("refusing to overwrite an existing visualization")
    frames, h, w, _ = rgb.shape
    if uv.shape != (frames, len(query_xy), 2) or support.shape != uv.shape[:2]:
        raise ValueError("RGB, tracks and support must share frame/query membership")
    if fps <= 0 or trail <= 0:
        raise ValueError("fps and trail length must be positive")
    x, y = query_xy.T
    hue = ((.8*x/w+.2*y/h)*179).astype(np.uint8)
    hsv = np.stack((hue, np.full_like(hue, 230), np.full_like(hue, 255)), -1)
    colors = cv2.cvtColor(hsv[:, None], cv2.COLOR_HSV2RGB)[:, 0]
    snapshots = []
    snapshot_ids = set(np.linspace(0, frames-1, min(5, frames)).round().astype(int))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(str(destination), fps=fps, codec="libx264",
            pixelformat="yuv420p", macro_block_size=1,
            ffmpeg_params=["-threads", "2", "-movflags", "+faststart"]) as writer:
        for t in range(frames):
            overlay = rgb[t].copy()
            for n, color in enumerate(colors):
                color = tuple(map(int, color))
                for a in range(max(1, t-trail+1), t+1):
                    if support[a-1, n] and support[a, n]:
                        cv2.line(overlay, tuple(np.rint(uv[a-1, n]).astype(int)),
                            tuple(np.rint(uv[a, n]).astype(int)), color, 1, cv2.LINE_AA)
                if support[t, n]:
                    cv2.circle(overlay, tuple(np.rint(uv[t, n]).astype(int)),
                        2, color, -1, cv2.LINE_AA)
            bar = np.zeros((52, 2*w, 3), np.uint8)
            cv2.putText(bar, f"RGB | MoT native-camera trails / frame {t:02d}",
                (8, 21), cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1)
            cv2.putText(bar, "No GT fit; in-frame support is NOT occlusion visibility",
                (8, 42), cv2.FONT_HERSHEY_SIMPLEX, .45, (200, 200, 200), 1)
            frame = np.concatenate((bar, np.concatenate((rgb[t], overlay), 1)))
            writer.append_data(frame)
            if t in snapshot_ids:
                snapshots.append(frame)
    imageio.imwrite(str(destination.with_suffix(".png")), np.concatenate(snapshots))
