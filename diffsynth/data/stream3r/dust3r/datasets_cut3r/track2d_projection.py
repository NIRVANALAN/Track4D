"""Opt-in dense 2D supervision from metric 3D tracks and visibility labels.

The 3D track stays amodal.  UV regression is supervised only when the target
is visible in the current frame, while visibility BCE keeps every valid query
anchor in its support.  This mirrors the separation used by TAPNext and the
depth-consistency construction used by TrackCraft3r. When an adapter exposes
``track_2d_visibility_native``, that annotation is authoritative; depth
consistency is only the fallback for sources without per-track occlusion GT.
"""

from __future__ import annotations

import numpy as np


def attach_projected_track2d_to_views(
    views: list[dict],
    *,
    depth_rel_tol: float = 0.05,
    depth_abs_tol: float = 0.0,
) -> list[dict]:
    """Attach dense UV, query support, and per-frame visibility to ``views``.

    ``track_2d_valid_mask`` intentionally means query-supported rather than
    currently visible.  The loss uses it for visibility BCE and intersects it
    with ``track_2d_visibility`` for coordinate regression.
    """
    if not views:
        return views
    query_index = int(views[0].get("track_query_idx", 0))
    if not 0 <= query_index < len(views):
        raise ValueError(f"track_query_idx {query_index} is outside {len(views)} views")
    query_support = np.asarray(
        views[query_index]["track_valid_mask"], dtype=bool
    )
    height, width = query_support.shape

    for view in views:
        track_world = np.asarray(view["track"], dtype=np.float32)
        if track_world.shape != (height, width, 3):
            raise ValueError(
                f"track shape {track_world.shape} does not match query raster "
                f"{(height, width, 3)}"
            )
        camera_pose = np.asarray(view["camera_pose"], dtype=np.float32)
        intrinsics = np.asarray(view["camera_intrinsics"], dtype=np.float32)
        world_to_camera = np.linalg.inv(camera_pose)
        track_camera = (
            np.einsum("ij,hwj->hwi", world_to_camera[:3, :3], track_world)
            + world_to_camera[:3, 3]
        )
        z = track_camera[..., 2]
        finite = np.isfinite(track_camera).all(axis=-1)
        projectable = query_support & finite & (z > 0.1)
        safe_z = np.where(projectable, z, 1.0)
        u = intrinsics[0, 0] * track_camera[..., 0] / safe_z + intrinsics[0, 2]
        v = intrinsics[1, 1] * track_camera[..., 1] / safe_z + intrinsics[1, 2]
        # Nearest depth lookup matches the integer raster semantics already
        # used by the 3D supervision adapters.  It is only a visibility test;
        # UV regression retains the subpixel floating-point coordinates.
        # A non-projectable 3D point may still carry NaN/Inf coordinates.
        # Sanitize before the integer cast/indexing; ``in_bounds`` continues
        # to exclude these pixels from every supervision mask.
        u_index = np.where(np.isfinite(u), u, 0.0)
        v_index = np.where(np.isfinite(v), v, 0.0)
        px_unclipped = np.rint(u_index).astype(np.int64)
        py_unclipped = np.rint(v_index).astype(np.int64)
        in_bounds = (
            projectable
            & np.isfinite(u)
            & np.isfinite(v)
            & (px_unclipped >= 0)
            & (px_unclipped < width)
            & (py_unclipped >= 0)
            & (py_unclipped < height)
        )
        px = np.clip(px_unclipped, 0, width - 1)
        py = np.clip(py_unclipped, 0, height - 1)
        depth = np.asarray(view["depthmap"], dtype=np.float32)
        depth_sample = depth[py, px]
        depth_valid = np.isfinite(depth_sample) & (depth_sample > 0.0)
        threshold = np.maximum(
            float(depth_abs_tol), float(depth_rel_tol) * np.abs(z)
        )
        native_visibility = view.get("track_2d_visibility_native")
        if native_visibility is None:
            # TrackCraft3r TartanAir rule: nearest camera-Z lookup and 5%
            # relative error against the projected track depth.
            visible = (
                in_bounds
                & depth_valid
                & (np.abs(z - depth_sample) < threshold)
            )
            visibility_source = "gt_depth_consistency"
        else:
            native_visibility = np.asarray(native_visibility, dtype=bool)
            if native_visibility.shape != (height, width):
                raise ValueError(
                    "native 2D visibility shape "
                    f"{native_visibility.shape} does not match {(height, width)}"
                )
            visible = in_bounds & native_visibility
            visibility_source = "native_annotation"

        track_2d = np.zeros((height, width, 2), dtype=np.float32)
        track_2d[..., 0][projectable] = u[projectable]
        track_2d[..., 1][projectable] = v[projectable]
        view["track_2d"] = track_2d
        view["track_2d_valid_mask"] = query_support.copy()
        view["track_2d_visibility"] = visible.astype(bool)
        view["track_2d_visibility_source"] = visibility_source
    return views
