"""CoTracker Kubric sparse tracks in the Track4D/Stream3R view schema.

The released data is commonly described as a 2D tracking dataset, but each
scene also stores per-track radial depth and calibrated cameras. Following
Track3R's ``Kubric_Tracks_Sparse`` loader, this adapter lifts the 2D
trajectories to sparse 3D tracks and rasters them at query-frame pixels.

Both known on-disk layouts are accepted explicitly::

    <root>/<scene>/<scene>.npy
    <root>/<scene>/<scene>/<scene>.npy
"""

from __future__ import annotations

import os
import os.path as osp

import numpy as np

from diffsynth.data.stream3r.dust3r.datasets_cut3r.base.base_stereo_view_dataset import (
    BaseStereoDynamicViewDataset,
)
from diffsynth.data.stream3r.dust3r.utils.image import imread_cv2


def _coerce_resolution_with_num_views(resolution, num_views: int | None):
    """Accept Track4D's common ``[[W,H], ...]`` video-config form."""
    if resolution is None or num_views is None:
        return resolution
    coerced = []
    for entry in resolution:
        if isinstance(entry, int):
            coerced.append((entry, int(num_views)))
        elif len(entry) == 2 and all(
            isinstance(value, (int, np.integer)) for value in entry
        ):
            coerced.append(([int(entry[0]), int(entry[1])], int(num_views)))
        else:
            coerced.append(entry)
    return coerced


class CoTrackerKubricSparseTracks(BaseStereoDynamicViewDataset):
    """Lift CoTracker-Kubric 2D trajectories to sparse world-space 3D tracks."""

    dataset_name = "CoTrackerKubricSparseTracks"

    def __init__(
        self,
        *,
        ROOT: str,
        split: str | None = "train",
        num_views: int | None = None,
        resolution=None,
        transform="ImgNorm",
        aug_crop=False,
        seed=None,
        allow_repeat=False,
        min_interval: int = 1,
        max_interval: int = 1,
        long_video_stride: int = 1,
        query_random_prob: float = 0.2,
        max_sequences: int | None = None,
        is_filter_dynamic: bool = False,
        filter_dynamic_threshold: float = 80,
        trackmask_usebbox_refine: bool = False,
        dynamic_filter_mode: str = "fixed_threshold",
        dynamic_filter_probability: float = 1.0,
        dynamic_filter_keep_min: float = 0.2,
        dynamic_filter_keep_max: float = 0.3,
    ):
        resolution = _coerce_resolution_with_num_views(resolution, num_views)
        super().__init__(
            split=split,
            resolution=resolution,
            transform=transform,
            aug_crop=aug_crop,
            seed=seed,
            allow_repeat=allow_repeat,
            is_filter_dynamic=is_filter_dynamic,
            filter_dynamic_threshold=filter_dynamic_threshold,
            trackmask_usebbox_refine=trackmask_usebbox_refine,
            dynamic_filter_mode=dynamic_filter_mode,
            dynamic_filter_probability=dynamic_filter_probability,
            dynamic_filter_keep_min=dynamic_filter_keep_min,
            dynamic_filter_keep_max=dynamic_filter_keep_max,
        )
        self.ROOT = osp.abspath(osp.expanduser(str(ROOT)))
        if not osp.isdir(self.ROOT):
            raise FileNotFoundError(f"CoTracker-Kubric root does not exist: {self.ROOT}")
        if split not in (None, "train"):
            raise ValueError(
                "the local CoTracker-Kubric release has no independent test split; "
                f"got split={split!r}"
            )
        if aug_crop not in (0, False):
            raise ValueError("CoTracker-Kubric currently requires aug_crop=0")
        self.video = True
        self.is_metric = False
        self.min_interval = int(min_interval)
        self.max_interval = int(max_interval)
        self.long_video_stride = int(long_video_stride)
        if self.long_video_stride < 1:
            raise ValueError("long_video_stride must be >= 1")
        self.query_random_prob = float(query_random_prob)
        if not 0.0 <= self.query_random_prob <= 1.0:
            raise ValueError("query_random_prob must be in [0,1]")
        if self.min_interval <= 0 or self.max_interval < self.min_interval:
            raise ValueError("require 0 < min_interval <= max_interval")
        if num_views is not None:
            self.num_views = int(num_views)
        if self.long_video_stride > 1:
            if self.long_video_stride % 4:
                raise ValueError("long_video_stride must be divisible by 4")
            if allow_repeat:
                raise ValueError("long_video_stride requires allow_repeat=False")
            if (int(self.num_views) - 1) % 4:
                raise ValueError(
                    "long_video_stride requires num_views=1+4*k for Wan latents"
                )
            if (
                self.min_interval != 1
                or self.max_interval != 1
                or self.query_random_prob != 0.0
            ):
                raise ValueError(
                    "long_video_stride requires contiguous query-0 sampling"
                )

        self._blender_to_opencv = np.diag([1.0, -1.0, -1.0, 1.0]).astype(
            np.float32
        )
        scene_ids = []
        for name in sorted(os.listdir(self.ROOT)):
            if name.startswith(".") or not osp.isdir(osp.join(self.ROOT, name)):
                continue
            try:
                self._resolve_scene_dir(name)
            except FileNotFoundError:
                continue
            scene_ids.append(name)
        if max_sequences is not None:
            scene_ids = scene_ids[: int(max_sequences)]
        if not scene_ids:
            raise FileNotFoundError(
                f"no CoTracker-Kubric scene payloads found under {self.ROOT}"
            )
        self.sceneids = scene_ids

    def _resolve_scene_dir(self, scene_id: str) -> str:
        flat = osp.join(self.ROOT, scene_id)
        nested = osp.join(flat, scene_id)
        for candidate in (flat, nested):
            if osp.isfile(osp.join(candidate, f"{scene_id}.npy")):
                return candidate
        raise FileNotFoundError(
            f"scene {scene_id!r} has neither {flat}/{scene_id}.npy nor "
            f"{nested}/{scene_id}.npy"
        )

    def __len__(self):
        return len(self.sceneids)

    def get_image_num(self):
        return len(self.sceneids) * int(self.num_views)

    @staticmethod
    def _camera_intrinsics(data: dict, height: int, width: int) -> np.ndarray:
        focal_length = float(np.asarray(data["camera"]["focal_length"]).reshape(()))
        sensor_width = float(np.asarray(data["camera"]["sensor_width"]).reshape(()))
        focal_px = focal_length * float(width) / sensor_width
        return np.array(
            [
                [focal_px, 0.0, width / 2.0],
                [0.0, focal_px, height / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )

    def _camera_pose_c2w(self, data: dict, frame_index: int) -> np.ndarray:
        position = np.asarray(
            data["camera"]["positions"][frame_index], dtype=np.float32
        )
        qw, qx, qy, qz = np.asarray(
            data["camera"]["quaternions"][frame_index], dtype=np.float32
        )
        rotation = np.array(
            [
                [
                    1 - 2 * qy * qy - 2 * qz * qz,
                    2 * qx * qy - 2 * qw * qz,
                    2 * qx * qz + 2 * qw * qy,
                ],
                [
                    2 * qx * qy + 2 * qw * qz,
                    1 - 2 * qx * qx - 2 * qz * qz,
                    2 * qy * qz - 2 * qw * qx,
                ],
                [
                    2 * qx * qz - 2 * qw * qy,
                    2 * qy * qz + 2 * qw * qx,
                    1 - 2 * qx * qx - 2 * qy * qy,
                ],
            ],
            dtype=np.float32,
        )
        pose = np.eye(4, dtype=np.float32)
        pose[:3, :3] = rotation
        pose[:3, 3] = position
        return (pose @ self._blender_to_opencv).astype(np.float32)

    @staticmethod
    def _radial_to_z_depth(radial_depth, xy, intrinsics):
        xy = np.asarray(xy, dtype=np.float32)
        radial = np.asarray(radial_depth, dtype=np.float32)
        fx, fy = float(intrinsics[0, 0]), float(intrinsics[1, 1])
        cx, cy = float(intrinsics[0, 2]), float(intrinsics[1, 2])
        ray_norm = np.sqrt(
            1.0
            + ((xy[..., 0] - cx) / fx) ** 2
            + ((xy[..., 1] - cy) / fy) ** 2
        )
        return radial / ray_norm

    def _get_views(self, idx, resolution, rng):
        spatial_resolution, num_views = resolution
        scene_id = self.sceneids[int(idx)]
        scene_dir = self._resolve_scene_dir(scene_id)
        data = np.load(
            osp.join(scene_dir, f"{scene_id}.npy"), allow_pickle=True
        ).item()

        total_frames = int(np.asarray(data["metadata"]["num_frames"]).reshape(()))
        if total_frames < int(num_views) and not self.allow_repeat:
            raise ValueError(
                f"scene {scene_id} has {total_frames} frames, fewer than requested {num_views}"
            )
        all_frame_ids = list(range(total_frames))
        if self.long_video_stride > 1:
            token_count = 1 + (int(num_views) - 1) // 4
            latent_num_frames = 1 + ((total_frames - 1 + 3) // 4)
            max_latent_start = latent_num_frames - token_count
            max_raw_start = min(total_frames - 1, 4 * max_latent_start)
            starts = list(range(0, max_raw_start + 1, self.long_video_stride))
            start_frame = starts[int(rng.integers(0, len(starts)))]
            positions = list(
                range(start_frame, min(start_frame + int(num_views), total_frames))
            )
            positions.extend(
                [total_frames - 1] * (int(num_views) - len(positions))
            )
            ordered_video = True
        else:
            latest_start = max(0, total_frames - int(num_views))
            start_frame = int(rng.integers(0, latest_start + 1))
            positions, ordered_video, _ = self.get_seq_from_start_id(
                int(num_views),
                start_frame,
                all_frame_ids,
                rng,
                min_interval=self.min_interval,
                max_interval=self.max_interval,
                video_prob=1.0,
                fix_interval_prob=1.0,
            )
        image_indices = np.asarray(all_frame_ids, dtype=np.int64)[positions]

        tracks_2d = np.asarray(data["coords"], dtype=np.float32)
        # CoTracker/Kubric stores False for visible and True for occluded.
        tracks_visible = ~np.asarray(data["visibility"], dtype=bool)
        tracks_radial_depth = np.asarray(data["coords_depth"], dtype=np.float32)
        if (
            tracks_2d.shape[:2] != tracks_visible.shape
            or tracks_visible.shape != tracks_radial_depth.shape
        ):
            raise ValueError(
                f"scene {scene_id} inconsistent track shapes: coords={tracks_2d.shape}, "
                f"visibility={tracks_visible.shape}, depth={tracks_radial_depth.shape}"
            )

        query_index = (
            int(rng.integers(0, int(num_views)))
            if rng.random() < self.query_random_prob
            else 0
        )
        query_frame = int(image_indices[query_index])
        query_rgb_path = osp.join(scene_dir, "frames", f"{query_frame:03d}.png")
        query_rgb = imread_cv2(query_rgb_path)
        height, width = query_rgb.shape[:2]
        query_intrinsics = self._camera_intrinsics(data, height, width)
        query_xy = tracks_2d[:, query_frame]
        query_z = self._radial_to_z_depth(
            tracks_radial_depth[:, query_frame], query_xy, query_intrinsics
        )
        query_in_bounds = (
            (query_xy[:, 0] >= 0)
            & (query_xy[:, 0] < width)
            & (query_xy[:, 1] >= 0)
            & (query_xy[:, 1] < height)
        )
        query_valid = (
            tracks_visible[:, query_frame]
            & query_in_bounds
            & np.isfinite(query_xy).all(axis=-1)
            & np.isfinite(query_z)
            & (query_z > 0)
        )
        query_pixels = query_xy.astype(np.int64)
        query_x = query_pixels[:, 0]
        query_y = query_pixels[:, 1]

        depth_range = np.asarray(data["metadata"]["depth_range"], dtype=np.float32)
        views = []
        for frame_index in image_indices.tolist():
            basename = f"{int(frame_index):03d}"
            rgb_path = osp.join(scene_dir, "frames", basename + ".png")
            rgb_image = imread_cv2(rgb_path)
            frame_height, frame_width = rgb_image.shape[:2]
            if (frame_height, frame_width) != (height, width):
                raise ValueError(
                    f"scene {scene_id} changes resolution from {(height, width)} to "
                    f"{(frame_height, frame_width)}"
                )
            intrinsics = self._camera_intrinsics(data, height, width)

            sidecar_depth = osp.join(scene_dir, "depths", basename + ".npy")
            if osp.isfile(sidecar_depth):
                # These sidecars are already camera-Z depth.
                depthmap = np.asarray(np.load(sidecar_depth), dtype=np.float32)
            else:
                raw_depth = np.asarray(data["depth"][int(frame_index)]).squeeze(-1)
                radial = depth_range[0] + raw_depth.astype(np.float32) * (
                    depth_range[1] - depth_range[0]
                ) / 65535.0
                yy, xx = np.meshgrid(
                    np.arange(height, dtype=np.float32),
                    np.arange(width, dtype=np.float32),
                    indexing="ij",
                )
                depthmap = self._radial_to_z_depth(
                    radial, np.stack([xx, yy], axis=-1), intrinsics
                ).astype(np.float32)

            target_xy = tracks_2d[:, int(frame_index)]
            target_z = self._radial_to_z_depth(
                tracks_radial_depth[:, int(frame_index)], target_xy, intrinsics
            )
            target_finite = (
                np.isfinite(target_xy).all(axis=-1)
                & np.isfinite(target_z)
                & (target_z > 0)
            )
            frame_valid = query_valid & target_finite
            x = (target_xy[:, 0] - intrinsics[0, 2]) * target_z / intrinsics[0, 0]
            y = (target_xy[:, 1] - intrinsics[1, 2]) * target_z / intrinsics[1, 1]
            track_camera = np.stack([x, y, target_z], axis=-1).astype(np.float32)

            track = np.zeros((height, width, 3), dtype=np.float32)
            track_valid_mask = np.zeros((height, width), dtype=bool)
            target_visibility = np.zeros((height, width), dtype=np.uint8)
            track[query_y[frame_valid], query_x[frame_valid]] = track_camera[frame_valid]
            track_valid_mask[query_y[frame_valid], query_x[frame_valid]] = True
            visible_valid = frame_valid & tracks_visible[:, int(frame_index)]
            target_visibility[
                query_y[visible_valid], query_x[visible_valid]
            ] = 1

            (
                rgb_image,
                depthmap,
                intrinsics,
                track,
                track_valid_mask,
                _unused_obj_coords,
                target_visibility,
            ) = self._crop_resize_if_necessary(
                rgb_image,
                depthmap,
                intrinsics,
                spatial_resolution,
                rng=rng,
                info=idx,
                track=track,
                track_valid_mask=track_valid_mask,
                allow_random_transpose=False,
                segm=target_visibility,
            )
            track_2d = np.zeros((*track.shape[:2], 2), dtype=np.float32)
            project_valid = track_valid_mask & np.isfinite(track).all(axis=-1)
            project_valid &= track[..., 2] > 0
            track_2d[..., 0][project_valid] = (
                intrinsics[0, 0] * track[..., 0][project_valid]
                / track[..., 2][project_valid]
                + intrinsics[0, 2]
            )
            track_2d[..., 1][project_valid] = (
                intrinsics[1, 1] * track[..., 1][project_valid]
                / track[..., 2][project_valid]
                + intrinsics[1, 2]
            )
            views.append(
                {
                    "img": rgb_image,
                    "track": track.astype(np.float32),
                    "track_valid_mask": track_valid_mask,
                    "track_2d": track_2d,
                    "track_2d_valid_mask": project_valid,
                    "track_2d_visibility": np.asarray(target_visibility, dtype=bool),
                    "track_2d_visibility_source": "native_annotation",
                    "depthmap": np.asarray(depthmap, dtype=np.float32),
                    "camera_pose": self._camera_pose_c2w(data, int(frame_index)),
                    "camera_intrinsics": np.asarray(intrinsics, dtype=np.float32),
                    "track_query_idx": query_index,
                    "dataset": self.dataset_name,
                    "label": f"{scene_id}_{basename}",
                    "instance": rgb_path,
                    "cache_source_video_id": scene_id,
                    "cache_source_frame_stem": basename,
                    "is_metric": self.is_metric,
                    "is_video": bool(ordered_video),
                    "quantile": np.array(1.0, dtype=np.float32),
                    "camera_only": False,
                    "depth_only": False,
                    "single_view": False,
                    "reset": False,
                    # Match Track3R: use rendered depth to lift tracks and form
                    # geometry condition, but do not train the depth head here.
                    "has_gt_depth": False,
                    "is_2d_track": True,
                }
            )

        if len(views) != int(num_views):
            raise RuntimeError(f"expected {num_views} views, built {len(views)}")
        return views


# Compatibility with the class name used by Track3R Hydra configs.
Kubric_Tracks_Sparse = CoTrackerKubricSparseTracks
