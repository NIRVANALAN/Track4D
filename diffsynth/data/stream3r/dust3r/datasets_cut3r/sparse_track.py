from __future__ import annotations

import gzip
import os
import os.path as osp
import pickle
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any

import cv2
from PIL import Image
import numpy as np
from numpy.lib import format as npy_format
import torch

from diffsynth.data.stream3r.dust3r.datasets_cut3r.base.base_stereo_view_dataset import (
    BaseStereoDynamicViewDataset,
)
from diffsynth.data.stream3r.dust3r.utils.image import imread_cv2


def _invert_se3_np(t: np.ndarray) -> np.ndarray:
    # Match Track3R preprocessing exactly. PointOdyssey extrinsics are close
    # to, but not perfectly, rigid (R.T @ R can differ from I by ~6e-4), so
    # the transpose shortcut changes camera poses and normalized pointmaps.
    return np.linalg.inv(np.asarray(t, dtype=np.float32)).astype(np.float32)


def _transform_points_np(t: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts)
    ones = np.ones((*pts.shape[:-1], 1), dtype=pts.dtype)
    pts_h = np.concatenate([pts, ones], axis=-1)
    out = np.einsum("ij,...j->...i", np.asarray(t, dtype=pts.dtype), pts_h)
    return out[..., :3]


def _project_world_points_to_camera_np(
    *,
    world_xyz: np.ndarray,
    w2c: np.ndarray,
    intrinsics: np.ndarray,
    eps_depth: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cam_xyz = _transform_points_np(w2c, np.asarray(world_xyz, dtype=np.float32)).astype(np.float32)
    z = cam_xyz[:, 2]
    finite = np.isfinite(cam_xyz).all(axis=-1) & (z >= float(eps_depth))
    z_safe = np.where(finite, z, 1.0).astype(np.float32)
    normalized = cam_xyz / z_safe[:, None]
    pix = np.einsum("ij,nj->ni", np.asarray(intrinsics, dtype=np.float32), normalized)
    uv = pix[:, :2].astype(np.float32)
    return uv, z.astype(np.float32), finite


def _depth_consistency_visible_mask(
    *,
    world_xyz: np.ndarray,
    w2c: np.ndarray,
    intrinsics: np.ndarray,
    depth: np.ndarray,
    threshold_m: float,
    base_valid: np.ndarray | None = None,
    eps_depth: float = 1e-6,
) -> np.ndarray:
    world_xyz = np.asarray(world_xyz, dtype=np.float32)
    if base_valid is None:
        valid = np.ones((world_xyz.shape[0],), dtype=np.bool_)
    else:
        valid = np.asarray(base_valid, dtype=bool).copy()

    uv, z, finite = _project_world_points_to_camera_np(
        world_xyz=world_xyz,
        w2c=w2c,
        intrinsics=intrinsics,
        eps_depth=eps_depth,
    )
    h, w = depth.shape[:2]
    safe_uv = np.nan_to_num(uv, nan=0.0, posinf=0.0, neginf=0.0)
    x = np.rint(safe_uv[:, 0]).astype(np.int64)
    y = np.rint(safe_uv[:, 1]).astype(np.int64)
    in_bounds = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    keep = valid & finite & in_bounds

    out = np.zeros_like(valid, dtype=np.bool_)
    if np.any(keep):
        observed = np.asarray(depth, dtype=np.float32)[y[keep], x[keep]]
        depth_ok = np.isfinite(observed) & (observed > float(eps_depth)) & (np.abs(observed - z[keep]) <= float(threshold_m))
        keep_idx = np.flatnonzero(keep)
        out[keep_idx[depth_ok]] = True
    return out


def _transform_points_torch(t: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    if pts.shape[-1] == t.shape[-1] - 1:
        pts = torch.nn.functional.pad(pts, (0, 1), value=1)
    return torch.einsum("ij,nj->ni", t.to(pts.dtype), pts)[..., :3]


def _invert_se3_torch(t: torch.Tensor) -> torch.Tensor:
    out = torch.eye(4, dtype=t.dtype, device=t.device)
    r = t[:3, :3]
    tr = t[:3, 3]
    out[:3, :3] = r.transpose(0, 1)
    out[:3, 3] = -(r.transpose(0, 1) @ tr)
    return out


def _to_4x4_torch(m: torch.Tensor) -> torch.Tensor:
    out = torch.eye(4, dtype=m.dtype, device=m.device)
    out[:3, :3] = m
    return out


def _se3_from_rt_torch(r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    out = torch.eye(4, dtype=r.dtype, device=r.device)
    out[:3, :3] = r
    out[:3, 3] = t
    return out


def _inside_image_torch(xy: torch.Tensor, image_size: tuple[int, int]) -> torch.Tensor:
    h, w = image_size
    x, y = xy.unbind(-1)
    return (0 <= x) & (x < w) & (0 <= y) & (y < h)


def _yaw_rotation_torch(yaw: Any) -> torch.Tensor:
    yaw = torch.as_tensor(yaw)
    cos_yaw = torch.cos(yaw)
    sin_yaw = torch.sin(yaw)
    zeros = torch.zeros_like(yaw)
    ones = torch.ones_like(yaw)
    return torch.stack(
        [
            torch.stack([cos_yaw, -sin_yaw, zeros], dim=-1),
            torch.stack([sin_yaw, cos_yaw, zeros], dim=-1),
            torch.stack([zeros, zeros, ones], dim=-1),
        ],
        dim=-2,
    )


def _create_pointmap_torch(
    image_size: tuple[int, int],
    coords_2d: torch.Tensor,
    values: torch.Tensor,
) -> torch.Tensor:
    h, w = image_size
    channels = int(values.shape[-1])
    xs, ys = coords_2d.long().chunk(2, dim=-1)
    coords_1d = ys * w + xs
    coords_1d = coords_1d.expand(-1, channels)
    pointmap = torch.zeros((h * w, channels), dtype=values.dtype, device=values.device)
    if coords_1d.numel() > 0:
        pointmap.scatter_(0, coords_1d, values)
    return pointmap.reshape(h, w, channels)


def _rasterize_query_tracks_to_target_camera(
    *,
    image_size: tuple[int, int],
    query_xy: np.ndarray,
    target_world_xyz: np.ndarray,
    target_w2c: np.ndarray,
    query_valid: np.ndarray,
    target_valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    h, w = image_size
    query_xy = np.asarray(query_xy, dtype=np.float32)
    target_world_xyz = np.asarray(target_world_xyz, dtype=np.float32)
    query_valid = np.asarray(query_valid, dtype=bool)
    if target_valid is None:
        target_valid = np.ones_like(query_valid, dtype=np.bool_)
    else:
        target_valid = np.asarray(target_valid, dtype=bool)

    finite = np.isfinite(query_xy).all(axis=-1) & np.isfinite(target_world_xyz).all(axis=-1)
    safe_xy = np.nan_to_num(query_xy, nan=0.0, posinf=0.0, neginf=0.0)
    safe_xy[~finite] = 0.0
    x = np.rint(safe_xy[:, 0]).astype(np.int64)
    y = np.rint(safe_xy[:, 1]).astype(np.int64)
    in_bounds = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    keep = query_valid & target_valid & finite & in_bounds

    track = np.zeros((h, w, 3), dtype=np.float32)
    mask = np.zeros((h, w), dtype=np.bool_)
    if np.any(keep):
        # BaseStereoDynamicViewDataset converts `track` from each view's camera
        # frame to world coordinates after crop/resize. Emit target-camera
        # coordinates here to match that contract.
        target_cam = _transform_points_np(target_w2c, target_world_xyz[keep]).astype(np.float32)
        track[y[keep], x[keep]] = target_cam
        mask[y[keep], x[keep]] = True
    return track, mask


def _read_depth_u16_metric(path: str, max_depth: float = 1000.0) -> np.ndarray:
    raw = cv2.imread(path, cv2.IMREAD_ANYDEPTH)
    if raw is None:
        raise FileNotFoundError(path)
    depth = raw.astype(np.float32) / float(np.iinfo(np.uint16).max) * float(max_depth)
    depth[~np.isfinite(depth)] = 0.0
    return depth


class _SceneRecord:
    def __init__(self, name: str, path: Path, frame_ids: list[int]):
        self.name = name
        self.path = path
        self.frame_ids = frame_ids


def _coerce_resolution_with_num_views(resolution, num_views: int | None):
    """Accept Track4D's common [[W, H], ...] config form for video datasets."""
    if resolution is None or num_views is None:
        return resolution

    coerced = []
    for entry in resolution:
        if isinstance(entry, int):
            coerced.append((entry, int(num_views)))
            continue
        if len(entry) == 2 and all(isinstance(v, (int, np.integer)) for v in entry):
            coerced.append(([int(entry[0]), int(entry[1])], int(num_views)))
        else:
            coerced.append(entry)
    return coerced


class _SparseTrackSequenceDataset(BaseStereoDynamicViewDataset):
    dataset_name = "SparseTrack"
    default_split: str | None = None

    def __init__(
        self,
        *,
        ROOT: str,
        split: str | None = None,
        num_views: int | None = None,
        resolution=None,
        transform="ImgNorm",
        aug_crop=False,
        seed=None,
        allow_repeat=False,
        min_interval: int = 1,
        max_interval: int = 4,
        long_video_stride: int = 1,
        query_random_prob: float = 0.2,
        max_sequences: int | None = None,
        max_samples_per_sequence: int | None = None,
        is_filter_dynamic: bool = False,
        filter_dynamic_threshold: float = 80,
        trackmask_usebbox_refine: bool = False,
        dynamic_filter_mode: str = "fixed_threshold",
        dynamic_filter_probability: float = 1.0,
        dynamic_filter_keep_min: float = 0.2,
        dynamic_filter_keep_max: float = 0.3,
        sparse_track_use_target_validity: bool = False,
        sparse_track_depth_occlusion_filter: bool = False,
        sparse_track_target_depth_occlusion_filter: bool | None = None,
        sparse_track_depth_occlusion_threshold_m: float = 0.15,
        skip_rgb_decode: bool = False,
        query_pointmap_only: bool = False,
        return_track_2d: bool = False,
        track_2d_depth_rel_tol: float = 0.05,
        track_2d_depth_abs_tol: float = 0.0,
        **kwargs,
    ):
        if kwargs:
            unknown = ", ".join(sorted(kwargs))
            raise TypeError(f"Unexpected {type(self).__name__} arguments: {unknown}")
        self.ROOT = str(ROOT)
        self.root = Path(ROOT)
        self.min_interval = int(min_interval)
        self.max_interval = int(max_interval)
        self.long_video_stride = int(long_video_stride)
        if self.long_video_stride < 1:
            raise ValueError(f"long_video_stride must be >= 1, got {long_video_stride}")
        if self.long_video_stride > 1:
            if allow_repeat:
                raise ValueError("long_video_stride requires allow_repeat=False")
            if num_views is None or (int(num_views) - 1) % 4:
                raise ValueError(
                    "long_video_stride requires num_views=1+4*k for Wan temporal latents"
                )
            if self.min_interval != 1 or self.max_interval != 1 or float(query_random_prob) != 0.0:
                raise ValueError(
                    "long_video_stride requires exact contiguous query-0 sampling: "
                    "min_interval=1, max_interval=1, query_random_prob=0"
                )
        self.query_random_prob = float(query_random_prob)
        self.max_sequences = None if max_sequences is None else int(max_sequences)
        self.max_samples_per_sequence = None if max_samples_per_sequence is None else int(max_samples_per_sequence)
        self.sparse_track_use_target_validity = bool(sparse_track_use_target_validity)
        self.sparse_track_depth_occlusion_filter = bool(sparse_track_depth_occlusion_filter)
        # Backward compatibility: historical configs used one flag for both
        # query-anchor reconstruction and target-frame filtering.  Track3R's
        # contract filters anchors at the query only, then supervises their
        # trajectories through target occlusion, so formal aligned configs can
        # now disable the target half independently.
        self.sparse_track_target_depth_occlusion_filter = (
            self.sparse_track_depth_occlusion_filter
            if sparse_track_target_depth_occlusion_filter is None
            else bool(sparse_track_target_depth_occlusion_filter)
        )
        self.sparse_track_depth_occlusion_threshold_m = float(sparse_track_depth_occlusion_threshold_m)
        self.skip_rgb_decode = bool(skip_rgb_decode)
        self.query_pointmap_only = bool(query_pointmap_only)
        self.return_track_2d = bool(return_track_2d)
        self.track_2d_depth_rel_tol = float(track_2d_depth_rel_tol)
        self.track_2d_depth_abs_tol = float(track_2d_depth_abs_tol)
        if self.query_pointmap_only and self.sparse_track_target_depth_occlusion_filter:
            raise ValueError(
                "query_pointmap_only=True is incompatible with "
                "sparse_track_target_depth_occlusion_filter=True because target-frame "
                "depth is intentionally not loaded"
            )
        self.video = True
        self.is_metric = True
        resolution = _coerce_resolution_with_num_views(resolution, num_views)
        super().__init__(
            split=self.default_split if split is None else split,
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
        if num_views is not None:
            self.num_views = int(num_views)
        self._load_data()

    def __getitem__(self, idx):
        views = super().__getitem__(idx)
        if self.return_track_2d:
            from .track2d_projection import attach_projected_track2d_to_views

            attach_projected_track2d_to_views(
                views,
                depth_rel_tol=self.track_2d_depth_rel_tol,
                depth_abs_tol=self.track_2d_depth_abs_tol,
            )
        return views

    def _discover_sequences(self) -> list[_SceneRecord]:
        raise NotImplementedError

    def _load_frame_payload(
        self,
        scene: _SceneRecord,
        frame_id: int,
        *,
        load_depth: bool = True,
        reference_hw: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        raise NotImplementedError

    def _build_track_for_frames(
        self,
        *,
        scene: _SceneRecord,
        frame_ids: list[int],
        query_local_idx: int,
        frame_payloads: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, np.ndarray]]:
        raise NotImplementedError

    def _load_data(self) -> None:
        scenes = self._discover_sequences()
        if self.max_sequences is not None:
            scenes = scenes[: self.max_sequences]
        if not scenes:
            raise ValueError(f"{type(self).__name__} found no usable sequences under {self.root!s}")

        self.scenes = scenes
        self.sceneids: list[int] = []
        self.images: list[int] = []
        self.start_img_ids: list[int] = []
        # Keep this table indexed by the original ``self.scenes`` index.
        # Some corpora (notably SynthVerse) contain short sequences that are
        # rejected below.  A compressed append-only table then disagrees with
        # ``sceneids`` and makes an accepted sample read another sequence's
        # frame ids during random-window sampling.
        self.scene_img_list: list[list[int] | None] = [None] * len(self.scenes)

        offset = 0
        for scene_idx, scene in enumerate(self.scenes):
            num_imgs = len(scene.frame_ids)
            cut_off = self.num_views if not self.allow_repeat else max(self.num_views // 3, 3)
            if num_imgs < cut_off:
                continue
            img_ids = list(np.arange(num_imgs) + offset)
            start_ids = img_ids[: num_imgs - cut_off + 1]
            if self.max_samples_per_sequence is not None:
                start_ids = start_ids[: self.max_samples_per_sequence]
            if self.long_video_stride > 1:
                token_count = 1 + (self.num_views - 1) // 4
                latent_num_frames = 1 + ((num_imgs - 1 + 3) // 4)
                max_latent_start = latent_num_frames - token_count
                max_raw_start = min(num_imgs - 1, 4 * max_latent_start)
                start_ids = [
                    img_ids[offset]
                    for offset in range(0, max_raw_start + 1, self.long_video_stride)
                ]
            self.start_img_ids.extend(start_ids)
            self.sceneids.extend([scene_idx] * num_imgs)
            self.images.extend(scene.frame_ids)
            self.scene_img_list[scene_idx] = img_ids
            offset += num_imgs

        if not self.start_img_ids:
            raise ValueError(
                f"{type(self).__name__} has no samples for ROOT={self.ROOT!r}, "
                f"split={self.split!r}, num_views={self.num_views}."
            )

    def __len__(self) -> int:
        return len(self.start_img_ids)

    def get_image_num(self) -> int:
        return len(self.images)

    def _get_views(self, idx, resolution, rng):
        resolution, num_views = resolution
        start_id = self.start_img_ids[idx]
        scene = self.scenes[self.sceneids[start_id]]
        all_image_ids = self.scene_img_list[self.sceneids[start_id]]
        if all_image_ids is None:
            raise RuntimeError("accepted sparse-track sample has no scene image-id table")
        if self.long_video_stride > 1:
            pos_ref = all_image_ids.index(start_id)
            pos = list(range(pos_ref, min(pos_ref + num_views, len(all_image_ids))))
            pos.extend([len(all_image_ids) - 1] * (num_views - len(pos)))
            ordered_video = True
        else:
            pos, ordered_video, _ = self.get_seq_from_start_id(
                num_views,
                start_id,
                all_image_ids,
                rng,
                min_interval=self.min_interval,
                max_interval=self.max_interval,
                video_prob=1.0,
                fix_interval_prob=1.0,
            )
        image_idxs = np.array(all_image_ids)[pos]
        frame_ids = [int(self.images[i]) for i in image_idxs]
        if rng.random() < self.query_random_prob:
            track_query_idx = int(rng.integers(0, num_views))
        else:
            track_query_idx = 0
        # The discriminative tracker is anchored by one query-frame pointmap.
        # In the opt-in query-only contract, load its depth first and use
        # shape-correct zero depth for all other frames. Sparse trajectories,
        # poses and intrinsics are still loaded for every target frame.
        if self.query_pointmap_only:
            query_payload = self._load_frame_payload(
                scene, frame_ids[track_query_idx], load_depth=True
            )
            query_hw = tuple(int(v) for v in np.asarray(query_payload["depth"]).shape[:2])
            frame_payloads = []
            for local_idx, frame_id in enumerate(frame_ids):
                if local_idx == track_query_idx:
                    frame_payloads.append(query_payload)
                else:
                    frame_payloads.append(
                        self._load_frame_payload(
                            scene,
                            frame_id,
                            load_depth=False,
                            reference_hw=query_hw,
                        )
                    )
        else:
            # Historical contract: load one dense depth map per video frame.
            frame_payloads = [self._load_frame_payload(scene, frame_id) for frame_id in frame_ids]
        track_payloads = self._build_track_for_frames(
            scene=scene,
            frame_ids=frame_ids,
            query_local_idx=track_query_idx,
            frame_payloads=frame_payloads,
        )

        views = []
        for local_idx, (frame_id, frame) in enumerate(zip(frame_ids, frame_payloads)):
            track_payload = track_payloads[local_idx]
            native_visibility = track_payload.get("track_2d_visibility_native")
            resized = self._crop_resize_if_necessary(
                frame["rgb"],
                frame["depth"],
                frame["intrinsics"],
                resolution,
                rng=rng,
                info=(scene.name, frame_id),
                track=track_payload["track"],
                track_valid_mask=track_payload["track_valid_mask"],
                segm=(
                    np.asarray(native_visibility, dtype=np.uint8)
                    if native_visibility is not None
                    else None
                ),
                allow_random_transpose=False,
            )
            rgb_image, depthmap, intrinsics, track, track_valid_mask = resized[:5]
            resized_native_visibility = resized[6] if len(resized) == 7 else None
            view = dict(
                    img=rgb_image,
                    depthmap=depthmap.astype(np.float32),
                    camera_pose=frame["camera_pose"].astype(np.float32),
                    camera_intrinsics=intrinsics.astype(np.float32),
                    track=track.astype(np.float32),
                    track_valid_mask=track_valid_mask.astype(np.bool_),
                    track_query_idx=int(track_query_idx),
                    dataset=self.dataset_name,
                    label=f"{scene.name}_{frame_id:05d}",
                    instance=str(frame["instance"]),
                    source_rgb_decode_skipped=bool(self.skip_rgb_decode),
                    query_pointmap_only=bool(self.query_pointmap_only),
                    query_pointmap_depth_loaded=bool(
                        not self.query_pointmap_only or local_idx == track_query_idx
                    ),
                    is_metric=self.is_metric,
                    is_video=ordered_video,
                    quantile=np.array(1.0, dtype=np.float32),
                    camera_only=False,
                    depth_only=False,
                    single_view=False,
                    reset=False,
                )
            if resized_native_visibility is not None:
                view["track_2d_visibility_native"] = np.asarray(
                    resized_native_visibility, dtype=bool
                )
            # Track3R per-frame datasets expose ROOT-relative provenance for
            # the one-file-per-video long latent cache. Legacy sparse datasets
            # retain the historical view schema.
            if hasattr(self, "_scene_payload_root") and hasattr(self, "_frame_stems"):
                view["cache_source_video_id"] = (
                    self._scene_payload_root(scene.path).relative_to(self.root).as_posix()
                )
                view["cache_source_frame_stem"] = self._frame_stems[
                    (scene.name, int(frame_id))
                ]
            views.append(view)
        return views


class PointOdysseySparseTrack(_SparseTrackSequenceDataset):
    dataset_name = "PointOdysseySparseTrack"
    default_split = "train"
    # Some local PointOdyssey scenes contain only 2D tracks; their anno.npz
    # stores trajs_3d as a scalar placeholder. Keep the known list as a cheap
    # fast path, and also verify NPZ array headers during discovery so newly
    # discovered malformed scenes are skipped before workers can sample them.
    _known_missing_3d_track_scenes = {
        "character",
        "character0",
        "character0_",
        "character0_f",
        "character0_f2",
        "character1",
        "character1_f",
        "character2",
        "character2_",
        "character2_f",
        "character3",
        "character3_f",
        "character4",
        "character4_",
        "character4_f",
        "character5",
        "character5_",
        "character5_f",
        "character6",
        "character6_f",
        "gso_in_big",
        "gso_out_big",
    }

    def __init__(
        self,
        *args,
        pointodyssey_cache_scenes: int = 4,
        processed_root: str | None = None,
        data_root: str | None = None,
        anno_chunk_size: int = 30,
        **kwargs,
    ):
        requested_root = Path(kwargs.get("ROOT", ""))
        requested_split = str(kwargs.get("split", self.default_split))
        # dpm-next keeps RGB/depth in `pointodyssey/` and chunked annotations in
        # `po_processed/`.  Accept either the raw root (legacy Track4D contract)
        # or the processed root the user normally has in a training config.
        if processed_root is None and (requested_root / f"seq_data.{requested_split}.npz").is_file():
            processed_root = str(requested_root)
            if data_root is None:
                data_root = str(requested_root.parent / "pointodyssey")
        if data_root is not None:
            kwargs["ROOT"] = str(data_root)
        self.processed_root = Path(processed_root) if processed_root else None
        self.anno_chunk_size = int(anno_chunk_size)
        if self.processed_root is not None and not Path(kwargs.get("ROOT", "")).is_dir():
            raise ValueError(
                "PointOdyssey processed annotations need the raw RGB/depth root; "
                f"resolved data_root={kwargs.get('ROOT')!r} from processed_root={str(self.processed_root)!r}. "
                "Pass data_root=... explicitly if it is not the sibling `pointodyssey/` directory."
            )
        self._anno_cache_max = int(pointodyssey_cache_scenes)
        self._anno_cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
        self._processed_num_frames: dict[str, int] = {}
        super().__init__(*args, **kwargs)

    @staticmethod
    def _npz_member_shape(path: Path, member: str) -> tuple[int, ...] | None:
        try:
            with zipfile.ZipFile(path) as zf:
                with zf.open(f"{member}.npy") as f:
                    version = npy_format.read_magic(f)
                    if version == (1, 0):
                        shape, _fortran_order, _dtype = npy_format.read_array_header_1_0(f)
                    elif version == (2, 0):
                        shape, _fortran_order, _dtype = npy_format.read_array_header_2_0(f)
                    else:
                        shape, _fortran_order, _dtype = npy_format._read_array_header(f, version)
            return tuple(int(v) for v in shape)
        except (KeyError, OSError, ValueError, zipfile.BadZipFile):
            return None

    @classmethod
    def _anno_header_shapes_are_usable(cls, anno_path: Path) -> bool:
        expected = {
            "trajs_2d": (3, 2),
            "trajs_3d": (3, 3),
            "valids": (2, None),
            "visibs": (2, None),
            "intrinsics": (3, (3, 3)),
            "extrinsics": (3, (4, 4)),
        }
        for member, (ndim, tail) in expected.items():
            shape = cls._npz_member_shape(anno_path, member)
            if shape is None or len(shape) != ndim:
                return False
            if isinstance(tail, int) and shape[-1] != tail:
                return False
            if isinstance(tail, tuple) and shape[-len(tail) :] != tail:
                return False
        return True

    def _discover_sequences(self) -> list[_SceneRecord]:
        if self.processed_root is not None:
            index_path = self.processed_root / f"seq_data.{self.split}.npz"
            if not index_path.is_file():
                raise ValueError(f"PointOdyssey processed index not found: {index_path}")
            with np.load(index_path) as index:
                scene_names = [str(v) for v in index["scene_name"].tolist()]
                num_frames = [int(v) for v in index["num_frames"].tolist()]
            scenes = []
            for scene_name, n_frames in zip(scene_names, num_frames):
                raw_scene = self.root / str(self.split) / scene_name
                processed_anno = self.processed_root / str(self.split) / scene_name / "anno"
                if not (raw_scene / "rgbs").is_dir() or not (raw_scene / "depths").is_dir():
                    continue
                if not processed_anno.is_dir():
                    continue
                # `seq_data.<split>.npz` is produced by the dpm-next preprocessor
                # from these raw folders. Trust its contiguous frame count instead
                # of issuing millions of Lustre stat calls at every worker startup.
                frame_ids = list(range(n_frames))
                if frame_ids and (raw_scene / "rgbs" / "rgb_00000.jpg").is_file():
                    self._processed_num_frames[scene_name] = n_frames
                    scenes.append(_SceneRecord(scene_name, raw_scene, frame_ids))
            return scenes

        split_root = self.root / str(self.split)
        if not split_root.is_dir():
            raise ValueError(f"PointOdyssey split directory not found: {split_root}")
        scenes = []
        for scene_dir in sorted(p for p in split_root.iterdir() if p.is_dir()):
            if str(scene_dir.name) in self._known_missing_3d_track_scenes:
                continue
            anno_path = scene_dir / "anno.npz"
            rgb_dir = scene_dir / "rgbs"
            if not anno_path.is_file() or not rgb_dir.is_dir():
                continue
            if not self._anno_header_shapes_are_usable(anno_path):
                continue
            frame_ids = sorted(
                int(p.stem.split("_")[-1])
                for p in rgb_dir.glob("rgb_*.jpg")
                if p.stem.split("_")[-1].isdigit()
            )
            if frame_ids:
                scenes.append(_SceneRecord(scene_dir.name, scene_dir, frame_ids))
        return scenes

    @staticmethod
    def _validate_anno_arrays(scene: _SceneRecord, anno: dict[str, np.ndarray]) -> None:
        required = ("trajs_2d", "trajs_3d", "valids", "visibs", "intrinsics", "extrinsics")
        missing = [k for k in required if k not in anno]
        if missing:
            raise ValueError(f"PointOdyssey scene {scene.name!r} is missing annotation arrays: {missing}")

        checks = [
            ("trajs_2d", anno["trajs_2d"].ndim == 3 and anno["trajs_2d"].shape[-1] == 2, "(T,N,2)"),
            ("trajs_3d", anno["trajs_3d"].ndim == 3 and anno["trajs_3d"].shape[-1] == 3, "(T,N,3)"),
            ("valids", anno["valids"].ndim == 2, "(T,N)"),
            ("visibs", anno["visibs"].ndim == 2, "(T,N)"),
            ("intrinsics", anno["intrinsics"].ndim == 3 and anno["intrinsics"].shape[-2:] == (3, 3), "(T,3,3)"),
            ("extrinsics", anno["extrinsics"].ndim == 3 and anno["extrinsics"].shape[-2:] == (4, 4), "(T,4,4)"),
        ]
        bad = [f"{name}: shape={getattr(anno[name], 'shape', None)} expected {expected}" for name, ok, expected in checks if not ok]
        if bad:
            raise ValueError(f"PointOdyssey scene {scene.name!r} has unusable annotations: {bad}")

    def _load_anno(self, scene: _SceneRecord) -> dict[str, np.ndarray]:
        key = str(scene.path)
        if key in self._anno_cache:
            self._anno_cache.move_to_end(key)
            return self._anno_cache[key]
        with np.load(scene.path / "anno.npz") as z:
            anno = {k: z[k] for k in z.files}
        self._validate_anno_arrays(scene, anno)
        self._anno_cache[key] = anno
        while len(self._anno_cache) > self._anno_cache_max:
            self._anno_cache.popitem(last=False)
        return anno

    def _load_processed_anno_chunk(self, scene: _SceneRecord, frame_id: int) -> tuple[dict[str, np.ndarray], int]:
        if self.processed_root is None:
            raise RuntimeError("processed PointOdyssey annotation requested without processed_root")
        start = int(frame_id) // self.anno_chunk_size * self.anno_chunk_size
        end = min(start + self.anno_chunk_size, self._processed_num_frames[scene.name])
        key = f"{scene.name}:{start}:{end}"
        if key in self._anno_cache:
            self._anno_cache.move_to_end(key)
            return self._anno_cache[key], start
        chunk_path = self.processed_root / str(self.split) / scene.name / "anno" / f"anno_{start:05d}_{end:05d}.npz"
        if not chunk_path.is_file():
            matches = sorted(chunk_path.parent.glob(f"anno_{start:05d}_*.npz"))
            if len(matches) != 1:
                raise FileNotFoundError(f"PointOdyssey annotation chunk not found: {chunk_path}")
            chunk_path = matches[0]
        with np.load(chunk_path) as z:
            anno = {k: z[k] for k in z.files}
        required = {"trajs_3d", "intrinsics", "extrinsics"}
        missing = sorted(required.difference(anno))
        if missing:
            raise ValueError(f"PointOdyssey annotation chunk {chunk_path} is missing {missing}")
        track3r_required = {"trajs_2d", "valids", "visibs"}
        missing = sorted(track3r_required.difference(anno))
        if missing:
            raise ValueError(
                f"PointOdyssey annotation chunk {chunk_path} is missing Track3R query fields {missing}. "
                "Run scripts/data_prep/add_track3r_fields_to_pointodyssey_chunks.py first."
            )
        self._anno_cache[key] = anno
        while len(self._anno_cache) > self._anno_cache_max:
            self._anno_cache.popitem(last=False)
        return anno, start

    def _load_anno_frames(self, scene: _SceneRecord, frame_ids: list[int]) -> dict[int, dict[str, np.ndarray]]:
        if self.processed_root is None:
            anno = self._load_anno(scene)
            return {frame_id: {k: v[frame_id] for k, v in anno.items()} for frame_id in frame_ids}
        frames = {}
        for frame_id in frame_ids:
            chunk, start = self._load_processed_anno_chunk(scene, frame_id)
            local_idx = int(frame_id) - start
            frames[frame_id] = {k: v[local_idx] for k, v in chunk.items()}
        return frames

    def _load_frame_payload(
        self,
        scene: _SceneRecord,
        frame_id: int,
        *,
        load_depth: bool = True,
        reference_hw: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        anno = self._load_anno_frames(scene, [frame_id])[frame_id]
        rgb_path = scene.path / "rgbs" / f"rgb_{frame_id:05d}.jpg"
        depth_path = scene.path / "depths" / f"depth_{frame_id:05d}.png"
        depth = _read_depth_u16_metric(str(depth_path)) if load_depth else None
        if self.skip_rgb_decode:
            if depth is not None:
                image_hw = tuple(int(v) for v in depth.shape[:2])
            elif reference_hw is not None:
                image_hw = tuple(int(v) for v in reference_hw)
            else:
                raise ValueError("RGB-free query-only payload requires reference_hw")
            rgb = Image.new("RGB", (image_hw[1], image_hw[0]))
        else:
            rgb = imread_cv2(str(rgb_path))
            image_hw = tuple(int(v) for v in np.asarray(rgb).shape[:2])
        if depth is None:
            depth = np.zeros(image_hw, dtype=np.float32)
        elif tuple(depth.shape[:2]) != image_hw:
            raise ValueError(
                f"PointOdyssey RGB/depth shape mismatch for {scene.name}/{frame_id}: "
                f"rgb={image_hw}, depth={tuple(depth.shape[:2])}"
            )
        w2c = np.asarray(anno["extrinsics"], dtype=np.float32)
        return dict(
            rgb=rgb,
            depth=depth,
            intrinsics=np.asarray(anno["intrinsics"], dtype=np.float32),
            camera_pose=_invert_se3_np(w2c),
            instance=rgb_path,
        )

    def _build_track_for_frames(
        self,
        *,
        scene: _SceneRecord,
        frame_ids: list[int],
        query_local_idx: int,
        frame_payloads: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, np.ndarray]]:
        anno = self._load_anno_frames(scene, frame_ids)
        query_frame_id = frame_ids[query_local_idx]
        query_anno = anno[query_frame_id]
        query_world_xyz = np.asarray(query_anno["trajs_3d"], dtype=np.float32)
        query_xy = np.asarray(query_anno["trajs_2d"], dtype=np.float32)
        query_valid = np.asarray(query_anno["valids"], dtype=bool) & np.asarray(query_anno["visibs"], dtype=bool)
        if self.sparse_track_depth_occlusion_filter:
            query_depth = (
                np.asarray(frame_payloads[query_local_idx]["depth"], dtype=np.float32)
                if frame_payloads is not None
                else _read_depth_u16_metric(str(scene.path / "depths" / f"depth_{query_frame_id:05d}.png"))
            )
            query_valid = _depth_consistency_visible_mask(
                world_xyz=query_world_xyz,
                w2c=np.asarray(query_anno["extrinsics"], dtype=np.float32),
                intrinsics=np.asarray(query_anno["intrinsics"], dtype=np.float32),
                depth=query_depth,
                threshold_m=self.sparse_track_depth_occlusion_threshold_m,
                base_valid=query_valid,
            )
        if frame_payloads is not None:
            h, w = np.asarray(frame_payloads[query_local_idx]["depth"]).shape[:2]
        else:
            h, w = imread_cv2(str(scene.path / "rgbs" / f"rgb_{query_frame_id:05d}.jpg")).shape[:2]
        # Match Track3R exactly: test bounds in floating-point annotation space,
        # then convert query anchors with NumPy's truncating astype(int), not
        # nearest-pixel rounding.
        x, y = query_xy[:, 0], query_xy[:, 1]
        query_valid &= np.isfinite(query_xy).all(axis=-1)
        query_valid &= (x >= 0) & (x < w) & (y >= 0) & (y < h)
        # Invalid PO tracks can carry NaN/Inf coordinates. They are masked out
        # above, so keep a harmless zero placeholder for them and only cast the
        # valid Track3R anchors. Casting the full array emits a RuntimeWarning
        # in every data worker even though those entries are never supervised.
        query_xy_raster = np.zeros_like(query_xy, dtype=np.float32)
        query_xy_raster[query_valid] = query_xy[query_valid].astype(np.int64)
        query_xy = query_xy_raster
        out = []
        for local_idx, frame_id in enumerate(frame_ids):
            target_anno = anno[frame_id]
            target_valid = None
            if self.sparse_track_use_target_validity:
                if self.processed_root is None:
                    target_valid = np.asarray(target_anno["valids"], dtype=bool) & np.asarray(target_anno["visibs"], dtype=bool)
                else:
                    target_valid = np.isfinite(np.asarray(target_anno["trajs_3d"], dtype=np.float32)).all(axis=-1)
            if self.sparse_track_target_depth_occlusion_filter:
                target_depth = (
                    np.asarray(frame_payloads[local_idx]["depth"], dtype=np.float32)
                    if frame_payloads is not None
                    else _read_depth_u16_metric(str(scene.path / "depths" / f"depth_{frame_id:05d}.png"))
                )
                target_valid = _depth_consistency_visible_mask(
                    world_xyz=np.asarray(target_anno["trajs_3d"], dtype=np.float32),
                    w2c=np.asarray(target_anno["extrinsics"], dtype=np.float32),
                    intrinsics=np.asarray(target_anno["intrinsics"], dtype=np.float32),
                    depth=target_depth,
                    threshold_m=self.sparse_track_depth_occlusion_threshold_m,
                    base_valid=target_valid,
                )
            track, mask = _rasterize_query_tracks_to_target_camera(
                image_size=(h, w),
                query_xy=query_xy,
                target_world_xyz=np.asarray(target_anno["trajs_3d"], dtype=np.float32),
                target_w2c=np.asarray(target_anno["extrinsics"], dtype=np.float32),
                query_valid=query_valid,
                target_valid=target_valid,
            )
            out.append({"track": track, "track_valid_mask": mask})
        return out


class SynthVerseSparseTrack(_SparseTrackSequenceDataset):
    dataset_name = "SynthVerseSparseTrack"

    def __init__(
        self,
        *args,
        synthverse_cache_scenes: int = 4,
        synthverse_query_depth_consistency_m: float = 0.5,
        **kwargs,
    ):
        self._anno_cache_max = int(synthverse_cache_scenes)
        self._anno_cache: OrderedDict[str, dict[str, np.ndarray]] = OrderedDict()
        self.query_depth_consistency_m = float(synthverse_query_depth_consistency_m)
        super().__init__(*args, **kwargs)

    def _discover_sequences(self) -> list[_SceneRecord]:
        index_path = self.root / "seq_data.train.npz"
        if index_path.is_file():
            with np.load(index_path) as index:
                scene_names = [str(v) for v in index["scene_name"].tolist()]
                num_frames = [int(v) for v in index["num_frames"].tolist()]
            scenes = []
            for scene_name, n_frames in zip(scene_names, num_frames):
                seq_dir = self.root / scene_name
                if (seq_dir / f"{seq_dir.name}.npy").is_file() and (seq_dir / "frames").is_dir():
                    scenes.append(_SceneRecord(scene_name, seq_dir, list(range(n_frames))))
            if scenes:
                return scenes
        roots = self._sequence_roots(self.root)
        scenes = []
        for seq_dir in roots:
            frame_ids = self._scan_frame_ids(seq_dir / "frames")
            if frame_ids:
                scenes.append(_SceneRecord(seq_dir.name, seq_dir, frame_ids))
        return scenes

    @staticmethod
    def _sequence_roots(root: Path) -> list[Path]:
        if (root / f"{root.name}.npy").is_file() and (root / "frames").is_dir():
            return [root]
        roots = []
        for dirpath, dirnames, _filenames in os.walk(root):
            p = Path(dirpath)
            if (p / f"{p.name}.npy").is_file() and (p / "frames").is_dir():
                roots.append(p)
                dirnames[:] = []
        return sorted(roots)

    @staticmethod
    def _scan_frame_ids(frames_dir: Path) -> list[int]:
        ids = []
        if not frames_dir.is_dir():
            return ids
        for p in frames_dir.iterdir():
            if p.suffix != ".png" or p.name.endswith("_depth.png"):
                continue
            if p.stem.isdigit():
                ids.append(int(p.stem))
        return sorted(ids)

    @staticmethod
    def _distance16_to_metric(raw_u16: np.ndarray, depth_range: np.ndarray) -> np.ndarray:
        raw = raw_u16.astype(np.float32)
        d0, d1 = float(depth_range[0]), float(depth_range[1])
        return d0 + raw * (d1 - d0) / 65535.0

    def _load_anno(self, scene: _SceneRecord) -> dict[str, np.ndarray]:
        key = str(scene.path)
        if key in self._anno_cache:
            self._anno_cache.move_to_end(key)
            return self._anno_cache[key]
        anno = np.load(scene.path / f"{scene.path.name}.npy", allow_pickle=True).item()
        self._anno_cache[key] = anno
        while len(self._anno_cache) > self._anno_cache_max:
            self._anno_cache.popitem(last=False)
        return anno

    def _load_frame_payload(
        self,
        scene: _SceneRecord,
        frame_id: int,
        *,
        load_depth: bool = True,
        reference_hw: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        anno = self._load_anno(scene)
        frames_dir = scene.path / "frames"
        rgb_path = frames_dir / f"{frame_id:04d}.png"
        depth_path = frames_dir / f"{frame_id:04d}_depth.png"
        z_depth = None
        if load_depth:
            raw_depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
            if raw_depth is None:
                raise FileNotFoundError(depth_path)
            # SynthVerse stores metric z-depth in its uint16 depth PNGs.
            z_depth = self._distance16_to_metric(
                raw_depth, np.asarray(anno["depth_range"], dtype=np.float32)
            ).astype(np.float32)
        if self.skip_rgb_decode:
            if z_depth is not None:
                image_hw = tuple(int(v) for v in z_depth.shape[:2])
            elif reference_hw is not None:
                image_hw = tuple(int(v) for v in reference_hw)
            else:
                raise ValueError("RGB-free query-only payload requires reference_hw")
            rgb = Image.new("RGB", (image_hw[1], image_hw[0]))
        else:
            rgb = imread_cv2(str(rgb_path))
            image_hw = tuple(int(v) for v in np.asarray(rgb).shape[:2])
        if z_depth is None:
            z_depth = np.zeros(image_hw, dtype=np.float32)
        elif tuple(z_depth.shape[:2]) != image_hw:
            raise ValueError(
                f"SynthVerse RGB/depth shape mismatch for {scene.name}/{frame_id}: "
                f"rgb={image_hw}, depth={tuple(z_depth.shape[:2])}"
            )
        k = np.asarray(anno["intrinsics"][frame_id], dtype=np.float32)
        c2w = np.asarray(anno["matrix_world"][frame_id], dtype=np.float32)
        return dict(
            rgb=rgb,
            depth=z_depth,
            intrinsics=k,
            camera_pose=c2w,
            instance=rgb_path,
        )

    def _filter_query_tracks_by_depth(
        self,
        *,
        scene: _SceneRecord,
        frame_id: int,
        query_xy: np.ndarray,
        query_world_xyz: np.ndarray,
        query_valid: np.ndarray,
    ) -> np.ndarray:
        threshold_m = float(self.query_depth_consistency_m)
        if threshold_m <= 0.0:
            return query_valid

        anno = self._load_anno(scene)
        depth_path = scene.path / "frames" / f"{frame_id:04d}_depth.png"
        raw_depth = cv2.imread(str(depth_path), cv2.IMREAD_UNCHANGED)
        if raw_depth is None:
            raise FileNotFoundError(depth_path)

        z_depth = self._distance16_to_metric(raw_depth, np.asarray(anno["depth_range"], dtype=np.float32))
        k = np.asarray(anno["intrinsics"][frame_id], dtype=np.float32)
        c2w = np.asarray(anno["matrix_world"][frame_id], dtype=np.float32)
        query_cam_xyz = _transform_points_np(_invert_se3_np(c2w), query_world_xyz)

        h, w = z_depth.shape
        safe_xy = np.nan_to_num(query_xy, nan=0.0, posinf=0.0, neginf=0.0)
        x_pix = np.rint(safe_xy[:, 0]).astype(np.int64)
        y_pix = np.rint(safe_xy[:, 1]).astype(np.int64)
        in_bounds = (x_pix >= 0) & (x_pix < w) & (y_pix >= 0) & (y_pix < h)

        depth_xyz = np.zeros_like(query_cam_xyz, dtype=np.float32)
        if np.any(in_bounds):
            z = z_depth[y_pix[in_bounds], x_pix[in_bounds]].astype(np.float32)
            depth_xyz[in_bounds, 0] = (x_pix[in_bounds].astype(np.float32) - float(k[0, 2])) / float(k[0, 0]) * z
            depth_xyz[in_bounds, 1] = (y_pix[in_bounds].astype(np.float32) - float(k[1, 2])) / float(k[1, 1]) * z
            depth_xyz[in_bounds, 2] = z

        finite = (
            in_bounds
            & np.isfinite(query_xy).all(axis=-1)
            & np.isfinite(query_cam_xyz).all(axis=-1)
            & np.isfinite(depth_xyz).all(axis=-1)
            & (depth_xyz[:, 2] > 0.0)
        )
        err = np.full(query_valid.shape, np.inf, dtype=np.float32)
        err[finite] = np.linalg.norm(query_cam_xyz[finite] - depth_xyz[finite], axis=-1)
        return query_valid & (err <= threshold_m)

    def _build_track_for_frames(
        self,
        *,
        scene: _SceneRecord,
        frame_ids: list[int],
        query_local_idx: int,
        frame_payloads: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, np.ndarray]]:
        anno = self._load_anno(scene)
        query_frame_id = frame_ids[query_local_idx]
        query_xy = np.asarray(anno["coords"][query_frame_id], dtype=np.float32)
        query_world_xyz = np.asarray(anno["traj_3d"][query_frame_id], dtype=np.float32)
        query_valid = ~np.asarray(anno["occluded"][query_frame_id], dtype=bool)
        query_valid = self._filter_query_tracks_by_depth(
            scene=scene,
            frame_id=query_frame_id,
            query_xy=query_xy,
            query_world_xyz=query_world_xyz,
            query_valid=query_valid,
        )
        if self.sparse_track_depth_occlusion_filter:
            raw_depth = cv2.imread(str(scene.path / "frames" / f"{query_frame_id:04d}_depth.png"), cv2.IMREAD_UNCHANGED)
            if raw_depth is None:
                raise FileNotFoundError(scene.path / "frames" / f"{query_frame_id:04d}_depth.png")
            query_depth = self._distance16_to_metric(raw_depth, np.asarray(anno["depth_range"], dtype=np.float32))
            query_valid = _depth_consistency_visible_mask(
                world_xyz=query_world_xyz,
                w2c=_invert_se3_np(np.asarray(anno["matrix_world"][query_frame_id], dtype=np.float32)),
                intrinsics=np.asarray(anno["intrinsics"][query_frame_id], dtype=np.float32),
                depth=query_depth,
                threshold_m=self.sparse_track_depth_occlusion_threshold_m,
                base_valid=query_valid,
            )
        sample_rgb = imread_cv2(str(scene.path / "frames" / f"{query_frame_id:04d}.png"))
        h, w = sample_rgb.shape[:2]
        out = []
        for frame_id in frame_ids:
            c2w = np.asarray(anno["matrix_world"][frame_id], dtype=np.float32)
            target_valid = None
            if self.sparse_track_use_target_validity:
                target_valid = ~np.asarray(anno["occluded"][frame_id], dtype=bool)
            if self.sparse_track_target_depth_occlusion_filter:
                raw_depth = cv2.imread(str(scene.path / "frames" / f"{frame_id:04d}_depth.png"), cv2.IMREAD_UNCHANGED)
                if raw_depth is None:
                    raise FileNotFoundError(scene.path / "frames" / f"{frame_id:04d}_depth.png")
                target_depth = self._distance16_to_metric(raw_depth, np.asarray(anno["depth_range"], dtype=np.float32))
                target_valid = _depth_consistency_visible_mask(
                    world_xyz=np.asarray(anno["traj_3d"][frame_id], dtype=np.float32),
                    w2c=_invert_se3_np(c2w),
                    intrinsics=np.asarray(anno["intrinsics"][frame_id], dtype=np.float32),
                    depth=target_depth,
                    threshold_m=self.sparse_track_depth_occlusion_threshold_m,
                    base_valid=target_valid,
                )
            track, mask = _rasterize_query_tracks_to_target_camera(
                image_size=(h, w),
                query_xy=query_xy,
                target_world_xyz=np.asarray(anno["traj_3d"][frame_id], dtype=np.float32),
                target_w2c=_invert_se3_np(c2w),
                query_valid=query_valid,
                target_valid=target_valid,
            )
            out.append({"track": track, "track_valid_mask": mask})
        return out


def _waymo_pts_in_box(pts3d: torch.Tensor, box: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
    cx, cy, cz, length, width, height, heading = tuple(box.tolist())
    half = torch.tensor([length * 0.5, width * 0.5, height * 0.5], dtype=pts3d.dtype)
    t = _se3_from_rt_torch(_yaw_rotation_torch(heading).to(pts3d.dtype), torch.tensor([cx, cy, cz], dtype=pts3d.dtype))
    pts_box = _transform_points_torch(_invert_se3_torch(t), pts3d)
    mask = (
        (-half[0] <= pts_box[:, 0])
        & (pts_box[:, 0] <= half[0])
        & (-half[1] <= pts_box[:, 1])
        & (pts_box[:, 1] <= half[1])
        & (-half[2] <= pts_box[:, 2])
        & (pts_box[:, 2] <= half[2])
    )
    nocs = pts_box[mask] / half.clamp_min(1e-6)
    return mask, nocs


def _waymo_nocs_to_vehicle(nocs: torch.Tensor, box: np.ndarray) -> torch.Tensor:
    cx, cy, cz, length, width, height, heading = tuple(box.tolist())
    half = torch.tensor([length * 0.5, width * 0.5, height * 0.5], dtype=nocs.dtype)
    pts_box = nocs * half
    t = _se3_from_rt_torch(_yaw_rotation_torch(heading).to(nocs.dtype), torch.tensor([cx, cy, cz], dtype=nocs.dtype))
    return _transform_points_torch(t, pts_box)


def _waymo_compute_3d_tracks(src_frame: dict[str, np.ndarray], tgt_frame: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    dtype = torch.float64
    h, w = [int(x) for x in src_frame["image_size"].tolist()]
    pts3d_src = torch.from_numpy(src_frame["pts3d"]).to(dtype)
    t_c2v_src = torch.from_numpy(src_frame["T_c2v"]).to(dtype)
    t_v2w_src = torch.from_numpy(src_frame["T_v2w"]).to(dtype)
    k = torch.from_numpy(src_frame["K"]).to(dtype)
    t_v2w_tgt = torch.from_numpy(tgt_frame["T_v2w"]).to(dtype)

    t_w2v_src = _invert_se3_torch(t_v2w_src)
    xyz = _transform_points_torch(_to_4x4_torch(k) @ _invert_se3_torch(t_c2v_src), pts3d_src)
    coords_2d = (xyz[:, :2] / xyz[:, 2:].clamp_min(1e-6)).round().long()
    valid_mask = _inside_image_torch(coords_2d, (h, w))
    coords_2d = coords_2d[valid_mask]
    pts3d_src = pts3d_src[valid_mask]
    real_ignore_mask = torch.from_numpy(src_frame["ignore_mask"]).bool()[valid_mask]

    ignore_mask = torch.zeros_like(pts3d_src[:, 0], dtype=torch.bool)
    fg_mask = torch.zeros_like(ignore_mask)
    pts3d_tgt = torch.zeros_like(pts3d_src)

    src_labels = src_frame["bbox_labels"]
    tgt_labels = tgt_frame["bbox_labels"]
    for bbox_idx, label in enumerate(src_labels):
        box = src_frame["bboxes"][bbox_idx]
        mask, nocs = _waymo_pts_in_box(pts3d_src, box)
        tgt_matches = np.where(tgt_labels == label)[0]
        if int(mask.sum()) < 10 or tgt_matches.size == 0:
            ignore_mask = ignore_mask | mask
            continue
        fg_mask = fg_mask | mask
        pts3d_tgt_vehicle = _waymo_nocs_to_vehicle(nocs, tgt_frame["bboxes"][int(tgt_matches[0])])
        pts3d_tgt_src = _transform_points_torch(t_w2v_src @ t_v2w_tgt, pts3d_tgt_vehicle)
        pts3d_tgt[mask] = pts3d_tgt_src.to(dtype)

    static_mask = ~fg_mask & ~ignore_mask & ~real_ignore_mask
    pts3d_tgt[static_mask] = pts3d_src[static_mask]
    valid_dynamic_mask = static_mask | fg_mask

    pts3d_tgt_world = _transform_points_torch(t_v2w_src, pts3d_tgt)
    t_wc_tgt = t_v2w_tgt @ torch.from_numpy(tgt_frame["T_c2v"]).to(dtype)
    return dict(
        pts3d_tgt=pts3d_tgt_world,
        valid_tgt_mask=valid_dynamic_mask,
        coords_2d_src=coords_2d,
        T_WC_tgt=t_wc_tgt,
    )


class WaymoSparseTrack(_SparseTrackSequenceDataset):
    dataset_name = "WaymoSparseTrack"
    default_split = "training"

    def __init__(self, *args, waymo_cache_frames: int = 64, **kwargs):
        self._frame_cache_max = int(waymo_cache_frames)
        if self._frame_cache_max < 0:
            raise ValueError("waymo_cache_frames must be non-negative")
        self._frame_cache: OrderedDict[tuple[str, int], dict[str, np.ndarray]] = OrderedDict()
        super().__init__(*args, **kwargs)

    def _discover_sequences(self) -> list[_SceneRecord]:
        split_root = self.root / str(self.split)
        if not split_root.is_dir():
            raise ValueError(f"Waymo split directory not found: {split_root}")

        pickle_path = self.root / f"waymo.{self.split}.pickle.gz"
        if pickle_path.is_file():
            with gzip.open(pickle_path, "rb") as f:
                seq_data = pickle.load(f)
            # The dpm-next preprocessor writes contiguous rgb_N/data_N files and
            # records the frame count in this compact index. Trust it instead of
            # scanning ~160k directory entries at every worker startup.
            scenes = []
            for scene_name in sorted(seq_data):
                scene_dir = split_root / str(scene_name)
                n_frames = len(seq_data[scene_name]["timestamps"])
                if scene_dir.is_dir() and (scene_dir / "rgb_0000.jpg").is_file() and (scene_dir / "data_0000.npz").is_file():
                    scenes.append(_SceneRecord(str(scene_name), scene_dir, list(range(n_frames))))
            if scenes:
                return scenes

        scenes = []
        for scene_dir in sorted(p for p in split_root.iterdir() if p.is_dir()):
            frame_ids = sorted(
                int(p.stem.split("_")[-1])
                for p in scene_dir.glob("rgb_*.jpg")
                if p.stem.split("_")[-1].isdigit() and (scene_dir / f"data_{p.stem.split('_')[-1]}.npz").is_file()
            )
            if frame_ids:
                scenes.append(_SceneRecord(scene_dir.name, scene_dir, frame_ids))
        return scenes

    def _load_waymo_frame_data(self, scene: _SceneRecord, frame_id: int) -> dict[str, np.ndarray]:
        key = (str(scene.path), int(frame_id))
        if key in self._frame_cache:
            self._frame_cache.move_to_end(key)
            return self._frame_cache[key]
        with np.load(scene.path / f"data_{frame_id:04d}.npz") as z:
            data = {k: z[k] for k in z.files}
        if self._frame_cache_max > 0:
            self._frame_cache[key] = data
            while len(self._frame_cache) > self._frame_cache_max:
                self._frame_cache.popitem(last=False)
        return data

    def _load_frame_payload(
        self,
        scene: _SceneRecord,
        frame_id: int,
        *,
        load_depth: bool = True,
        reference_hw: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        data = self._load_waymo_frame_data(scene, frame_id)
        rgb_path = scene.path / f"rgb_{frame_id:04d}.jpg"
        # Match Track3R's Waymo_Track raster contract exactly: the processed
        # points/calibration are float32 and projection stays float32.  A
        # float64 promotion changes rounding for points on half-pixel
        # boundaries and can select a different winner for LiDAR collisions.
        pts3d_v = torch.from_numpy(data["pts3d"])
        k = torch.from_numpy(data["K"])
        t_c2v = torch.from_numpy(data["T_c2v"])
        h, w = [int(x) for x in data["image_size"].tolist()]
        if load_depth:
            xyz = _transform_points_torch(_to_4x4_torch(k) @ _invert_se3_torch(t_c2v), pts3d_v)
            coords = (xyz[:, :2] / xyz[:, 2:]).round().long()
            valid = _inside_image_torch(coords, (h, w))
            coords = coords[valid]
            pts3d_c = _transform_points_torch(_invert_se3_torch(t_c2v), pts3d_v[valid])
            depth = _create_pointmap_torch(
                (h, w), coords, pts3d_c[:, 2:3].float()
            ).squeeze(-1).cpu().numpy()
        else:
            if reference_hw is not None and tuple(reference_hw) != (h, w):
                raise ValueError(
                    f"Waymo frame shape changed within a clip: query={reference_hw}, target={(h, w)}"
                )
            depth = np.zeros((h, w), dtype=np.float32)
        # T_v2w is stored as float64.  Keep the pose composition in that dtype
        # without changing the float32 dense-depth projection above.
        t_wc = torch.from_numpy(data["T_v2w"]).to(torch.float64) @ t_c2v.to(torch.float64)
        return dict(
            rgb=imread_cv2(str(rgb_path)),
            depth=depth.astype(np.float32),
            intrinsics=np.asarray(data["K"], dtype=np.float32),
            camera_pose=t_wc.cpu().numpy().astype(np.float32),
            instance=rgb_path,
        )

    def _build_track_for_frames(
        self,
        *,
        scene: _SceneRecord,
        frame_ids: list[int],
        query_local_idx: int,
        frame_payloads: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, np.ndarray]]:
        frames = [self._load_waymo_frame_data(scene, frame_id) for frame_id in frame_ids]
        src_frame = frames[query_local_idx]
        h, w = [int(x) for x in src_frame["image_size"].tolist()]
        out = []
        for tgt_frame in frames:
            track_results = _waymo_compute_3d_tracks(src_frame, tgt_frame)
            t_wc_tgt = track_results["T_WC_tgt"]
            pts3d_tgt_cam = _transform_points_torch(_invert_se3_torch(t_wc_tgt), track_results["pts3d_tgt"])
            track = _create_pointmap_torch((h, w), track_results["coords_2d_src"], pts3d_tgt_cam.float())
            mask = _create_pointmap_torch(
                (h, w),
                track_results["coords_2d_src"],
                track_results["valid_tgt_mask"].float().unsqueeze(-1),
            ).squeeze(-1) > 0.5
            out.append({"track": track.cpu().numpy().astype(np.float32), "track_valid_mask": mask.cpu().numpy()})
        return out


# Backward-friendly aliases for YAML readability.
PointOdyssey_SparseTrack = PointOdysseySparseTrack
SynthVerse_SparseTrack = SynthVerseSparseTrack
Waymo_SparseTrack = WaymoSparseTrack
