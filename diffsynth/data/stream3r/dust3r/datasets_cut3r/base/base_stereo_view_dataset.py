# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.

# Copyright (C) 2024-present Naver Corporation. All rights reserved.
# Licensed under CC BY-NC-SA 4.0 (non-commercial use only).
#
# --------------------------------------------------------
# base class for implementing datasets
# --------------------------------------------------------
import numpy as np
import PIL
import torch
import itertools
import os
import types
import zlib
import cv2

from ..utils import cropping
from .easy_dataset import EasyDataset
from ..utils.transforms import ImgNorm, SeqColorJitter, VggtSeqAug
from ...utils.geometry import depthmap_to_absolute_camera_coordinates, geotrf, inv


def _generate_random_block_mask(h, w, rng, coverage=0.02, num_blocks=2):
    mask = np.zeros((h, w), dtype=bool)
    target_area = float(coverage) * h * w
    block_area = max(target_area / max(int(num_blocks), 1), 1.0)
    side = max(int(np.sqrt(block_area)), 1)
    for _ in range(max(int(num_blocks), 1)):
        bh = int(rng.integers(max(1, side // 2), min(h, side * 2) + 1))
        bw = int(rng.integers(max(1, side // 2), min(w, side * 2) + 1))
        y0 = int(rng.integers(0, max(1, h - bh + 1)))
        x0 = int(rng.integers(0, max(1, w - bw + 1)))
        mask[y0 : y0 + bh, x0 : x0 + bw] = True
    return mask


def _filter_dynamic_to_regions(
    valid_mask,
    diff,
    threshold,
    *,
    min_component_size=16,
    dilation_radius=20,
    extra_block_mask=None,
):
    valid_mask = np.asarray(valid_mask, dtype=bool)
    diff = np.asarray(diff, dtype=np.float32)
    valid_diffs = diff[valid_mask & np.isfinite(diff)]
    if valid_diffs.size == 0:
        return valid_mask

    thr = np.percentile(valid_diffs, float(threshold))
    dynamic = (valid_mask & (diff >= thr)).astype(np.uint8)
    if not dynamic.any():
        return dynamic.astype(bool)

    if min_component_size > 1:
        num_labels, labeled, stats, _ = cv2.connectedComponentsWithStats(dynamic, connectivity=4)
        keep = np.zeros(num_labels, dtype=np.uint8)
        for label in range(1, num_labels):
            if stats[label, cv2.CC_STAT_AREA] >= int(min_component_size):
                keep[label] = 1
        dynamic = keep[labeled]

    if dilation_radius > 0:
        kernel_size = int(dilation_radius) * 2 + 1
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        dynamic = cv2.dilate(dynamic, kernel)

    region_mask = dynamic.astype(bool)
    if extra_block_mask is not None:
        region_mask = region_mask | np.asarray(extra_block_mask, dtype=bool)
    return valid_mask & region_mask


def _trajectory_topk_keep_mask(tracks_thwc, valid_thw, query_index, keep_fraction, rng):
    """Select one spatial trajectory set by its maximum query-relative motion.

    The returned (H,W) mask is shared by every frame. Selecting an exact count
    is important when many static trajectories have identical zero
    displacement: percentile ties would keep far more than the requested
    20--30 percent.
    """
    tracks = np.asarray(tracks_thwc, dtype=np.float32)
    valid = np.asarray(valid_thw, dtype=bool)
    if tracks.ndim != 4 or tracks.shape[-1] != 3:
        raise ValueError(f"tracks_thwc must be (T,H,W,3), got {tracks.shape}")
    if valid.shape != tracks.shape[:-1]:
        raise ValueError(
            f"valid_thw shape {valid.shape} must match tracks {tracks.shape[:-1]}"
        )
    if not 0 <= int(query_index) < int(tracks.shape[0]):
        raise IndexError(f"query_index={query_index} is outside T={tracks.shape[0]}")
    if not 0.0 < float(keep_fraction) <= 1.0:
        raise ValueError(f"keep_fraction must be in (0,1], got {keep_fraction}")

    ref_track = tracks[int(query_index)]
    displacement = np.linalg.norm(tracks - ref_track[None], axis=-1)
    finite = valid & np.isfinite(displacement)
    score = np.where(finite, displacement, -np.inf).max(axis=0)
    any_valid = finite.any(axis=0) & np.isfinite(score)
    candidate_indices = np.flatnonzero(any_valid.reshape(-1))
    keep = np.zeros(any_valid.size, dtype=bool)
    if candidate_indices.size == 0:
        return keep.reshape(any_valid.shape), score

    keep_count = max(
        1, int(np.ceil(float(keep_fraction) * float(candidate_indices.size)))
    )
    # Randomize before the stable score sort so equal-motion trajectories do
    # not create a persistent raster-order bias, while the selected count stays
    # exact and the highest-displacement trajectories always win.
    candidates_randomized = rng.permutation(candidate_indices)
    candidate_scores = score.reshape(-1)[candidates_randomized]
    ranked = candidates_randomized[
        np.argsort(-candidate_scores, kind="stable")
    ]
    keep[ranked[:keep_count]] = True
    return keep.reshape(any_valid.shape), score


class BaseStereoViewDataset(EasyDataset):
    """Define all basic options.

    Usage:
        class MyDataset (BaseStereoViewDataset):
            def _get_views(self, idx, rng):
                # overload here
                views = []
                views.append(dict(img=, ...))
                return views
    """

    def __init__(
        self,
        *,  # only keyword arguments
        split=None,
        resolution=None,  # square_size or (width, height) or list of [(width,height), ...]
        transform=ImgNorm,
        aug_crop=False,
        seed=None,
        is_filter_dynamic=False,
        filter_dynamic_threshold=80,
        trackmask_usebbox_refine=False,
        dynamic_filter_mode="fixed_threshold",
        dynamic_filter_probability=1.0,
        dynamic_filter_keep_min=0.2,
        dynamic_filter_keep_max=0.3,
    ):
        self.num_views = 24
        self.split = split
        self._set_resolutions(resolution)

        self.sequence_transform_factory = None
        if isinstance(transform, str):
            transform = eval(transform)
        if isinstance(transform, types.FunctionType) and transform.__name__ in {
            "SeqColorJitter",
            "VggtSeqAug",
        }:
            self.sequence_transform_factory = transform
            transform = None
        self.transform = transform

        self.aug_crop = aug_crop
        self.seed = seed
        self.is_filter_dynamic = bool(is_filter_dynamic)
        self.filter_dynamic_threshold = float(filter_dynamic_threshold)
        self.trackmask_usebbox_refine = bool(trackmask_usebbox_refine)
        self.dynamic_filter_mode = str(dynamic_filter_mode)
        if self.dynamic_filter_mode not in {"fixed_threshold", "probabilistic_topk"}:
            raise ValueError(
                "dynamic_filter_mode must be fixed_threshold or probabilistic_topk, "
                f"got {self.dynamic_filter_mode!r}"
            )
        self.dynamic_filter_probability = float(dynamic_filter_probability)
        self.dynamic_filter_keep_min = float(dynamic_filter_keep_min)
        self.dynamic_filter_keep_max = float(dynamic_filter_keep_max)
        if not 0.0 <= self.dynamic_filter_probability <= 1.0:
            raise ValueError("dynamic_filter_probability must be in [0,1]")
        if not 0.0 < self.dynamic_filter_keep_min <= self.dynamic_filter_keep_max <= 1.0:
            raise ValueError(
                "dynamic_filter_keep_min/max must satisfy 0 < min <= max <= 1"
            )

    def _dynamic_filter_rng_for_fetch(self):
        """Worker-local RNG that advances across repeated fetches of one item."""
        if self.dynamic_filter_mode == "fixed_threshold":
            return self._rng
        worker_pid = os.getpid()
        if getattr(self, "_dynamic_filter_rng_pid", None) != worker_pid:
            identity = type(self).__name__ + ":" + str(getattr(self, "ROOT", ""))
            salt = zlib.crc32(identity.encode("utf-8"))
            seed = (int(torch.initial_seed()) + int(salt)) % (2 ** 63 - 1)
            self._dynamic_filter_rng = np.random.default_rng(seed=seed)
            self._dynamic_filter_rng_pid = worker_pid
        return self._dynamic_filter_rng

    def _sample_dynamic_filter_threshold(self, rng=None):
        """Return a percentile threshold, or None for full motion supervision."""
        if not self.is_filter_dynamic:
            return None
        if self.dynamic_filter_mode == "fixed_threshold":
            return float(self.filter_dynamic_threshold)
        rng = self._dynamic_filter_rng_for_fetch() if rng is None else rng
        if rng.random() >= self.dynamic_filter_probability:
            return None
        keep_fraction = float(
            rng.uniform(
                self.dynamic_filter_keep_min, self.dynamic_filter_keep_max
            )
        )
        return 100.0 * (1.0 - keep_fraction)

    def __len__(self):
        return len(self.scenes)

    def get_stats(self):
        return f"{len(self)} pairs"

    def __repr__(self):
        resolutions_str = "[" + ";".join(f"{w}x{h}" for w, h in self._resolutions) + "]"
        return (
            f"""{type(self).__name__}({self.get_stats()},
            {self.split=},
            {self.seed=},
            resolutions={resolutions_str},
            {self.transform=})""".replace(
                "self.", ""
            )
            .replace("\n", "")
            .replace("   ", "")
        )

    def _get_views(self, idx, resolution, rng):
        raise NotImplementedError()

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            # the idx is specifying the aspect-ratio
            if len(idx) == 3:
                # Compatible with cut3r sampler tuples: (sample_idx, ar_idx, nview)
                idx, ar_idx, _ = idx
            elif len(idx) == 2:
                idx, ar_idx = idx
            else:
                raise ValueError(f"Expected tuple of length 2 or 3, got {len(idx)}")
        else:
            assert len(self._resolutions) == 1
            ar_idx = 0

        # set-up the rng
        if self.seed:  # reseed for each __getitem__
            self._rng = np.random.default_rng(seed=self.seed + idx)
        elif not hasattr(self, "_rng"):
            seed = torch.initial_seed()  # this is different for each dataloader process
            self._rng = np.random.default_rng(seed=seed)

        # over-loaded code
        resolution = self._resolutions[
            ar_idx
        ]  # DO NOT CHANGE THIS (compatible with BatchedRandomSampler)
        views = self._get_views(idx, resolution, self._rng)
        transform = self.sequence_transform_factory() if self.sequence_transform_factory is not None else self.transform
        # if type(self).__name__ not in ["DTU", "SevenScenes", "NRGBD"]:
        #     assert len(views) == self.num_views

        has_valid_pts3d = False
        has_valid_track = False
        has_any_track = any("track" in v for v in views)
        track_query_idx = 0
        if views:
            track_query_idx = int(views[0].get("track_query_idx", 0))
            track_query_idx = max(0, min(track_query_idx, len(views) - 1))
        # check data-types
        for v, view in enumerate(views):
            assert (
                "pts3d" not in view
            ), f"pts3d should not be there, they will be computed afterwards based on intrinsics+depthmap for view {view_name(view)}"
            view["idx"] = (idx, ar_idx, v)

            # encode the image
            width, height = view["img"].size
            view["true_shape"] = np.int32((height, width))
            view["img"] = transform(view["img"])

            assert "camera_intrinsics" in view
            if "camera_pose" not in view:
                view["camera_pose"] = np.full((4, 4), np.nan, dtype=np.float32)
            else:
                assert np.isfinite(
                    view["camera_pose"]
                ).all(), f"NaN in camera pose for view {view_name(view)}"
            assert "pts3d" not in view
            assert "valid_mask" not in view
            assert np.isfinite(
                view["depthmap"]
            ).all(), f"NaN in depthmap for view {view_name(view)}"
            pts3d, valid_mask = depthmap_to_absolute_camera_coordinates(**view)

            view["pts3d"] = pts3d
            view["valid_mask"] = valid_mask & np.isfinite(pts3d).all(axis=-1)

            if np.any(view["valid_mask"]):
                has_valid_pts3d = True

            if "track" in view:
                # We use track in the global coordinate system.
                camera_pose = view["camera_pose"]
                R_cam2world = camera_pose[:3, :3]
                t_cam2world = camera_pose[:3, 3]

                # Express in absolute coordinates (invalid depth values).
                view["track"] = (
                    np.einsum("ik, vuk -> vui", R_cam2world, view["track"])
                    + t_cam2world[None, None, :]
                )

            # check all datatypes
            for key, val in view.items():
                res, err_msg = is_good_type(key, val)
                assert res, f"{err_msg} with {key}={val} for view {view_name(view)}"
            K = view["camera_intrinsics"]

        if has_any_track:
            anchor_valid_mask = views[track_query_idx]["valid_mask"]
            for view in views:
                if "track" not in view:
                    continue
                view["track_valid_mask"] = view["track_valid_mask"] & anchor_valid_mask
                if np.any(view["track_valid_mask"]):
                    has_valid_track = True

        dynamic_filter_rng = (
            self._dynamic_filter_rng_for_fetch()
            if has_any_track and self.is_filter_dynamic
            else self._rng
        )
        dynamic_filter_threshold = (
            self._sample_dynamic_filter_threshold(dynamic_filter_rng)
            if has_any_track else None
        )
        apply_dynamic_filter = dynamic_filter_threshold is not None

        if apply_dynamic_filter and self.dynamic_filter_mode == "probabilistic_topk":
            tracked_views = [view for view in views if "track" in view]
            tracked_indices = [idx for idx, view in enumerate(views) if "track" in view]
            if track_query_idx not in tracked_indices:
                raise RuntimeError(
                    "probabilistic_topk requires the query view to contain track data"
                )
            query_in_tracked = tracked_indices.index(track_query_idx)
            tracks_thwc = np.stack(
                [np.asarray(view["track"], dtype=np.float32) for view in tracked_views]
            )
            valid_before = np.stack(
                [np.asarray(view["track_valid_mask"], dtype=bool) for view in tracked_views]
            )
            keep_fraction = 1.0 - float(dynamic_filter_threshold) / 100.0
            trajectory_keep, _trajectory_score = _trajectory_topk_keep_mask(
                tracks_thwc,
                valid_before,
                query_in_tracked,
                keep_fraction,
                dynamic_filter_rng,
            )
            has_valid_track = False
            for view, before in zip(tracked_views, valid_before):
                after = before & trajectory_keep
                view["track_valid_mask"] = after
                before_count = int(before.sum())
                view["dynamic_filter_retained_fraction"] = (
                    float(after.sum()) / float(before_count)
                    if before_count > 0 else 0.0
                )
                view["dynamic_filter_applied"] = True
                view["dynamic_filter_selection"] = "trajectory_max"
                if np.any(after):
                    has_valid_track = True
        elif apply_dynamic_filter:
            # Backward-compatible historical path: preserve the original
            # per-frame percentile and query-frame random subset exactly.
            ref_track = np.asarray(views[track_query_idx]["track"], dtype=np.float32)
            h, w = views[track_query_idx]["track_valid_mask"].shape
            extra_block_mask = _generate_random_block_mask(
                h, w, dynamic_filter_rng, coverage=0.02, num_blocks=2
            )
            has_valid_track = False
            for view_idx, view in enumerate(views):
                if "track" not in view:
                    continue
                valid_mask = np.asarray(view["track_valid_mask"], dtype=bool)
                if view_idx == track_query_idx:
                    valid_flat = valid_mask.reshape(-1)
                    valid_indices = np.flatnonzero(valid_flat)
                    keep_count = int(valid_indices.size * (1.0 - dynamic_filter_threshold / 100.0))
                    if keep_count <= 0 and valid_indices.size > 0:
                        keep_count = 1
                    new_flat = np.zeros_like(valid_flat, dtype=bool)
                    if keep_count > 0:
                        keep_indices = dynamic_filter_rng.choice(
                            valid_indices, keep_count, replace=False
                        )
                        new_flat[keep_indices] = True
                    view["track_valid_mask"] = new_flat.reshape(valid_mask.shape)
                else:
                    diff = np.linalg.norm(np.asarray(view["track"], dtype=np.float32) - ref_track, axis=-1)
                    valid_diffs = diff[valid_mask & np.isfinite(diff)]
                    if valid_diffs.size == 0:
                        view["track_valid_mask"] = np.zeros_like(valid_mask, dtype=bool)
                    elif self.trackmask_usebbox_refine:
                        view["track_valid_mask"] = _filter_dynamic_to_regions(
                            valid_mask,
                            diff,
                            dynamic_filter_threshold + 5.0,
                            min_component_size=max(int(w / 504 * 30), 1),
                            dilation_radius=max(int(w / 504 * 15), 0),
                            extra_block_mask=extra_block_mask,
                        )
                    else:
                        threshold = np.percentile(valid_diffs, dynamic_filter_threshold)
                        view["track_valid_mask"] = valid_mask & (diff >= threshold)
                if np.any(view["track_valid_mask"]):
                    has_valid_track = True

        if has_any_track and self.dynamic_filter_mode == "probabilistic_topk" and not apply_dynamic_filter:
            for view in views:
                if "track" not in view:
                    continue
                view["dynamic_filter_retained_fraction"] = 1.0
                view["dynamic_filter_applied"] = False
                view["dynamic_filter_selection"] = "all"

        if not has_valid_pts3d or (has_any_track and not has_valid_track):
            return self.__getitem__(((idx + 1) % self.__len__(), ar_idx))

        # last thing done!
        for view in views:
            # transpose to make sure all views are the same size
            transpose_to_landscape(view)
            # this allows to check whether the RNG is is the same state each time
            view["rng"] = int.from_bytes(self._rng.bytes(4), "big")

            if "is_2d_track" not in view:
                view["is_2d_track"] = False

        return views

    def _set_resolutions(self, resolutions):
        assert resolutions is not None, "undefined resolution"

        if not isinstance(resolutions, list):
            resolutions = [resolutions]

        self._resolutions = []
        for resolution in resolutions:
            if isinstance(resolution, int):
                width = height = resolution
            else:
                (width, height), num_views = resolution
            assert isinstance(
                width, int
            ), f"Bad type for {width=} {type(width)=}, should be int"
            assert isinstance(
                height, int
            ), f"Bad type for {height=} {type(height)=}, should be int"
            assert isinstance(
                num_views, int
            ), f"Bad type for {num_views=} {type(num_views)=}, should be int"
            assert width >= height
            self._resolutions.append(((width, height), num_views))

    def _crop_resize_if_necessary(
        self,
        image,
        depthmap,
        intrinsics,
        resolution,
        rng=None,
        info=None,
        track=None,
        track_valid_mask=None,
        allow_random_transpose=True,
        obj_coords=None,
        segm=None,
    ):
        """This function:
        - first downsizes the image with LANCZOS inteprolation,
          which is better than bilinear interpolation in
        """
        if not isinstance(image, PIL.Image.Image):
            image = PIL.Image.fromarray(image)

        # downscale with lanczos interpolation so that image.size == resolution
        # cropping centered on the principal point
        W, H = image.size
        cx, cy = intrinsics[:2, 2].round().astype(int)
        min_margin_x = min(cx, W - cx)
        min_margin_y = min(cy, H - cy)
        assert min_margin_x > W / 5, f"Bad principal point in view={info}"
        assert min_margin_y > H / 5, f"Bad principal point in view={info}"
        # the new window will be a rectangle of size (2*min_margin_x, 2*min_margin_y) centered on (cx,cy)
        l, t = cx - min_margin_x, cy - min_margin_y
        r, b = cx + min_margin_x, cy + min_margin_y
        crop_bbox = (l, t, r, b)

        if track is not None and (obj_coords is not None or segm is not None):
            image, depthmap, intrinsics, track, track_valid_mask, obj_coords, segm = cropping.crop_image_depthmap(
                image,
                depthmap,
                intrinsics,
                crop_bbox,
                track=track,
                track_valid_mask=track_valid_mask,
                obj_coords=obj_coords,
                segm=segm,
            )
        elif track is not None:
            image, depthmap, intrinsics, track, track_valid_mask = cropping.crop_image_depthmap(
                image, depthmap, intrinsics, crop_bbox, track=track, track_valid_mask=track_valid_mask
            )
        elif obj_coords is not None or segm is not None:
            image, depthmap, intrinsics, obj_coords, segm = cropping.crop_image_depthmap(
                image, depthmap, intrinsics, crop_bbox, obj_coords=obj_coords, segm=segm
            )
        else:
            image, depthmap, intrinsics = cropping.crop_image_depthmap(image, depthmap, intrinsics, crop_bbox)

        # transpose the resolution if necessary
        W, H = image.size  # new size
        assert resolution[0] >= resolution[1]
        if H > 1.1 * W:
            # image is portrait mode
            resolution = resolution[::-1]
        elif 0.9 < H / W < 1.1 and resolution[0] != resolution[1]:
            # image is square, so we chose (portrait, landscape) randomly
            if allow_random_transpose and rng.integers(2):
                resolution = resolution[::-1]

        # high-quality Lanczos down-scaling
        target_resolution = np.array(resolution)
        if self.aug_crop > 1:
            target_resolution += rng.integers(0, self.aug_crop)

        if track is not None and (obj_coords is not None or segm is not None):
            image, depthmap, intrinsics, track, track_valid_mask, obj_coords, segm = cropping.rescale_image_depthmap(
                image,
                depthmap,
                intrinsics,
                target_resolution,
                track=track,
                track_valid_mask=track_valid_mask,
                obj_coords=obj_coords,
                segm=segm,
            )
        elif track is not None:
            image, depthmap, intrinsics, track, track_valid_mask = cropping.rescale_image_depthmap(
                image, depthmap, intrinsics, target_resolution, track=track, track_valid_mask=track_valid_mask
            )
        elif obj_coords is not None or segm is not None:
            image, depthmap, intrinsics, obj_coords, segm = cropping.rescale_image_depthmap(
                image, depthmap, intrinsics, target_resolution, obj_coords=obj_coords, segm=segm
            )
        else:
            image, depthmap, intrinsics = cropping.rescale_image_depthmap(image, depthmap, intrinsics, target_resolution)

        # actual cropping (if necessary) with bilinear interpolation
        intrinsics2 = cropping.camera_matrix_of_crop(
            intrinsics, image.size, resolution, offset_factor=0.5
        )
        crop_bbox = cropping.bbox_from_intrinsics_in_out(
            intrinsics, intrinsics2, resolution
        )
        if track is not None and (obj_coords is not None or segm is not None):
            image, depthmap, intrinsics2, track, track_valid_mask, obj_coords, segm = cropping.crop_image_depthmap(
                image,
                depthmap,
                intrinsics,
                crop_bbox,
                track=track,
                track_valid_mask=track_valid_mask,
                obj_coords=obj_coords,
                segm=segm,
            )
        elif track is not None:
            image, depthmap, intrinsics2, track, track_valid_mask = cropping.crop_image_depthmap(
                image, depthmap, intrinsics, crop_bbox, track=track, track_valid_mask=track_valid_mask
            )
        elif obj_coords is not None or segm is not None:
            image, depthmap, intrinsics2, obj_coords, segm = cropping.crop_image_depthmap(
                image, depthmap, intrinsics, crop_bbox, obj_coords=obj_coords, segm=segm
            )
        else:
            image, depthmap, intrinsics2 = cropping.crop_image_depthmap(image, depthmap, intrinsics, crop_bbox)

        if track is not None and (obj_coords is not None or segm is not None):
            return image, depthmap, intrinsics2, track, track_valid_mask, obj_coords, segm
        if track is not None:
            return image, depthmap, intrinsics2, track, track_valid_mask
        if obj_coords is not None or segm is not None:
            return image, depthmap, intrinsics2, obj_coords, segm
        return image, depthmap, intrinsics2


class BaseStereoDynamicViewDataset(BaseStereoViewDataset):
    def __init__(
        self,
        *,
        split=None,
        resolution=None,
        transform=ImgNorm,
        aug_crop=False,
        seed=None,
        allow_repeat=True, # modified by yihang
        is_filter_dynamic=False,
        filter_dynamic_threshold=80,
        trackmask_usebbox_refine=False,
        dynamic_filter_mode="fixed_threshold",
        dynamic_filter_probability=1.0,
        dynamic_filter_keep_min=0.2,
        dynamic_filter_keep_max=0.3,
    ):
        super().__init__(
            split=split,
            resolution=resolution,
            transform=transform,
            aug_crop=aug_crop,
            seed=seed,
            is_filter_dynamic=is_filter_dynamic,
            filter_dynamic_threshold=filter_dynamic_threshold,
            trackmask_usebbox_refine=trackmask_usebbox_refine,
            dynamic_filter_mode=dynamic_filter_mode,
            dynamic_filter_probability=dynamic_filter_probability,
            dynamic_filter_keep_min=dynamic_filter_keep_min,
            dynamic_filter_keep_max=dynamic_filter_keep_max,
        )
        self.allow_repeat = allow_repeat

    @staticmethod
    def blockwise_shuffle(x, rng, block_shuffle):
        if block_shuffle is None:
            return rng.permutation(x).tolist()
        else:
            assert block_shuffle > 0
            blocks = [x[i : i + block_shuffle] for i in range(0, len(x), block_shuffle)]
            shuffled_blocks = [rng.permutation(block).tolist() for block in blocks]
            shuffled_list = [item for block in shuffled_blocks for item in block]
            return shuffled_list

    def get_seq_from_start_id(
        self,
        num_views,
        id_ref,
        ids_all,
        rng,
        min_interval=1,
        max_interval=25,
        video_prob=0.5,
        fix_interval_prob=0.5,
        block_shuffle=None,
    ):
        """
        args:
            num_views: number of views to return
            id_ref: the reference id (first id)
            ids_all: all the ids
            rng: random number generator
            max_interval: maximum interval between two views
        returns:
            pos: list of positions of the views in ids_all, i.e., index for ids_all
            is_video: True if the views are consecutive
        """
        assert min_interval > 0, f"min_interval should be > 0, got {min_interval}"
        assert (
            min_interval <= max_interval
        ), f"min_interval should be <= max_interval, got {min_interval} and {max_interval}"
        assert id_ref in ids_all
        pos_ref = ids_all.index(id_ref)
        all_possible_pos = np.arange(pos_ref, len(ids_all))

        remaining_sum = len(ids_all) - 1 - pos_ref

        if remaining_sum >= num_views - 1:
            if remaining_sum == num_views - 1:
                assert ids_all[-num_views] == id_ref
                return [pos_ref + i for i in range(num_views)], True, list(range(num_views))
            max_interval = min(max_interval, 2 * remaining_sum // (num_views - 1))
            intervals = [
                rng.choice(range(min_interval, max_interval + 1))
                for _ in range(num_views - 1)
            ]

            # if video or collection
            if rng.random() < video_prob:
                # if fixed interval or random
                if rng.random() < fix_interval_prob:
                    # regular interval
                    fixed_interval = rng.choice(
                        range(
                            1,
                            min(remaining_sum // (num_views - 1) + 1, max_interval + 1),
                        )
                    )
                    intervals = [fixed_interval for _ in range(num_views - 1)]
                is_video = True
            else:
                is_video = False

            pos = list(itertools.accumulate([pos_ref] + intervals))
            pos = [p for p in pos if p < len(ids_all)]
            pos_candidates = [p for p in all_possible_pos if p not in pos]
            pos = (
                pos
                + rng.choice(
                    pos_candidates, num_views - len(pos), replace=False
                ).tolist()
            )

            pos = (
                sorted(pos)
                if is_video
                else self.blockwise_shuffle(pos, rng, block_shuffle)
            )
        else:
            # assert self.allow_repeat
            uniq_num = remaining_sum
            new_pos_ref = rng.choice(np.arange(pos_ref + 1))
            new_remaining_sum = len(ids_all) - 1 - new_pos_ref
            new_max_interval = min(max_interval, new_remaining_sum // (uniq_num - 1))
            new_intervals = [
                rng.choice(range(1, new_max_interval + 1)) for _ in range(uniq_num - 1)
            ]

            revisit_random = rng.random()
            video_random = rng.random()

            if rng.random() < fix_interval_prob and video_random < video_prob:
                # regular interval
                fixed_interval = rng.choice(range(1, new_max_interval + 1))
                new_intervals = [fixed_interval for _ in range(uniq_num - 1)]
            pos = list(itertools.accumulate([new_pos_ref] + new_intervals))

            is_video = False
            if revisit_random < 0.5 or video_prob == 1.0:  # revisit, video / collection
                is_video = video_random < video_prob
                pos = (
                    self.blockwise_shuffle(pos, rng, block_shuffle)
                    if not is_video
                    else pos
                )
                num_full_repeat = num_views // uniq_num
                pos = (
                    pos * num_full_repeat
                    + pos[: num_views - len(pos) * num_full_repeat]
                )
            elif revisit_random < 0.9:  # random
                pos = rng.choice(pos, num_views, replace=True)
            else:  # ordered
                pos = sorted(rng.choice(pos, num_views, replace=True))
        assert len(pos) == num_views
        pos_ref_zero = [int(x) - pos[0] for x in pos]
        return pos, is_video, pos_ref_zero


# generate tracks for static scenes automatically
class BaseStereoStaticTrackDataset(BaseStereoDynamicViewDataset):
    def __init__(
        self,
        *,
        split=None,
        resolution=None,
        transform=ImgNorm,
        aug_crop=False,
        seed=None,
        allow_repeat=True, # modified by yihang
        contain_dynamic=False,
    ):
        super().__init__(
            split=split,
            resolution=resolution,
            transform=transform,
            aug_crop=aug_crop,
            seed=seed,
            allow_repeat=allow_repeat,
        )
        self.contain_dynamic = contain_dynamic

    def __getitem__(self, idx):
        if isinstance(idx, tuple):
            # the idx is specifying the aspect-ratio
            idx, ar_idx = idx
        else:
            assert len(self._resolutions) == 1
            ar_idx = 0

        # set-up the rng
        if self.seed:  # reseed for each __getitem__
            self._rng = np.random.default_rng(seed=self.seed + idx)
        elif not hasattr(self, "_rng"):
            seed = torch.initial_seed()  # this is different for each dataloader process
            self._rng = np.random.default_rng(seed=seed)

        # over-loaded code
        resolution = self._resolutions[
            ar_idx
        ]  # DO NOT CHANGE THIS (compatible with BatchedRandomSampler)
        try:
            views = self._get_views(idx, resolution, self._rng)
        except Exception as e:
            print(f"get_views error: {e}")
            return self.__getitem__(((idx + 1) % self.__len__(), ar_idx))
        transform = self.sequence_transform_factory() if self.sequence_transform_factory is not None else self.transform

        # if type(self).__name__ not in ["DTU", "SevenScenes", "NRGBD"]:
        #     assert len(views) == self.num_views

        has_valid_pts3d = False
        has_valid_track = False
        # check data-types
        for v, view in enumerate(views):
            assert (
                "pts3d" not in view
            ), f"pts3d should not be there, they will be computed afterwards based on intrinsics+depthmap for view {view_name(view)}"
            assert (
                "track" not in view
            ), f"track should not be there, they will be computed afterwards based on intrinsics+depthmap for view {view_name(view)}"
            view["idx"] = (idx, ar_idx, v)

            # encode the image
            width, height = view["img"].size
            view["true_shape"] = np.int32((height, width))
            view["img"] = transform(view["img"])

            assert "camera_intrinsics" in view
            if "camera_pose" not in view:
                view["camera_pose"] = np.full((4, 4), np.nan, dtype=np.float32)
            else:
                assert np.isfinite(
                    view["camera_pose"]
                ).all(), f"NaN in camera pose for view {view_name(view)}"
            assert "valid_mask" not in view
            assert np.isfinite(
                view["depthmap"]
            ).all(), f"NaN in depthmap for view {view_name(view)}"
            pts3d, valid_mask = depthmap_to_absolute_camera_coordinates(**view)
            view["pts3d"] = pts3d
            view["valid_mask"] = valid_mask & np.isfinite(pts3d).all(axis=-1)

            if not self.contain_dynamic:
                view["track_valid_mask"] = views[0]["valid_mask"]
            else:
                if v == 0:
                    view["track_valid_mask"] = views[0]["valid_mask"]
                else:
                    view["track_valid_mask"] = np.zeros_like(views[0]["valid_mask"])

            if v == 0:
                anchor_world_pts3d = view["pts3d"]

            # generate tracks
            # cur_inv_camera_matrix = inv(view["camera_pose"])
            # view["track"] = geotrf(cur_inv_camera_matrix, anchor_world_pts3d)
            view["track"] = anchor_world_pts3d

            if np.any(view["valid_mask"]):
                has_valid_pts3d = True
            if np.any(view["track_valid_mask"]):
                has_valid_track = True

            # check all datatypes
            for key, val in view.items():
                res, err_msg = is_good_type(key, val)
                assert res, f"{err_msg} with {key}={val} for view {view_name(view)}"
            K = view["camera_intrinsics"]

        if not has_valid_pts3d or ("track" in view and not has_valid_track):
            return self.__getitem__(((idx + 1) % self.__len__(), ar_idx))

        # last thing done!
        for view in views:
            # transpose to make sure all views are the same size
            transpose_to_landscape(view)
            # this allows to check whether the RNG is is the same state each time
            view["rng"] = int.from_bytes(self._rng.bytes(4), "big")

            if "is_2d_track" not in view:
                view["is_2d_track"] = False

        return views


def is_good_type(key, v):
    """returns (is_good, err_msg)"""
    if isinstance(v, (str, int, tuple)):
        return True, None
    if v.dtype not in (np.float32, torch.float32, bool, np.int32, np.int64, np.uint8):
        return False, f"bad {v.dtype=}"
    return True, None


def view_name(view, batch_index=None):
    def sel(x):
        return x[batch_index] if batch_index not in (None, slice(None)) else x

    db = sel(view["dataset"])
    label = sel(view["label"])
    instance = sel(view["instance"])
    return f"{db}/{label}/{instance}"


def transpose_to_landscape(view):
    height, width = view["true_shape"]

    if width < height:
        # rectify portrait to landscape
        assert view["img"].shape == (3, height, width)
        view["img"] = view["img"].swapaxes(1, 2)

        assert view["valid_mask"].shape == (height, width)
        view["valid_mask"] = view["valid_mask"].swapaxes(0, 1)

        assert view["depthmap"].shape == (height, width)
        view["depthmap"] = view["depthmap"].swapaxes(0, 1)

        assert view["pts3d"].shape == (height, width, 3)
        view["pts3d"] = view["pts3d"].swapaxes(0, 1)

        if "track" in view:
            assert view["track"].shape == (height, width, 3)
            view["track"] = view["track"].swapaxes(0, 1)
            assert view["track_valid_mask"].shape == (height, width)
            view["track_valid_mask"] = view["track_valid_mask"].swapaxes(0, 1)
            if "track_2d" in view:
                assert view["track_2d"].shape == (height, width, 2)
                view["track_2d"] = view["track_2d"].swapaxes(0, 1)
                # UV components follow the image-axis transpose.
                view["track_2d"] = view["track_2d"][..., [1, 0]]
                assert view["track_2d_valid_mask"].shape == (height, width)
                view["track_2d_valid_mask"] = view[
                    "track_2d_valid_mask"
                ].swapaxes(0, 1)
                assert view["track_2d_visibility"].shape == (height, width)
                view["track_2d_visibility"] = view[
                    "track_2d_visibility"
                ].swapaxes(0, 1)
            if "track_2d_visibility_native" in view:
                assert view["track_2d_visibility_native"].shape == (height, width)
                view["track_2d_visibility_native"] = view[
                    "track_2d_visibility_native"
                ].swapaxes(0, 1)

        # transpose x and y pixels
        view["camera_intrinsics"] = view["camera_intrinsics"][[1, 0, 2]]
