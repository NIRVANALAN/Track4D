"""Track3R-format per-frame sparse trajectory datasets.

These adapters deliberately live in Track4D rather than importing the external
``track3r_feedforward`` checkout at runtime.  They reproduce the Track3R
on-disk contract for PointOdyssey and Dynamic Replica while emitting the common
``track`` / ``track_valid_mask`` view schema consumed by the VDM probe.
"""

from __future__ import annotations

import gzip
import pickle
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from diffsynth.data.stream3r.dust3r.datasets_cut3r.sparse_track import (
    _SceneRecord,
    _SparseTrackSequenceDataset,
)
from diffsynth.data.stream3r.dust3r.utils.image import imread_cv2


class _Track3RPerFrameSparseTrack(_SparseTrackSequenceDataset):
    """Shared implementation for Track3R's per-frame PO/DR annotations."""

    rgb_extension = ".jpg"
    dataset_name = "Track3RPerFrameSparseTrack"
    default_split = "train"
    sequence_cache_version = 1

    def __init__(self, *args, track3r_cache_frames: int = 64, **kwargs):
        self._frame_stems: dict[tuple[str, int], str] = {}
        self._anno_cache_max = int(track3r_cache_frames)
        if self._anno_cache_max < 0:
            raise ValueError("track3r_cache_frames must be non-negative")
        self._anno_cache: OrderedDict[
            tuple[str, int], dict[str, np.ndarray]
        ] = OrderedDict()
        super().__init__(*args, **kwargs)

    @classmethod
    def _scene_payload_root(cls, scene_path: Path) -> Path:
        return scene_path

    def _sequence_cache_path(self) -> Path:
        return self.root / f"track3r-perframe-sequences-{self.split}.pkl.gz"

    @classmethod
    def _build_sequence_cache_data(cls, root: Path, split: str) -> dict[str, Any]:
        split_root = Path(root) / str(split)
        if not split_root.is_dir():
            raise ValueError(f"{cls.__name__} split directory not found: {split_root}")

        scene_records: list[dict[str, Any]] = []
        for scene_path in sorted(path for path in split_root.iterdir() if path.is_dir()):
            payload_root = cls._scene_payload_root(scene_path)
            rgb_dir = payload_root / "rgb"
            depth_dir = payload_root / "depth"
            anno_dir = payload_root / "anno"
            if not (rgb_dir.is_dir() and depth_dir.is_dir() and anno_dir.is_dir()):
                continue
            stems = sorted(
                path.stem
                for path in rgb_dir.glob(f"*{cls.rgb_extension}")
                if (depth_dir / f"{path.stem}.npy").is_file()
                and (anno_dir / f"{path.stem}.npz").is_file()
            )
            if not stems:
                continue
            scene_records.append(
                {
                    "name": scene_path.name,
                    "scene_relpath": scene_path.relative_to(root).as_posix(),
                    "frame_stems": stems,
                    "frame_ids": list(range(len(stems))),
                }
            )

        return {
            "version": int(cls.sequence_cache_version),
            "dataset_name": cls.dataset_name,
            "split": str(split),
            "rgb_extension": cls.rgb_extension,
            "scenes": scene_records,
        }

    @classmethod
    def write_sequence_cache(cls, root: str | Path, split: str, force: bool = False) -> Path:
        root = Path(root)
        cache_path = root / f"track3r-perframe-sequences-{split}.pkl.gz"
        if cache_path.is_file() and not force:
            return cache_path
        payload = cls._build_sequence_cache_data(root=root, split=split)
        with gzip.open(cache_path, "wb") as f:
            pickle.dump(payload, f, protocol=pickle.HIGHEST_PROTOCOL)
        return cache_path

    def _load_sequence_cache(self) -> list[_SceneRecord] | None:
        cache_path = self._sequence_cache_path()
        if not cache_path.is_file():
            return None
        with gzip.open(cache_path, "rb") as f:
            payload = pickle.load(f)
        if int(payload.get("version", -1)) != int(self.sequence_cache_version):
            return None
        if str(payload.get("split")) != str(self.split):
            return None

        self._frame_stems.clear()
        scenes: list[_SceneRecord] = []
        for scene_data in payload.get("scenes", []):
            scene_name = str(scene_data["name"])
            frame_ids = [int(v) for v in scene_data["frame_ids"]]
            frame_stems = [str(v) for v in scene_data["frame_stems"]]
            if len(frame_ids) != len(frame_stems):
                raise ValueError(
                    f"{type(self).__name__} cache {cache_path} is inconsistent for scene {scene_name}: "
                    f"{len(frame_ids)} frame ids vs {len(frame_stems)} stems."
                )
            scene_path = self.root / str(scene_data["scene_relpath"])
            for frame_id, stem in zip(frame_ids, frame_stems):
                self._frame_stems[(scene_name, frame_id)] = stem
            scenes.append(_SceneRecord(scene_name, scene_path, frame_ids))
        return scenes

    def _discover_sequences(self) -> list[_SceneRecord]:
        cached = self._load_sequence_cache()
        if cached is not None:
            return cached

        split_root = self.root / str(self.split)
        if not split_root.is_dir():
            raise ValueError(f"{type(self).__name__} split directory not found: {split_root}")
        scenes: list[_SceneRecord] = []
        for scene_path in sorted(path for path in split_root.iterdir() if path.is_dir()):
            payload_root = self._scene_payload_root(scene_path)
            rgb_dir = payload_root / "rgb"
            depth_dir = payload_root / "depth"
            anno_dir = payload_root / "anno"
            if not (rgb_dir.is_dir() and depth_dir.is_dir() and anno_dir.is_dir()):
                continue
            stems = sorted(
                path.stem
                for path in rgb_dir.glob(f"*{self.rgb_extension}")
                if (depth_dir / f"{path.stem}.npy").is_file()
                and (anno_dir / f"{path.stem}.npz").is_file()
            )
            if not stems:
                continue
            frame_ids = list(range(len(stems)))
            for frame_id, stem in enumerate(stems):
                self._frame_stems[(scene_path.name, frame_id)] = stem
            scenes.append(_SceneRecord(scene_path.name, scene_path, frame_ids))
        return scenes

    def _paths(self, scene: _SceneRecord, frame_id: int) -> tuple[Path, Path, Path]:
        payload_root = self._scene_payload_root(scene.path)
        stem = self._frame_stems[(scene.name, int(frame_id))]
        return (
            payload_root / "rgb" / f"{stem}{self.rgb_extension}",
            payload_root / "depth" / f"{stem}.npy",
            payload_root / "anno" / f"{stem}.npz",
        )

    def _annotation(self, scene: _SceneRecord, frame_id: int) -> dict[str, np.ndarray]:
        key = (scene.name, int(frame_id))
        if key in self._anno_cache:
            self._anno_cache.move_to_end(key)
            return self._anno_cache[key]
        _rgb, _depth, anno_path = self._paths(scene, frame_id)
        with np.load(anno_path) as archive:
            required = {"trajs_2d", "trajs_3d", "visibs", "intrinsics", "pose"}
            missing = sorted(required.difference(archive.files))
            if missing:
                raise ValueError(f"Track3R annotation {anno_path} is missing {missing}")
            annotation = {name: archive[name] for name in archive.files}
        if self._anno_cache_max > 0:
            self._anno_cache[key] = annotation
            while len(self._anno_cache) > self._anno_cache_max:
                self._anno_cache.popitem(last=False)
        return annotation

    def _load_frame_payload(
        self,
        scene: _SceneRecord,
        frame_id: int,
        *,
        load_depth: bool = True,
        reference_hw: tuple[int, int] | None = None,
    ) -> dict[str, Any]:
        """Load one Track3R frame under the shared query-only depth contract."""
        rgb_path, depth_path, _anno_path = self._paths(scene, frame_id)
        anno = self._annotation(scene, frame_id)
        depth = None
        if load_depth:
            depth = np.load(depth_path).astype(np.float32)
            depth[~np.isfinite(depth)] = 0.0
            depth[depth > 1000.0] = 0.0

        # Cached Wan latents replace RGB pixels, but the inherited crop path
        # still needs the native image shape. Query depth supplies it once;
        # all target frames reuse that verified clip shape without reading 48
        # redundant depth arrays.
        if self.skip_rgb_decode:
            if depth is not None:
                image_hw = tuple(int(value) for value in depth.shape[:2])
            elif reference_hw is not None:
                image_hw = tuple(int(value) for value in reference_hw)
            else:
                raise ValueError("RGB-free query-only payload requires reference_hw")
            rgb = Image.new("RGB", (image_hw[1], image_hw[0]))
        else:
            rgb = imread_cv2(str(rgb_path))
            image_hw = tuple(int(value) for value in np.asarray(rgb).shape[:2])
            if depth is not None and tuple(depth.shape[:2]) != image_hw:
                raise ValueError(
                    f"Track3R RGB/depth shape mismatch for {rgb_path}: "
                    f"rgb={image_hw}, depth={tuple(depth.shape[:2])}"
                )

        if depth is None:
            depth = np.zeros(image_hw, dtype=np.float32)
        return {
            "rgb": rgb,
            "depth": depth,
            "intrinsics": np.asarray(anno["intrinsics"], dtype=np.float32),
            "camera_pose": np.asarray(anno["pose"], dtype=np.float32),
            "instance": rgb_path,
        }

    def _query_mask(self, anno: dict[str, np.ndarray], image_size: tuple[int, int]) -> np.ndarray:
        h, w = image_size
        xy = np.asarray(anno["trajs_2d"], dtype=np.float32)
        mask = np.asarray(anno["visibs"], dtype=bool)
        if "valids" in anno:
            mask &= np.asarray(anno["valids"], dtype=bool)
        mask &= np.isfinite(xy).all(axis=-1)
        mask &= (xy[:, 0] >= 0) & (xy[:, 0] < w) & (xy[:, 1] >= 0) & (xy[:, 1] < h)
        return mask

    def _build_track_for_frames(
        self,
        *,
        scene: _SceneRecord,
        frame_ids: list[int],
        query_local_idx: int,
        frame_payloads: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, np.ndarray]]:
        if frame_payloads is None:
            raise RuntimeError("Track3R per-frame sparse tracks require loaded frame payloads")
        query_anno = self._annotation(scene, frame_ids[query_local_idx])
        h, w = np.asarray(frame_payloads[query_local_idx]["depth"]).shape[:2]
        query_mask = self._query_mask(query_anno, (h, w))
        # Track3R uses NumPy's truncating integer conversion for query anchors.
        query_xy = np.asarray(query_anno["trajs_2d"], dtype=np.float32)[query_mask].astype(np.int64)
        x, y = query_xy[:, 0], query_xy[:, 1]
        outputs = []
        for frame_id in frame_ids:
            target_anno = self._annotation(scene, frame_id)
            target_xyz = np.asarray(target_anno["trajs_3d"], dtype=np.float32)[query_mask]
            target_visible = np.asarray(target_anno["visibs"], dtype=bool)[query_mask]
            if "valids" in target_anno:
                target_visible &= np.asarray(target_anno["valids"], dtype=bool)[query_mask]
            track = np.zeros((h, w, 3), dtype=np.float32)
            valid = np.zeros((h, w), dtype=np.bool_)
            native_visibility = np.zeros((h, w), dtype=np.uint8)
            finite = np.isfinite(target_xyz).all(axis=-1)
            track[y[finite], x[finite]] = target_xyz[finite]
            valid[y[finite], x[finite]] = True
            np.maximum.at(
                native_visibility,
                (y[finite], x[finite]),
                target_visible[finite].astype(np.uint8),
            )
            outputs.append({
                "track": track,
                "track_valid_mask": valid,
                "track_2d_visibility_native": native_visibility,
            })
        return outputs


class PointOdysseyTrack3RSparseTrack(_Track3RPerFrameSparseTrack):
    """PointOdyssey in the 4RC/Track3R per-frame sparse-track layout."""

    dataset_name = "PointOdysseyTrack3RSparseTrack"
    rgb_extension = ".jpg"


class DynamicReplicaTrack3RSparseTrack(_Track3RPerFrameSparseTrack):
    """Dynamic Replica in the 4RC/Track3R per-frame sparse-track layout."""

    dataset_name = "DynamicReplicaTrack3RSparseTrack"
    rgb_extension = ".png"

    @classmethod
    def _scene_payload_root(cls, scene_path: Path) -> Path:
        return scene_path / "left"


# YAML-friendly aliases.
PointOdyssey_Track3R_SparseTrack = PointOdysseyTrack3RSparseTrack
DynamicReplica_Track3R_SparseTrack = DynamicReplicaTrack3RSparseTrack
