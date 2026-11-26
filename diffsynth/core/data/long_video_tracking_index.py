"""Metadata index for long-video Wan latents and per-frame supervision.

The long-video cache stores one ``TCHW`` latent tensor per source video.  This
module adds the missing, loss-agnostic index: it records the raw frame list,
the annotation/depth/camera files belonging to every frame, and every valid
49-frame window whose start is an integer Wan temporal-latent position.

The index is deliberately separate from the training target representation.
PO/DR annotations remain sparse per-frame Track3R files; static datasets keep
their per-frame calibrated RGB/depth/camera files and the existing
``StaticTrackMixin`` remains responsible for constructing the zero-residual
track target.  This keeps old per-window caches and old dataset configs
backward compatible.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import torch
from safetensors import safe_open


INDEX_FORMAT_VERSION = "track4d_long_video_annotation_index_v1"
LONG_LATENT_FORMAT_VERSION = "track4d_long_video_latent_v1"
TEMPORAL_GROUP_SIZE = 4


@dataclass(frozen=True)
class LongVideoWindow:
    """One exact 49-frame training window from a long-video record."""

    dataset_name: str
    source_video_id: str
    vae_name: str
    resolution: str
    latent_path: str
    latent_start: int
    raw_start_frame: int
    frame_indices: tuple[int, ...]
    frame_stems: tuple[str, ...]
    tail_pad_frames: int
    annotation_kind: str


def _json_list(metadata: dict[str, str], key: str) -> list[str]:
    try:
        values = json.loads(metadata[key])
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"long latent metadata has malformed {key}") from error
    if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
        raise ValueError(f"long latent metadata {key} must be a JSON string list")
    return values


def _annotation_kind(dataset_name: str) -> str:
    if dataset_name in {"pointodyssey", "dynamic_replica"}:
        return "track3r_per_frame_sparse"
    if dataset_name in {"tartanair", "scannet", "dl3dv"}:
        return "static_calibrated_geometry"
    if dataset_name == "kubric49":
        return "kubric_dense"
    return "per_frame_files"


def _frame_files(dataset_name: str, source_video: Path, stem: str) -> dict[str, str]:
    """Return source/annotation paths without loading any frame payload."""
    if dataset_name == "pointodyssey":
        return {
            "rgb": str(source_video / "rgb" / f"{stem}.jpg"),
            "depth": str(source_video / "depth" / f"{stem}.npy"),
            "annotation": str(source_video / "anno" / f"{stem}.npz"),
        }
    if dataset_name == "dynamic_replica":
        return {
            "rgb": str(source_video / "rgb" / f"{stem}.png"),
            "depth": str(source_video / "depth" / f"{stem}.npy"),
            "annotation": str(source_video / "anno" / f"{stem}.npz"),
        }
    if dataset_name == "tartanair":
        return {
            "rgb": str(source_video / f"{stem}_rgb.png"),
            "depth": str(source_video / f"{stem}_depth.npy"),
            "camera": str(source_video / f"{stem}_cam.safetensor"),
        }
    if dataset_name == "scannet":
        return {
            "rgb": str(source_video / "color" / f"{stem}.jpg"),
            "depth": str(source_video / "depth" / f"{stem}.png"),
            "camera": str(source_video / "cam" / f"{stem}.safetensor"),
        }
    if dataset_name == "dl3dv":
        return {
            "rgb": str(source_video / "dense" / "rgb" / f"{stem}.png"),
            "depth": str(source_video / "dense" / "depth" / f"{stem}.npy"),
            "camera": str(source_video / "dense" / "cam" / f"{stem}.npz"),
        }
    return {"source": str(source_video / stem)}


def _window_records(
    *,
    dataset_name: str,
    source_video_id: str,
    vae_name: str,
    resolution: str,
    latent_path: Path,
    raw_num_frames: int,
    latent_num_frames: int,
    frame_stems: list[str],
    annotation_kind: str,
    num_frames: int,
) -> Iterator[dict[str, Any]]:
    if num_frames < 1 or (num_frames - 1) % TEMPORAL_GROUP_SIZE:
        raise ValueError(
            f"num_frames={num_frames} must satisfy num_frames=1+4*k for Wan VAE"
        )
    token_count = 1 + (num_frames - 1) // TEMPORAL_GROUP_SIZE
    max_latent_start = int(latent_num_frames) - token_count
    if max_latent_start < 0:
        return
    for latent_start in range(max_latent_start + 1):
        raw_start = latent_start * TEMPORAL_GROUP_SIZE
        raw_indices = list(range(raw_start, min(raw_start + num_frames, raw_num_frames)))
        if not raw_indices:
            continue
        tail_pad = num_frames - len(raw_indices)
        raw_indices.extend([raw_indices[-1]] * tail_pad)
        stems = tuple(frame_stems[index] for index in raw_indices)
        yield {
            "latent_start": int(latent_start),
            "raw_start_frame": int(raw_start),
            "num_frames": int(num_frames),
            "frame_indices": raw_indices,
            "frame_stems": list(stems),
            "tail_pad_frames": int(tail_pad),
            "dataset_name": dataset_name,
            "source_video_id": source_video_id,
            "vae_name": vae_name,
            "resolution": resolution,
            "latent_path": str(latent_path),
            "annotation_kind": annotation_kind,
        }


def read_long_video_record(
    latent_path: str | Path,
    *,
    num_frames: int = 49,
    include_windows: bool = True,
) -> dict[str, Any]:
    """Read one latent's metadata and construct its annotation/frame index."""
    latent_path = Path(latent_path).expanduser().resolve()
    with safe_open(latent_path, framework="pt", device="cpu") as handle:
        if set(handle.keys()) != {"video_latents"}:
            raise ValueError(f"{latent_path}: expected only video_latents")
        metadata = handle.metadata() or {}
        shape = tuple(int(value) for value in handle.get_slice("video_latents").get_shape())
    required = {
        "format_version": LONG_LATENT_FORMAT_VERSION,
        "latent_layout": "TCHW",
    }
    for key, expected in required.items():
        if metadata.get(key) != expected:
            raise ValueError(
                f"{latent_path}: {key}={metadata.get(key)!r}, expected {expected!r}"
            )
    dataset_name = str(metadata["dataset_name"])
    source_video_id = str(metadata["source_video_id"])
    vae_name = str(metadata["vae_name"])
    resolution = str(metadata["resolution"])
    source_video = Path(str(metadata["source_video"])).expanduser()
    raw_num_frames = int(metadata["raw_num_frames"])
    frame_stems = _json_list(metadata, "source_frame_stems_json")
    if len(frame_stems) != raw_num_frames:
        raise ValueError(
            f"{latent_path}: {len(frame_stems)} frame stems but raw_num_frames={raw_num_frames}"
        )
    frame_records = [
        {"index": index, "stem": stem, **_frame_files(dataset_name, source_video, stem)}
        for index, stem in enumerate(frame_stems)
    ]
    record: dict[str, Any] = {
        "format_version": INDEX_FORMAT_VERSION,
        "latent_format_version": LONG_LATENT_FORMAT_VERSION,
        "dataset_name": dataset_name,
        "source_video_id": source_video_id,
        "source_video": str(source_video),
        "vae_name": vae_name,
        "resolution": resolution,
        "latent_path": str(latent_path),
        "latent_shape": list(shape),
        "raw_num_frames": raw_num_frames,
        "latent_num_frames": int(shape[0]),
        "temporal_group_size": TEMPORAL_GROUP_SIZE,
        "annotation_kind": _annotation_kind(dataset_name),
        "frame_records": frame_records,
    }
    if include_windows:
        record["windows"] = list(
            _window_records(
                dataset_name=dataset_name,
                source_video_id=source_video_id,
                vae_name=vae_name,
                resolution=resolution,
                latent_path=latent_path,
                raw_num_frames=raw_num_frames,
                latent_num_frames=int(shape[0]),
                frame_stems=frame_stems,
                annotation_kind=record["annotation_kind"],
                num_frames=num_frames,
            )
        )
    return record


class LongVideoAnnotationIndex:
    """Lazy, read-only lookup for an annotation-index JSONL file."""

    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser().resolve()
        if not self.path.is_file():
            raise FileNotFoundError(self.path)
        self.records: dict[tuple[str, str, str, str], dict[str, Any]] = {}
        with self.path.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                record = json.loads(line)
                if record.get("format_version") != INDEX_FORMAT_VERSION:
                    raise ValueError(f"{self.path}:{line_number}: unsupported index format")
                key = (
                    str(record["dataset_name"]),
                    str(record["source_video_id"]),
                    str(record["vae_name"]),
                    str(record["resolution"]),
                )
                if key in self.records:
                    raise ValueError(f"duplicate long-video index record: {key}")
                self.records[key] = record

    def get_video(
        self, dataset_name: str, source_video_id: str, vae_name: str, resolution: str
    ) -> dict[str, Any]:
        key = (str(dataset_name), str(source_video_id), str(vae_name), str(resolution))
        try:
            return self.records[key]
        except KeyError as error:
            raise KeyError(f"long-video annotation index has no record for {key}") from error

    def windows(self, **kwargs: str) -> Iterator[dict[str, Any]]:
        for record in self.records.values():
            if all(str(record.get(key)) == str(value) for key, value in kwargs.items()):
                yield from record.get("windows", [])


def load_long_video_latent_slice(
    latent_path: str | Path,
    *,
    latent_start: int,
    num_frames: int = 49,
) -> torch.Tensor:
    """Read a contiguous latent window starting at an integer latent index."""
    if int(latent_start) < 0:
        raise ValueError(f"latent_start must be non-negative, got {latent_start}")
    if int(num_frames) < 1 or (int(num_frames) - 1) % TEMPORAL_GROUP_SIZE:
        raise ValueError(f"num_frames={num_frames} is incompatible with temporal group size 4")
    token_count = 1 + (int(num_frames) - 1) // TEMPORAL_GROUP_SIZE
    path = Path(latent_path).expanduser().resolve()
    with safe_open(path, framework="pt", device="cpu") as handle:
        metadata = handle.metadata() or {}
        if metadata.get("format_version") != LONG_LATENT_FORMAT_VERSION:
            raise ValueError(f"{path}: not a Track4D long-video latent")
        view = handle.get_slice("video_latents")
        shape = tuple(int(value) for value in view.get_shape())
        stop = int(latent_start) + token_count
        if stop > shape[0]:
            raise ValueError(f"{path}: latent range [{latent_start},{stop}) exceeds {shape}")
        latent = view[int(latent_start):stop]
    if latent.dtype != torch.bfloat16 or latent.ndim != 4:
        raise ValueError(f"{path}: expected BF16 TCHW latent, got {latent.dtype} {tuple(latent.shape)}")
    return latent.contiguous()


def load_indexed_long_video_window(
    index: LongVideoAnnotationIndex,
    *,
    dataset_name: str,
    source_video_id: str,
    vae_name: str,
    resolution: str,
    latent_start: int,
    num_frames: int = 49,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Load one latent window and its exact annotation provenance."""
    record = index.get_video(dataset_name, source_video_id, vae_name, resolution)
    candidates = [
        window for window in record.get("windows", [])
        if int(window["latent_start"]) == int(latent_start)
        and int(window["num_frames"]) == int(num_frames)
    ]
    if len(candidates) != 1:
        raise KeyError(
            f"expected one indexed window for {dataset_name}/{source_video_id} "
            f"{vae_name}/{resolution} latent_start={latent_start}, got {len(candidates)}"
        )
    window = candidates[0]
    latent = load_long_video_latent_slice(
        record["latent_path"], latent_start=int(latent_start), num_frames=int(num_frames)
    )
    return latent, window
