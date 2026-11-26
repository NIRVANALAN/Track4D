"""Strict source-video latent lookup for mixed Track4D tracking datasets."""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open


def tracking_cache_dataset_name(dataset_label: str) -> str:
    label = str(dataset_label).lower().replace("_", "")
    if "pointodyssey" in label:
        return "pointodyssey"
    if "dynamicreplica" in label:
        return "dynamic_replica"
    if "cotrackerkubric" in label or "kubrictrackssparse" in label:
        return "cotracker_kubric"
    if "kubric" in label:
        return "kubric49"
    if "mvssynth" in label:
        return "mvs_synth"
    if "tartanair" in label:
        return "tartanair"
    if "scannet" in label:
        return "scannet"
    if "dl3dv" in label:
        return "dl3dv"
    raise ValueError(f"no tracking latent-cache namespace for {dataset_label!r}")


def mixed_dataset_cache_slot(base, sample_index: int) -> int:
    """Return the child-local virtual index used by the extraction config."""
    dataset = base
    index = int(sample_index)
    for _ in range(8):
        datasets = getattr(dataset, "datasets", None)
        cumulative = getattr(dataset, "_cum_sizes", None)
        if datasets is not None and cumulative is not None:
            child = 0
            while child < len(cumulative) and index >= int(cumulative[child]):
                child += 1
            if child >= len(datasets):
                raise IndexError(index)
            if child:
                index -= int(cumulative[child - 1])
            dataset = datasets[child]
            continue
        if hasattr(dataset, "_idxs_mapping"):
            return index
        if hasattr(dataset, "indices"):
            index = int(dataset.indices[index])
        nested = getattr(dataset, "dataset", None)
        if nested is None:
            # Fixed TakeDataset gates may wrap a leaf directly rather than the
            # extraction config's ResizedDataset/MulDataset virtual view. Their
            # local indices are identical to cache virtual indices by contract.
            labels = (getattr(dataset, "dataset_name", ""), type(dataset).__name__)
            if any(
                label and any(name in str(label).lower().replace("_", "")
                              for name in ("pointodyssey", "dynamicreplica", "kubric"))
                for label in labels
            ):
                return index
            break
        dataset = nested
    raise TypeError(
        "cached tracking expects a recognized tracking leaf or a ResizedDataset "
        "virtual-index contract"
    )

def mixed_dataset_cache_namespace_and_slot(base, sample_index: int) -> tuple[str, int]:
    """Resolve the cache namespace and child-local slot without decoding a sample."""
    dataset = base
    index = int(sample_index[0] if isinstance(sample_index, tuple) else sample_index)
    for _ in range(8):
        datasets = getattr(dataset, "datasets", None)
        cumulative = getattr(dataset, "_cum_sizes", None)
        if datasets is not None and cumulative is not None:
            child = 0
            while child < len(cumulative) and index >= int(cumulative[child]):
                child += 1
            if child >= len(datasets):
                raise IndexError(index)
            if child:
                index -= int(cumulative[child - 1])
            dataset = datasets[child]
            continue
        if hasattr(dataset, "_idxs_mapping"):
            leaf = getattr(dataset, "dataset", dataset)
            labels = (
                getattr(leaf, "dataset_name", ""),
                type(leaf).__name__,
                type(dataset).__name__,
            )
            for label in labels:
                try:
                    return tracking_cache_dataset_name(str(label)), index
                except ValueError:
                    continue
            raise ValueError(f"cannot resolve tracking cache namespace from {labels!r}")
        if hasattr(dataset, "indices"):
            index = int(dataset.indices[index])
        nested = getattr(dataset, "dataset", None)
        if nested is None:
            labels = (getattr(dataset, "dataset_name", ""), type(dataset).__name__)
            for label in labels:
                try:
                    return tracking_cache_dataset_name(str(label)), index
                except ValueError:
                    continue
            break
        dataset = nested
    raise TypeError(
        "cached tracking expects a recognized tracking leaf or a ResizedDataset "
        "virtual-index contract"
    )


@lru_cache(maxsize=32)
def _cache_directory_index(root: str, dataset_name: str, suffix: str) -> dict[int, Path]:
    """Index one cache directory once per persistent worker process."""
    directory = Path(root) / dataset_name / suffix
    index: dict[int, Path] = {}
    for path in sorted(directory.glob("v*_*.safetensors")):
        try:
            virtual_index = int(path.name[1:9])
        except ValueError as error:
            raise ValueError(f"malformed tracking cache filename: {path}") from error
        if virtual_index in index:
            raise ValueError(
                f"duplicate cached virtual index {virtual_index} in {directory}: "
                f"{index[virtual_index].name}, {path.name}"
            )
        index[virtual_index] = path
    return index


def _unique_cache_path(root: str | Path, dataset_name: str, suffix: str, virtual_index: int) -> Path:
    directory = Path(root).expanduser().resolve() / dataset_name / suffix
    index = _cache_directory_index(str(Path(root).expanduser().resolve()), dataset_name, suffix)
    path = index.get(int(virtual_index))
    if path is None:
        raise FileNotFoundError(
            f"expected exactly one cached item for {dataset_name}/{suffix}/"
            f"v{int(virtual_index):08d}, found 0 in {directory}; do not substitute membership"
        )
    return path


def clip_membership(sample: dict) -> tuple[str, int]:
    required = (
        "info-clip-frame-labels",
        "info-clip-frame-instances",
        "track_query_idx",
    )
    missing = [name for name in required if name not in sample]
    if missing:
        raise KeyError(f"tracking sample lacks cached-membership fields: {missing}")
    labels = [str(value) for value in sample["info-clip-frame-labels"]]
    instances = [str(value) for value in sample["info-clip-frame-instances"]]
    query = int(torch.as_tensor(sample["track_query_idx"]).reshape(-1)[0])
    payload = json.dumps(
        {"labels": labels, "instances": instances, "query": query},
        separators=(",", ":"),
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest(), query


def load_tracking_video_latent(
    *,
    root: str | Path,
    base,
    sample_index: int,
    sample: dict,
    height: int,
    width: int,
    num_frames: int,
    vae_name: str,
) -> torch.Tensor:
    """Load one exact source latent and validate all semantic metadata."""
    if isinstance(sample_index, tuple):
        sample_index = int(sample_index[0])
    virtual_index = mixed_dataset_cache_slot(base, int(sample_index))
    dataset_name = tracking_cache_dataset_name(sample["dataset_label"])
    membership_sha, query = clip_membership(sample)
    suffix = f"{int(height)}x{int(width)}x{int(num_frames)}"
    path = (
        Path(root).expanduser().resolve()
        / dataset_name
        / suffix
        / f"v{virtual_index:08d}_{membership_sha[:16]}.safetensors"
    )
    if not path.is_file():
        raise FileNotFoundError(
            f"missing exact cached source latent {path}; do not substitute another "
            "window/resolution because its tracking labels would be mispaired"
        )
    expected = {
        "format_version": "track4d_source_video_latent_v1",
        "dataset_name": dataset_name,
        "resolution": f"{int(height)}x{int(width)}",
        "num_frames": str(int(num_frames)),
        "virtual_index": str(virtual_index),
        "track_query_idx": str(query),
        "membership_sha256": membership_sha,
        "vae_name": str(vae_name),
    }
    with safe_open(path, framework="pt", device="cpu") as handle:
        if set(handle.keys()) != {"video_latents"}:
            raise ValueError(f"{path}: expected only video_latents, got {list(handle.keys())}")
        metadata = handle.metadata() or {}
        for name, value in expected.items():
            if metadata.get(name) != value:
                raise ValueError(
                    f"{path}: {name}={metadata.get(name)!r}, expected {value!r}"
                )
        latent = handle.get_tensor("video_latents")
    if latent.dtype != torch.bfloat16 or latent.ndim != 4:
        raise ValueError(f"{path}: expected BF16 C,T,H,W, got {latent.dtype} {tuple(latent.shape)}")
    return latent.contiguous()


def load_cached_tracking_training_item(
    *,
    latent_root: str | Path,
    target_root: str | Path,
    base,
    sample_index: int,
    height: int,
    width: int,
    num_frames: int,
    vae_name: str,
    residual_k: float,
) -> dict[str, object]:
    """Load an exact source-latent/K18-target pair without raw dataset I/O."""
    dataset_name, virtual_index = mixed_dataset_cache_namespace_and_slot(base, sample_index)
    suffix = f"{int(height)}x{int(width)}x{int(num_frames)}"
    latent_path = _unique_cache_path(latent_root, dataset_name, suffix, virtual_index)
    target_path = _unique_cache_path(target_root, dataset_name, suffix, virtual_index)

    with safe_open(latent_path, framework="pt", device="cpu") as handle:
        latent_metadata = handle.metadata() or {}
        latent = handle.get_tensor("video_latents")
    required_latent = {
        "format_version": "track4d_source_video_latent_v1",
        "dataset_name": dataset_name,
        "resolution": f"{int(height)}x{int(width)}",
        "num_frames": str(int(num_frames)),
        "virtual_index": str(int(virtual_index)),
        "vae_name": str(vae_name),
    }
    for name, value in required_latent.items():
        if latent_metadata.get(name) != value:
            raise ValueError(f"{latent_path}: {name}={latent_metadata.get(name)!r}, expected {value!r}")
    membership_sha = latent_metadata.get("membership_sha256", "")
    query = latent_metadata.get("track_query_idx", "")
    if len(membership_sha) != 64 or query == "":
        raise ValueError(f"{latent_path}: incomplete membership metadata")

    with safe_open(target_path, framework="pt", device="cpu") as handle:
        if set(handle.keys()) != {"target", "valid"}:
            raise ValueError(f"{target_path}: expected target+valid, got {list(handle.keys())}")
        target_metadata = handle.metadata() or {}
        target = handle.get_tensor("target")
        valid = handle.get_tensor("valid")
    required_target = {
        "format_version": "track4d_k18_target_v1",
        "dataset_name": dataset_name,
        "resolution": f"{int(height)}x{int(width)}",
        "num_frames": str(int(num_frames)),
        "virtual_index": str(int(virtual_index)),
        "track_query_idx": str(query),
        "membership_sha256": membership_sha,
        "residual_k": f"{float(residual_k):.8g}",
    }
    for name, value in required_target.items():
        if target_metadata.get(name) != value:
            raise ValueError(f"{target_path}: {name}={target_metadata.get(name)!r}, expected {value!r}")
    if target_path.name != latent_path.name:
        raise ValueError(f"cache filename mismatch: {latent_path.name} vs {target_path.name}")
    if latent.dtype != torch.bfloat16 or latent.ndim != 4:
        raise ValueError(f"{latent_path}: expected BF16 C,T,H,W source latent")
    if target.dtype != torch.float16 or target.ndim != 4 or target.shape[0] != 3:
        raise ValueError(f"{target_path}: expected FP16 3,T,H,W target")
    if valid.dtype != torch.uint8 or valid.shape != (1, *target.shape[1:]):
        raise ValueError(f"{target_path}: malformed uint8 1,T,H,W valid mask {tuple(valid.shape)}")
    return {
        "input_latents": latent.contiguous().unsqueeze(0),
        "z": target.float().contiguous().unsqueeze(0),
        "valid": valid.float().contiguous().unsqueeze(0),
        "track_loss_mask": torch.tensor([float(target_metadata.get("track_loss_mask", "1"))]),
        "dataset_label": target_metadata.get("dataset_label", dataset_name),
        "query_anchor_source": "clean_gt",
        "sk": target_metadata.get("scene_key", latent_path.stem),
    }
