"""Lazy loading for one-video TCHW Wan-VAE long caches.

The legacy per-window cache loader remains in tracking_video_latents.py. This
module only handles the newer one-file-per-video format.
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open


@lru_cache(maxsize=32)
def _long_video_index(root: str, dataset_name: str, resolution: str, vae_name: str | None = None) -> dict[str, Path]:
    root_path = Path(root).expanduser().resolve()
    # Accept both the historical VAE-namespace root and the cache-root form.
    if vae_name and (root_path / str(vae_name)).is_dir():
        root_path = root_path / str(vae_name)
    directory = root_path / dataset_name
    if not directory.is_dir():
        raise FileNotFoundError(f"long-video cache namespace is missing: {directory}")
    index: dict[str, Path] = {}
    for path in sorted(directory.rglob(f"{resolution}.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
        if metadata.get("format_version") != "track4d_long_video_latent_v1":
            continue
        source_video_id = metadata.get("source_video_id", "")
        if not source_video_id:
            raise ValueError(f"{path}: missing source_video_id metadata")
        if source_video_id in index:
            raise ValueError(
                f"duplicate long-video source_video_id={source_video_id!r}: "
                f"{index[source_video_id]} and {path}"
            )
        index[source_video_id] = path
    if not index:
        raise FileNotFoundError(
            f"no {resolution}.safetensors long-video entries under {directory}"
        )
    return index


def load_long_video_tracking_latent(
    *,
    root: str | Path,
    sample: dict,
    height: int,
    width: int,
    num_frames: int,
    vae_name: str,
) -> torch.Tensor:
    """Load an exact contiguous, 4-frame-aligned window from one long cache.

    The dataset adapter supplies source-video/frame provenance only when
    return_clip_membership=True. A long cache is not used for arbitrary
    strided windows: the selected raw frame stems must be contiguous and the
    first *source-list position* must be divisible by the VAE temporal group
    size (4). Thus 0-based starts are 0, 4, 8, ...; in 1-based notation they
    are 1, 5, 9, ... (4n+1). A short final window may only repeat its final
    source frame; it may never wrap to frame zero.
    """
    from .tracking_video_latents import tracking_cache_dataset_name

    required = (
        "dataset_label",
        "info-clip-cache-source-video-ids",
        "info-clip-cache-source-frame-stems",
    )
    missing = [name for name in required if name not in sample]
    if missing:
        raise KeyError(
            "long-video loading requires adapter provenance fields; missing "
            f"{missing}. Build the adapter with return_clip_membership=True."
        )
    dataset_name = tracking_cache_dataset_name(sample["dataset_label"])
    video_ids = [str(value) for value in sample["info-clip-cache-source-video-ids"]]
    frame_stems = [str(value) for value in sample["info-clip-cache-source-frame-stems"]]
    if len(video_ids) != int(num_frames) or len(frame_stems) != int(num_frames):
        raise ValueError(
            "long-video provenance length mismatch: "
            f"video_ids={len(video_ids)} frame_stems={len(frame_stems)} "
            f"num_frames={num_frames}"
        )
    if not video_ids or len(set(video_ids)) != 1:
        raise ValueError(
            "long-video sample must contain one source video; "
            f"got {sorted(set(video_ids))[:4]}"
        )
    resolution = f"{int(height)}x{int(width)}"
    path = _long_video_index(
        str(Path(root).expanduser().resolve()), dataset_name, resolution, str(vae_name)
    )[video_ids[0]]
    with safe_open(path, framework="pt", device="cpu") as handle:
        if set(handle.keys()) != {"video_latents"}:
            raise ValueError(f"{path}: expected only video_latents, got {list(handle.keys())}")
        metadata = handle.metadata() or {}
        expected = {
            "format_version": "track4d_long_video_latent_v1",
            "dataset_name": dataset_name,
            "resolution": resolution,
            "latent_layout": "TCHW",
            "vae_name": str(vae_name),
        }
        for name, value in expected.items():
            if metadata.get(name) != value:
                raise ValueError(
                    f"{path}: {name}={metadata.get(name)!r}, expected {value!r}"
                )
        try:
            source_frame_stems = [
                str(value)
                for value in json.loads(metadata["source_frame_stems_json"])
            ]
        except (KeyError, TypeError, json.JSONDecodeError) as error:
            raise ValueError(f"{path}: malformed source_frame_stems_json") from error
        positions_by_stem = {stem: index for index, stem in enumerate(source_frame_stems)}
        try:
            positions = [positions_by_stem[stem] for stem in frame_stems]
        except KeyError as error:
            raise ValueError(
                f"{path}: sample frame stem {error.args[0]!r} is absent from long cache"
            ) from error
        if not positions:
            raise ValueError("long-video sample has no frame positions")
        raw_num_frames = len(source_frame_stems)
        real_end = min(positions[0] + int(num_frames), raw_num_frames)
        expected_positions = list(range(positions[0], real_end))
        expected_positions.extend(
            [raw_num_frames - 1] * (int(num_frames) - len(expected_positions))
        )
        if positions != expected_positions:
            raise ValueError(
                "long-video loader requires contiguous frame windows, optionally "
                "tail-padded by repeating the final source frame; "
                f"got positions={positions[:4]}...{positions[-4:]}"
            )
        start_frame = int(positions[0])
        if start_frame % 4 != 0:
            raise ValueError(
                "long-video loader requires a 4-frame-aligned start; "
                f"source_video={video_ids[0]} start_frame={start_frame}. "
                "Use long_video_stride=4 in the static dataset config."
            )
        if (int(num_frames) - 1) % 4 != 0:
            raise ValueError(
                f"num_frames={num_frames} is incompatible with temporal group size 4"
            )
        token_start = start_frame // 4
        token_count = 1 + (int(num_frames) - 1) // 4
        latent_slice = handle.get_slice("video_latents")
        shape = tuple(int(value) for value in latent_slice.get_shape())
        if token_start + token_count > shape[0]:
            raise ValueError(
                f"{path}: requested token range "
                f"[{token_start},{token_start + token_count}) exceeds {shape}"
            )
        latent = latent_slice[token_start : token_start + token_count]
    if latent.dtype != torch.bfloat16 or latent.ndim != 4:
        raise ValueError(
            f"{path}: expected BF16 TCHW latent, got {latent.dtype} {tuple(latent.shape)}"
        )
    if tuple(latent.shape[:1]) != (token_count,):
        raise ValueError(
            f"{path}: expected {token_count} latent tokens, got {tuple(latent.shape)}"
        )
    return latent.contiguous()
