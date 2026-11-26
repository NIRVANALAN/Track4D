"""Deterministic sampling helpers shared by public benchmark launchers."""

from collections.abc import Iterable
from typing import TypeVar


VideoT = TypeVar("VideoT")


def index_replay_videos(videos: Iterable[VideoT]) -> list[tuple[int, int, VideoT]]:
    """Attach stable global and per-dataset indices before replay slicing.

    Each video must expose its dataset name as element zero.  Calling this
    before selecting a shard keeps seeded outputs bitwise reproducible with an
    unsliced run.
    """
    indexed = []
    dataset_counts: dict[str, int] = {}
    for global_index, video in enumerate(videos):
        dataset_name = video[0]  # type: ignore[index]
        dataset_index = dataset_counts.get(dataset_name, 0)
        dataset_counts[dataset_name] = dataset_index + 1
        indexed.append((global_index, dataset_index, video))
    return indexed


def scoped_video_seed(
    base_seed: int,
    *,
    global_video_index: int,
    dataset_video_index: int,
    seed_scope: str,
) -> int:
    """Return a legacy-global or independently restarted per-dataset seed."""
    if seed_scope == "global":
        offset = global_video_index
    elif seed_scope == "per_dataset":
        offset = dataset_video_index
    else:
        raise ValueError(f"unsupported seed scope: {seed_scope!r}")
    return int(base_seed) + int(offset)
