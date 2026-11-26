from __future__ import annotations

from typing import Any, Mapping, Optional


def _normalize_resolutions(value: Any) -> Optional[list[tuple[int, int]]]:
    if value is None:
        return None

    if isinstance(value, (int, float)):
        side = int(value)
        return [(side, side)]

    if isinstance(value, (list, tuple)):
        if len(value) == 2 and all(isinstance(x, (int, float)) for x in value):
            return [(int(value[0]), int(value[1]))]

        resolutions: list[tuple[int, int]] = []
        for item in value:
            if isinstance(item, (list, tuple)) and len(item) == 2:
                resolutions.append((int(item[0]), int(item[1])))
        return resolutions or None

    return None


def assert_stream3r_cfg_matches_cli(
    stream3r_cfg: Mapping[str, Any],
    *,
    num_frames: Optional[int],
    width: Optional[int],
    height: Optional[int],
) -> None:
    cfg_num_views = stream3r_cfg.get("num_views", None)
    if cfg_num_views is not None and num_frames is not None:
        assert int(cfg_num_views) == int(num_frames), (
            f"Stream3R config mismatch: cfg.num_views={cfg_num_views} "
            f"but CLI --num_frames={num_frames}. "
            "Set --num_frames to match `num_views` in the YAML (or update the YAML)."
        )

    cfg_resolutions = _normalize_resolutions(stream3r_cfg.get("resolution", None))
    if cfg_resolutions is not None and width is not None and height is not None:
        cli_resolution = (int(width), int(height))
        if cli_resolution not in cfg_resolutions:
            swapped = (int(height), int(width))
            if swapped in cfg_resolutions:
                raise AssertionError(
                    f"Stream3R config mismatch: cfg.resolution contains {cfg_resolutions} (width,height), "
                    f"but CLI provided --width/--height={cli_resolution}. "
                    "It looks like width/height may be swapped."
                )
            raise AssertionError(
                f"Stream3R config mismatch: cfg.resolution contains {cfg_resolutions} (width,height), "
                f"but CLI provided --width/--height={cli_resolution}. "
                "Set --width/--height to one of the YAML resolutions (or update the YAML)."
            )
