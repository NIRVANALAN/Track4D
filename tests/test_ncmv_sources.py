from pathlib import Path
import sys

import numpy as np


INFERENCE_DIR = Path(__file__).resolve().parents[1] / "examples" / "wanvideo" / "model_inference"
sys.path.insert(0, str(INFERENCE_DIR))

from ncmv_sources import load_video_file, parse_source_spec


def test_video_source_spec_and_short_video_padding(monkeypatch, tmp_path):
    video_path = tmp_path / "input.mp4"
    video_path.touch()
    raw_frames = [
        np.full((12, 20, 3), fill_value=value, dtype=np.uint8)
        for value in (16, 128, 240)
    ]

    class Reader:
        def __iter__(self):
            return iter(raw_frames)

        def close(self):
            pass

    module = sys.modules[load_video_file.__module__]
    monkeypatch.setattr(module.imageio, "get_reader", lambda _path: Reader())

    label, kind, path = parse_source_spec(f"demo::video::{video_path}")
    assert (label, kind, path) == ("demo", "video", video_path)

    loaded = load_video_file(
        video_path,
        num_frames=5,
        height=16,
        width=24,
        resize_mode="stretch",
    )
    assert loaded.shape == (5, 3, 16, 24)
    assert np.isfinite(loaded).all()
    np.testing.assert_array_equal(loaded[2], loaded[3])
    np.testing.assert_array_equal(loaded[3], loaded[4])
