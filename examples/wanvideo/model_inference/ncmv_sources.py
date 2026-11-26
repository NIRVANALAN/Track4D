"""Lightweight NCMV source parsing and RGB loading utilities."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image


def center_crop_resize(image: Image.Image, *, height: int, width: int) -> Image.Image:
    """Resize to cover ``height x width`` and apply torchvision-compatible crop rounding."""
    source_width, source_height = image.size
    scale = max(float(width) / float(source_width), float(height) / float(source_height))
    resized = image.resize(
        (round(source_width * scale), round(source_height * scale)),
        resample=Image.Resampling.BILINEAR,
    )
    resized_width, resized_height = resized.size
    top = int(round((resized_height - height) / 2.0))
    left = int(round((resized_width - width) / 2.0))
    return resized.crop((left, top, left + width, top + height))


def load_frame_directory(
    sequence_dir: Path,
    *,
    num_frames: int,
    height: int,
    width: int,
    resize_mode: str,
) -> np.ndarray:
    frame_paths = sorted(
        path
        for path in sequence_dir.iterdir()
        if path.suffix.lower() in {".jpg", ".jpeg", ".png"}
    )
    # Kubric camera folders contain several image-valued modalities. Prefer
    # natural RGB frames when their explicit naming convention is present.
    rgb_frame_paths = [path for path in frame_paths if path.stem.lower().startswith("rgb_")]
    if rgb_frame_paths:
        frame_paths = rgb_frame_paths
    if not frame_paths:
        raise FileNotFoundError(f"no RGB JPEG/PNG frames found: {sequence_dir}")
    frame_paths = frame_paths[:num_frames]
    if len(frame_paths) < num_frames:
        frame_paths.extend([frame_paths[-1]] * (num_frames - len(frame_paths)))
    frames = []
    for path in frame_paths:
        image = Image.open(path).convert("RGB")
        image = _resize(image, height=height, width=width, resize_mode=resize_mode)
        frames.append(np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0)
    return np.stack(frames, axis=0)


def load_stream3r_npz(npz_path: Path, *, num_frames: int) -> np.ndarray:
    if not npz_path.is_file():
        raise FileNotFoundError(f"Stream3R RGB NPZ not found: {npz_path}")
    with np.load(str(npz_path), allow_pickle=True) as data:
        if "images" not in data.files:
            raise KeyError(f"NPZ missing images: {npz_path}")
        images = np.asarray(data["images"], dtype=np.float32)
    t_use = min(int(num_frames), int(images.shape[0]))
    images = images[:t_use]
    if t_use < int(num_frames):
        pad = np.repeat(images[-1:, ...], int(num_frames) - t_use, axis=0)
        images = np.concatenate([images, pad], axis=0)
    return images


def load_video_file(
    video_path: Path,
    *,
    num_frames: int,
    height: int,
    width: int,
    resize_mode: str,
) -> np.ndarray:
    if not video_path.is_file():
        raise FileNotFoundError(f"RGB video not found: {video_path}")
    reader = imageio.get_reader(str(video_path))
    frames = []
    try:
        for frame in reader:
            image = Image.fromarray(np.asarray(frame)).convert("RGB")
            image = _resize(image, height=height, width=width, resize_mode=resize_mode)
            frames.append(np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0)
            if len(frames) >= int(num_frames):
                break
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"RGB video contains no decodable frames: {video_path}")
    if len(frames) < int(num_frames):
        frames.extend([frames[-1].copy() for _ in range(int(num_frames) - len(frames))])
    return np.stack(frames, axis=0)


def parse_source_spec(spec: str) -> tuple[str, str, Path]:
    parts = spec.split("::", maxsplit=2)
    if len(parts) != 3:
        raise ValueError(
            "source specs must use label::kind::path, where kind is npz, frames, or video; "
            f"got {spec!r}"
        )
    label, kind, raw_path = parts
    if not label:
        raise ValueError(f"source spec has an empty label: {spec!r}")
    if kind not in {"npz", "frames", "video"}:
        raise ValueError(f"source spec kind must be npz, frames, or video, got {kind!r}")
    return label, kind, Path(raw_path).expanduser()


def _resize(image: Image.Image, *, height: int, width: int, resize_mode: str) -> Image.Image:
    if resize_mode == "center_crop":
        return center_crop_resize(image, height=height, width=width)
    return image.resize((width, height), resample=Image.Resampling.BILINEAR)
