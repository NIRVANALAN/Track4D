"""Dataset for self-contained RGB/NCMV MP4 plus Wan-VAE latent caches."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.utils.data import Dataset


class NCMVVideoLatentCacheDataset(Dataset):
    """Load source/target BF16 latents without invoking the Wan VAE online."""

    def __init__(
        self,
        root: str | Path,
        *,
        prompt: str,
        resolution: int,
        num_frames: int = 49,
        repeat: int = 1,
        require_mp4: bool = True,
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.prompt = str(prompt)
        self.resolution = int(resolution)
        self.num_frames = int(num_frames)
        self.repeat = int(repeat)
        self.require_mp4 = bool(require_mp4)
        if self.repeat <= 0:
            raise ValueError(f"repeat must be positive, got {self.repeat}")
        if not self.root.is_dir():
            raise FileNotFoundError(f"NCMV latent cache root does not exist: {self.root}")
        self.files = sorted(self.root.rglob("video_latents.safetensors"))
        if not self.files:
            raise FileNotFoundError(f"No video_latents.safetensors under {self.root}")

    def __len__(self) -> int:
        return len(self.files) * self.repeat

    def __getitem__(self, index: int) -> dict:
        path = self.files[int(index) % len(self.files)]
        out_dir = path.parent
        source_mp4 = out_dir / "source_rgb.mp4"
        target_mp4 = out_dir / "target_ncmv_frame0.mp4"
        if self.require_mp4 and (not source_mp4.is_file() or not target_mp4.is_file()):
            raise FileNotFoundError(f"Latent cache is missing corresponding MP4 payloads: {out_dir}")
        tensors = load_file(str(path), device="cpu")
        required = {"source_rgb_latents", "target_ncmv_latents"}
        missing = required - set(tensors)
        if missing:
            raise KeyError(f"{path}: missing latent keys {sorted(missing)}")
        source = tensors["source_rgb_latents"]
        target = tensors["target_ncmv_latents"]
        if source.dtype != torch.bfloat16 or target.dtype != torch.bfloat16:
            raise TypeError(f"{path}: expected BF16 source/target, got {source.dtype}/{target.dtype}")
        if source.ndim != 4 or target.ndim != 4 or source.shape != target.shape:
            raise ValueError(f"{path}: expected equal C,T,H,W tensors, got {source.shape}/{target.shape}")
        return {
            "source_rgb_latents": source,
            "target_ncmv_latents": target,
            "height": self.resolution,
            "width": self.resolution,
            "num_frames": self.num_frames,
            "prompt": self.prompt,
            "dataset_label": "kubric_ncmv_latent_cache",
            "info-dataset_label-instance": str(path.relative_to(self.root)),
            "source_rgb_mp4_path": str(source_mp4),
            "target_ncmv_mp4_path": str(target_mp4),
        }
