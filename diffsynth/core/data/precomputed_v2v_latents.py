"""Strict paired source/target latent dataset for Wan V2V training."""

from __future__ import annotations

from pathlib import Path

import torch
from safetensors import safe_open
from torch.utils.data import Dataset


class PrecomputedV2VLatentDataset(Dataset):
    """Load resolution-labelled source RGB and corrected NCMV BF16 latents.

    The cache contract is intentionally strict. Historical KNN NCMV caches
    cannot satisfy the required corrected-target metadata and therefore cannot
    be selected silently.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        resolution: int,
        num_frames: int,
        prompt: str,
        expected_samples: int = 0,
        limit: int = 0,
        cache_num_frames: int | None = None,
        random_temporal_window: bool = False,
        condition_dropout_prob: float = 0.0,
        ncmv_format_version: str = "track4d_ncmv_video_cache_v3",
        ncmv_normalization: str = "query_frame_bbox_minmax",
        ncmv_cdf_lut_sha256: str = "",
    ) -> None:
        self.root = Path(root).expanduser().resolve()
        self.resolution = int(resolution)
        self.num_frames = int(num_frames)
        self.cache_num_frames = int(cache_num_frames or self.num_frames)
        self.random_temporal_window = bool(random_temporal_window)
        self.condition_dropout_prob = float(condition_dropout_prob)
        self.ncmv_format_version = str(ncmv_format_version)
        self.ncmv_normalization = str(ncmv_normalization)
        self.ncmv_cdf_lut_sha256 = str(ncmv_cdf_lut_sha256)
        if not 0.0 <= self.condition_dropout_prob <= 1.0:
            raise ValueError(
                "condition_dropout_prob must be in [0,1], "
                f"got {self.condition_dropout_prob}"
            )
        if self.num_frames <= 0 or self.cache_num_frames <= 0:
            raise ValueError("num_frames and cache_num_frames must be positive")
        if (self.num_frames - 1) % 4 or (self.cache_num_frames - 1) % 4:
            raise ValueError("Wan cached frame counts must satisfy 4*k+1")
        self.window_latent_frames = (self.num_frames - 1) // 4 + 1
        self.cache_latent_frames = (self.cache_num_frames - 1) // 4 + 1
        if not self.random_temporal_window and self.cache_num_frames != self.num_frames:
            raise ValueError("cache_num_frames differs from num_frames but random_temporal_window is disabled")
        if self.random_temporal_window and self.cache_num_frames < self.num_frames:
            raise ValueError("random temporal windows require cache_num_frames >= num_frames")
        self.prompt = str(prompt)
        suffix = f"{self.resolution}x{self.resolution}x{self.cache_num_frames}"
        target_name = f"ncmv_latents_{suffix}.safetensors"
        source_name = f"video_latents_{suffix}.safetensors"

        pairs: list[tuple[Path, Path]] = []
        for target_path in sorted(self.root.rglob(target_name)):
            source_path = target_path.with_name(source_name)
            if source_path.is_file():
                pairs.append((source_path, target_path))
        if limit > 0:
            pairs = pairs[: int(limit)]
        if not pairs:
            raise FileNotFoundError(
                f"No complete source/corrected-NCMV latent pairs under {self.root}"
            )
        if expected_samples > 0 and len(pairs) != int(expected_samples):
            raise RuntimeError(
                f"Precomputed V2V cache is incomplete: found {len(pairs)} pairs, "
                f"expected {int(expected_samples)} under {self.root}"
            )

        self.pairs = pairs
        # Validate every file's cheap header/metadata at construction time.
        # Tensor payloads remain lazy and are read in __getitem__ workers.
        expected_shape = None
        for source_path, target_path in self.pairs:
            source_shape = self._validate_file(
                source_path,
                key="video_latents",
                role="source_rgb",
                required_metadata={},
            )
            target_shape = self._validate_file(
                target_path,
                key="ncmv_latents",
                role="ncmv_frame0",
                required_metadata={
                    "format_version": self.ncmv_format_version,
                    "ncmv_correspondence": "analytic_bbox",
                    "ncmv_normalization": self.ncmv_normalization,
                    "ncmv_source": "raw_kubric_geometry",
                    **(
                        {"ncmv_cdf_lut_sha256": self.ncmv_cdf_lut_sha256}
                        if self.ncmv_cdf_lut_sha256
                        else {}
                    ),
                },
            )
            if source_shape != target_shape:
                raise ValueError(
                    f"Source/target latent shape mismatch for {target_path.parent}: "
                    f"{source_shape} vs {target_shape}"
                )
            if expected_shape is None:
                expected_shape = source_shape
            elif source_shape != expected_shape:
                raise ValueError(
                    f"Mixed latent shapes in one fixed-resolution cache: "
                    f"{source_shape} vs {expected_shape}"
                )
        if expected_shape is None:
            raise RuntimeError("paired latent validation produced no shape")
        if expected_shape[0] not in {16, 48} or expected_shape[1] != self.cache_latent_frames:
            raise ValueError(
                "Expected Wan2.1/Wan2.2 cache latent shape "
                f"(16|48,{self.cache_latent_frames},H,W), got {expected_shape}"
            )
        self.cache_latent_shape = expected_shape
        self.latent_shape = (
            expected_shape[0], self.window_latent_frames, expected_shape[2], expected_shape[3]
        )
        self.max_window_start = self.cache_latent_frames - self.window_latent_frames

    def _validate_file(
        self,
        path: Path,
        *,
        key: str,
        role: str,
        required_metadata: dict[str, str],
    ) -> tuple[int, ...]:
        with safe_open(path, framework="pt", device="cpu") as handle:
            metadata = handle.metadata() or {}
            if set(handle.keys()) != {key}:
                raise ValueError(f"{path}: expected only key {key!r}, got {list(handle.keys())}")
            if metadata.get("latent_role") != role:
                raise ValueError(
                    f"{path}: latent_role={metadata.get('latent_role')!r}, expected {role!r}"
                )
            if metadata.get("resolution") != str(self.resolution):
                raise ValueError(
                    f"{path}: resolution={metadata.get('resolution')!r}, "
                    f"expected {self.resolution}"
                )
            if metadata.get("num_frames") != str(self.cache_num_frames):
                raise ValueError(
                    f"{path}: num_frames={metadata.get('num_frames')!r}, "
                    f"expected {self.cache_num_frames}"
                )
            for name, value in required_metadata.items():
                if metadata.get(name) != value:
                    raise ValueError(
                        f"{path}: {name}={metadata.get(name)!r}, expected {value!r}"
                    )
            tensor = handle.get_slice(key)
            shape = tuple(int(value) for value in tensor.get_shape())
            dtype = str(tensor.get_dtype()).upper()
            if dtype not in {"BF16", "BFLOAT16"}:
                raise ValueError(f"{path}: expected BF16 latent, got {dtype}")
            if len(shape) != 4:
                raise ValueError(f"{path}: expected C,T,H,W latent, got {shape}")
            return shape

    @staticmethod
    def _load(path: Path, key: str) -> torch.Tensor:
        with safe_open(path, framework="pt", device="cpu") as handle:
            return handle.get_tensor(key).to(torch.bfloat16).contiguous()

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> dict:
        source_path, target_path = self.pairs[int(index)]
        source_latents = self._load(source_path, "video_latents")
        target_latents = self._load(target_path, "ncmv_latents")
        if self.random_temporal_window:
            window_start = int(torch.randint(self.max_window_start + 1, (1,)).item())
        else:
            window_start = 0
        window_end = window_start + self.window_latent_frames
        source_latents = source_latents[:, window_start:window_end].contiguous()
        target_latents = target_latents[:, window_start:window_end].contiguous()
        condition_dropped = False
        if self.condition_dropout_prob > 0.0 and torch.rand(()) < self.condition_dropout_prob:
            # Source-only CFG dropout: keep the target NCMV and shared text
            # context unchanged while removing only the RGB condition.
            source_latents = torch.zeros_like(source_latents)
            condition_dropped = True
        return {
            "input_latents": source_latents,
            "track_video_latents": target_latents,
            "prompt": self.prompt,
            "height": self.resolution,
            "width": self.resolution,
            "num_frames": self.num_frames,
            "dataset_label": "kubric_ncmv_precomputed",
            "info-dataset_label_instance": str(target_path.parent.relative_to(self.root)),
            "info-temporal_window_start": window_start,
            "info-condition_dropped": condition_dropped,
        }
