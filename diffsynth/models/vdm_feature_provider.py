"""Frozen DiffSynth-Wan feature provider for TrackJiT.

This is intentionally **not** the VidFM3D diffusers ``WanFeaturizer`` path. Track4D
already loads the requested Wan backbone through DiffSynth; TrackJiT keeps a frozen
reference to that original DiT before replacing ``pipe.dit`` with the trainable
TrackJiT predictor.

Provider contract:
    provider.extract(input_video, context=prompt_emb) -> (B, S, feature_dim)

The RGB video is encoded with the same DiffSynth Wan VAE, noised at a fixed DIFT
timestep, then forwarded through the frozen original Wan DiT while a forward hook
captures the requested transformer block output.
"""
from __future__ import annotations

from typing import Any, List

import torch
from PIL import Image


class VDMFeatureProvider:
    """Frozen feature extractor backed by the already-loaded DiffSynth Wan DiT."""

    def __init__(
        self,
        pipe,
        dit,
        *,
        model_id: str = "diffsynth:current_pipe",
        output_layer: int = 20,
        timestep: int = 750,
        frame_independent_vae: bool = False,
    ):
        self.pipe = pipe
        self.dit = dit
        self.model_id = str(model_id)
        self.output_layer = int(output_layer)
        self.timestep = int(timestep)
        self.frame_independent_vae = bool(frame_independent_vae)

        self.dit.eval()
        for p in self.dit.parameters():
            p.requires_grad_(False)

    def feature_dim(self) -> int:
        return int(getattr(self.dit, "dim", 0))

    def _video_to_bcthw(self, video: Any) -> torch.Tensor:
        """Convert dataloader video input to B,C,T,H,W in [-1,1]."""
        if torch.is_tensor(video):
            x = video
            if x.ndim == 4:
                x = x.unsqueeze(0)
            if x.ndim != 5:
                raise ValueError(f"Expected video tensor [B,C,T,H,W] or [C,T,H,W], got {tuple(x.shape)}")
            return x.to(device=self.pipe.device, dtype=torch.float32)

        if isinstance(video, (list, tuple)) and len(video) > 0:
            if isinstance(video[0], Image.Image):
                x = self.pipe.preprocess_video(list(video), torch_dtype=torch.float32, device=self.pipe.device)
                return x if x.ndim == 5 else x.unsqueeze(0)
            if isinstance(video[0], (list, tuple)):
                batch = [
                    self.pipe.preprocess_video(list(frames), torch_dtype=torch.float32, device=self.pipe.device)
                    for frames in video
                ]
                batch = [x if x.ndim == 5 else x.unsqueeze(0) for x in batch]
                return torch.cat(batch, dim=0)

        raise ValueError(f"Unsupported video type for DiffSynth VDM feature extraction: {type(video)}")

    @torch.no_grad()
    def extract(self, video: Any, *, context: torch.Tensor | None = None, t: int | None = None) -> torch.Tensor:
        """Return frozen Wan block features as (B, S, dim)."""
        from diffsynth.pipelines.wan_video_v2v import _vae_encode_video

        if context is None:
            raise KeyError("VDMFeatureProvider.extract requires `context` prompt embeddings from inputs_posi.")
        if not hasattr(self.dit, "blocks") or len(self.dit.blocks) == 0:
            raise RuntimeError("Frozen DiffSynth VDM DiT has no transformer blocks.")
        if self.output_layer < 0 or self.output_layer >= len(self.dit.blocks):
            raise ValueError(
                f"track_jit_vdm_layer={self.output_layer} out of range for {len(self.dit.blocks)} frozen Wan blocks."
            )

        rgb = self._video_to_bcthw(video)
        rgb = rgb.to(device=self.pipe.device, dtype=self.pipe.torch_dtype)
        self.pipe.load_models_to_device(["vae"])
        latents = _vae_encode_video(
            self.pipe,
            rgb,
            device=self.pipe.device,
            tiled=False,
            tile_size=(34, 34),
            tile_stride=(18, 16),
            frame_independent_vae=self.frame_independent_vae,
        ).to(device=self.pipe.device, dtype=self.pipe.torch_dtype)

        timestep_value = self.timestep if t is None else int(t)
        timestep = torch.tensor([float(timestep_value)], device=self.pipe.device, dtype=torch.float32)
        noise = torch.randn_like(latents)
        noised = self.pipe.scheduler.add_noise(latents, noise, timestep).to(dtype=self.pipe.torch_dtype)
        timestep_b = timestep.to(dtype=self.pipe.torch_dtype).expand(int(noised.shape[0]))

        captured: List[torch.Tensor] = []

        def _capture(_module, _inputs, output):
            captured.append(output.detach())

        handle = self.dit.blocks[self.output_layer].register_forward_hook(_capture)
        try:
            _ = self.dit(
                noised,
                timestep_b,
                context.to(device=self.pipe.device, dtype=self.pipe.torch_dtype),
                use_gradient_checkpointing=False,
            )
        finally:
            handle.remove()

        if not captured:
            raise RuntimeError(f"Failed to capture frozen Wan block {self.output_layer} features.")
        return captured[-1].to(device=self.pipe.device, dtype=self.pipe.torch_dtype)
