"""Private motion expert with joint attention to a Wan world expert.

World tokens encode ``[RGB_t | XYZ_t]``. Motion tokens encode the repeated
query row ``[RGB_q | XYZ_q]`` at each target timestamp. Both groups project
into the same attention head space and share one attention softmax, but have
private norms, Q/K/V/O, FFN, modulation and input projections. Four motion
taps are returned to the external spatial readout.

The recovery1000 wrapper supplies framewise RGB VAE latents and spatial XYZ
patch-encoder outputs. Its legacy ``row_encoder='vae'`` name denotes the
concatenated latent-shaped row input; it does NOT encode XYZ with a VAE.
The optional ``'patchify'`` row variant instead consumes raw query pixels;
it is retained as a building block, not selected by the released checkpoint.

FastWAM-style initialization optionally interpolates backbone tensors per
semantic axis and rescales reduced input widths. Strict inference restoration
loads all private-expert tensors, so their random initialization is unused.
Tensor names and transformer math follow the research implementation;
portable provenance and validation boundaries are documented in docs/MOT.md.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from diffsynth.models.wan_video_dit import (
    RMSNorm,
    modulate,
    rope_apply,
    sinusoidal_embedding_1d,
)


# --------------------------------------------------------------------------
# FastWAM semantic-axis initialization
# --------------------------------------------------------------------------

def _resize_axis(value: Tensor, axis: int, size: int) -> Tensor:
    if int(value.shape[axis]) == int(size):
        return value
    permutation = [i for i in range(value.ndim) if i != int(axis)] + [int(axis)]
    inverse = [0] * value.ndim
    for index, original in enumerate(permutation):
        inverse[original] = index
    moved = value.permute(*permutation).contiguous()
    prefix = moved.shape[:-1]
    resized = F.interpolate(
        moved.reshape(-1, 1, moved.shape[-1]).float(),
        size=int(size),
        mode="linear",
        align_corners=True,
    ).reshape(*prefix, int(size))
    return resized.permute(*inverse).contiguous().to(dtype=value.dtype)


def semantic_resize_tensor(key: str, source: Tensor, target_shape: Sequence[int]) -> Tensor:
    """Resize each named semantic axis independently (never a flat reshape)."""
    target_shape = tuple(int(v) for v in target_shape)
    if tuple(source.shape) == target_shape:
        return source
    if source.ndim != len(target_shape):
        raise ValueError(
            f"cannot change tensor rank for {key}: {tuple(source.shape)} -> {target_shape}"
        )
    result = source
    for axis, size in enumerate(target_shape):
        result = _resize_axis(result, axis, size)
    return result


def fastwam_init_tensor(key: str, source: Tensor, target: Tensor) -> Tensor:
    """FastWAM rule: per-axis interpolation plus alpha on a shrunk input width.

    ``time_projection.1.weight`` stores its six modulation chunks flattened
    into one output axis, so resizing that axis interpolates across chunk
    boundaries.  That is what the audited WMM/FastWAM conversion does, and this
    stays byte-identical to it rather than inventing a per-chunk variant.
    """
    value = semantic_resize_tensor(key, source, target.shape)
    if (
        source.ndim >= 2
        and int(source.shape[-1]) != int(target.shape[-1])
    ):
        value = value.float() * (float(source.shape[-1]) / float(target.shape[-1])) ** 0.5
    return value.to(dtype=target.dtype, device=target.device).contiguous()


def _base_layer_state_dict(module: nn.Module) -> dict[str, Tensor]:
    """PEFT-transparent view of a module's weights.

    ``inject_adapter_in_model`` renames ``q.weight`` to ``q.base_layer.weight``
    and adds ``lora_A``/``lora_B`` tensors.  The expert is initialized from the
    pretrained base weights only, so LoRA tensors are dropped and the
    ``base_layer`` segment is folded away.
    """
    folded: dict[str, Tensor] = {}
    for key, value in module.state_dict().items():
        if ".lora_A." in key or ".lora_B." in key or ".lora_embedding_" in key:
            continue
        folded[key.replace(".base_layer.", ".")] = value
    return folded


# --------------------------------------------------------------------------
# Private row expert
# --------------------------------------------------------------------------

class MotionAttentionProjection(nn.Module):
    """Private hidden width projected into the shared ``num_heads*head_dim`` space."""

    def __init__(self, hidden_dim: int, attention_dim: int, eps: float) -> None:
        super().__init__()
        self.q = nn.Linear(hidden_dim, attention_dim)
        self.k = nn.Linear(hidden_dim, attention_dim)
        self.v = nn.Linear(hidden_dim, attention_dim)
        self.o = nn.Linear(attention_dim, hidden_dim)
        self.norm_q = RMSNorm(attention_dim, eps=eps)
        self.norm_k = RMSNorm(attention_dim, eps=eps)


class MotionBlock(nn.Module):
    """One private row block; parameter names mirror the Wan ``DiTBlock``."""

    def __init__(self, hidden_dim: int, *, ffn_dim: int, attention_dim: int, eps: float) -> None:
        super().__init__()
        self.self_attn = MotionAttentionProjection(hidden_dim, attention_dim, eps)
        self.cross_attn = MotionAttentionProjection(hidden_dim, attention_dim, eps)
        self.norm1 = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.norm2 = nn.LayerNorm(hidden_dim, eps=eps, elementwise_affine=False)
        self.norm3 = nn.LayerNorm(hidden_dim, eps=eps)
        self.ffn = nn.Sequential(
            nn.Linear(hidden_dim, ffn_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(ffn_dim, hidden_dim),
        )
        self.modulation = nn.Parameter(torch.randn(1, 6, hidden_dim) / hidden_dim**0.5)


class MotionExpert(nn.Module):
    """Full-depth private expert with Wan-compatible backbone keys."""

    def __init__(
        self,
        *,
        hidden_dim: int,
        ffn_dim: int,
        num_layers: int,
        num_heads: int,
        head_dim: int,
        text_dim: int,
        freq_dim: int,
        eps: float,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        self.ffn_dim = int(ffn_dim)
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.attention_dim = self.num_heads * self.head_dim
        self.text_dim = int(text_dim)
        self.freq_dim = int(freq_dim)
        self.eps = float(eps)
        self.text_embedding = nn.Sequential(
            nn.Linear(self.text_dim, self.hidden_dim),
            nn.GELU(approximate="tanh"),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.time_embedding = nn.Sequential(
            nn.Linear(self.freq_dim, self.hidden_dim),
            nn.SiLU(),
            nn.Linear(self.hidden_dim, self.hidden_dim),
        )
        self.time_projection = nn.Sequential(
            nn.SiLU(), nn.Linear(self.hidden_dim, self.hidden_dim * 6)
        )
        self.blocks = nn.ModuleList(
            MotionBlock(
                self.hidden_dim,
                ffn_dim=self.ffn_dim,
                attention_dim=self.attention_dim,
                eps=self.eps,
            )
            for _ in range(self.num_layers)
        )


# --------------------------------------------------------------------------
# Dual-expert forward
# --------------------------------------------------------------------------

class PatchifyPointmapEncoder(nn.Module):
    """Pixel-resolution pointmap -> action-expert tokens, with no VAE.

    ``unfold`` + ``Linear`` on raw XYZ.  A patch *mean* would discard exactly
    the within-patch boundaries a dense residual has to reproduce, which is the
    failure this repository already recorded for the WMM tokenizer; this
    mirrors its ``vit_patchify`` replacement.
    """

    def __init__(self, *, hidden_dim: int, patch_size: int) -> None:
        super().__init__()
        self.patch_size = int(patch_size)
        self.projection = nn.Linear(3 * self.patch_size * self.patch_size, int(hidden_dim))

    def forward(self, pointmap_b3hw: Tensor, *, grid_h: int, grid_w: int) -> Tensor:
        if pointmap_b3hw.ndim != 4 or int(pointmap_b3hw.shape[1]) != 3:
            raise ValueError(
                f"query pointmap must be [B,3,H,W], got {tuple(pointmap_b3hw.shape)}"
            )
        _, _, height, width = (int(v) for v in pointmap_b3hw.shape)
        if height != int(grid_h) * self.patch_size or width != int(grid_w) * self.patch_size:
            raise ValueError(
                f"{height}x{width} query pointmap does not patchify to "
                f"{grid_h}x{grid_w} at patch_size={self.patch_size}"
            )
        patches = F.unfold(
            pointmap_b3hw.to(self.projection.weight.dtype),
            kernel_size=self.patch_size,
            stride=self.patch_size,
        )  # [B, 3*p*p, h*w]
        return self.projection(patches.transpose(1, 2))  # [B, h*w, D]


class TrackCraftMoT(nn.Module):
    """TrackCraft diagonal/row streams as two experts under one joint attention.

    ``dit`` stays owned by the TrackCraft pipeline (LoRA, freezing and
    checkpointing are the host's business); this module holds only the private
    row parameters and drives both towers for one forward.
    """

    def __init__(
        self,
        dit: nn.Module,
        *,
        motion_hidden_dim: int,
        motion_ffn_dim: int,
        row_encoder: str,
        query_patch_size: int,
        tap_layers: Sequence[int] = (7, 14, 22, 29),
        fastwam_init: bool = True,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        if row_encoder not in {"vae", "patchify"}:
            raise ValueError(f"row_encoder must be 'vae' or 'patchify', got {row_encoder!r}")
        self.row_encoder = str(row_encoder)
        self.query_patch_size = int(query_patch_size)
        num_heads = int(dit.blocks[0].self_attn.num_heads)
        head_dim = int(dit.dim) // num_heads
        if num_heads * head_dim != int(dit.dim):
            raise ValueError(f"world dim {dit.dim} is not divisible into {num_heads} heads")
        self.tap_layers = tuple(int(v) for v in tap_layers)
        if len(self.tap_layers) != 4 or tuple(sorted(set(self.tap_layers))) != self.tap_layers:
            raise ValueError(f"expected four ordered unique tap layers, got {tap_layers}")
        if self.tap_layers[-1] >= len(dit.blocks):
            raise ValueError(f"tap layer {self.tap_layers[-1]} outside the {len(dit.blocks)}-block DiT")
        self.gradient_checkpointing = bool(gradient_checkpointing)
        self.num_heads = num_heads
        self.motion = MotionExpert(
            hidden_dim=int(motion_hidden_dim),
            ffn_dim=int(motion_ffn_dim),
            num_layers=len(dit.blocks),
            num_heads=num_heads,
            head_dim=head_dim,
            text_dim=int(dit.text_embedding[0].in_features),
            freq_dim=int(dit.freq_dim),
            eps=float(dit.blocks[0].norm1.eps),
        )
        # Private row tokenizer: same patch geometry and same 2*z_dim input as
        # the world tokenizer, own output width.  Built after the host expanded
        # `dit.patch_embedding` to [RGB | Pj], so `in_channels` is already 2*z.
        patch = dit.patch_embedding
        if self.row_encoder == "vae":
            self.row_patch_embedding = nn.Conv3d(
                patch.in_channels,
                self.motion.hidden_dim,
                kernel_size=patch.kernel_size,
                stride=patch.stride,
            )
            self.row_pointmap_encoder = None
        else:
            self.row_patch_embedding = None
            self.row_pointmap_encoder = PatchifyPointmapEncoder(
                hidden_dim=self.motion.hidden_dim, patch_size=self.query_patch_size
            )
        self.init_report: dict[str, object] = {"method": "random"}
        if fastwam_init:
            self.init_report = self.load_fastwam_init(dit)

    # -- initialization ----------------------------------------------------

    def load_fastwam_init(self, dit: nn.Module) -> dict[str, object]:
        source = _base_layer_state_dict(dit)
        target = self.motion.state_dict()
        missing = sorted(set(target) - set(source))
        if missing:
            raise KeyError(f"world DiT misses row-expert backbone keys: {missing[:10]}")
        copied = resized = 0
        converted: dict[str, Tensor] = {}
        for key in sorted(target):
            value = source[key]
            converted[key] = fastwam_init_tensor(key, value, target[key])
            if tuple(value.shape) == tuple(target[key].shape):
                copied += 1
            else:
                resized += 1
        self.motion.load_state_dict(converted, strict=True)
        if self.row_patch_embedding is not None:
            # The patchify encoder has no pretrained counterpart; only the VAE
            # route inherits the world tokenizer.
            with torch.no_grad():
                self.row_patch_embedding.weight.copy_(
                    fastwam_init_tensor(
                        "patch_embedding.weight",
                        source["patch_embedding.weight"],
                        self.row_patch_embedding.weight,
                    )
                )
                self.row_patch_embedding.bias.copy_(
                    fastwam_init_tensor(
                        "patch_embedding.bias",
                        source["patch_embedding.bias"],
                        self.row_patch_embedding.bias,
                    )
                )
        return {
            "method": "fastwam_semantic_axis_linear_interp_alpha_scale",
            "row_encoder": self.row_encoder,
            "copied": copied,
            "resized": resized,
            "hidden_dim": self.motion.hidden_dim,
            "ffn_dim": self.motion.ffn_dim,
            "attention_dim": self.motion.attention_dim,
            "world_dim": int(dit.dim),
        }

    # -- forward -----------------------------------------------------------

    def _rope(self, dit: nn.Module, frames: int, grid_h: int, grid_w: int, device) -> Tensor:
        """Exactly the per-group RoPE native TrackCraft gives each half."""
        return torch.cat(
            [
                dit.freqs[0][:frames].view(frames, 1, 1, -1).expand(frames, grid_h, grid_w, -1),
                dit.freqs[1][:grid_h].view(1, grid_h, 1, -1).expand(frames, grid_h, grid_w, -1),
                dit.freqs[2][:grid_w].view(1, 1, grid_w, -1).expand(frames, grid_h, grid_w, -1),
            ],
            dim=-1,
        ).reshape(frames * grid_h * grid_w, 1, -1).to(device)

    def _cross_attention(self, block: nn.Module, attn, x: Tensor, context: Tensor) -> Tensor:
        q = block.cross_attn.norm_q(block.cross_attn.q(x))
        k = block.cross_attn.norm_k(block.cross_attn.k(context))
        v = block.cross_attn.v(context)
        return block.cross_attn.o(attn(q, k, v))

    def _layer(
        self,
        world_block: nn.Module,
        row_block: nn.Module,
        world_tokens: Tensor,
        row_tokens: Tensor,
        world_context: Tensor,
        row_context: Tensor,
        world_modulation: Tensor,
        row_modulation: Tensor,
        freqs: Tensor,
    ) -> tuple[Tensor, Tensor]:
        attn = world_block.self_attn.attn
        w_shift_msa, w_scale_msa, w_gate_msa, w_shift_mlp, w_scale_mlp, w_gate_mlp = (
            world_block.modulation.to(dtype=world_modulation.dtype, device=world_modulation.device)
            + world_modulation
        ).chunk(6, dim=1)
        r_shift_msa, r_scale_msa, r_gate_msa, r_shift_mlp, r_scale_mlp, r_gate_mlp = (
            row_block.modulation.to(dtype=row_modulation.dtype, device=row_modulation.device)
            + row_modulation
        ).chunk(6, dim=1)

        world_in = modulate(world_block.norm1(world_tokens), w_shift_msa, w_scale_msa)
        row_in = modulate(row_block.norm1(row_tokens), r_shift_msa, r_scale_msa)

        wq = rope_apply(world_block.self_attn.norm_q(world_block.self_attn.q(world_in)), freqs, self.num_heads)
        wk = rope_apply(world_block.self_attn.norm_k(world_block.self_attn.k(world_in)), freqs, self.num_heads)
        wv = world_block.self_attn.v(world_in)
        rq = rope_apply(row_block.self_attn.norm_q(row_block.self_attn.q(row_in)), freqs, self.num_heads)
        rk = rope_apply(row_block.self_attn.norm_k(row_block.self_attn.k(row_in)), freqs, self.num_heads)
        rv = row_block.self_attn.v(row_in)

        # One softmax over [diagonal | row] -- the same sequence native
        # TrackCraft attends over, only with per-group projections.
        length = int(world_tokens.shape[1])
        attended = attn(
            torch.cat([wq, rq], dim=1), torch.cat([wk, rk], dim=1), torch.cat([wv, rv], dim=1)
        )
        world_attended, row_attended = attended[:, :length], attended[:, length:]

        world_tokens = world_tokens + w_gate_msa * world_block.self_attn.o(world_attended)
        row_tokens = row_tokens + r_gate_msa * row_block.self_attn.o(row_attended)

        world_tokens = world_tokens + world_block.cross_attn(world_block.norm3(world_tokens), world_context)
        row_tokens = row_tokens + self._cross_attention(
            row_block, attn, row_block.norm3(row_tokens), row_context
        )

        world_tokens = world_tokens + w_gate_mlp * world_block.ffn(
            modulate(world_block.norm2(world_tokens), w_shift_mlp, w_scale_mlp)
        )
        row_tokens = row_tokens + r_gate_mlp * row_block.ffn(
            modulate(row_block.norm2(row_tokens), r_shift_mlp, r_scale_mlp)
        )
        return world_tokens, row_tokens

    def forward(
        self,
        dit: nn.Module,
        rgb_latents: Tensor,
        pj_latents: Tensor,
        context: Tensor,
        timestep: Tensor,
        query_pointmap: Tensor | None = None,
    ) -> tuple[tuple[Tensor, ...], tuple[int, int, int]]:
        """Return four row taps ``[B,T,h*w,D_motion]`` and the ``(T,h,w)`` grid.

        ``query_pointmap`` is the pixel-resolution ``[B,3,H,W]`` query anchor and
        is required by, and only by, ``row_encoder="patchify"``.
        """
        if rgb_latents.shape != pj_latents.shape:
            raise ValueError(
                f"RGB/Pj latent shape mismatch: {tuple(rgb_latents.shape)} vs {tuple(pj_latents.shape)}"
            )
        frames = int(rgb_latents.shape[2])
        # Only the diagonal enters the world tower now; the repeated query group
        # is the action expert's input.
        # The research Wan helper returned (tokens, grid), whereas public
        # DiffSynth returns the unflattened tensor. Use the shared Conv3d
        # explicitly so this module does not depend on either helper API.
        embedded = dit.patch_embedding(torch.cat([rgb_latents, pj_latents], dim=1))
        grid_f, grid_h, grid_w = embedded.shape[2:]
        world_tokens = embedded.flatten(2).transpose(1, 2).contiguous()
        if int(grid_f) != frames:
            raise RuntimeError(
                f"TrackCraft requires one latent time per RGB frame, got {grid_f} for {frames}"
            )
        if self.row_encoder == "vae":
            if query_pointmap is not None:
                raise ValueError("row_encoder='vae' does not take a pixel query pointmap")
            row = torch.cat(
                [
                    rgb_latents[:, :, 0:1].expand(-1, -1, frames, -1, -1),
                    pj_latents[:, :, 0:1].expand(-1, -1, frames, -1, -1),
                ],
                dim=1,
            )
            row_tokens = self.row_patch_embedding(row).flatten(2).transpose(1, 2).contiguous()
        else:
            if query_pointmap is None:
                raise ValueError("row_encoder='patchify' requires a pixel query pointmap")
            # One encode, then the same query tokens repeated per target time.
            # The action expert separates the groups by its temporal RoPE, so no
            # extra target-time embedding is introduced.
            query_tokens = self.row_pointmap_encoder(
                query_pointmap, grid_h=int(grid_h), grid_w=int(grid_w)
            )
            row_tokens = (
                query_tokens.unsqueeze(1)
                .expand(-1, frames, -1, -1)
                .reshape(int(query_tokens.shape[0]), frames * int(grid_h) * int(grid_w), -1)
                .to(dtype=world_tokens.dtype)
                .contiguous()
            )
        freqs = self._rope(dit, frames, int(grid_h), int(grid_w), world_tokens.device)

        world_time = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep))
        world_modulation = dit.time_projection(world_time).unflatten(1, (6, dit.dim))
        world_context = dit.text_embedding(context)
        row_time = self.motion.time_embedding(
            sinusoidal_embedding_1d(self.motion.freq_dim, timestep)
        )
        row_modulation = self.motion.time_projection(row_time).unflatten(
            1, (6, self.motion.hidden_dim)
        )
        row_context = self.motion.text_embedding(context)

        taps: list[Tensor] = []
        wanted = set(self.tap_layers)
        for index, (world_block, row_block) in enumerate(zip(dit.blocks, self.motion.blocks)):
            arguments = (
                world_block, row_block, world_tokens, row_tokens,
                world_context, row_context, world_modulation, row_modulation, freqs,
            )
            if self.gradient_checkpointing and self.training:
                world_tokens, row_tokens = torch.utils.checkpoint.checkpoint(
                    self._layer, *arguments, use_reentrant=False
                )
            else:
                world_tokens, row_tokens = self._layer(*arguments)
            if index in wanted:
                taps.append(
                    row_tokens.reshape(
                        int(row_tokens.shape[0]), frames, int(grid_h) * int(grid_w), -1
                    )
                )
            if index == self.tap_layers[-1]:
                # Omega-DPT is the only readout, so no block past the deepest tap
                # can reach the loss.  With the registered (7,14,22,29) taps on a
                # 30-block DiT this is the last iteration anyway and nothing
                # changes; it only stops a shallower tap choice from paying for
                # blocks whose entire output is discarded.
                break
        return tuple(taps), (frames, int(grid_h), int(grid_w))


__all__ = [
    "MotionAttentionProjection",
    "PatchifyPointmapEncoder",
    "MotionBlock",
    "MotionExpert",
    "TrackCraftMoT",
    "fastwam_init_tensor",
    "semantic_resize_tensor",
]
