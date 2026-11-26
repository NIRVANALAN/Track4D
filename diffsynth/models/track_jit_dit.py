"""From-scratch JiT / MM-JiT for 3D-track diffusion, conditioned on FROZEN VDM features.

NEW, self-contained, BACKWARD-COMPATIBLE: this module only *imports* reusable blocks from
``wan_video_dit`` (DiTBlock, Head, freqs/time helpers). Nothing in the existing pipeline imports
``track_jit_dit``, so default behavior of every current run is unchanged.

Design (dev1.7 §AB.9 + VidFM3D + modality-forcing):
  - The pretrained Wan VDM is used ONLY as a frozen FEATURE extractor (DIFT, t~0.75) — we do NOT
    ask it to output 3D tracks (that direction was judged wrong).
  - This from-scratch SMALL DiT (the "-B" config) diffuses the 3D-track pixel-token target and
    consumes the VDM features through the SAME cross-attention slot Wan uses for text:
    ``DiTBlock.forward(x, context, t_mod, freqs)`` with ``context`` = projected VDM features.
  - Pure flow-matching diffusion loss on the 3D track target (same pixel-space target as the
    current pixel-token path). JiT block ops on (SwiGLU FFN + RMSNorm + QK-norm self-attn).
"""
from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange

from .wan_video_dit import (
    DiTBlock,
    Head,
    RMSNorm,
    SelfAttention,
    SwiGLU,
    precompute_freqs_cis_3d,
    sinusoidal_embedding_1d,
)


class _VDMPreambleBlock(nn.Module):
    """Plain self-attn + SwiGLU block (NO adaLN/timestep) that refines the VDM condition tokens before
    they enter the joint stream — mirrors MM-JiT's txt_preamble (PlainTextTransformerBlock): the
    condition attends to itself first, then joins the (noised) track tokens."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6):
        super().__init__()
        self.norm1 = RMSNorm(dim, eps=eps)
        self.attn = SelfAttention(dim, num_heads, eps=eps)
        self.norm2 = RMSNorm(dim, eps=eps)
        self.ffn = SwiGLU(dim, ffn_dim)

    def forward(self, x, freqs):
        x = x + self.attn(self.norm1(x), freqs)
        x = x + self.ffn(self.norm2(x))
        return x


class TrackJiT(nn.Module):
    """Small from-scratch DiT that diffuses 3D-track tokens, cross-attending FROZEN VDM features.

    Args:
        in_dim: channels of the (patchified) track target — e.g. 3 for a per-frame xyz residual,
            or ``temporal_compression * patch^2 * 3`` if you feed an already-token-packed target.
        vdm_feature_dim: channel dim of the frozen VDM features fed as cross-attn context
            (Wan2.1-1.3B hidden dim = 1536).
        dim/ffn_dim/num_heads/num_layers: the "-B" small config (defaults ~ a small base model).
        patch_size: (t, h, w) Conv3d patchify, mirrors Wan's patch grid.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int | None = None,
        vdm_feature_dim: int = 1536,
        dim: int = 768,
        ffn_dim: int = 3072,
        num_heads: int = 12,
        num_layers: int = 12,
        patch_size: tuple[int, int, int] = (1, 2, 2),
        freq_dim: int = 256,
        eps: float = 1e-6,
        conditioning: str = "joint",
        vdm_preamble_depth: int = 2,
    ):
        super().__init__()
        out_dim = in_dim if out_dim is None else out_dim
        self.dim = dim
        self.out_dim = out_dim
        self.patch_size = tuple(patch_size)
        self.freq_dim = freq_dim
        self.conditioning = str(conditioning).lower()
        if self.conditioning not in ("joint", "cross"):
            raise ValueError(f"conditioning must be 'joint' or 'cross', got {conditioning!r}")

        # 3D RoPE requires the per-head split (t,h,w) to sum to head_dim//2 exactly, which holds only
        # when floor(head_dim/3) is even (OK for head_dim 48/96/128, NOT 64). Fail fast otherwise.
        head_dim = dim // num_heads
        _split = (head_dim - 2 * (head_dim // 3)) // 2 + 2 * ((head_dim // 3) // 2)
        if _split != head_dim // 2:
            raise ValueError(
                f"head_dim={head_dim} (dim={dim}/num_heads={num_heads}) does not split cleanly for 3D RoPE "
                f"({_split} != {head_dim // 2}); pick num_heads so head_dim is e.g. 48/96/128."
            )

        self.in_dim = int(in_dim)
        self.vdm_feature_dim = int(vdm_feature_dim)
        self.patch_embedding = nn.Conv3d(in_dim, dim, kernel_size=self.patch_size, stride=self.patch_size)
        # VDM feature -> model dim (mirrors Wan's text_embedding / MM-JiT's txt_embedder role).
        self.vdm_proj = nn.Sequential(
            nn.Linear(vdm_feature_dim, dim), nn.GELU(approximate="tanh"), nn.Linear(dim, dim)
        )
        # MM-JiT txt_preamble: refine the condition tokens with a few self-attn blocks BEFORE the joint
        # stream (the condition attends to itself first). vdm_preamble_depth=0 disables it.
        self.vdm_preamble = nn.ModuleList(
            [_VDMPreambleBlock(dim, num_heads, ffn_dim, eps) for _ in range(int(vdm_preamble_depth))]
        )
        self.time_embedding = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.time_projection = nn.Sequential(nn.SiLU(), nn.Linear(dim, dim * 6))
        # JiT blocks (SwiGLU + RMSNorm + QK-norm self-attn). 'joint': VDM tokens are CONCATENATED with the
        # track tokens and the blocks run SELF-attention over the full sequence (MM-JiT / FLUX style, shared
        # spatial+temporal RoPE) -> no cross-attn submodule. 'cross': legacy cross-attn (VDM as K/V).
        _has_cross = self.conditioning == "cross"
        self.blocks = nn.ModuleList([
            DiTBlock(False, dim, num_heads, ffn_dim, eps, has_cross_attn=_has_cross, swiglu_ffn=True, use_rmsnorm=True)
            for _ in range(num_layers)
        ])
        self.head = Head(dim, out_dim, self.patch_size, eps)
        self.freqs = precompute_freqs_cis_3d(dim // num_heads)
        self.initialize_weights()

    def initialize_weights(self):
        """Mirror JiT's initialize_weights (geo4d_360/JiT/model_jit.py): xavier Linear + bias 0, conv
        patch-embed as linear, timestep MLP normal(0.02), and ZERO the adaLN (per-block modulation +
        shared time_projection) and the output head so blocks start as identity and x0-pred starts at 0.
        RMSNorm/QK-norm keep weight=1 (not Linear, untouched by _basic_init)."""
        def _basic_init(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        self.apply(_basic_init)
        # patch embed (Conv3d) initialized like a linear
        w = self.patch_embedding.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.constant_(self.patch_embedding.bias, 0)
        # timestep MLP: normal(std=0.02)
        nn.init.normal_(self.time_embedding[0].weight, std=0.02)
        nn.init.normal_(self.time_embedding[2].weight, std=0.02)
        # zero adaLN: per-block modulation + shared time_projection -> identity blocks at init
        nn.init.zeros_(self.time_projection[-1].weight)
        nn.init.zeros_(self.time_projection[-1].bias)
        for blk in self.blocks:
            nn.init.zeros_(blk.modulation)
        # zero output head: final linear + its adaLN modulation
        nn.init.zeros_(self.head.head.weight)
        nn.init.zeros_(self.head.head.bias)
        nn.init.zeros_(self.head.modulation)

    def forward(
        self,
        x: torch.Tensor,            # (B, in_dim, F, H, W) noised track target
        timestep: torch.Tensor,     # (B,) flow-matching timestep
        vdm_features: torch.Tensor, # (B, S, vdm_feature_dim) frozen VDM features (cross-attn context)
        use_gradient_checkpointing: bool = False,
    ) -> torch.Tensor:
        t = self.time_embedding(sinusoidal_embedding_1d(self.freq_dim, timestep).to(x.dtype))
        t_mod = self.time_projection(t).unflatten(1, (6, self.dim))  # (B, 6, dim)
        cond = self.vdm_proj(vdm_features)                            # (B, S_vdm, dim)

        x = self.patch_embedding(x)
        b, c, f, h, w = x.shape
        track = rearrange(x, "b c f h w -> b (f h w) c")             # (B, S_track, dim)
        s_track = track.shape[1]

        track_freqs = torch.cat([
            self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(f * h * w, 1, -1).to(track.device)        # (S_track, 1, -1)

        # MM-JiT txt_preamble: refine the VDM condition tokens (self-attn over their own grid, which is
        # aligned with the track grid) before they meet the track stream.
        for blk in self.vdm_preamble:
            cond = blk(cond, track_freqs[: cond.shape[1]])

        if self.conditioning == "joint":
            # MM-JiT / FLUX: CONCATENATE VDM tokens + track tokens, run SELF-attention over the joint
            # sequence (no cross-attn). VDM tokens share the SAME spatial/temporal 3D RoPE as the track
            # (the two grids are aligned), and carry NO timestep modulation (clean conditioning); only the
            # noised track tokens get the timestep adaLN. Read out the track tokens after the stack.
            s_vdm = cond.shape[1]
            if s_vdm != s_track:
                raise ValueError(
                    f"joint TrackJiT requires VDM tokens ({s_vdm}) to equal track tokens ({s_track}) for "
                    "shared RoPE; set conditioning='cross' or align the grids."
                )
            freqs = torch.cat([track_freqs, track_freqs], dim=0)     # shared grid for both streams
            seq = torch.cat([cond, track], dim=1)                    # (B, S_vdm+S_track, dim)
            joint_mod = t_mod.new_zeros(b, s_vdm + s_track, 6, self.dim)
            joint_mod[:, s_vdm:] = t_mod.unsqueeze(1)                # track stream: timestep adaLN; VDM: 0
            for block in self.blocks:
                if self.training and use_gradient_checkpointing:
                    seq = torch.utils.checkpoint.checkpoint(
                        lambda *inp: block(*inp), seq, None, joint_mod, freqs, use_reentrant=False
                    )
                else:
                    seq = block(seq, None, joint_mod, freqs)
            out = seq[:, s_vdm:]                                     # readout track tokens
        else:  # legacy cross-attn (VDM as K/V context)
            out = track
            for block in self.blocks:
                if self.training and use_gradient_checkpointing:
                    out = torch.utils.checkpoint.checkpoint(
                        lambda *inp: block(*inp), out, cond, t_mod, track_freqs, use_reentrant=False
                    )
                else:
                    out = block(out, cond, t_mod, track_freqs)

        out = self.head(out, t)
        out = rearrange(
            out, "b (f h w) (pt ph pw c) -> b c (f pt) (h ph) (w pw)",
            f=f, h=h, w=w, pt=self.patch_size[0], ph=self.patch_size[1], pw=self.patch_size[2],
        )
        return out


# "-B" small config (a base-size from-scratch model). head_dim=768/8=96 (valid 3D-RoPE split).
TRACK_JIT_B_CONFIG = dict(dim=768, ffn_dim=3072, num_heads=8, num_layers=12, patch_size=(1, 2, 2))
