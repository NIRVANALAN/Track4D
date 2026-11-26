"""TrackCrossJiT — single-stream JiT for 3D-track diffusion with CROSS-ATTENTION to VDM features.

Sibling of `TrackMMJiT` (track_mmjit.py), built for an A/B comparison. Same framework (JiT track
backbone, shared 3D RoPE, timestep adaLN, the same decode heads + local RGB/VDM condition), but the VDM
condition is injected by a **cross-attention** per block instead of MM-JiT's dual-stream joint attention.

Rationale (user): the VDM only *adds information* and is already SPATIALLY ALIGNED to the track grid
(`_align_vdm_to_track`), so a single per-block cross-attention (track queries attend to the aligned VDM
keys/values, shared 3D RoPE) may suffice — lighter than dual-stream joint attention (the VDM has no
separate self-update stream; it is a fixed KV source, computed once, optionally preamble-refined).

The interface matches TrackMMJiT exactly: `forward(x, timestep, vdm_features, *, local_rgb=None,
use_gradient_checkpointing=False)`; select with `--track_jit_arch xjit`.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange

from .wan_video_dit import (
    AttentionModule, RMSNorm, SwiGLU, precompute_freqs_cis_3d, rope_apply, sinusoidal_embedding_1d,
)
# Reuse MM-JiT's building blocks/heads verbatim (no duplication; track_mmjit.py is left untouched).
from .track_mmjit import _PreambleBlock, _NoiseRefinerBlock, _UpsampleDecodeHead, _DPTDecodeHead


class _CrossStreamBlock(nn.Module):
    """JiT block: track self-attn (timestep adaLN) -> cross-attn into the aligned VDM -> SwiGLU MLP.

    All three residual paths are gated by the timestep adaLN (7 chunks: self shift/scale/gate, cross gate,
    mlp shift/scale/gate); zero-init adaLN -> identity at start (DiT adaLN-zero). The cross-attn keys come
    from the VDM; because the VDM is aligned to the track grid, q (track) and k (VDM) share the same 3D
    RoPE -> position-aware injection."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6, attn_scope: str = "global"):
        super().__init__()
        self.num_heads = num_heads
        self.attn_scope = attn_scope          # "global" (full f*hw) | "spatial" (within-frame hw) | "temporal" (across-frame f)
        # self-attn (track)
        self.norm1 = RMSNorm(dim, eps=eps)
        self.self_qkv = nn.Linear(dim, dim * 3)
        self.q_norm = RMSNorm(dim, eps=eps)
        self.k_norm = RMSNorm(dim, eps=eps)
        self.self_proj = nn.Linear(dim, dim)
        # cross-attn (track q -> VDM k/v)
        self.norm_cross = RMSNorm(dim, eps=eps)
        self.cross_q = nn.Linear(dim, dim)
        self.cross_kv = nn.Linear(dim, dim * 2)
        self.cq_norm = RMSNorm(dim, eps=eps)
        self.ck_norm = RMSNorm(dim, eps=eps)
        self.cross_proj = nn.Linear(dim, dim)
        # mlp
        self.norm2 = RMSNorm(dim, eps=eps)
        self.mlp = SwiGLU(dim, ffn_dim)
        self.attn = AttentionModule(num_heads)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 7 * dim))

    def _group(self, t, B, f, hw):            # (B, f*hw, D) -> attention groups for this block's scope
        D = t.shape[-1]
        if self.attn_scope == "spatial":
            return t.view(B, f, hw, D).reshape(B * f, hw, D)
        if self.attn_scope == "temporal":
            return t.view(B, f, hw, D).permute(0, 2, 1, 3).reshape(B * hw, f, D)
        return t
    def _ungroup(self, o, B, f, hw):
        D = o.shape[-1]
        if self.attn_scope == "spatial":
            return o.reshape(B, f * hw, D)
        if self.attn_scope == "temporal":
            return o.reshape(B, hw, f, D).permute(0, 2, 1, 3).reshape(B, f * hw, D)
        return o

    def forward(self, img, vdm, vec, freqs, f, hw):
        # freqs is chosen by the caller to match attn_scope: full (f*hw) for global, hw for spatial, f for
        # temporal. global == full joint attention (backward-compatible); spatial/temporal are the cheap
        # factorized scopes (the model alternates spatial<->temporal blocks for ~the vggt-omega AA pattern).
        s1, sc1, g1, gc, s2, sc2, g2 = self.adaLN(vec).chunk(7, dim=-1)  # (B, dim) each
        B = img.shape[0]
        # self-attn
        h = self._group(self.norm1(img) * (1 + sc1[:, None]) + s1[:, None], B, f, hw)
        q, k, v = self.self_qkv(h).chunk(3, dim=-1)
        q = rope_apply(self.q_norm(q), freqs, self.num_heads)
        k = rope_apply(self.k_norm(k), freqs, self.num_heads)
        img = img + g1[:, None] * self.self_proj(self._ungroup(self.attn(q, k, v), B, f, hw))
        # cross-attn into the aligned VDM (same scope grouping; shared RoPE on q and k)
        qc = self._group(self.cross_q(self.norm_cross(img)), B, f, hw)
        qc = rope_apply(self.cq_norm(qc), freqs, self.num_heads)
        kc, vc = self.cross_kv(vdm).chunk(2, dim=-1)
        kc = rope_apply(self.ck_norm(self._group(kc, B, f, hw)), freqs, self.num_heads)
        img = img + gc[:, None] * self.cross_proj(self._ungroup(self.attn(qc, kc, self._group(vc, B, f, hw)), B, f, hw))
        # mlp
        img = img + g2[:, None] * self.mlp(self.norm2(img) * (1 + sc2[:, None]) + s2[:, None])
        return img


class TrackCrossJiT(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int | None = None,
        vdm_feature_dim: int = 3072,
        dim: int = 768,
        ffn_dim: int = 3072,
        num_heads: int = 8,
        num_layers: int = 12,
        patch_size: tuple[int, int, int] = (1, 1, 1),
        txt_preamble_depth: int = 2,
        noise_refiner_depth: int = 0,
        freq_dim: int = 256,
        eps: float = 1e-6,
        decode_head: str = "linear",
        decode_head_time_condition: bool = True,
        use_local_rgb_vdm_condition: bool = False,
        attn_factorized: bool = False,
    ):
        super().__init__()
        out_dim = in_dim if out_dim is None else out_dim
        self.attn_factorized = bool(attn_factorized)
        self.dim = dim
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.vdm_feature_dim = int(vdm_feature_dim)
        self.patch_size = tuple(patch_size)
        self.freq_dim = freq_dim
        self.use_local_rgb_vdm_condition = bool(use_local_rgb_vdm_condition)

        head_dim = dim // num_heads
        _split = (head_dim - 2 * (head_dim // 3)) // 2 + 2 * ((head_dim // 3) // 2)
        if _split != head_dim // 2:
            raise ValueError(f"head_dim={head_dim} does not split for 3D RoPE; pick num_heads so head_dim is 48/96/128.")

        self.track_embedder = nn.Conv3d(in_dim, dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.vdm_embedder = nn.Linear(vdm_feature_dim, dim)
        if self.use_local_rgb_vdm_condition:
            self.rgb_local_embedder = nn.Conv3d(in_dim, dim, kernel_size=self.patch_size, stride=self.patch_size)
            self.vdm_local_embedder = nn.Linear(vdm_feature_dim, dim)
            self.local_condition_norm = RMSNorm(dim, eps=eps)
        self.t_embedder = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        # VDM preamble (fixed KV source self-attends once before the cross blocks); noise_refiner on track.
        self.txt_preamble = nn.ModuleList([_PreambleBlock(dim, num_heads, ffn_dim, eps) for _ in range(int(txt_preamble_depth))])
        self.noise_refiner = nn.ModuleList([_NoiseRefinerBlock(dim, num_heads, ffn_dim, eps) for _ in range(int(noise_refiner_depth))])
        # factorized = alternate cheap spatial (within-frame) and temporal (across-frame) attention blocks
        # (vggt-omega-style alternating attention); else every block does full joint attention (default).
        scopes = (["spatial" if i % 2 == 0 else "temporal" for i in range(num_layers)]
                  if self.attn_factorized else ["global"] * num_layers)
        self.cross_blocks = nn.ModuleList([_CrossStreamBlock(dim, num_heads, ffn_dim, eps, attn_scope=s) for s in scopes])
        self.decode_head = str(decode_head)
        if self.decode_head == "upsample":
            if self.patch_size[1] != self.patch_size[2]:
                raise ValueError(f"upsample decode needs a square spatial patch, got {self.patch_size}")
            self.upsample_head = _UpsampleDecodeHead(dim, out_dim, int(self.patch_size[1]), eps)
        elif self.decode_head == "dpt":
            if self.patch_size[1] != self.patch_size[2]:
                raise ValueError(f"dpt decode needs a square spatial patch, got {self.patch_size}")
            self.dpt_tap_idx = [num_layers // 4 - 1, num_layers // 2 - 1, 3 * num_layers // 4 - 1, num_layers - 1]
            self.dpt_head = _DPTDecodeHead(
                dim, out_dim, int(self.patch_size[1]),
                time_dim=(dim if bool(decode_head_time_condition) else None),
            )
        else:
            self.final_norm = RMSNorm(dim, eps=eps)
            self.final_linear = nn.Linear(dim, out_dim * int(self.patch_size[0] * self.patch_size[1] * self.patch_size[2]))
        self.freqs = precompute_freqs_cis_3d(dim // num_heads)
        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        self.apply(_basic_init)
        w = self.track_embedder.weight.data
        nn.init.xavier_uniform_(w.view(w.shape[0], -1))
        nn.init.constant_(self.track_embedder.bias, 0)
        if self.use_local_rgb_vdm_condition:
            w = self.rgb_local_embedder.weight.data
            nn.init.xavier_uniform_(w.view(w.shape[0], -1))
            nn.init.constant_(self.rgb_local_embedder.bias, 0)
        nn.init.normal_(self.t_embedder[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder[2].weight, std=0.02)
        for blk in self.cross_blocks:                       # adaLN-zero -> identity start
            nn.init.zeros_(blk.adaLN[-1].weight)
            nn.init.constant_(blk.adaLN[-1].bias, 0)
        for blk in self.noise_refiner:
            nn.init.zeros_(blk.adaLN[-1].weight)
            nn.init.constant_(blk.adaLN[-1].bias, 0)
        if self.decode_head == "upsample":
            nn.init.zeros_(self.upsample_head.final.weight)
            nn.init.constant_(self.upsample_head.final.bias, 0)
        elif self.decode_head == "dpt":
            nn.init.normal_(self.dpt_head.proj.weight, std=0.02)
            nn.init.constant_(self.dpt_head.proj.bias, 0)
        else:
            nn.init.zeros_(self.final_linear.weight)
            nn.init.constant_(self.final_linear.bias, 0)

    def _local_condition_tokens(self, local_rgb, vdm_features, f: int, h: int, w: int):
        if not self.use_local_rgb_vdm_condition:
            return None
        if local_rgb is None:
            raise ValueError("TrackCrossJiT local RGB+VDM conditioning is enabled but local_rgb was not provided.")
        rgb = self.rgb_local_embedder(local_rgb)
        if tuple(rgb.shape[2:]) != (int(f), int(h), int(w)):
            raise ValueError(
                f"local_rgb patch grid {tuple(rgb.shape[2:])} != track grid {(int(f), int(h), int(w))}; "
                "ensure RGB is tokenized with the same temporal/spatial patch config as the noised track."
            )
        rgb = rearrange(rgb, "b c f h w -> b (f h w) c")
        if int(vdm_features.shape[1]) != int(rgb.shape[1]):
            raise ValueError(
                f"local VDM tokens ({vdm_features.shape[1]}) must match local RGB/track tokens ({rgb.shape[1]})."
            )
        return self.local_condition_norm(rgb + self.vdm_local_embedder(vdm_features))

    def forward(self, x, timestep, vdm_features, *, local_rgb=None, use_gradient_checkpointing: bool = False):
        vec = self.t_embedder(sinusoidal_embedding_1d(self.freq_dim, timestep).to(x.dtype))  # (B, dim)
        vdm = self.vdm_embedder(vdm_features)                                                 # (B, S_vdm, dim) KV

        x = self.track_embedder(x)
        b, c, f, h, w = x.shape
        img = rearrange(x, "b c f h w -> b (f h w) c")
        local = self._local_condition_tokens(local_rgb, vdm_features, f, h, w)
        if local is not None:
            img = img + local
        freqs = torch.cat([
            self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(f * h * w, 1, -1).to(img.device)
        if self.attn_factorized:
            # axis-split RoPE: spatial freqs over the (h,w) grid with t held at index 0 (constant -> cancels
            # in attention); temporal freqs over f with (h,w) held at 0. Same thirds/order as the full freqs.
            freqs_sp = torch.cat([
                self.freqs[0][0:1].view(1, 1, 1, -1).expand(1, h, w, -1),
                self.freqs[1][:h].view(1, h, 1, -1).expand(1, h, w, -1),
                self.freqs[2][:w].view(1, 1, w, -1).expand(1, h, w, -1),
            ], dim=-1).reshape(h * w, 1, -1).to(img.device)
            freqs_t = torch.cat([
                self.freqs[0][:f].view(f, 1, 1, -1).expand(f, 1, 1, -1),
                self.freqs[1][0:1].view(1, 1, 1, -1).expand(f, 1, 1, -1),
                self.freqs[2][0:1].view(1, 1, 1, -1).expand(f, 1, 1, -1),
            ], dim=-1).reshape(f, 1, -1).to(img.device)

        if vdm.shape[1] != img.shape[1]:
            raise ValueError(f"TrackCrossJiT shares RoPE across q(track)/k(VDM); VDM tokens ({vdm.shape[1]}) must "
                             f"equal track tokens ({img.shape[1]}). Align the grids (the loss slices the cache).")

        for blk in self.txt_preamble:
            vdm = blk(vdm, freqs)
        for blk in self.noise_refiner:
            img = blk(img, vec, freqs)
        _dpt = self.decode_head == "dpt"
        _taps = [] if _dpt else None
        hw = h * w
        _freqs = {"global": freqs, "spatial": freqs_sp, "temporal": freqs_t} if self.attn_factorized else {"global": freqs}
        for _i, blk in enumerate(self.cross_blocks):
            fr = _freqs[blk.attn_scope]                            # spatial->(h,w) rope, temporal->t rope, global->full
            if self.training and use_gradient_checkpointing:
                img = torch.utils.checkpoint.checkpoint(blk, img, vdm, vec, fr, f, hw, use_reentrant=False)  # pass blk directly (lambda would late-bind the loop var -> scope mismatch on recompute)
            else:
                img = blk(img, vdm, vec, fr, f, hw)
            if _dpt and _i in self.dpt_tap_idx:
                _taps.append(img)

        if _dpt:
            return self.dpt_head(_taps, f, h, w, t_emb=vec)
        if self.decode_head == "upsample":
            return self.upsample_head(img, f, h, w)
        out = self.final_linear(self.final_norm(img))
        out = rearrange(
            out, "b (f h w) (pt ph pw c) -> b c (f pt) (h ph) (w pw)",
            f=f, h=h, w=w, pt=self.patch_size[0], ph=self.patch_size[1], pw=self.patch_size[2],
        )
        return out


# "-B" config (matches TrackMMJiT-B): head_dim = 768/8 = 96 (valid 3D-RoPE split).
TRACK_XJIT_B_CONFIG = dict(dim=768, ffn_dim=3072, num_heads=8, num_layers=12, patch_size=(1, 1, 1), txt_preamble_depth=2)
