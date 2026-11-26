"""TrackQueryJiT (`qjit`) — QUERY-BASED SPARSE-POINT JiT diffusion for 3D tracks.

Motivation: the dense pixel-token archs (`xjit`/`mmjit`) decode each 16x16 token back to a 32x32 pixel
patch via one `nn.Linear` (track_xjit.py:163 + unpatchify) -> independent per-patch prediction with no
inter-patch overlap = the patch-seam CHECKERBOARD seen in the track sample mp4s. DPT/upsample heads
smooth it but DPT is unstable in diffusion.

This arch removes patches entirely (d4rt / track3r_feedforward style): predict M SPARSE query points,
each with a per-query `nn.Linear` head -> no patches, no seams. Each query (a pixel (u,v) on the query
frame) predicts that point's FULL trajectory across all T frames (K-space signed-log-ratio residual).

Pipeline (matches the user's spec: noisy offsets -> Fourier embed -> JiT -> xjit factorized attention
with VDM condition -> per-query linear decode; same diffusion loss):
  token[m,t] = ValueEmbed(noised_offset[m,t])        # the diffusion input x_t (3D), Fourier or Linear
             + PosEmbed(Fourier(u_m,v_m))            # d4rt continuous position (broadcast over t)
             + FrameEmbed(t)                          # sinusoidal frame index
             + LocalVDM(grid_sample VDM @ (u,v,t))    # bilinear VDM cue (VDM > raw RGB in our probes)
  blocks: factorized self-attn (spatial over M / temporal over T, t-RoPE) + optional GLOBAL cross-attn into VDM
  head:   nn.Linear(dim, out_dim) per (m,t) -> (B, out_dim, T, M)

Select with `--track_jit_arch qjit`. forward(x, timestep, vdm_features, *, query_uv, ...): x is
(B,C,T,M) noised offsets at the queries; vdm_features is the per-frame-aligned cache (B, T*256, C_vdm)
(the loss aligns it before calling); query_uv is (B,M,2) in [0,1].
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .wan_video_dit import (
    AttentionModule, RMSNorm, SwiGLU, precompute_freqs_cis_3d, rope_apply, sinusoidal_embedding_1d,
)


class _FourierEmbed(nn.Module):
    """d4rt-style Fourier features: x -> [x, sin(2^k pi x), cos(2^k pi x)] then Linear to `dim`.
    `num_bands=0` degrades to a plain Linear(in_dim, dim) (the `linear` value-embed option)."""

    def __init__(self, in_dim: int, dim: int, num_bands: int = 8):
        super().__init__()
        self.in_dim = int(in_dim)
        self.num_bands = int(num_bands)
        if self.num_bands > 0:
            bands = (2.0 ** torch.arange(self.num_bands).float()) * math.pi
            self.register_buffer("bands", bands, persistent=False)
            feat_dim = in_dim * (1 + 2 * self.num_bands)
        else:
            feat_dim = in_dim
        self.proj = nn.Linear(feat_dim, dim)

    def forward(self, x):                       # x: (..., in_dim) -> (..., dim)
        if self.num_bands > 0:
            xb = x.unsqueeze(-1) * self.bands.to(x.dtype)            # (..., in_dim, num_bands)
            feats = torch.cat([x, torch.sin(xb).flatten(-2), torch.cos(xb).flatten(-2)], dim=-1)
        else:
            feats = x
        return self.proj(feats)


class _QueryCrossBlock(nn.Module):
    """JiT block on SPARSE query tokens: factorized self-attn -> GLOBAL cross-attn into VDM -> SwiGLU.

    Token layout is (B, T*M, dim) with frame T outer, query M inner. `attn_scope`:
      - "spatial":  self-attn over the M queries within each frame (no RoPE; position is in the token).
      - "temporal": self-attn over the T frames per query (temporal RoPE).
      - "global":   self-attn over all T*M tokens (no RoPE; fallback / non-factorized).
    Cross-attn, when enabled, is GLOBAL: every query token attends to ALL VDM tokens (q and k live on different
    grids -> no shared RoPE; spatial/temporal alignment is carried by the grid_sample local-VDM cue).
    All paths are gated by the 7-chunk timestep adaLN (zero-init -> identity start)."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_dim: int,
        eps: float = 1e-6,
        attn_scope: str = "spatial",
        use_cross_attn: bool = True,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.attn_scope = attn_scope
        self.use_cross_attn = bool(use_cross_attn)
        self.norm1 = RMSNorm(dim, eps=eps)
        self.self_qkv = nn.Linear(dim, dim * 3)
        self.q_norm = RMSNorm(dim, eps=eps)
        self.k_norm = RMSNorm(dim, eps=eps)
        self.self_proj = nn.Linear(dim, dim)
        if self.use_cross_attn:
            self.norm_cross = RMSNorm(dim, eps=eps)
            self.cross_q = nn.Linear(dim, dim)
            self.cross_kv = nn.Linear(dim, dim * 2)
            self.cq_norm = RMSNorm(dim, eps=eps)
            self.ck_norm = RMSNorm(dim, eps=eps)
            self.cross_proj = nn.Linear(dim, dim)
        self.norm2 = RMSNorm(dim, eps=eps)
        self.mlp = SwiGLU(dim, ffn_dim)
        self.attn = AttentionModule(num_heads)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 7 * dim))

    def _group(self, t, B, T, M):
        D = t.shape[-1]
        if self.attn_scope == "spatial":
            return t.view(B, T, M, D).reshape(B * T, M, D)
        if self.attn_scope == "temporal":
            return t.view(B, T, M, D).permute(0, 2, 1, 3).reshape(B * M, T, D)
        return t

    def _ungroup(self, o, B, T, M):
        D = o.shape[-1]
        if self.attn_scope == "spatial":
            return o.reshape(B, T * M, D)
        if self.attn_scope == "temporal":
            return o.reshape(B, M, T, D).permute(0, 2, 1, 3).reshape(B, T * M, D)
        return o

    def forward(self, img, vdm, vec, freqs_t, T, M):
        s1, sc1, g1, gc, s2, sc2, g2 = self.adaLN(vec).chunk(7, dim=-1)
        B = img.shape[0]
        # factorized self-attn
        h = self._group(self.norm1(img) * (1 + sc1[:, None]) + s1[:, None], B, T, M)
        q, k, v = self.self_qkv(h).chunk(3, dim=-1)
        q, k = self.q_norm(q), self.k_norm(k)
        if self.attn_scope == "temporal":                     # only the frame axis gets RoPE
            q = rope_apply(q, freqs_t, self.num_heads)
            k = rope_apply(k, freqs_t, self.num_heads)
        img = img + g1[:, None] * self.self_proj(self._ungroup(self.attn(q, k, v), B, T, M))
        # global cross-attn into VDM (q: all query tokens, k/v: all VDM tokens)
        if self.use_cross_attn:
            if vdm is None:
                raise ValueError("qjit global cross-attn is enabled but vdm memory is None.")
            qc = self.cq_norm(self.cross_q(self.norm_cross(img)))
            kc, vc = self.cross_kv(vdm).chunk(2, dim=-1)
            img = img + gc[:, None] * self.cross_proj(self.attn(qc, self.ck_norm(kc), vc))
        # mlp
        img = img + g2[:, None] * self.mlp(self.norm2(img) * (1 + sc2[:, None]) + s2[:, None])
        return img


class _D4RTCrossBlock(nn.Module):
    """Independent real-query decoder block with an optional virtual-token bottleneck.

    Real queries never attend directly to other real queries. They first cross-attend to the VDM memory, then, if
    virtual tokens are present, exchange information only through the virtual tokens:
      virtual <- real queries, then real queries <- virtual.
    This keeps the Open-d4rt independent-query readout property while preserving the CoTracker/Track3R-style global
    proxy-token path.
    """
    def __init__(self, dim, num_heads, ffn_dim, eps=1e-6, use_bottleneck: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.use_bottleneck = bool(use_bottleneck)
        self.norm_cross = RMSNorm(dim, eps=eps)
        self.cross_q = nn.Linear(dim, dim)
        self.cross_kv = nn.Linear(dim, dim * 2)
        self.cq_norm = RMSNorm(dim, eps=eps)
        self.ck_norm = RMSNorm(dim, eps=eps)
        self.cross_proj = nn.Linear(dim, dim)
        if self.use_bottleneck:
            self.norm_v_from_q = RMSNorm(dim, eps=eps)
            self.norm_q_for_v = RMSNorm(dim, eps=eps)
            self.v_from_q_q = nn.Linear(dim, dim)
            self.v_from_q_kv = nn.Linear(dim, dim * 2)
            self.vq_norm = RMSNorm(dim, eps=eps)
            self.vk_norm = RMSNorm(dim, eps=eps)
            self.v_from_q_proj = nn.Linear(dim, dim)
            self.norm_q_from_v = RMSNorm(dim, eps=eps)
            self.norm_v_for_q = RMSNorm(dim, eps=eps)
            self.q_from_v_q = nn.Linear(dim, dim)
            self.q_from_v_kv = nn.Linear(dim, dim * 2)
            self.qv_q_norm = RMSNorm(dim, eps=eps)
            self.qv_k_norm = RMSNorm(dim, eps=eps)
            self.q_from_v_proj = nn.Linear(dim, dim)
        self.norm2 = RMSNorm(dim, eps=eps)
        self.mlp = SwiGLU(dim, ffn_dim)
        self.attn = AttentionModule(num_heads)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, (8 if self.use_bottleneck else 6) * dim))

    @staticmethod
    def _repeat_frame_rope(freqs_t, tokens_per_frame: int):
        """Repeat temporal RoPE freqs for flattened (frame-major) tokens: [t0_m0..t0_mN, t1_m0..]."""
        n = int(tokens_per_frame)
        if n <= 0:
            raise ValueError(f"d4rt_cross expected a positive token count for temporal RoPE, got {n}.")
        return freqs_t[:, None].expand(-1, n, *freqs_t.shape[1:]).reshape(
            freqs_t.shape[0] * n, *freqs_t.shape[1:]
        )

    def forward(self, img, vdm, vec, freqs_t, T, M):
        if vdm is None:
            raise ValueError("d4rt_cross qjit requires global VDM memory for query->memory cross-attn.")
        if self.use_bottleneck:
            s1, sc1, gc, gv, gqv, s2, sc2, g2 = self.adaLN(vec).chunk(8, dim=-1)
        else:
            s1, sc1, gc, s2, sc2, g2 = self.adaLN(vec).chunk(6, dim=-1)
        B, N, D = img.shape
        if N % int(T) != 0:
            raise ValueError(f"d4rt_cross expected token count divisible by T={T}, got {N}.")
        Mb = N // int(T)
        V = Mb - int(M)
        if V < 0:
            raise ValueError(f"d4rt_cross got real query count M={M} larger than per-frame tokens {Mb}.")
        q_in = self.norm_cross(img) * (1 + sc1[:, None]) + s1[:, None]
        qc = self.cq_norm(self.cross_q(q_in))
        kc, vc = self.cross_kv(vdm).chunk(2, dim=-1)
        img = img + gc[:, None] * self.cross_proj(self.attn(qc, self.ck_norm(kc), vc))
        if self.use_bottleneck:
            if V <= 0:
                raise ValueError("d4rt_cross bottleneck mode requires num_virtual_tracks > 0.")
            tok = img.view(B, int(T), Mb, D)
            real = tok[:, :, :int(M)].reshape(B, int(T) * int(M), D)
            virt = tok[:, :, int(M):].reshape(B, int(T) * V, D)
            freqs_real = self._repeat_frame_rope(freqs_t, int(M))
            freqs_virt = self._repeat_frame_rope(freqs_t, V)
            vq = rope_apply(self.vq_norm(self.v_from_q_q(self.norm_v_from_q(virt))), freqs_virt, self.num_heads)
            rk, rv = self.v_from_q_kv(self.norm_q_for_v(real)).chunk(2, dim=-1)
            rk = rope_apply(self.vk_norm(rk), freqs_real, self.num_heads)
            virt = virt + gv[:, None] * self.v_from_q_proj(self.attn(vq, rk, rv))
            rq = rope_apply(self.qv_q_norm(self.q_from_v_q(self.norm_q_from_v(real))), freqs_real, self.num_heads)
            vk, vv = self.q_from_v_kv(self.norm_v_for_q(virt)).chunk(2, dim=-1)
            vk = rope_apply(self.qv_k_norm(vk), freqs_virt, self.num_heads)
            real = real + gqv[:, None] * self.q_from_v_proj(self.attn(rq, vk, vv))
            img = torch.cat([
                real.view(B, int(T), int(M), D),
                virt.view(B, int(T), V, D),
            ], dim=2).reshape(B, N, D)
        else:
            if V != 0:
                raise ValueError("cross_only qjit requires num_virtual_tracks=0.")
        img = img + g2[:, None] * self.mlp(self.norm2(img) * (1 + sc2[:, None]) + s2[:, None])
        return img


class TrackQueryJiT(nn.Module):
    def __init__(
        self,
        in_dim: int,
        out_dim: int | None = None,
        vdm_feature_dim: int = 3072,
        dim: int = 768,
        ffn_dim: int = 3072,
        num_heads: int = 8,
        num_layers: int = 12,
        freq_dim: int = 256,
        eps: float = 1e-6,
        token_patch: int = 16,
        query_local_vdm: bool = True,
        query_local_rgb_patch: int = 0,
        query_corr_vdm: bool = False,
        query_corr_replace_local: bool = True,
        query_corr_tokens: int = 256,
        query_corr_mode: str = "fullframe",   # "fullframe" (16x16 cosine map) | "windowed" (d4rt 7x7 window-vs-window)
        corr_template_radius: int = 3,        # query-frame template window = (2r+1)^2 (d4rt corr_radius=3 -> 7x7)
        corr_search_radius: int = 3,          # per-frame search window around the query (u,v) = (2r+1)^2
        query_corr_inject: str = "add",       # how the corr cue enters the token: "add" | "concat" (DiffusionSfM-style)
        query_corr_chunk_size: int = 128,     # windowed corr: process queries in chunks to avoid B*M*T*K*C OOM
        query_global_cross_attn: bool = True,
        num_virtual_tracks: int = 64,        # CoTracker proxy/virtual tracks: V learnable global tokens carried
                                             # through factorized space+time attn (global track<->track bottleneck).
        query_decoder_mode: str = "factorized",  # "factorized" qjit | "temporal_only" query-independent, temporal self-attn only | "d4rt_cross" independent queries + virtual bottleneck | "cross_only" exact Open-D4RT cross-attn-only
        value_embed: str = "fourier",
        value_fourier_bands: int = 8,        # match d4rt FourierFeatures (2^k*pi, 8 bands) -> Linear
        pos_fourier_bands: int = 8,
        attn_factorized: bool = True,
        **_ignored,
    ):
        super().__init__()
        self.is_query_model = True                # the loss/sampler branch on this
        out_dim = in_dim if out_dim is None else out_dim
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)
        self.dim = dim
        self.vdm_feature_dim = int(vdm_feature_dim)
        self.freq_dim = freq_dim
        self.token_patch = int(token_patch)       # VDM spatial grid is token_patch x token_patch (16)
        self.query_local_vdm = bool(query_local_vdm)
        self.query_local_rgb_patch = int(query_local_rgb_patch)
        if self.query_local_rgb_patch < 0:
            raise ValueError(f"query_local_rgb_patch must be >= 0, got {self.query_local_rgb_patch}")
        self.query_corr_vdm = bool(query_corr_vdm)
        self.query_corr_replace_local = bool(query_corr_replace_local)
        self.query_corr_tokens = int(query_corr_tokens)
        self.query_corr_mode = str(query_corr_mode)
        if self.query_corr_mode not in ("fullframe", "windowed"):
            raise ValueError(f"query_corr_mode must be fullframe|windowed, got {self.query_corr_mode!r}")
        self.corr_template_radius = int(corr_template_radius)
        self.corr_search_radius = int(corr_search_radius)
        self.query_corr_inject = str(query_corr_inject)
        if self.query_corr_inject not in ("add", "concat"):
            raise ValueError(f"query_corr_inject must be add|concat, got {self.query_corr_inject!r}")
        self.query_corr_chunk_size = int(query_corr_chunk_size)
        # corr embed input dim: fullframe = 16x16 cosine map; windowed = (search window) x (template window) 4D volume
        self._corr_tpl_n = (2 * self.corr_template_radius + 1) ** 2
        self._corr_search_n = (2 * self.corr_search_radius + 1) ** 2
        self._corr_in_dim = (self.query_corr_tokens if self.query_corr_mode == "fullframe"
                             else self._corr_search_n * self._corr_tpl_n)
        self.query_global_cross_attn = bool(query_global_cross_attn)
        self.num_virtual_tracks = int(num_virtual_tracks)
        self.query_decoder_mode = str(query_decoder_mode or "factorized")
        if self.query_decoder_mode not in ("factorized", "temporal_only", "d4rt_cross", "cross_only"):
            raise ValueError(
                f"query_decoder_mode must be factorized|temporal_only|d4rt_cross|cross_only, got {self.query_decoder_mode!r}"
            )
        if self.query_decoder_mode in ("d4rt_cross", "temporal_only", "cross_only") and not self.query_global_cross_attn:
            raise ValueError(f"query_decoder_mode={self.query_decoder_mode!r} requires query_global_cross_attn=True.")
        if self.query_decoder_mode in ("temporal_only", "cross_only") and self.num_virtual_tracks != 0:
            raise ValueError(
                f"query_decoder_mode={self.query_decoder_mode!r} requires num_virtual_tracks=0 "
                "(virtual tracks would be dead tokens with no path to the loss -> DDP unused-param crash)."
            )
        self.query_use_fixed_local_vdm = self.query_local_vdm and not (
            self.query_corr_vdm and self.query_corr_replace_local
        )
        self.attn_factorized = bool(attn_factorized)
        if self.query_decoder_mode == "d4rt_cross" and self.num_virtual_tracks <= 0:
            raise ValueError("query_decoder_mode='d4rt_cross' requires num_virtual_tracks > 0.")
        self.use_local_rgb_vdm_condition = False   # qjit's local cue is grid_sampled VDM, not the dense RGB path

        head_dim = dim // num_heads
        _split = (head_dim - 2 * (head_dim // 3)) // 2 + 2 * ((head_dim // 3) // 2)
        if _split != head_dim // 2:
            raise ValueError(f"head_dim={head_dim} does not split for 3D RoPE; pick num_heads so head_dim is 48/96/128.")

        self.value_embed_mode = str(value_embed)
        self.value_embed = _FourierEmbed(in_dim, dim, num_bands=(value_fourier_bands if value_embed == "fourier" else 0))
        self.pos_embed = _FourierEmbed(2, dim, num_bands=pos_fourier_bands)
        self.frame_embed = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        if self.num_virtual_tracks > 0:
            # CoTracker virtual/proxy tracks: V learnable global tokens, present in every frame. In factorized mode
            # they join the real queries in self-attn; in d4rt_cross mode they are the only query-query
            # communication path (real queries never attend directly to each other). Dropped before the head.
            self.virtual_tracks = nn.Parameter(torch.randn(1, self.num_virtual_tracks, dim) * 0.02)
        if self.query_global_cross_attn:
            self.vdm_embedder = nn.Linear(vdm_feature_dim, dim)        # cross-attn KV projection
        if self.query_corr_vdm:
            if self.query_corr_mode == "windowed":
                # LEARNABLE channel reduction 3072->tokens before grid_sample/window materialization. It learns the
                # matching metric (which feature subspace the cosine compares) on the FROZEN VDM -- this MUST be
                # trainable (d4rt's matching features are learned via its encoder; a fixed/random projection would
                # match on un-adapted features). Memory is handled by gradient-CHECKPOINTING the corr volume
                # (recompute window/einsum in backward) + the channel reduction (lower peak) + point-vs-window, NOT
                # by freezing it.
                self.vdm_corr_preprojector = nn.Linear(vdm_feature_dim, self.query_corr_tokens)
            self.vdm_corr_embedder = nn.Sequential(
                nn.Linear(self._corr_in_dim, dim),
                nn.SiLU(),
                nn.Linear(dim, dim),
            )
            self.corr_norm = RMSNorm(dim, eps=eps)
            if self.query_corr_inject == "concat":
                # DiffusionSfM / VideoX-Fun TokenConcatProjector-style: fuse the correlated evidence with the
                # per-step value (noised target) by channel-concat -> MLP, added as a RESIDUAL. zero/identity
                # init (initialize_weights) -> no-op at start (val unchanged); identity-last keeps the proj on the
                # gradient path (corr gets gradient once the zero-init final head moves, like all other blocks).
                self.corr_inject_proj = nn.Sequential(
                    nn.Linear(2 * dim, dim), nn.GELU(), nn.Linear(dim, dim),
                )
        if self.query_local_rgb_patch > 0:
            patch_dim = 3 * self.query_local_rgb_patch * self.query_local_rgb_patch
            self.rgb_patch_proj = nn.Sequential(
                nn.Linear(patch_dim, dim),
                nn.GELU(),
                nn.Linear(dim, dim),
            )
        if self.query_use_fixed_local_vdm:
            self.vdm_local_embedder = nn.Linear(vdm_feature_dim, dim)
            self.local_norm = RMSNorm(dim, eps=eps)
        self.t_embedder = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))

        if self.query_decoder_mode == "d4rt_cross":
            self.blocks = nn.ModuleList([
                _D4RTCrossBlock(dim, num_heads, ffn_dim, eps)
                for _ in range(num_layers)
            ])
        elif self.query_decoder_mode == "cross_only":
            self.blocks = nn.ModuleList([
                _D4RTCrossBlock(dim, num_heads, ffn_dim, eps, use_bottleneck=False)
                for _ in range(num_layers)
            ])
        else:
            if self.query_decoder_mode == "temporal_only":
                scopes = ["temporal"] * num_layers
            else:
                scopes = (["spatial" if i % 2 == 0 else "temporal" for i in range(num_layers)]
                          if self.attn_factorized else ["global"] * num_layers)
            self.blocks = nn.ModuleList([
                _QueryCrossBlock(
                    dim, num_heads, ffn_dim, eps, attn_scope=s,
                    use_cross_attn=self.query_global_cross_attn,
                )
                for s in scopes
            ])
        self.final_norm = RMSNorm(dim, eps=eps)
        self.final_linear = nn.Linear(dim, out_dim)               # per-query linear head -> NO patches
        self.num_heads = num_heads
        self.freqs = precompute_freqs_cis_3d(head_dim)
        self.initialize_weights()

    def initialize_weights(self):
        def _basic_init(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        self.apply(_basic_init)
        nn.init.normal_(self.t_embedder[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder[2].weight, std=0.02)
        nn.init.normal_(self.frame_embed[0].weight, std=0.02)
        nn.init.normal_(self.frame_embed[2].weight, std=0.02)
        for blk in self.blocks:                                   # adaLN-zero -> identity start
            nn.init.zeros_(blk.adaLN[-1].weight)
            nn.init.constant_(blk.adaLN[-1].bias, 0)
        nn.init.zeros_(self.final_linear.weight)                  # x0_pred starts at 0 (stable)
        nn.init.constant_(self.final_linear.bias, 0)
        if self.query_corr_vdm and self.query_corr_inject == "concat":
            # ReCamMaster/TokenConcatProjector init: zero first layer + identity last -> residual no-op at start
            # (val unchanged). identity-last keeps proj on the gradient path; corr starts learning once the
            # zero-init final_linear head moves (same step-0 behavior as the adaLN-zero blocks).
            nn.init.zeros_(self.corr_inject_proj[0].weight)
            nn.init.zeros_(self.corr_inject_proj[0].bias)
            nn.init.eye_(self.corr_inject_proj[-1].weight)
            nn.init.zeros_(self.corr_inject_proj[-1].bias)
        if self.query_local_rgb_patch > 0:
            nn.init.zeros_(self.rgb_patch_proj[-1].weight)
            nn.init.zeros_(self.rgb_patch_proj[-1].bias)

    def _temporal_freqs(self, T: int, device):
        """Temporal-only RoPE: real positions on the f-third, h/w thirds held at index 0 (identity)."""
        return torch.cat([
            self.freqs[0][:T].view(T, 1, 1, -1).expand(T, 1, 1, -1),
            self.freqs[1][0:1].view(1, 1, 1, -1).expand(T, 1, 1, -1),
            self.freqs[2][0:1].view(1, 1, 1, -1).expand(T, 1, 1, -1),
        ], dim=-1).reshape(T, 1, -1).to(device)

    def _sample_local_vdm(self, vdm_grid, query_uv, T):
        """Bilinear-sample the per-frame VDM grid at each query (u,v). vdm_grid: (B,C,T,16,16), query_uv:
        (B,M,2) in [0,1] -> (B,M,T,C). Same (u,v) for every frame (the query's image location)."""
        B, C, _T, gh, gw = vdm_grid.shape
        M = query_uv.shape[1]
        grid = (query_uv * 2.0 - 1.0).view(B, 1, M, 2).expand(B, T, M, 2).reshape(B * T, 1, M, 2)
        feat = vdm_grid.permute(0, 2, 1, 3, 4).reshape(B * T, C, gh, gw)        # (B*T,C,16,16)
        sampled = F.grid_sample(feat.float(), grid.float(), mode="bilinear",
                                padding_mode="border", align_corners=True)      # (B*T,C,1,M)
        return sampled.view(B, T, C, M).permute(0, 3, 1, 2).contiguous().to(vdm_grid.dtype)  # (B,M,T,C)

    def _sample_local_rgb_patch(self, rgb, query_uv, query_frame: int):
        """Sample a raw-RGB patch around each query on the query frame only.

        rgb: (B,3,T,H,W), query_uv: (B,M,2) in [0,1] -> (B,M,3*P*P)
        """
        if self.query_local_rgb_patch <= 0:
            raise RuntimeError("_sample_local_rgb_patch called with query_local_rgb_patch=0.")
        if not torch.is_tensor(rgb):
            raise TypeError(f"query_local_rgb_patch requires tensor rgb, got {type(rgb)}")
        if rgb.ndim != 5 or int(rgb.shape[1]) != 3:
            raise ValueError(f"query_local_rgb_patch expects rgb as (B,3,T,H,W), got {tuple(rgb.shape)}")
        B, C, T, H, W = rgb.shape
        qf = int(query_frame)
        if not (0 <= qf < T):
            raise ValueError(f"query_local_rgb_patch query_frame={qf} outside [0,{T})")
        P = int(self.query_local_rgb_patch)
        M = int(query_uv.shape[1])
        src = rgb[:, :, qf].contiguous()                                             # (B,3,H,W)
        src = src.unsqueeze(1).expand(B, M, C, H, W).reshape(B * M, C, H, W)
        offsets = torch.linspace(-(P - 1) / 2.0, (P - 1) / 2.0, P, device=rgb.device, dtype=torch.float32)
        dx = offsets * (2.0 / max(W - 1, 1))
        dy = offsets * (2.0 / max(H - 1, 1))
        grid_y, grid_x = torch.meshgrid(dy, dx, indexing="ij")
        base_grid = torch.stack([grid_x, grid_y], dim=-1)                            # (P,P,2)
        centers = (query_uv.float() * 2.0 - 1.0).reshape(-1, 2)                      # (B*M,2)
        grid = base_grid.unsqueeze(0).expand(B * M, P, P, 2).clone()
        grid[..., 0] = grid[..., 0] + centers[:, 0].view(-1, 1, 1)
        grid[..., 1] = grid[..., 1] + centers[:, 1].view(-1, 1, 1)
        patches = F.grid_sample(
            src.float(),
            grid.float(),
            mode="bilinear",
            padding_mode="border",
            align_corners=True,
        )                                                                               # (B*M,3,P,P)
        return patches.reshape(B, M, C * P * P).to(rgb.dtype)

    def _sample_vdm_correlation(self, vdm_grid, query_uv, T):
        """Full-frame cosine correlation against the query-frame VDM template.

        This fixes the fixed-UV local-cue failure mode: if a foreground point moves, sampling VDM at the
        original (u,v) in later frames reads background. Instead, use the query-frame VDM vector as a
        template and correlate it against every VDM cell in every frame.

        vdm_grid: (B,C,T,gh,gw), query_uv: (B,M,2) -> corr: (B,M,T,gh,gw).
        """
        B, C, _T, gh, gw = vdm_grid.shape
        if int(_T) != int(T):
            raise ValueError(f"qjit correlation expected T={T}, got VDM grid T={_T}.")
        query_feat = self._sample_local_vdm(vdm_grid[:, :, :1], query_uv, 1)[:, :, 0]  # (B,M,C)
        query_feat = F.normalize(query_feat.float(), dim=-1, eps=1e-6)
        fmap = vdm_grid.permute(0, 2, 3, 4, 1).float()                                # (B,T,gh,gw,C)
        fmap = F.normalize(fmap, dim=-1, eps=1e-6)
        return torch.einsum("bthwc,bmc->bmthw", fmap, query_feat).to(vdm_grid.dtype)

    @staticmethod
    def _window_offsets(radius, gw, gh, device):
        """(K,2) grid_sample offsets in [-1,1] units for a (2r+1)x(2r+1) window; one grid cell = 2/(g-1)
        with align_corners=True."""
        r = int(radius)
        ks = torch.arange(-r, r + 1, device=device, dtype=torch.float32)
        du = ks.view(1, -1).expand(2 * r + 1, -1).reshape(-1) * (2.0 / max(gw - 1, 1))   # x (col) offsets
        dv = ks.view(-1, 1).expand(-1, 2 * r + 1).reshape(-1) * (2.0 / max(gh - 1, 1))   # y (row) offsets
        return torch.stack([du, dv], dim=-1)                                             # (K,2)

    def _sample_window(self, vdm_grid, query_uv, radius, T):
        """Bilinear-sample a (2r+1)x(2r+1) neighborhood of the per-frame VDM grid around each query (u,v).
        vdm_grid: (B,C,T,gh,gw), query_uv: (B,M,2) in [0,1] -> (B,M,T,K,C), K=(2r+1)^2. Window is centered at
        the same (u,v) for every frame (anchored at the query; Phase-2 re-centers it at the current estimate)."""
        B, C, _T, gh, gw = vdm_grid.shape
        M = query_uv.shape[1]
        offs = self._window_offsets(radius, gw, gh, query_uv.device)                  # (K,2)
        K = offs.shape[0]
        base = (query_uv.float() * 2.0 - 1.0).view(B, M, 1, 2)                        # (B,M,1,2)
        grid = (base + offs.view(1, 1, K, 2)).view(B, 1, M, K, 2).expand(B, T, M, K, 2).reshape(B * T, M, K, 2)
        feat = vdm_grid.permute(0, 2, 1, 3, 4).reshape(B * T, C, gh, gw)              # (B*T,C,gh,gw)
        sampled = F.grid_sample(feat.float(), grid, mode="bilinear", padding_mode="border", align_corners=True)
        return sampled.view(B, T, C, M, K).permute(0, 3, 1, 4, 2).contiguous().to(vdm_grid.dtype)  # (B,M,T,K,C)

    def _sample_windowed_correlation(self, vdm_grid, query_uv, T):
        """d4rt-style window-vs-window LOCAL cosine correlation, anchored at the query (u,v) (no re-centering).
        TEMPLATE = (2*tpl_r+1)^2 window at the query frame; TARGET = (2*search_r+1)^2 window per frame around the
        SAME (u,v). features L2-normed -> einsum = cosine. vdm_grid:(B,C,T,gh,gw) -> corr (B,M,T, searchK*tplK)."""
        B, C, _T, gh, gw = vdm_grid.shape
        if int(_T) != int(T):
            raise ValueError(f"qjit windowed correlation expected T={T}, got VDM grid T={_T}.")
        M = query_uv.shape[1]
        chunk = int(self.query_corr_chunk_size)
        if chunk > 0 and M > chunk:
            return torch.cat([
                self._sample_windowed_correlation(vdm_grid, query_uv[:, i:i + chunk], T)
                for i in range(0, M, chunk)
            ], dim=1)
        tpl = self._sample_window(vdm_grid[:, :, :1], query_uv, self.corr_template_radius, 1)[:, :, 0]  # (B,M,J,C)
        tpl = F.normalize(tpl.float(), dim=-1, eps=1e-6)
        tgt = self._sample_window(vdm_grid, query_uv, self.corr_search_radius, T)     # (B,M,T,K,C)
        tgt = F.normalize(tgt.float(), dim=-1, eps=1e-6)
        corr = torch.einsum("bmtkc,bmjc->bmtkj", tgt, tpl)                            # (B,M,T,K,J) cosine volume
        return corr.reshape(B, M, T, -1).to(vdm_grid.dtype)                           # (B,M,T,K*J)

    def precompute_cond(self, query_uv, vdm_features, T: int, dtype=None, rgb=None, query_frame: int = 0,
                        rgb_patch_enabled: bool = True):
        """Build the per-query conditioning that is CONSTANT across denoise steps: vdm_kv (cross-attn memory),
        the static token part (pos + frame + grid_sampled local VDM + optional RGB patch), and temporal RoPE. The sampler computes
        this ONCE and reuses it for every step -> avoids recomputing the 3072-ch grid_sample + embeds per step.
        Returns a `cond` tuple to pass to forward(..., cond=cond)."""
        dt = dtype
        if dt is None:
            if self.query_global_cross_attn:
                dt = self.vdm_embedder.weight.dtype
            elif self.query_corr_vdm:
                dt = self.vdm_corr_embedder[0].weight.dtype
            elif self.query_use_fixed_local_vdm:
                dt = self.vdm_local_embedder.weight.dtype
            elif self.query_local_rgb_patch > 0:
                dt = self.rgb_patch_proj[0].weight.dtype
            else:
                dt = self.pos_embed.proj.weight.dtype
        query_uv = query_uv.to(dt)
        B = query_uv.shape[0]
        M = query_uv.shape[1]
        S = vdm_features.shape[1]
        if S % T != 0:
            raise ValueError(f"qjit: VDM tokens {S} not divisible by T={T} (need per-frame-aligned VDM, tc=1).")
        gp = int(round(math.sqrt(S // T)))                            # VDM spatial grid (16), derived from shape
        if gp * gp != S // T:
            raise ValueError(f"qjit: VDM per-frame tokens {S // T} is not a square grid.")
        vdm_kv = self.vdm_embedder(vdm_features) if self.query_global_cross_attn else None
        pos = self.pos_embed(query_uv).unsqueeze(1)                   # (B,1,M,dim)
        fr_idx = torch.arange(T, device=query_uv.device, dtype=torch.float32)
        frame = self.frame_embed(sinusoidal_embedding_1d(self.freq_dim, fr_idx).to(dt))  # (T,dim)
        static = pos + frame.view(1, T, 1, self.dim)                  # (B,T,M,dim) broadcast
        if self.query_local_rgb_patch > 0 and bool(rgb_patch_enabled):
            if rgb is None:
                raise KeyError(
                    "query_local_rgb_patch>0 requires rgb=(B,3,T,H,W) in precompute_cond(..., rgb=...)."
                )
            rgb_patch = self._sample_local_rgb_patch(rgb.to(device=query_uv.device, dtype=dt), query_uv, query_frame)
            static = static + self.rgb_patch_proj(rgb_patch).unsqueeze(1)
        corr_inject = None                                            # concat-mode corr cue, fused per-step in forward
        needs_full_vdm_grid = self.query_use_fixed_local_vdm or (
            self.query_corr_vdm and self.query_corr_mode == "fullframe"
        )
        if needs_full_vdm_grid:
            vdm_grid = vdm_features.view(B, T, gp, gp, self.vdm_feature_dim).permute(0, 4, 1, 2, 3)
        if self.query_corr_vdm:
            if self.query_corr_mode == "fullframe":
                if gp * gp != self.query_corr_tokens:
                    raise ValueError(
                        f"qjit correlation expected query_corr_tokens={self.query_corr_tokens}, "
                        f"but VDM grid is {gp}x{gp}={gp * gp}."
                    )
                corr = self._sample_vdm_correlation(vdm_grid, query_uv, T).flatten(-2)  # (B,M,T,gp*gp)
            else:                                                                       # windowed (d4rt-style)
                # LEARNABLE preprojector -> the corr volume IS in the graph. To avoid keeping the big
                # (B,M,T,K,C) window + (B,M,T,K,J) einsum tensors through the deep transformer backward, gradient-
                # CHECKPOINT the corr volume: recompute window/einsum in backward instead of storing. Preprojector
                # still trains (it learns the matching metric). Safe to checkpoint here -- no flash-attn inside
                # (just preproj/grid_sample/einsum), unlike the attention blocks.
                def _corr_volume(quv, vfeat):
                    cv = self.vdm_corr_preprojector(vfeat)
                    cg = cv.view(B, T, gp, gp, self.query_corr_tokens).permute(0, 4, 1, 2, 3)
                    return self._sample_windowed_correlation(cg, quv, T)               # (B,M,T,K*J)
                if self.training and torch.is_grad_enabled():
                    corr = torch.utils.checkpoint.checkpoint(_corr_volume, query_uv, vdm_features, use_reentrant=False)
                else:
                    corr = _corr_volume(query_uv, vdm_features)
            corr = self.vdm_corr_embedder(corr).permute(0, 2, 1, 3)                    # (B,T,M,dim)
            corr_emb = self.corr_norm(corr)
            if self.query_corr_inject == "add":
                static = static + corr_emb                                              # additive injection
            else:                                                                       # concat (DiffusionSfM-style)
                corr_inject = corr_emb                                                  # fused per-step in forward
        if self.query_use_fixed_local_vdm:
            local = self.vdm_local_embedder(self._sample_local_vdm(vdm_grid, query_uv, T))     # (B,M,T,dim)
            static = static + self.local_norm(local.permute(0, 2, 1, 3))                       # (B,T,M,dim)
        freqs_t = self._temporal_freqs(T, query_uv.device)
        return static, vdm_kv, freqs_t, corr_inject

    def forward(self, x, timestep, vdm_features=None, *, query_uv=None, cond=None, local_rgb=None, query_frame: int = 0,
                use_gradient_checkpointing: bool = False, **_kw):
        # x: (B, C_in, T, M) noised offsets. Either pass query_uv+vdm_features (training; cond built inline)
        # or a precomputed `cond` from precompute_cond (sampler; static conditioning cached across steps).
        B, C, T, M = x.shape
        vec = self.t_embedder(sinusoidal_embedding_1d(self.freq_dim, timestep).to(x.dtype))  # (B,dim)
        if cond is None:
            cond = self.precompute_cond(query_uv, vdm_features, T, dtype=x.dtype, rgb=local_rgb, query_frame=query_frame)
        static, vdm_kv, freqs_t = cond[0], cond[1], cond[2]
        corr_inject = cond[3] if len(cond) > 3 else None             # concat-mode corr cue (None for add mode)

        val = self.value_embed(x.permute(0, 2, 3, 1))                 # (B,T,M,dim) -- the ONLY per-step embed
        if corr_inject is not None:                                   # DiffusionSfM-style: fuse evidence + estimate
            val = val + self.corr_inject_proj(torch.cat([val, corr_inject], dim=-1))  # RESIDUAL; zero-init->no-op start
        tok = val + static                                            # (B,T,M,dim) real query tokens

        V = self.num_virtual_tracks
        if V > 0:
            # CoTracker proxy tracks: append V learnable global tokens (with the same per-frame frame-embed) to the
            # M real queries. They flow through the factorized space (M+V per frame) + time attention -> global
            # track<->track bottleneck. Dropped before the per-query head.
            fr = self.frame_embed(sinusoidal_embedding_1d(self.freq_dim,
                    torch.arange(T, device=x.device, dtype=torch.float32)).to(tok.dtype))     # (T,dim)
            vt = self.virtual_tracks.to(tok.dtype).view(1, 1, V, self.dim).expand(B, T, V, self.dim) \
                 + fr.view(1, T, 1, self.dim)                          # (B,T,V,dim)
            tok = torch.cat([tok, vt], dim=2)                         # (B,T,M+V,dim)
        Mb = M + V
        img = tok.reshape(B, T * Mb, self.dim)                        # T outer, (M+V) inner

        for blk in self.blocks:
            if self.training and use_gradient_checkpointing:
                # pass `blk` DIRECTLY (not `lambda *a: blk(*a)`): the lambda captures the loop var `blk` by
                # REFERENCE, so checkpoint's backward-recompute would run the LAST block instead of this one
                # -> spatial/temporal scope mismatch -> CheckpointError (recomputed metadata differs).
                block_m = M if self.query_decoder_mode in ("d4rt_cross", "temporal_only", "cross_only") else Mb
                img = torch.utils.checkpoint.checkpoint(blk, img, vdm_kv, vec, freqs_t, T, block_m, use_reentrant=False)
            else:
                block_m = M if self.query_decoder_mode in ("d4rt_cross", "temporal_only", "cross_only") else Mb
                img = blk(img, vdm_kv, vec, freqs_t, T, block_m)

        if V > 0:                                                     # drop the virtual tracks, keep the M queries
            img = img.view(B, T, Mb, self.dim)[:, :, :M].reshape(B, T * M, self.dim)
        out = self.final_linear(self.final_norm(img))                 # (B, T*M, out_dim)
        return out.view(B, T, M, self.out_dim).permute(0, 3, 1, 2).contiguous()  # (B, out_dim, T, M)


# "-B" config (head_dim = 768/8 = 96 -> valid 3D-RoPE split; factorized AA by default).
TRACK_QJIT_B_CONFIG = dict(dim=768, ffn_dim=3072, num_heads=8, num_layers=12)
