"""TrackMMJiT — MM-JiT dual-stream transformer for 3D track diffusion.

Direct port of MiniT2I/JiT's `DoubleStreamDiTBlock` (geo4d_360/minit2i-torch/diffusers/mmdit.py):
the IMG stream and TXT stream each have their OWN q/k/v/proj/MLP weights and interact ONLY through
JOINT attention (concat q/k/v, one softmax). The separate weights ARE the modality identity, so no
domain token is needed.

Mapping for tracking:
  * MM-JiT `img` stream  -> the noised 3D-TRACK target  (diffused, carries the timestep, read out as the prediction)
  * MM-JiT `txt` stream  -> the frozen VDM features      (clean condition; replaces text)

Differences from the 2D image MM-JiT (forced by the data): both streams live on the SAME aligned 3D
grid, so they share a 3D RoPE (Wan `precompute_freqs_cis_3d` / `rope_apply`) instead of separate
2D-image / 1D-text ropes; and the track stream gets a DiT adaLN from the timestep (MiniT2I's blocks
left `vec` unused — fine for them, but our diffusion needs the noise level injected). Attention runs
through the repo's flash-attention backend so large batches fit.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange

from .wan_video_dit import (
    AttentionModule,
    RMSNorm,
    SwiGLU,
    precompute_freqs_cis_3d,
    rope_apply,
    sinusoidal_embedding_1d,
)


class _PreambleBlock(nn.Module):
    """MM-JiT txt_preamble (PlainTextTransformerBlock): the condition self-attends before the joint stream."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6):
        super().__init__()
        self.num_heads = num_heads
        self.norm1 = RMSNorm(dim, eps=eps)
        self.norm2 = RMSNorm(dim, eps=eps)
        self.qkv = nn.Linear(dim, dim * 3)
        self.q_norm = RMSNorm(dim, eps=eps)
        self.k_norm = RMSNorm(dim, eps=eps)
        self.proj = nn.Linear(dim, dim)
        self.attn = AttentionModule(num_heads)
        self.mlp = SwiGLU(dim, ffn_dim)

    def forward(self, x, freqs):
        q, k, v = self.qkv(self.norm1(x)).chunk(3, dim=-1)
        q = rope_apply(self.q_norm(q), freqs, self.num_heads)
        k = rope_apply(self.k_norm(k), freqs, self.num_heads)
        x = x + self.proj(self.attn(q, k, v))
        x = x + self.mlp(self.norm2(x))
        return x


class _NoiseRefinerBlock(nn.Module):
    """Z-Image/Lumina-L2P noise_refiner: self-attn + SwiGLU on the (noised) TRACK tokens before the joint
    stream, WITH timestep adaLN (the txt/VDM preamble has none). adaLN zero-init -> identity at start."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6):
        super().__init__()
        self.num_heads = num_heads
        self.norm1 = RMSNorm(dim, eps=eps)
        self.norm2 = RMSNorm(dim, eps=eps)
        self.qkv = nn.Linear(dim, dim * 3)
        self.q_norm = RMSNorm(dim, eps=eps)
        self.k_norm = RMSNorm(dim, eps=eps)
        self.proj = nn.Linear(dim, dim)
        self.attn = AttentionModule(num_heads)
        self.mlp = SwiGLU(dim, ffn_dim)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))

    def forward(self, x, vec, freqs):
        shift1, scale1, gate1, shift2, scale2, gate2 = self.adaLN(vec).chunk(6, dim=-1)
        h = self.norm1(x) * (1 + scale1[:, None]) + shift1[:, None]
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = rope_apply(self.q_norm(q), freqs, self.num_heads)
        k = rope_apply(self.k_norm(k), freqs, self.num_heads)
        x = x + gate1[:, None] * self.proj(self.attn(q, k, v))
        x = x + gate2[:, None] * self.mlp(self.norm2(x) * (1 + scale2[:, None]) + shift2[:, None])
        return x


class _DoubleStreamBlock(nn.Module):
    """MM-JiT DoubleStreamDiTBlock: separate img(track)/txt(vdm) weights, joint attention. The track
    stream additionally gets a DiT adaLN (shift/scale/gate) from the timestep; the vdm stream is plain."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, eps: float = 1e-6, update_txt: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.update_txt = update_txt
        # img == track stream
        self.img_norm1 = RMSNorm(dim, eps=eps)
        self.img_norm2 = RMSNorm(dim, eps=eps)
        self.img_qkv = nn.Linear(dim, dim * 3)
        self.img_proj = nn.Linear(dim, dim)
        self.img_mlp = SwiGLU(dim, ffn_dim)
        self.img_adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        # txt == vdm condition stream. norm1 + qkv always exist (they feed the joint attention's k/v that
        # the track attends to). The txt OUTPUT update (proj/mlp/norm2) only matters if a later block reads
        # txt; in the LAST block txt is discarded (we read out only the track), so skip it -> those weights
        # would otherwise be unused and crash DDP (no find_unused_parameters).
        self.txt_norm1 = RMSNorm(dim, eps=eps)
        self.txt_qkv = nn.Linear(dim, dim * 3)
        if update_txt:
            self.txt_norm2 = RMSNorm(dim, eps=eps)
            self.txt_proj = nn.Linear(dim, dim)
            self.txt_mlp = SwiGLU(dim, ffn_dim)
        # shared q/k norm (MM-JiT shares q_norm/k_norm across the two streams)
        self.q_norm = RMSNorm(dim, eps=eps)
        self.k_norm = RMSNorm(dim, eps=eps)
        self.attn = AttentionModule(num_heads)

    def forward(self, img, txt, vec, freqs):
        lt = txt.shape[1]
        shift1, scale1, gate1, shift2, scale2, gate2 = self.img_adaLN(vec).chunk(6, dim=-1)  # (B, dim)
        img_n = self.img_norm1(img) * (1 + scale1[:, None]) + shift1[:, None]
        txt_n = self.txt_norm1(txt)
        qi, ki, vi = self.img_qkv(img_n).chunk(3, dim=-1)
        qt, kt, vt = self.txt_qkv(txt_n).chunk(3, dim=-1)
        qi = rope_apply(self.q_norm(qi), freqs, self.num_heads)
        ki = rope_apply(self.k_norm(ki), freqs, self.num_heads)
        qt = rope_apply(self.q_norm(qt), freqs, self.num_heads)
        kt = rope_apply(self.k_norm(kt), freqs, self.num_heads)
        q = torch.cat([qt, qi], dim=1)
        k = torch.cat([kt, ki], dim=1)
        v = torch.cat([vt, vi], dim=1)
        out = self.attn(q, k, v)
        out_t, out_i = out[:, :lt], out[:, lt:]
        img = img + gate1[:, None] * self.img_proj(out_i)
        img = img + gate2[:, None] * self.img_mlp(self.img_norm2(img) * (1 + scale2[:, None]) + shift2[:, None])
        if self.update_txt:
            txt = txt + self.txt_proj(out_t)
            txt = txt + self.txt_mlp(self.txt_norm2(txt))
        return img, txt


class _UpsampleDecodeHead(nn.Module):
    """d4rt-style per-pixel decode head. Upsamples the coarse (hgrid x wgrid) token feature map back to
    full spatial resolution in factor-2 PixelShuffle stages, then a 1x1 conv -> out_dim PER PIXEL. Replaces
    the linear-patch decode + unpatchify (whose 16x16 channel-block reconstruction causes the checkerboard).
    Runs per temporal token (frame), so spatial detail is produced by convs with real spatial structure,
    the dense analog of d4rt's per-query Linear->3."""

    def __init__(self, dim: int, out_dim: int, up_factor: int, eps: float = 1e-6):
        super().__init__()
        import math as _math
        n = int(round(_math.log2(int(up_factor))))
        if 2 ** n != int(up_factor):
            raise ValueError(f"upsample decode factor {up_factor} must be a power of 2")
        self.norm = RMSNorm(dim, eps=eps)
        chans = dim
        stages = []
        for _ in range(n):
            out_c = max(chans // 2, 64)
            stages += [nn.Conv2d(chans, out_c * 4, kernel_size=3, padding=1), nn.PixelShuffle(2), nn.SiLU()]
            chans = out_c
        self.ups = nn.Sequential(*stages)
        self.final = nn.Conv2d(chans, out_dim, kernel_size=1)

    def forward(self, img, f, hgrid, wgrid):  # img: (B, f*hgrid*wgrid, dim) -> (B, out_dim, f, H, W)
        b = img.shape[0]
        x = self.norm(img).reshape(b, f, hgrid, wgrid, -1).permute(0, 1, 4, 2, 3).contiguous()
        x = x.reshape(b * f, x.shape[2], hgrid, wgrid)
        x = self.final(self.ups(x))
        oc, hh, ww = x.shape[1], x.shape[2], x.shape[3]
        return x.reshape(b, f, oc, hh, ww).permute(0, 2, 1, 3, 4).contiguous()


class _ResidualConvUnit(nn.Module):
    def __init__(self, features: int, time_dim: int | None = None):
        super().__init__()
        # 1x1 (lightweight, 3D-friendly): no big-kernel spatial smoothing that would blur depth/geometry
        # edges; the multi-scale interpolate + pixelshuffle already provide the spatial structure.
        self.conv1 = nn.Conv2d(features, features, 1, 1, 0)
        self.conv2 = nn.Conv2d(features, features, 1, 1, 0)
        self.act = nn.ReLU(inplace=False)
        # DiffusionSfM: the DPT decodes NOISY backbone features at random t, so the 2nd residual unit of
        # each fusion block is timestep-conditioned (FiLM shift/scale/gate). Lightweight: one Linear, no
        # extra conv. None -> the plain deterministic vggt-omega unit (decode_head time-conditioning off).
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(time_dim, 3 * features)) if time_dim else None

    def forward(self, x, t_emb=None):
        if self.adaLN is not None and t_emb is not None:
            shift, scale, gate = self.adaLN(t_emb).chunk(3, dim=-1)  # each (B*f, features)
            x = x * (1 + scale[:, :, None, None]) + shift[:, :, None, None]  # modulate in-place (DiffusionSfM)
            out = self.conv2(self.act(self.conv1(self.act(x))))
            return x + gate[:, :, None, None] * out
        return x + self.conv2(self.act(self.conv1(self.act(x))))


class _FeatureFusionBlock(nn.Module):
    def __init__(self, features: int, has_residual: bool = True, time_dim: int | None = None):
        super().__init__()
        self.out_conv = nn.Conv2d(features, features, 1)
        self.has_residual = has_residual
        if has_residual:
            self.res1 = _ResidualConvUnit(features)  # lateral path: no time (matches DiffusionSfM resConfUnit1)
        self.res2 = _ResidualConvUnit(features, time_dim=time_dim)

    def forward(self, x, residual=None, size=None, t_emb=None):
        out = x + self.res1(residual) if self.has_residual else x
        out = self.res2(out, t_emb)
        if size is not None and tuple(out.shape[-2:]) != tuple(size):
            out = F.interpolate(out, size=size, mode="bilinear", align_corners=True)
        return self.out_conv(out)


class _DPTDecodeHead(nn.Module):
    """Hybrid DPT head, ported from vggt-omega DenseHead (xyz-only; no conf/exp). Reassembles features from
    4 intermediate double-blocks at multi-scale, fuses via the DPT refinenet ladder, decodes at 1/4 spatial
    res then PixelShuffle to full -> per-pixel out_dim. 'A better linear' (multi-layer, no checkerboard)."""

    def __init__(self, dim_in: int, out_dim: int, patch_size: int,
                 features: int = 256, out_channels=(256, 512, 1024, 1024), time_dim: int | None = None):
        super().__init__()
        if patch_size % 4 != 0:
            raise ValueError(f"DPT head needs patch_size %4==0 (decodes from 1/4 scale); got {patch_size}")
        self.final_shuffle_factor = patch_size // 4
        self.out_dim = out_dim
        self.norm = nn.LayerNorm(dim_in, eps=1e-5)
        self.projects = nn.ModuleList([nn.Conv2d(dim_in, oc, 1) for oc in out_channels])
        # multi-scale: x4, x2, x1, x0.5 (matches vggt-omega)
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(out_channels[0], out_channels[0], 4, 4),
            nn.ConvTranspose2d(out_channels[1], out_channels[1], 2, 2),
            nn.Identity(),
            nn.Conv2d(out_channels[3], out_channels[3], 3, 2, 1),
        ])
        self.layer_rn = nn.ModuleList([nn.Conv2d(oc, features, 1, 1, 0, bias=False) for oc in out_channels])  # 1x1, lightweight
        self.refinenet4 = _FeatureFusionBlock(features, has_residual=False, time_dim=time_dim)
        self.refinenet3 = _FeatureFusionBlock(features, time_dim=time_dim)
        self.refinenet2 = _FeatureFusionBlock(features, time_dim=time_dim)
        self.refinenet1 = _FeatureFusionBlock(features, time_dim=time_dim)
        self.proj = nn.Conv2d(features, out_dim * self.final_shuffle_factor ** 2, 1)

    def forward(self, feats, f, hgrid, wgrid, t_emb=None):  # feats: list[4] of (B, f*hgrid*wgrid, dim_in)
        if t_emb is not None:
            # (B, time_dim) -> (B*f, time_dim) matching the per-frame conv batch (B-major, f contiguous).
            t_emb = t_emb[:, None].expand(-1, f, -1).reshape(-1, t_emb.shape[-1])
        ms = []
        for i, tok in enumerate(feats):
            x = self.norm(tok).reshape(-1, f, hgrid, wgrid, tok.shape[-1])
            x = x.permute(0, 1, 4, 2, 3).reshape(-1, tok.shape[-1], hgrid, wgrid)  # (B*f, dim, h, w)
            ms.append(self.resize_layers[i](self.projects[i](x)))
        l1, l2, l3, l4 = [self.layer_rn[i](ms[i]) for i in range(4)]
        out = self.refinenet4(l4, size=l3.shape[2:], t_emb=t_emb)
        out = self.refinenet3(out, l3, size=l2.shape[2:], t_emb=t_emb)
        out = self.refinenet2(out, l2, size=l1.shape[2:], t_emb=t_emb)
        out = self.refinenet1(out, l1, size=l1.shape[2:], t_emb=t_emb)
        out = F.pixel_shuffle(self.proj(out), self.final_shuffle_factor)             # (B*f, out_dim, H, W)
        bf = out.shape[0]
        return out.reshape(bf // f, f, self.out_dim, out.shape[-2], out.shape[-1]).permute(0, 2, 1, 3, 4)


class TrackMMJiT(nn.Module):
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
    ):
        super().__init__()
        out_dim = in_dim if out_dim is None else out_dim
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

        # img == track patchify; txt == vdm projection
        self.track_embedder = nn.Conv3d(in_dim, dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.vdm_embedder = nn.Linear(vdm_feature_dim, dim)
        if self.use_local_rgb_vdm_condition:
            # Dense D4RT-style local query cue: project the same-location raw RGB patch (already in the
            # same basis as the noised track input) and the aligned local VDM token, then add them to the
            # noised track stream. The global VDM stream below is kept separate for joint attention.
            self.rgb_local_embedder = nn.Conv3d(in_dim, dim, kernel_size=self.patch_size, stride=self.patch_size)
            self.vdm_local_embedder = nn.Linear(vdm_feature_dim, dim)
            self.local_condition_norm = RMSNorm(dim, eps=eps)
        self.t_embedder = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        self.txt_preamble = nn.ModuleList([_PreambleBlock(dim, num_heads, ffn_dim, eps) for _ in range(int(txt_preamble_depth))])
        # Z-Image/L2P noise_refiner: refine the track (noise) tokens before the joint stream (0 = off).
        self.noise_refiner = nn.ModuleList([_NoiseRefinerBlock(dim, num_heads, ffn_dim, eps) for _ in range(int(noise_refiner_depth))])
        # last block doesn't update txt (its output is discarded -> avoids DDP-unused params)
        self.double_blocks = nn.ModuleList([
            _DoubleStreamBlock(dim, num_heads, ffn_dim, eps, update_txt=(i < num_layers - 1))
            for i in range(num_layers)
        ])
        self.decode_head = str(decode_head)
        if self.decode_head == "upsample":
            # per-pixel conv-upsample decode (factor = spatial patch). Needs in_dim=3 + patch=(1,p,p).
            if self.patch_size[1] != self.patch_size[2]:
                raise ValueError(f"upsample decode needs a square spatial patch, got {self.patch_size}")
            self.upsample_head = _UpsampleDecodeHead(dim, out_dim, int(self.patch_size[1]), eps)
        elif self.decode_head == "dpt":
            # hybrid DPT (vggt-omega DenseHead): taps 4 intermediate double-blocks. Needs in_dim=3 +
            # patch=(1,p,p), p % 4 == 0.
            if self.patch_size[1] != self.patch_size[2]:
                raise ValueError(f"dpt decode needs a square spatial patch, got {self.patch_size}")
            self.dpt_tap_idx = [num_layers // 4 - 1, num_layers // 2 - 1, 3 * num_layers // 4 - 1, num_layers - 1]
            # time_dim=dim: the DPT reads noisy JiT taps at random t -> FiLM each fusion block (DiffusionSfM).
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
        """JiT init (geo4d_360/JiT/model_jit.py): xavier Linear + bias 0, conv patch-embed as linear,
        timestep MLP normal(0.02), ZERO the per-block adaLN and the output head -> identity start."""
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
        for blk in self.double_blocks:
            nn.init.zeros_(blk.img_adaLN[-1].weight)
            nn.init.constant_(blk.img_adaLN[-1].bias, 0)
        for blk in self.noise_refiner:
            nn.init.zeros_(blk.adaLN[-1].weight)
            nn.init.constant_(blk.adaLN[-1].bias, 0)
        if self.decode_head == "upsample":
            nn.init.zeros_(self.upsample_head.final.weight)
            nn.init.constant_(self.upsample_head.final.bias, 0)
        elif self.decode_head == "dpt":
            # small-std (NOT zero): near-zero output for a stable start, but the upstream JiT blocks (incl.
            # the tapped last layer) receive nonzero gradient from step 0 (zero-init would 0 them at step 0).
            nn.init.normal_(self.dpt_head.proj.weight, std=0.02)
            nn.init.constant_(self.dpt_head.proj.bias, 0)
        else:
            nn.init.zeros_(self.final_linear.weight)
            nn.init.constant_(self.final_linear.bias, 0)

    def _local_condition_tokens(self, local_rgb, vdm_features, f: int, h: int, w: int):
        if not self.use_local_rgb_vdm_condition:
            return None
        if local_rgb is None:
            raise ValueError("TrackMMJiT local RGB+VDM conditioning is enabled but local_rgb was not provided.")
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
        txt = self.vdm_embedder(vdm_features)                                                # (B, S_vdm, dim)

        x = self.track_embedder(x)
        b, c, f, h, w = x.shape
        img = rearrange(x, "b c f h w -> b (f h w) c")                                       # (B, S_track, dim)
        local = self._local_condition_tokens(local_rgb, vdm_features, f, h, w)
        if local is not None:
            img = img + local
        freqs = torch.cat([
            self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(f * h * w, 1, -1).to(img.device)

        if txt.shape[1] != img.shape[1]:
            raise ValueError(f"TrackMMJiT shares RoPE across streams; VDM tokens ({txt.shape[1]}) must equal "
                             f"track tokens ({img.shape[1]}). Align the grids (the loss slices the cache).")

        for blk in self.txt_preamble:
            txt = blk(txt, freqs)
        for blk in self.noise_refiner:
            img = blk(img, vec, freqs)
        _dpt = self.decode_head == "dpt"
        _taps = [] if _dpt else None
        for _i, blk in enumerate(self.double_blocks):
            if self.training and use_gradient_checkpointing:
                img, txt = torch.utils.checkpoint.checkpoint(blk, img, txt, vec, freqs, use_reentrant=False)  # pass blk directly (lambda late-binds the loop var on recompute)
            else:
                img, txt = blk(img, txt, vec, freqs)
            if _dpt and _i in self.dpt_tap_idx:
                _taps.append(img)                                 # img-stream feature at this double-block

        if _dpt:
            return self.dpt_head(_taps, f, h, w, t_emb=vec)       # (B, out_dim, f, H, W) per-pixel (DPT, time-cond)
        if self.decode_head == "upsample":
            return self.upsample_head(img, f, h, w)               # (B, out_dim, f, H, W) per-pixel
        out = self.final_linear(self.final_norm(img))
        out = rearrange(
            out, "b (f h w) (pt ph pw c) -> b c (f pt) (h ph) (w pw)",
            f=f, h=h, w=w, pt=self.patch_size[0], ph=self.patch_size[1], pw=self.patch_size[2],
        )
        return out


# "-B" config: head_dim = 768/8 = 96 (valid 3D-RoPE split).
TRACK_MMJIT_B_CONFIG = dict(dim=768, ffn_dim=3072, num_heads=8, num_layers=12, patch_size=(1, 1, 1), txt_preamble_depth=2)
