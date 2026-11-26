"""TrackAddJiT — pure self-attention JiT; the aligned VDM is ADDED at the input (no attention to it).

Third conditioning variant (A/B with TrackMMJiT dual-stream and TrackCrossJiT cross-attn). The simplest
possible use of the VDM: because the cache is already spatial/temporal aligned to the track grid
(`_align_vdm_to_track`), we just **add** the projected VDM token to each track token at the input, then run
a plain self-attention JiT backbone and predict. There is NO VDM stream and NO cross-attention — this
isolates the question "are the VDM features (aligned) already good enough for 3D tracking on their own?".

Same framework as the siblings (3D RoPE, timestep adaLN, the same decode heads incl. time-conditioned DPT,
the local RGB+VDM condition, JiT init); only the conditioning path changes. Select with
`--track_jit_arch addjit`. The self-attention block is MM-JiT's `_NoiseRefinerBlock` (adaLN self-attn +
SwiGLU), reused verbatim.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from einops import rearrange

from .wan_video_dit import RMSNorm, precompute_freqs_cis_3d, sinusoidal_embedding_1d
from .track_mmjit import _NoiseRefinerBlock, _UpsampleDecodeHead, _DPTDecodeHead


class TrackAddJiT(nn.Module):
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
        txt_preamble_depth: int = 2,      # accepted for config parity; unused (no VDM stream to preamble)
        noise_refiner_depth: int = 0,     # accepted for config parity; the whole backbone is self-attn anyway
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

        self.track_embedder = nn.Conv3d(in_dim, dim, kernel_size=self.patch_size, stride=self.patch_size)
        self.vdm_embedder = nn.Linear(vdm_feature_dim, dim)      # projected VDM is ADDED to the track tokens
        if self.use_local_rgb_vdm_condition:
            self.rgb_local_embedder = nn.Conv3d(in_dim, dim, kernel_size=self.patch_size, stride=self.patch_size)
            self.vdm_local_embedder = nn.Linear(vdm_feature_dim, dim)
            self.local_condition_norm = RMSNorm(dim, eps=eps)
        self.t_embedder = nn.Sequential(nn.Linear(freq_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
        # pure self-attention backbone (adaLN self-attn + SwiGLU), no VDM stream / cross-attn.
        self.blocks = nn.ModuleList([_NoiseRefinerBlock(dim, num_heads, ffn_dim, eps) for _ in range(num_layers)])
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
        for blk in self.blocks:                              # adaLN-zero -> identity start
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
            raise ValueError("TrackAddJiT local RGB+VDM conditioning is enabled but local_rgb was not provided.")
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

        x = self.track_embedder(x)
        b, c, f, h, w = x.shape
        img = rearrange(x, "b c f h w -> b (f h w) c")
        vdm = self.vdm_embedder(vdm_features)                                                 # (B, S_vdm, dim)
        if vdm.shape[1] != img.shape[1]:
            raise ValueError(f"TrackAddJiT adds the aligned VDM to the track tokens; VDM tokens ({vdm.shape[1]}) "
                             f"must equal track tokens ({img.shape[1]}). Align the grids (the loss slices the cache).")
        img = img + vdm                                                                       # INPUT-ADD conditioning
        local = self._local_condition_tokens(local_rgb, vdm_features, f, h, w)
        if local is not None:
            img = img + local
        freqs = torch.cat([
            self.freqs[0][:f].view(f, 1, 1, -1).expand(f, h, w, -1),
            self.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            self.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(f * h * w, 1, -1).to(img.device)

        _dpt = self.decode_head == "dpt"
        _taps = [] if _dpt else None
        for _i, blk in enumerate(self.blocks):
            if self.training and use_gradient_checkpointing:
                img = torch.utils.checkpoint.checkpoint(lambda *a: blk(*a), img, vec, freqs, use_reentrant=False)
            else:
                img = blk(img, vec, freqs)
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


# "-B" config (matches the siblings): head_dim = 768/8 = 96 (valid 3D-RoPE split).
TRACK_ADDJIT_B_CONFIG = dict(dim=768, ffn_dim=3072, num_heads=8, num_layers=12, patch_size=(1, 1, 1), txt_preamble_depth=2)
