# DPT-lite dense head for the Stage-A track stream.
#
# Adapted from vggt-omega's DenseHead (DepthAnythingV2-style DPT). Replaces the raw
# linear unpatchify head: takes the N track-decoder-block features (at the DiT token
# grid), 1x1-projects each, resizes to multi-scale, fuses with RefineNet conv blocks
# (3x3 convs + bilinear upsample), then pixel-shuffles to a DENSE pixel-resolution map.
# The conv fusion + bilinear upsampling give inter-block continuity that the per-token
# reshape head lacks -> kills the 16px checkerboard/seam.
#
# Differences vs the depth head: outputs `out_dim` SIGNED channels (xyz residual in
# ratio-K space) with NO exp activation and NO confidence/pos-embed (dependency-free).
from __future__ import annotations

from typing import List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class _ResidualConvUnit(nn.Module):
    def __init__(self, features: int):
        super().__init__()
        self.conv1 = nn.Conv2d(features, features, 3, 1, 1, bias=True)
        self.conv2 = nn.Conv2d(features, features, 3, 1, 1, bias=True)
        self.act = nn.ReLU(inplace=False)

    def forward(self, x):
        out = self.conv1(self.act(x))
        out = self.conv2(self.act(out))
        return out + x


class _FeatureFusionBlock(nn.Module):
    def __init__(self, features: int, has_residual: bool = True):
        super().__init__()
        self.has_residual = has_residual
        if has_residual:
            self.resConfUnit1 = _ResidualConvUnit(features)
        self.resConfUnit2 = _ResidualConvUnit(features)
        self.out_conv = nn.Conv2d(features, features, 1, 1, 0, bias=True)

    def forward(self, x, residual=None, size=None):
        out = x
        if self.has_residual:
            out = out + self.resConfUnit1(residual)
        out = self.resConfUnit2(out)
        if size is not None and tuple(out.shape[-2:]) != tuple(size):
            out = F.interpolate(out, size=size, mode="bilinear", align_corners=True)
        return self.out_conv(out)


def _resize_layer(channels: int, scale: float) -> nn.Module:
    if scale == 1.0:
        return nn.Identity()
    if scale == 0.5:
        return nn.Conv2d(channels, channels, 3, stride=2, padding=1)
    s = int(scale)
    return nn.ConvTranspose2d(channels, channels, kernel_size=s, stride=s, padding=0)


class TrackDPTHead(nn.Module):
    """DPT-lite: N layer features at the DiT token grid -> dense (B, out_dim, T, H, W)."""

    def __init__(
        self,
        dim_in: int,
        dpt_patch_size: int = 32,
        out_dim: int = 3,
        features: int = 128,
        out_channels: Sequence[int] = (128, 256, 512, 512),
    ):
        super().__init__()
        if dpt_patch_size % 4 != 0:
            raise ValueError(f"dpt_patch_size must be divisible by 4, got {dpt_patch_size}")
        if len(out_channels) != 4:
            raise ValueError("TrackDPTHead expects exactly 4 layer features")
        self.dpt_patch_size = int(dpt_patch_size)
        self.out_dim = int(out_dim)
        self.shuffle = self.dpt_patch_size // 4
        self.norm = nn.LayerNorm(dim_in, eps=1e-5)
        self.projects = nn.ModuleList([nn.Conv2d(dim_in, oc, 1) for oc in out_channels])
        self.resize_layers = nn.ModuleList([
            _resize_layer(out_channels[0], 4.0),
            _resize_layer(out_channels[1], 2.0),
            _resize_layer(out_channels[2], 1.0),
            _resize_layer(out_channels[3], 0.5),
        ])
        self.layer_rn = nn.ModuleList([nn.Conv2d(oc, features, 3, 1, 1, bias=False) for oc in out_channels])
        self.refinenet4 = _FeatureFusionBlock(features, has_residual=False)
        self.refinenet3 = _FeatureFusionBlock(features)
        self.refinenet2 = _FeatureFusionBlock(features)
        self.refinenet1 = _FeatureFusionBlock(features)
        self.proj = nn.Conv2d(features, self.out_dim * self.shuffle ** 2, 1)
        # adaLN-zero-analog: start at "0 residual" so step-0 x-pred is tame.
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, feats: List[torch.Tensor], grid: Tuple[int, int, int]) -> torch.Tensor:
        f, h, w = (int(grid[0]), int(grid[1]), int(grid[2]))
        ms = []
        for i, x in enumerate(feats):
            # x: (B, n_track=f*h*w, dim) -> (B*f, dim, h, w)
            b = x.shape[0]
            # FP32 head (vggt-omega runs DenseHead autocast-disabled). Caller passes fp32
            # feats and keeps these params fp32, so .float() is consistent (no mixed dtype).
            x = self.norm(x.float())
            x = x.reshape(b * f, h, w, -1).permute(0, 3, 1, 2).contiguous()
            x = self.projects[i](x)
            x = self.resize_layers[i](x)
            ms.append(x)
        l1, l2, l3, l4 = (self.layer_rn[0](ms[0]), self.layer_rn[1](ms[1]),
                          self.layer_rn[2](ms[2]), self.layer_rn[3](ms[3]))
        out = self.refinenet4(l4, size=l3.shape[2:])
        out = self.refinenet3(out, l3, size=l2.shape[2:])
        out = self.refinenet2(out, l2, size=l1.shape[2:])
        out = self.refinenet1(out, l1, size=l1.shape[2:])
        out = self.proj(out)                                   # (B*f, out_dim*shuffle^2, gh, gw)
        out = F.pixel_shuffle(out, self.shuffle)               # (B*f, out_dim, H, W)
        out = out.reshape(-1, f, self.out_dim, out.shape[-2], out.shape[-1])  # (B,f,out_dim,H,W)
        return out.permute(0, 2, 1, 3, 4).contiguous()         # (B, out_dim, f, H, W)


def _demo():
    import torch as _t
    B, f, h, w, dim = 1, 3, 8, 8, 64
    feats = [_t.randn(B, f * h * w, dim) for _ in range(4)]
    head = TrackDPTHead(dim_in=dim, dpt_patch_size=32, out_dim=3, features=32, out_channels=(32, 64, 96, 96))
    y = head(feats, (f, h, w))
    assert y.shape == (B, 3, f, 32 * 8, 32 * 8), y.shape   # 8*4=32 grid? -> H = h*patch = 8*32=256
    # zero-init proj -> step-0 output is exactly 0
    assert _t.allclose(y, _t.zeros_like(y)), y.abs().max().item()
    print("OK", tuple(y.shape), "zero-init verified")


if __name__ == "__main__":
    _demo()
