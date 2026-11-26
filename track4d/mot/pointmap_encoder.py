"""Spatial-only normalized-XYZ encoder; no coordinate or feature normalization."""
import torch
from torch import nn


class PointMapPatchEncoder(nn.Module):
    """[B,3,T,H,W] -> [B,48,T,H/16,W/16], independently per frame."""

    def __init__(self):
        super().__init__()
        self.patch_projection = nn.Conv2d(3, 128, 16, 16, bias=False)
        self.channel_projection = nn.Conv2d(128, 48, 1, bias=True)

    def forward(self, points):
        if points.ndim != 5 or points.shape[1] != 3:
            raise ValueError("expected normalized XYZ [B,3,T,H,W]")
        b, _, t, h, w = points.shape
        if h % 16 or w % 16:
            raise ValueError("pointmap height and width must be divisible by 16")
        frames = points.transpose(1, 2).reshape(b * t, 3, h, w)
        features = self.channel_projection(self.patch_projection(frames))
        return features.reshape(b, t, 48, h // 16, w // 16).transpose(1, 2)
