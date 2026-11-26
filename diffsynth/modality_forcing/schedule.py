"""Per-modality flow-matching timestep schedules for joint depth + 3D-track (Modality Forcing).

Ported/adapted from modality-forcing/flux_rgbd/depth/schedule.py (World Labs, Apache-2.0). Their RGB/depth
pair -> our depth/track pair. JiT convention here: t=1 is DATA, t=0 is NOISE (so "hold clean" = t=1, full
noise = t=0), matching diffsynth/diffusion/jit_schedule.py. (Their FLUX code uses the opposite; we flip.)

- training: each modality gets an INDEPENDENT logit-normal t (this is what makes any inference permutation
  work). `sample_train_timesteps`.
- sampling: `rollout_timesteps` walks both modalities t: 1->0 (data->noise reversed at inference), warped by
  the SD3/FLUX shift; modes joint / d2t (depth clean) / t2d (track clean); `log2_alpha` tilts depth-first vs
  track-first in joint mode.

Self-test: `python -m diffsynth.modality_forcing.schedule`.
"""
from __future__ import annotations

import dataclasses
import math
from typing import Literal

import torch
from torch import Tensor

Mode = Literal["joint", "d2t", "t2d"]


@dataclasses.dataclass
class MFScheduleConfig:
    depth_shift_mu: float = 0.0
    depth_shift_sigma: float = 1.0
    track_shift_mu: float = 0.0
    track_shift_sigma: float = 1.0
    # training-time logit-normal (JiT) per-modality t sampler params
    train_t_mu: float = -0.8
    train_t_sigma: float = 0.8


def _shift(mu: float, sigma: float, t: Tensor) -> Tensor:
    # t in (0,1); larger mu -> noisier. guard the endpoints.
    t = t.clamp(1e-6, 1.0 - 1e-6)
    return math.exp(mu) / (math.exp(mu) + (1.0 / t - 1.0) ** sigma)


def _f_alpha(t: Tensor, alpha: float) -> Tensor:
    """Möbius warp f(t)=alpha*t/(1+(alpha-1)*t); fixes 0 and 1."""
    return (alpha * t) / (1.0 + (alpha - 1.0) * t)


def sample_train_timesteps(batch: int, cfg: MFScheduleConfig, *, device=None, dtype=torch.float32):
    """INDEPENDENT per-modality training t (JiT logit-normal, t=1 data). Returns (t_depth, t_track) (B,)."""
    def _one():
        return torch.sigmoid(torch.randn(batch, device=device, dtype=dtype) * cfg.train_t_sigma + cfg.train_t_mu)
    return _one(), _one()


def rollout_timesteps(cfg: MFScheduleConfig, num_steps: int, *, mode: Mode = "joint",
                      log2_alpha: float | None = None, device=None, dtype=torch.float32):
    """Return (t_depth, t_track), each (num_steps+1,), walking DATA->NOISE order reversed for sampling
    (we step t: 0->1 is noise->data, so the sampler ascends). Held-clean modality is pinned at t=1."""
    if num_steps < 1:
        raise ValueError(f"num_steps must be >= 1; got {num_steps}")
    linear = torch.linspace(0.0, 1.0, num_steps + 1, device=device, dtype=dtype)  # JiT: 0 noise -> 1 data
    t_depth = _shift(cfg.depth_shift_mu, cfg.depth_shift_sigma, linear)
    t_track = _shift(cfg.track_shift_mu, cfg.track_shift_sigma, linear)
    if mode == "d2t":                              # depth clean -> condition track on it
        t_depth = torch.ones_like(t_depth)
    elif mode == "t2d":                            # track clean -> condition depth on it
        t_track = torch.ones_like(t_track)
    elif mode == "joint":
        if log2_alpha is not None:                 # JiT t=1=data: alpha>1 raises track t (track resolves
            t_track = _f_alpha(t_depth, 2.0 ** log2_alpha)  # first -> cleaner depth follows); alpha<1 depth-first
    else:
        raise ValueError(f"unknown mode {mode!r}; expected joint / d2t / t2d")
    return t_depth, t_track


def _selftest():
    cfg = MFScheduleConfig()
    td, tt = sample_train_timesteps(1000, cfg)
    assert td.shape == (1000,) and (td > 0).all() and (td < 1).all(), "train t out of (0,1)"
    assert abs(float((td - tt).abs().mean()) - 0.0) > 1e-3, "depth/track train t must be INDEPENDENT (differ)"
    for mode in ("joint", "d2t", "t2d"):
        td, tt = rollout_timesteps(cfg, 50, mode=mode)
        assert td.shape == (51,) and tt.shape == (51,)
        if mode == "d2t":
            assert torch.allclose(td, torch.ones_like(td)), "d2t: depth must be pinned clean (t=1)"
        if mode == "t2d":
            assert torch.allclose(tt, torch.ones_like(tt)), "t2d: track must be pinned clean (t=1)"
    td, tt = rollout_timesteps(cfg, 50, mode="joint", log2_alpha=1.0)   # alpha=2 (JiT t=1=data): track t raised
    assert (tt >= td - 1e-5).all(), "log2_alpha=1 should raise track t (track resolves first)"
    print("schedule self-test OK: independent train t; d2t/t2d pin clean; log2_alpha tilts.")


if __name__ == "__main__":
    _selftest()
