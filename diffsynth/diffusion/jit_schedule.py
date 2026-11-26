"""JiT / MiniT2I flow-matching schedule.

Mimics geo4d_360/minit2i-torch (MiniT2IFlowMatchScheduler) and geo4d_360/JiT/denoiser.py:
  * timestep ~ LOGIT-NORMAL: t = sigmoid(randn * sigma + mu)   (MiniT2I mu=-0.8, sigma=0.8)
  * rectified flow forward:   x_t = t * x0 + (1 - t) * (noise * noise_scale)
  * x-prediction model, velocity loss: v_pred=(x0_pred-x_t)/(1-t), v=(x0-x_t)/(1-t).

This is selectable next to the Wan scheduler (loss flag track_jit_schedule={wan,jit}). Note JiT's t
orientation is opposite of the Wan sigma convention: t=0 is pure noise, t=1 is data.
"""
from __future__ import annotations

import torch


class JiTSchedule:
    def __init__(
        self,
        t_lognorm_mu: float = -0.8,
        t_lognorm_sigma: float = 0.8,
        noise_scale: float = 1.0,
        zero_t_prob: float = 0.0,
    ):
        self.t_lognorm_mu = float(t_lognorm_mu)
        self.t_lognorm_sigma = float(t_lognorm_sigma)
        self.noise_scale = float(noise_scale)
        self.zero_t_prob = float(zero_t_prob)
        if not (0.0 <= self.zero_t_prob <= 1.0):
            raise ValueError(f"zero_t_prob must be in [0,1], got {self.zero_t_prob}")

    def sample_t(self, batch_size, device, dtype=torch.float32, generator=None):
        z = torch.randn(batch_size, device=device, dtype=torch.float32, generator=generator)
        t = torch.sigmoid(z * self.t_lognorm_sigma + self.t_lognorm_mu)
        if self.zero_t_prob > 0.0:
            zero_mask = torch.rand(batch_size, device=device, dtype=torch.float32, generator=generator) < self.zero_t_prob
            t = torch.where(zero_mask, torch.zeros_like(t), t)
        return t.to(dtype=dtype)

    def add_noise(self, x0, noise, t):
        """JiT rectified flow: x_t = t*x0 + (1-t)*noise. t is (B,); noise already carries noise_scale."""
        s = t.reshape(t.shape[0], *([1] * (x0.ndim - 1))).to(x0.dtype)
        return s * x0 + (1.0 - s) * noise

    def training_weight(self, t, mode: str = "velocity_equiv", eps: float = 0.05):
        """x-pred -> velocity-equivalent weight 1/(1-t)^2; else 1."""
        if mode in ("velocity_equiv", "velocity_pure"):
            denom = (1.0 - t).clamp_min(eps)
            return 1.0 / (denom * denom)
        return torch.ones_like(t)


if __name__ == "__main__":  # ponytail: one runnable check
    sch = JiTSchedule()
    t = sch.sample_t(100000, "cpu")
    assert (t > 0).all() and (t < 1).all(), "logit-normal t must be in (0,1)"
    # mu=-0.8 -> median sigmoid(-0.8) ~ 0.31
    assert abs(t.median().item() - 0.31) < 0.02, t.median().item()
    x0 = torch.zeros(4, 3); noise = torch.ones(4, 3)
    tt = torch.tensor([0.0, 0.5, 1.0, 0.25])
    xt = sch.add_noise(x0, noise, tt)
    assert torch.allclose(xt[:, 0], 1.0 - tt), "x_t at x0=0,noise=1 must equal 1-t"
    sch0 = JiTSchedule(zero_t_prob=0.1)
    t0 = sch0.sample_t(100000, "cpu")
    zfrac = (t0 == 0).float().mean().item()
    assert abs(zfrac - 0.1) < 0.02, zfrac
    print("JiTSchedule OK; t.median=", round(t.median().item(), 3))
