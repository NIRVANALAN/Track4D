from __future__ import annotations

import torch


def ensure_v2v_target_latent_token(
    dit: torch.nn.Module,
    *,
    channels: int,
    init_std: float = 0.0,
) -> torch.nn.Parameter:
    if dit is None:
        raise ValueError("learned V2V target latent requires a DiT module")
    channels = int(channels)
    if channels <= 0:
        raise ValueError(f"channels must be positive, got {channels}")

    existing = getattr(dit, "v2v_target_latent_token", None)
    if isinstance(existing, torch.nn.Parameter):
        if int(existing.shape[1]) != channels:
            raise ValueError(
                "Existing v2v_target_latent_token channel mismatch: "
                f"token={tuple(existing.shape)} vs channels={channels}"
            )
        return existing

    param = torch.nn.Parameter(torch.zeros(1, channels, 1, 1, 1, dtype=torch.float32))
    if float(init_std) > 0:
        torch.nn.init.normal_(param, mean=0.0, std=float(init_std))
    dit.register_parameter("v2v_target_latent_token", param)
    return param


def make_v2v_target_latents(
    dit: torch.nn.Module,
    reference: torch.Tensor,
    *,
    mode: str = "gaussian",
    init_std: float = 0.0,
    noise_std: float = 0.0,
) -> torch.Tensor:
    mode = str(mode or "gaussian").strip().lower()
    if mode in {"gaussian", "noise", "random"}:
        return torch.randn_like(reference)
    if mode not in {"learned", "learned_token"}:
        raise ValueError(f"Unsupported v2v_target_latent_init_mode={mode!r}")

    token = ensure_v2v_target_latent_token(
        dit,
        channels=int(reference.shape[1]),
        init_std=float(init_std),
    )
    target = token.to(device=reference.device, dtype=reference.dtype).expand_as(reference)
    if float(noise_std) > 0:
        target = target + torch.randn_like(reference) * float(noise_std)
    return target
