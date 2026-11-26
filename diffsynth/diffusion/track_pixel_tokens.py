from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor, nn


_KNOWN_STAGES = frozenset(
    {
        "none",
        "contract",
        "unit_mean_norm",
        "signed_log_ratio",
    }
)


@dataclasses.dataclass(frozen=True)
class TrackPixelConfig:
    """Pixel-space tracking tokenization config.

    The default is Track4D/TrackCraft3r-style difference-of-logs, not the
    modality-forcing depth unit-mean contract. The latter remains available as
    an opt-in normalization stage for depth-like positive scalar ablations.
    """

    normalize_mode: tuple[str, ...] | str = ("signed_log_ratio",)
    patch_size: int = 16
    log_scale: float = 6.0
    value_scale: float = 1.0

    def __post_init__(self) -> None:
        stages = self.normalize_mode
        if isinstance(stages, str):
            stages = (stages,)
            object.__setattr__(self, "normalize_mode", stages)
        unknown = set(stages) - _KNOWN_STAGES
        if unknown:
            raise ValueError(f"unknown track pixel normalize stages {sorted(unknown)}")
        if self.patch_size <= 0:
            raise ValueError(f"patch_size must be > 0, got {self.patch_size}")
        if self.log_scale <= 0:
            raise ValueError(f"log_scale must be > 0, got {self.log_scale}")
        if self.value_scale <= 0:
            raise ValueError(f"value_scale must be > 0, got {self.value_scale}")


def _signed_log1p(x: Tensor) -> Tensor:
    return torch.sign(x) * torch.log1p(x.abs())


def _signed_expm1(x: Tensor) -> Tensor:
    return torch.sign(x) * torch.expm1(x.abs())


def _contract_vectors(x: Tensor) -> Tensor:
    mag = x.norm(dim=1, keepdim=True)
    safe = mag.clamp_min(1e-12)
    scale = torch.where(mag <= 1.0, torch.ones_like(mag), (2.0 - 1.0 / safe) / safe)
    return x * scale


def _inv_contract_vectors(x: Tensor) -> Tensor:
    mag_sq = x.square().sum(dim=1, keepdim=True).clamp_min(1.0)
    return x / (2.0 * mag_sq.sqrt() - mag_sq).clamp_min(1e-12)


def _coerce_mask(mask: Tensor | None, target: Tensor) -> Tensor | None:
    if mask is None:
        return None
    if mask.ndim == 4:
        mask = mask[:, None]
    if mask.ndim != 5:
        raise ValueError(f"valid_mask must be Bx1xTxHxW or BxTxHxW, got {tuple(mask.shape)}")
    if mask.shape[0] != target.shape[0] or mask.shape[2:] != target.shape[2:]:
        raise ValueError(f"valid_mask shape {tuple(mask.shape)} does not match target {tuple(target.shape)}")
    return mask.to(device=target.device, dtype=torch.bool)


def _masked_mean_norm(x: Tensor, valid_mask: Tensor | None) -> Tensor:
    norm = x.norm(dim=1, keepdim=True)
    if valid_mask is None:
        return norm.flatten(1).mean(dim=1).view(-1, 1, 1, 1, 1).clamp_min(1e-12)
    valid = valid_mask.to(dtype=norm.dtype)
    denom = valid.flatten(1).sum(dim=1).view(-1, 1, 1, 1, 1).clamp_min(1.0)
    return (norm * valid).flatten(1).sum(dim=1).view(-1, 1, 1, 1, 1).div(denom).clamp_min(1e-12)


def _patchify_spatial(x: Tensor, patch_size: int) -> Tensor:
    b, c, t, h, w = x.shape
    p = int(patch_size)
    if h % p != 0 or w % p != 0:
        raise ValueError(f"H/W must be divisible by patch_size={p}, got {(h, w)}")
    x = x.view(b, c, t, h // p, p, w // p, p)
    x = x.permute(0, 2, 3, 5, 4, 6, 1).contiguous()
    return x.view(b, t, h // p, w // p, p * p * c)


def _unpatchify_spatial(tokens: Tensor, patch_size: int, channels: int = 3) -> Tensor:
    if tokens.ndim != 5:
        raise ValueError(f"tokens must be BxTxHpWxCpatch, got {tuple(tokens.shape)}")
    b, t, h, w, cp = tokens.shape
    p = int(patch_size)
    expected = p * p * int(channels)
    if cp != expected:
        raise ValueError(f"token channel dimension must be {expected}, got {cp}")
    x = tokens.view(b, t, h, w, p, p, channels)
    x = x.permute(0, 6, 1, 2, 4, 3, 5).contiguous()
    return x.view(b, channels, t, h * p, w * p)


def _compressed_frame_count(num_frames: int, temporal_compression: int) -> int:
    tc = int(temporal_compression)
    if tc <= 0:
        raise ValueError(f"temporal_compression must be > 0, got {tc}")
    frames = int(num_frames)
    if frames <= 0:
        raise ValueError(f"num_frames must be > 0, got {frames}")
    if (frames - 1) % tc != 0:
        raise ValueError(
            f"Wan-compatible temporal compression expects a 4n+1-style frame count "
            f"(1 + n * temporal_compression); got num_frames={frames}, temporal_compression={tc}"
        )
    return 1 + (frames - 1) // tc


def _patchify_temporal_spatial(x: Tensor, patch_size: int, temporal_compression: int) -> Tensor:
    """Causal Wan-style temporal patchify plus spatial patchify.

    Frame 0 occupies compressed token 0 / phase 0. Later compressed tokens pack
    `temporal_compression` consecutive raw frames into the channel dimension:
    token 1 = frames [1..r], token 2 = [r+1..2r], ...
    """
    if x.ndim != 5:
        raise ValueError(f"x must be BxCxTxHxW, got {tuple(x.shape)}")
    b, c, t, h, w = x.shape
    p = int(patch_size)
    r = int(temporal_compression)
    t_comp = _compressed_frame_count(t, r)
    if h % p != 0 or w % p != 0:
        raise ValueError(f"H/W must be divisible by patch_size={p}, got {(h, w)}")
    grouped = x.new_zeros((b, c, t_comp, r, h, w))
    grouped[:, :, 0, 0] = x[:, :, 0]
    if t_comp > 1:
        grouped[:, :, 1:] = x[:, :, 1:].view(b, c, t_comp - 1, r, h, w)
    grouped = grouped.view(b, c, t_comp, r, h // p, p, w // p, p)
    grouped = grouped.permute(0, 2, 4, 6, 3, 5, 7, 1).contiguous()
    return grouped.view(b, t_comp, h // p, w // p, r * p * p * c)


def _unpatchify_temporal_spatial(
    tokens: Tensor,
    patch_size: int,
    temporal_compression: int,
    *,
    num_frames: int,
    channels: int = 3,
) -> Tensor:
    if tokens.ndim != 5:
        raise ValueError(f"tokens must be BxTcxHpWxCpatch, got {tuple(tokens.shape)}")
    b, t_comp, hp, wp, cp = tokens.shape
    p = int(patch_size)
    r = int(temporal_compression)
    c = int(channels)
    expected = r * p * p * c
    if cp != expected:
        raise ValueError(f"token channel dimension must be {expected}, got {cp}")
    expected_t = _compressed_frame_count(int(num_frames), r)
    if t_comp != expected_t:
        raise ValueError(f"token temporal length {t_comp} does not match num_frames={num_frames} -> {expected_t}")
    grouped = tokens.view(b, t_comp, hp, wp, r, p, p, c)
    grouped = grouped.permute(0, 7, 1, 4, 2, 5, 3, 6).contiguous()
    grouped = grouped.view(b, c, t_comp, r, hp * p, wp * p)
    x = grouped.new_empty((b, c, int(num_frames), hp * p, wp * p))
    x[:, :, 0] = grouped[:, :, 0, 0]
    if t_comp > 1:
        x[:, :, 1:] = grouped[:, :, 1:].reshape(b, c, int(num_frames) - 1, hp * p, wp * p)
    return x


def _as_scale(scale: Tensor | float | None, target: Tensor) -> Tensor:
    if scale is None:
        return torch.ones((target.shape[0], 1, 1, 1, 1), device=target.device, dtype=target.dtype)
    if not torch.is_tensor(scale):
        return torch.full((target.shape[0], 1, 1, 1, 1), float(scale), device=target.device, dtype=target.dtype)
    scale = scale.to(device=target.device, dtype=target.dtype)
    while scale.ndim < 5:
        scale = scale.view(*scale.shape, *([1] * (5 - scale.ndim)))
    return scale.clamp_min(1e-12)


def normalize_track_pixels(
    track: Tensor,
    config: TrackPixelConfig,
    *,
    anchor: Tensor | None = None,
    scale: Tensor | float | None = None,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Normalize a BxCxTxHxW dense tracking map before pixel tokenization."""
    if track.ndim != 5:
        raise ValueError(f"track must be BxCxTxHxW, got {tuple(track.shape)}")
    x = track
    mask = _coerce_mask(valid_mask, x)
    for stage in config.normalize_mode:
        if stage == "none":
            continue
        if stage == "unit_mean_norm":
            x = x / _masked_mean_norm(x, mask)
        elif stage == "contract":
            x = _contract_vectors(x)
        elif stage == "signed_log_ratio":
            if anchor is None:
                raise ValueError("signed_log_ratio normalization requires anchor")
            if anchor.shape != x.shape:
                raise ValueError(f"anchor shape {tuple(anchor.shape)} does not match track {tuple(x.shape)}")
            s = _as_scale(scale, x)
            x = (_signed_log1p(x / s) - _signed_log1p(anchor.to(device=x.device, dtype=x.dtype) / s)) * float(config.log_scale)
        else:  # pragma: no cover - guarded by config validation
            raise ValueError(f"unsupported normalization stage {stage!r}")
    if config.value_scale != 1.0:
        x = x * float(config.value_scale)
    return x


def denormalize_track_pixels(
    normalized: Tensor,
    config: TrackPixelConfig,
    *,
    anchor: Tensor | None = None,
    scale: Tensor | float | None = None,
    undo_normalization: bool = True,
) -> Tensor:
    if not undo_normalization:
        return normalized
    x = normalized
    if config.value_scale != 1.0:
        x = x / float(config.value_scale)
    for stage in reversed(config.normalize_mode):
        if stage in {"none", "unit_mean_norm"}:
            continue
        if stage == "contract":
            x = _inv_contract_vectors(x)
        elif stage == "signed_log_ratio":
            if anchor is None:
                raise ValueError("signed_log_ratio denormalization requires anchor")
            if anchor.shape != x.shape:
                raise ValueError(f"anchor shape {tuple(anchor.shape)} does not match normalized {tuple(x.shape)}")
            s = _as_scale(scale, x)
            anchor_log = _signed_log1p(anchor.to(device=x.device, dtype=x.dtype) / s)
            x = _signed_expm1((x / float(config.log_scale)) + anchor_log) * s
        else:  # pragma: no cover
            raise ValueError(f"unsupported normalization stage {stage!r}")
    return x


def encode_track_tokens(
    track: Tensor,
    config: TrackPixelConfig,
    *,
    anchor: Tensor | None = None,
    scale: Tensor | float | None = None,
    valid_mask: Tensor | None = None,
) -> Tensor:
    normalized = normalize_track_pixels(track, config, anchor=anchor, scale=scale, valid_mask=valid_mask)
    return _patchify_spatial(normalized, config.patch_size)


def decode_track_tokens(
    tokens: Tensor,
    config: TrackPixelConfig,
    *,
    anchor: Tensor | None = None,
    scale: Tensor | float | None = None,
    undo_normalization: bool = True,
    channels: int = 3,
) -> Tensor:
    normalized = _unpatchify_spatial(tokens, config.patch_size, channels=channels)
    return denormalize_track_pixels(
        normalized,
        config,
        anchor=anchor,
        scale=scale,
        undo_normalization=undo_normalization,
    )


def _local_neighborhood_tokens(feat: Tensor, kernel_size: int) -> Tensor:
    """Return local spatial neighborhoods as true neighbor tokens.

    Args:
        feat: BxDxTxHxW feature grid.
        kernel_size: odd spatial neighborhood size.

    Returns:
        Tensor shaped (B*T*H*W, kernel_size*kernel_size, D), where each K/V
        token is one spatial neighbor vector and token order is row-major over
        the local window.
    """
    if feat.ndim != 5:
        raise ValueError(f"feat must be BxDxTxHxW, got {tuple(feat.shape)}")
    if kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd integer, got {kernel_size}")
    b, d, t, h, w = feat.shape
    feat_bt = feat.permute(0, 2, 1, 3, 4).reshape(b * t, d, h, w)
    unfolded = F.unfold(feat_bt, kernel_size=kernel_size, padding=kernel_size // 2)
    return (
        unfolded.transpose(1, 2)
        .reshape(b * t * h * w, d, kernel_size * kernel_size)
        .transpose(1, 2)
        .contiguous()
    )


class AttentionTrackDetokenizer(nn.Module):
    """Attention-based latent-grid to dense pixel tracking decoder.

    This mirrors the modality-forcing depth branch at the important interface:
    a token-grid stream predicts clean pixel-space tracking tokens. It is kept
    as a small opt-in module so legacy Wan VAE decode and latent diffusion runs
    are unaffected.
    """

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int = 3,
        patch_size: int = 8,
        hidden_dim: int = 256,
        num_heads: int = 8,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        if in_channels <= 0:
            raise ValueError(f"in_channels must be > 0, got {in_channels}")
        if out_channels <= 0:
            raise ValueError(f"out_channels must be > 0, got {out_channels}")
        if patch_size <= 0:
            raise ValueError(f"patch_size must be > 0, got {patch_size}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be > 0, got {hidden_dim}")
        if num_heads <= 0 or hidden_dim % num_heads != 0:
            raise ValueError(f"num_heads must divide hidden_dim, got hidden={hidden_dim} heads={num_heads}")
        self.patch_size = int(patch_size)
        self.out_channels = int(out_channels)
        self.input_proj = nn.Conv3d(int(in_channels), int(hidden_dim), kernel_size=1)
        self.local_attention_kernel = 3
        self.pixel_queries = nn.Parameter(torch.zeros(self.patch_size * self.patch_size, int(hidden_dim)))
        nn.init.normal_(self.pixel_queries, std=0.02)
        self.attn = nn.MultiheadAttention(int(hidden_dim), int(num_heads), dropout=float(dropout), batch_first=True)
        self.norm = nn.LayerNorm(int(hidden_dim))
        self.out = nn.Linear(int(hidden_dim), int(out_channels))

    def forward(self, latents: Tensor, *, output_size: Sequence[int] | None = None) -> Tensor:
        if latents.ndim != 5:
            raise ValueError(f"latents must be BxCxTxHxW, got {tuple(latents.shape)}")
        b, _c, t, h, w = latents.shape
        feat = self.input_proj(latents)
        hidden = int(feat.shape[1])
        feat_bt = feat.permute(0, 2, 1, 3, 4).reshape(b * t, hidden, h, w)
        kernel = self.local_attention_kernel
        local_tokens = _local_neighborhood_tokens(feat, kernel_size=kernel)
        center_tokens = feat_bt.permute(0, 2, 3, 1).reshape(b * t * h * w, hidden)
        queries = self.pixel_queries.to(device=latents.device, dtype=feat.dtype).unsqueeze(0)
        queries = queries.expand(local_tokens.shape[0], -1, -1) + center_tokens.unsqueeze(1)
        decoded, _ = self.attn(queries, local_tokens, local_tokens, need_weights=False)
        decoded = self.out(self.norm(decoded))
        p = self.patch_size
        decoded = decoded.view(b, t, h, w, p, p, self.out_channels)
        decoded = decoded.permute(0, 6, 1, 2, 4, 3, 5).contiguous()
        decoded = decoded.view(b, self.out_channels, t, h * p, w * p)
        if output_size is not None and tuple(decoded.shape[-2:]) != tuple(int(x) for x in output_size):
            bt = b * t
            resized = decoded.permute(0, 2, 1, 3, 4).reshape(bt, self.out_channels, decoded.shape[-2], decoded.shape[-1])
            resized = F.interpolate(resized, size=tuple(int(x) for x in output_size), mode="bilinear", align_corners=False)
            decoded = resized.view(b, t, self.out_channels, int(output_size[0]), int(output_size[1]))
            decoded = decoded.permute(0, 2, 1, 3, 4).contiguous()
        return decoded


def encode_track_token_target(
    track: Tensor,
    config: TrackPixelConfig,
    *,
    anchor: Tensor | None = None,
    scale: Tensor | float | None = None,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Deterministic pixel-token diffusion target (modality-forcing depth-token analog).

    Normalizes (signed_log_ratio K6 by default) + patchifies a dense BxCxTxHxW
    track into a *channel-first* token grid

        B x (patch*patch*C) x T x (H/patch) x (W/patch)

    ready to be diffused by the DiT in place of a Wan VAE latent. This is the
    encode side that lets the DiT operate in tracking-token space (true
    modality-forcing flow) rather than VAE-latent space. Pairs with
    `decode_track_token_target`.
    """
    tokens = encode_track_tokens(track, config, anchor=anchor, scale=scale, valid_mask=valid_mask)
    # (B, T, Hp, Wp, patch*patch*C) -> (B, patch*patch*C, T, Hp, Wp)
    return tokens.permute(0, 4, 1, 2, 3).contiguous()


def decode_track_token_target(
    token_target: Tensor,
    config: TrackPixelConfig,
    *,
    anchor: Tensor | None = None,
    scale: Tensor | float | None = None,
    undo_normalization: bool = True,
    channels: int = 3,
) -> Tensor:
    """Inverse of `encode_track_token_target` -> dense BxCxTxHxW track."""
    if token_target.ndim != 5:
        raise ValueError(f"token_target must be Bx(P*P*C)xTxHpxWp, got {tuple(token_target.shape)}")
    tokens = token_target.permute(0, 2, 3, 4, 1).contiguous()  # (B, T, Hp, Wp, P*P*C)
    return decode_track_tokens(
        tokens,
        config,
        anchor=anchor,
        scale=scale,
        undo_normalization=undo_normalization,
        channels=channels,
    )


def encode_temporal_compressed_track_token_target(
    track: Tensor,
    config: TrackPixelConfig,
    *,
    temporal_compression: int = 4,
    anchor: Tensor | None = None,
    scale: Tensor | float | None = None,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Wan-lattice track token target with causal temporal compression.

    The output is channel-first for diffusion:

        B x (temporal_compression * patch*patch*C) x T' x H/patch x W/patch

    where ``T' = 1 + (T - 1) // temporal_compression``. This is a linear,
    exactly invertible tokenizer for dense controls; sparse-data use still needs
    an explicit missing-data/noise strategy before training on partial labels.
    """
    normalized = normalize_track_pixels(track, config, anchor=anchor, scale=scale, valid_mask=valid_mask)
    tokens = _patchify_temporal_spatial(normalized, config.patch_size, int(temporal_compression))
    return tokens.permute(0, 4, 1, 2, 3).contiguous()


def decode_temporal_compressed_track_token_target(
    token_target: Tensor,
    config: TrackPixelConfig,
    *,
    num_frames: int,
    temporal_compression: int = 4,
    anchor: Tensor | None = None,
    scale: Tensor | float | None = None,
    undo_normalization: bool = True,
    channels: int = 3,
) -> Tensor:
    if token_target.ndim != 5:
        raise ValueError(
            "token_target must be Bx(temporal_compression*P*P*C)xTcxHpxWp, "
            f"got {tuple(token_target.shape)}"
        )
    tokens = token_target.permute(0, 2, 3, 4, 1).contiguous()
    normalized = _unpatchify_temporal_spatial(
        tokens,
        config.patch_size,
        int(temporal_compression),
        num_frames=int(num_frames),
        channels=channels,
    )
    return denormalize_track_pixels(
        normalized,
        config,
        anchor=anchor,
        scale=scale,
        undo_normalization=undo_normalization,
    )
