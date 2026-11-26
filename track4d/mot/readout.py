"""Four motion-expert taps -> spatial Omega-DPT -> residual XYZ.

The recovery1000 model explicitly selects identity activation, a separate
visibility branch, and ``hard_zero_query=False``. Its query residual is learned,
not forced to zero. Legacy hard-zero composition is an opt-in utility retained
for experiments; it is not the released checkpoint's inference contract.

DPT upsamples space only. Framewise RGB VAE encoding preserves one latent
timestamp per image, so no temporal interpolation or Conv3D is used here.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

# Historical hard-zero arm metadata, not recovery1000's model contract.
LINEAR_RESIDUAL_CONTRACT = {
    "head_activation": "identity",
    "output_space": "linear_canonical_residual",
    "signed_expm1": False,
    "confidence_weighting": False,
    "dynamic_weighting": False,
    "query_residual": "hard_zero",
    "temporal_upsampling": "none",
}

RESIDUAL_ACTIVATIONS = ("identity", "signed_expm1")

# exp(30) is ~1e13 residual units; far past any normalized gauge, far below the
# fp32 overflow at ~88 that turns the untaken torch.where branch into a NaN.
_SIGNED_EXPM1_MAX = 30.0


def decode_residual(raw: Tensor, activation: str) -> Tensor:
    """Decode the DPT XYZ logits without changing its checkpoint topology.

    ``signed_expm1`` is the exact 4RC ``inv_log`` head activation:
    ``sign(x) * (exp(abs(x)) - 1)``.  Its derivative at zero is one, so it is
    compatible with the registered zero-initialized projection.
    """
    mode = str(activation)
    if mode == "identity":
        return raw
    if mode == "signed_expm1":
        # ``sign(x) * expm1(abs(x))`` is numerically equal but PyTorch gives it
        # zero derivative at x=0.  The branch form preserves 4RC's value while
        # giving the zero-initialized DPT projection the correct unit gradient.
        #
        # ``torch.where`` evaluates BOTH branches, so an unclamped magnitude
        # makes the untaken branch overflow to inf; its local derivative is
        # then -inf and ``inf * 0`` poisons backward with NaN even though the
        # forward value is correct.  Clamp the argument, not the result.
        bounded = raw.clamp(-_SIGNED_EXPM1_MAX, _SIGNED_EXPM1_MAX)
        return torch.where(bounded >= 0, torch.expm1(bounded), -torch.expm1(-bounded))
    raise ValueError(
        f"residual_activation must be one of {RESIDUAL_ACTIVATIONS}, got {mode!r}"
    )


def compose_absolute_from_residual(
    residual_bthw3: Tensor, query_pointmap_b3hw: Tensor, query_index: int
) -> tuple[Tensor, Tensor]:
    """Hard-zero the query residual, then anchor it: ``P_hat_t = P_q + Delta_t``.

    Returns ``(delta, absolute)``.  The zeroing is applied to the *tensor*, not
    merely supervised, so the query row cannot drift and cannot contribute a
    gradient through the anchor.
    """
    if residual_bthw3.ndim != 5 or int(residual_bthw3.shape[-1]) != 3:
        raise ValueError(f"residual must be (B,T,H,W,3), got {tuple(residual_bthw3.shape)}")
    batch, frames, height, width, _ = (int(v) for v in residual_bthw3.shape)
    if tuple(query_pointmap_b3hw.shape) != (batch, 3, height, width):
        raise ValueError(
            f"query pointmap must be {(batch, 3, height, width)}, got "
            f"{tuple(query_pointmap_b3hw.shape)}"
        )
    if not 0 <= int(query_index) < frames:
        raise ValueError(f"query_index={query_index} outside T={frames}")
    keep = torch.ones(
        (1, frames, 1, 1, 1), device=residual_bthw3.device, dtype=residual_bthw3.dtype
    )
    keep[:, int(query_index)] = 0.0
    delta = residual_bthw3 * keep
    query = query_pointmap_b3hw.permute(0, 2, 3, 1).unsqueeze(1)  # (B,1,H,W,3)
    return delta, query + delta


class TrackCraftOmegaDPTAdapter(nn.Module):
    """Four row taps -> optional projectors -> Omega-DPT -> linear residual XYZ.

    ``tap_dim`` is the motion expert width (1024 for recovery1000).
    ``patch_size`` is the pixel-to-token ratio: the /16 spatial encoder and
    /2 transformer patch embedding give 32 for this model. It is checked
    against actual image/grid shapes on every forward.

    ``projector_dim`` optionally adds per-tap linear projections. Recovery1000
    does not use them. Constructor defaults preserve older experiments; the
    release model supplies all checkpoint-specific choices explicitly.
    """

    def __init__(
        self,
        *,
        tap_dim: int = 1536,
        patch_size: int = 16,
        features: int = 256,
        out_channels=(256, 512, 1024, 1024),
        projector_dim: int | None = None,
        visibility_head: bool = False,
        separate_visibility_head: bool = False,
        hard_zero_query: bool = True,
        residual_activation: str = "identity",
    ) -> None:
        super().__init__()
        from .dense_head import build_dense_head

        self.tap_dim = int(tap_dim)
        self.patch_size = int(patch_size)
        self.visibility_head = bool(visibility_head)
        self.separate_visibility_head = bool(separate_visibility_head)
        if self.separate_visibility_head and not self.visibility_head:
            raise ValueError("separate visibility head requires confidence head")
        self.hard_zero_query = bool(hard_zero_query)
        if str(residual_activation) not in RESIDUAL_ACTIVATIONS:
            raise ValueError(
                "residual_activation must be one of "
                f"{RESIDUAL_ACTIVATIONS}, got {residual_activation!r}"
            )
        self.residual_activation = str(residual_activation)
        if projector_dim is None:
            self.projectors = None
            head_dim_in = self.tap_dim
        else:
            head_dim_in = int(projector_dim)
            self.projectors = nn.ModuleList(
                [nn.Linear(self.tap_dim, head_dim_in) for _ in range(4)]
            )
        self.head = build_dense_head(
            dim_in=head_dim_in,
            patch_size=self.patch_size,
            features=int(features),
            out_channels=[int(v) for v in out_channels],
            visibility_head=self.visibility_head,
            separate_visibility_head=self.separate_visibility_head,
        )
        # A zero-initialised output projection makes the model start at exactly
        # the zero-motion predictor.  That is the reference point every TC1
        # metric is quoted against, so starting anywhere else would make the
        # early curve uninterpretable.
        nn.init.zeros_(self.head.proj.weight)
        if self.head.proj.bias is not None:
            nn.init.zeros_(self.head.proj.bias)
        if not self.visibility_head:
            self.head.proj_conf.requires_grad_(False)

    def forward(
        self,
        row_taps,
        images_bt3hw: Tensor,
        query_pointmap_b3hw: Tensor,
        query_index: int,
    ):
        if len(row_taps) != 4:
            raise ValueError(f"Omega-DPT requires four row taps, got {len(row_taps)}")
        batch, frames, patches, channels = (int(v) for v in row_taps[0].shape)
        if channels != self.tap_dim:
            raise ValueError(
                f"row taps carry {channels} channels, expected tap_dim={self.tap_dim}"
            )
        if images_bt3hw.ndim != 5 or int(images_bt3hw.shape[2]) != 3:
            raise ValueError(
                f"images must be (B,T,3,H,W), got {tuple(images_bt3hw.shape)}"
            )
        if int(images_bt3hw.shape[1]) != frames:
            raise ValueError(
                "one row tap frame must correspond to one RGB frame "
                f"(taps T={frames}, images T={int(images_bt3hw.shape[1])}); "
                "TrackCraft encodes framewise, so any mismatch means temporal "
                "compression leaked into the control"
            )
        height, width = int(images_bt3hw.shape[3]), int(images_bt3hw.shape[4])
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(
                f"{height}x{width} is not divisible by patch_size={self.patch_size}"
            )
        if (height // self.patch_size) * (width // self.patch_size) != patches:
            raise ValueError(
                f"row grid carries {patches} patches but {height}x{width} at "
                f"patch_size={self.patch_size} implies "
                f"{(height // self.patch_size) * (width // self.patch_size)}"
            )

        taps = [tap.float() for tap in row_taps]
        if self.projectors is not None:
            taps = [projector(tap) for projector, tap in zip(self.projectors, taps)]

        # The vendored Omega/VGGT DenseHead has an explicit FP32 output contract;
        # an outer BF16 autocast would otherwise recast its final projection.
        with torch.autocast(device_type=taps[0].device.type, enabled=False):
            head_output = self.head(
                taps,
                images_bt3hw.float(),
                patch_token_start=0,
                frames_chunk_size=None,
            )
        raw, confidence = head_output[:2]
        visibility_logits = (
            head_output[2] if self.separate_visibility_head else
            (confidence if self.visibility_head else None)
        )
        raw = decode_residual(raw, self.residual_activation)
        if self.hard_zero_query:
            delta, absolute = compose_absolute_from_residual(
                raw, query_pointmap_b3hw, query_index
            )
        else:
            # The native TrackCraft objective retains the zero-valued query
            # target but does not hard-code the model output to zero.  The
            # matched TC-Omega calibration therefore keeps the query row
            # learnable; ``hard_zero_query=True`` remains the preregistered
            # TC1 residual-capacity contract.
            delta = raw
            query = query_pointmap_b3hw.permute(0, 2, 3, 1).unsqueeze(1)
            absolute = query + delta
        return {
            "delta": delta,
            "absolute": absolute,
            "confidence_logits": confidence if self.visibility_head else None,
            "visibility_logits": visibility_logits,
            "contract": {
                **LINEAR_RESIDUAL_CONTRACT,
                "head_activation": self.residual_activation,
                "output_space": (
                    "signed_expm1_canonical_residual"
                    if self.residual_activation == "signed_expm1"
                    else "linear_canonical_residual"
                ),
                "signed_expm1": self.residual_activation == "signed_expm1",
                "query_residual": (
                    "hard_zero" if self.hard_zero_query else "supervised_zero"
                ),
            },
        }


__all__ = [
    "LINEAR_RESIDUAL_CONTRACT",
    "TrackCraftOmegaDPTAdapter",
    "compose_absolute_from_residual",
    "decode_residual",
    "RESIDUAL_ACTIVATIONS",
]
