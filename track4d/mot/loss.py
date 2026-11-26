"""Masked residual objective shared by the Omega-DPT and MoT arms.

Upstream TrackCraft3R (``diffsynth/pipelines/wan_video_new.py::training_loss``,
byte-identical in the vendored tree) reduces with one global ratio::

    (mse * valid).sum() / (valid.sum() + 1e-6) * 10

That is ``batch_pooled`` here and stays the default, because it is what upstream
does and what the registered arms were launched with.

The pooled normalizer weights every sample by its own valid-pixel count. Kubric
is supervised on its dense foreground while PointOdyssey and DynamicReplica are
supervised only where sparse tracks scatter onto the grid -- order a few percent
of pixels -- so in a mixed 30/30/30 batch the denominator, and therefore the
gradient, is dominated by Kubric. ``per_sample`` normalizes each sample by its
own support first and then averages, which makes every clip contribute equally
regardless of how densely it is annotated.

``per_sample`` is a change to upstream's recipe, not a restoration of it. It is
a new experimental variable and must be set identically across any arms being
compared.
"""

from __future__ import annotations

import torch
from torch import Tensor

REDUCTIONS = ("batch_pooled", "per_sample")
OBJECTIVES = ("trackcraft_mse", "fourrc_track", "vdpm_pointmap")
VDPM_OUTPUT_MODES = (
    "direct_pointmap",
    "residual_target_anchor",
    "anchor_residual_legacy",
)


def vdpm_absolute_prediction(
    head_output: Tensor, query_pointmap: Tensor, output_mode: str,
) -> Tensor:
    """Return the absolute XYZ passed to the V-DPM pointmap objective.

    ``direct_pointmap`` is the V-DPM contract: the dense head predicts P_t
    itself. ``residual_target_anchor`` is residual inference: it composes the
    predicted Delta with the supplied source pointmap. During training its
    loss-side composition deliberately uses GT P_q instead (see
    ``vdpm_training_absolute_prediction``), so an imperfect source raster
    cannot corrupt the supervised residual. ``anchor_residual_legacy`` exists
    only to replay the earlier, invalid loss-side source-anchor composition.
    """
    if output_mode == "direct_pointmap":
        return head_output
    if output_mode in {"residual_target_anchor", "anchor_residual_legacy"}:
        if query_pointmap.ndim != 4 or query_pointmap.shape[:2] != head_output.shape[:2]:
            raise ValueError("query pointmap must be [B,3,H,W] for anchor residual")
        return head_output + query_pointmap.unsqueeze(2)
    raise ValueError(f"unknown vdpm_output_mode={output_mode!r}")


def vdpm_training_absolute_prediction(
    head_output: Tensor, target: Tensor, query_pointmap: Tensor, output_mode: str,
) -> Tensor:
    """Compose the tensor passed to the V-DPM point objective.

    For residual supervision, using ``G_q + Delta`` is exactly equivalent to
    supervising ``Delta`` against ``G_t-G_q`` while retaining V-DPM's
    confidence likelihood. It avoids treating the input source geometry as GT
    during training. Inference still uses ``A_q + Delta`` through
    :func:`vdpm_absolute_prediction`.
    """
    if output_mode == "direct_pointmap":
        return head_output
    if output_mode == "residual_target_anchor":
        if target.ndim != 5 or target.shape[:2] != head_output.shape[:2]:
            raise ValueError("target must be [B,3,T,H,W] for residual V-DPM")
        return head_output + target[:, :, :1]
    if output_mode == "anchor_residual_legacy":
        return vdpm_absolute_prediction(head_output, query_pointmap, output_mode)
    raise ValueError(f"unknown vdpm_output_mode={output_mode!r}")


@torch.no_grad()
def pointmap_target_audit(target: Tensor, valid: Tensor, *, pixel_delta: bool,
                         query: Tensor | None = None) -> list[dict]:
    """Separate position, true motion and the error of the supplied query anchor.

    Absolute XYZ norms are origin-dependent and must never be called motion.
    For residual targets the reference is the GT query used by the builder.
    For absolute targets, the supplied depth-derived query can differ from GT.
    This diagnostic never participates in the optimization graph.
    """
    if not pixel_delta and (query is None or query.shape != target[:, :, 0].shape):
        raise ValueError("absolute targets require query [B,3,H,W]")
    motion = target if pixel_delta else target - target[:, :, :1]
    fields = {"gt_motion": motion, "zero_motion_error": target if pixel_delta
              else target - query[:, :, None]}
    if not pixel_delta:
        fields["absolute_position"] = target
        fields["query_anchor_error"] = target[:, :, :1] - query[:, :, None]
    rows = []
    for b in range(target.shape[0]):
        row = {"valid": int(valid[b].sum()), "target_semantics":
               "residual" if pixel_delta else "absolute_pointmap"}
        for name, field in fields.items():
            mask = valid[b, :1] if name == "query_anchor_error" else valid[b]
            values = field[b].float().norm(dim=0)[mask.bool()]
            row[name] = (dict(mean=float(values.mean()), median=float(values.median()),
                              p95=float(torch.quantile(values, .95)), max=float(values.max()))
                         if values.numel() else None)
        rows.append(row)
    return rows


def dynamic_pixel_mask(motion_target: Tensor, valid: Tensor, threshold: float = 0.05) -> Tensor:
    """Trajectory-level dynamic membership, shared by the losses and diagnostics.

    ``motion_target`` is the [B,3,T,H,W] displacement field of the *target*
    (already query-subtracted).  A pixel counts as dynamic when its own track
    moves more than ``threshold`` at any time, so membership is a property of
    the trajectory rather than of a single frame.
    """
    magnitude = torch.linalg.vector_norm(motion_target.permute(0, 2, 3, 4, 1), dim=-1)
    valid_bool = valid.bool()
    # Invalid observations must not make a trajectory dynamic. A large
    # garbage/NaN value at an invalid target frame must not up-weight valid
    # frames in the same trajectory.
    magnitude = torch.where(valid_bool, magnitude, torch.zeros_like(magnitude))
    query_valid = valid_bool[:, :1]
    dynamic_trajectory = magnitude.amax(dim=1, keepdim=True) > float(threshold)
    dynamic_trajectory = dynamic_trajectory & query_valid
    return dynamic_trajectory.expand_as(valid_bool) & valid_bool


def _dynamic_weights(valid: Tensor, dynamic: Tensor | None, multiplier: float) -> Tensor:
    """4RC dynamic up-weighting: static pixels keep weight 1, moving ones ``m``.

    The weight enters the denominator too, so ``m`` changes the *relative*
    contribution of moving trajectories rather than the overall loss scale --
    unlike the x10 objective scale, which multiplies every valid coordinate.
    """
    weights = valid.float()
    if dynamic is None or float(multiplier) == 1.0:
        return weights
    if float(multiplier) < 1.0:
        raise ValueError(f"dynamic_multiplier must be >= 1, got {multiplier}")
    return weights * (1.0 + (float(multiplier) - 1.0) * dynamic.float())


def vdpm_pointmap_loss(prediction: Tensor, target: Tensor, valid: Tensor) -> Tensor:
    """Confidence-neutral V-DPM L21: valid mean per sample, then sample mean.

    Inputs are direct absolute pointmaps [B,3,T,H,W] in the SAME pre-normalized
    gauge. No residual composition, extra scale fitting, or signed-log loss.
    Camera/confidence branches from upstream V-DPM are intentionally excluded.
    """
    if prediction.shape != target.shape or prediction.ndim != 5 or prediction.shape[1] != 3:
        raise ValueError("expected matching [B,3,T,H,W] absolute pointmaps")
    if valid.shape != prediction.shape[:1] + prediction.shape[2:]:
        raise ValueError("pointmap validity shape mismatch")
    mask = valid.bool()
    difference = torch.where(mask[:, None], prediction.float() - target.float(), 0.0)
    error = torch.linalg.vector_norm(difference, dim=1)
    counts = mask.flatten(1).sum(1)
    means = error.flatten(1).sum(1) / counts.clamp_min(1)
    return means[counts > 0].mean() if bool((counts > 0).any()) else means.sum() * 0


def vdpm_confidence_pointmap_loss(
    prediction: Tensor, target: Tensor, confidence: Tensor, valid: Tensor, alpha: float = 0.2,
    *, confidence_is_logits: bool = False,
    dynamic: Tensor | None = None, dynamic_multiplier: float = 1.0,
) -> Tensor:
    """V-DPM point loss with decoded confidence, averaged per sample.

    By default confidence is already positive, for compatibility. Callers with
    raw visibility logits MUST pass confidence_is_logits=True. A three-channel
    decoded logit map is averaged before applying the V-DPM exp-plus-one link.
    The resulting point confidence is used in the
    upstream ``c * ||e|| - alpha * log(c)`` objective. Camera supervision is
    intentionally omitted by this tracking-only arm.
    """
    if confidence.ndim == 4:
        conf = confidence.float()
    elif confidence.shape[1] == 3:
        conf = confidence.float().mean(1)
    elif confidence.shape[-1] == 3:
        conf = confidence.float().mean(-1)
    else:
        conf = confidence.float().squeeze(1)
    if conf.shape != valid.shape:
        raise ValueError(f"confidence shape {conf.shape} does not match valid {valid.shape}")
    mask = valid.bool()
    # Mask before nonlinearities: invalid NaNs must not poison backward.
    conf = torch.where(mask, conf, 0.0 if confidence_is_logits else 1.0)
    if confidence_is_logits:
        # Preserve the existing 1+exp link in its normal range while keeping
        # extreme logits finite in mixed-precision training and replay.
        conf = 1.0 + torch.exp(conf.clamp(max=30.0))
    elif bool((conf[mask] <= 0).any()):
        raise ValueError("positive confidence required; raw logits need confidence_is_logits=True")
    difference = torch.where(mask[:, None], prediction.float() - target.float(), 0.0)
    error = torch.linalg.vector_norm(difference, dim=1)
    term = conf * error - float(alpha) * torch.log(conf)
    weight = _dynamic_weights(valid, dynamic, dynamic_multiplier)
    masked = torch.where(mask, term, 0.0) * weight
    counts = weight.flatten(1).sum(1)
    per_sample = masked.flatten(1).sum(1) / counts.clamp_min(1)
    return per_sample[counts > 0].mean() if bool((counts > 0).any()) else per_sample.sum() * 0




def masked_residual_loss(
    prediction: Tensor,
    target: Tensor,
    valid: Tensor,
    *,
    reduction: str = "batch_pooled",
    scale: float = 10.0,
    dynamic: Tensor | None = None,
    dynamic_multiplier: float = 1.0,
) -> Tensor:
    """Masked MSE on the residual field.

    ``prediction``/``target`` are ``[B,3,T,H,W]`` and ``valid`` is ``[B,T,H,W]``.
    Samples with no valid pixel are dropped from the ``per_sample`` mean rather
    than contributing a 0/0; if no sample in the batch has support, the result is
    a zero that still carries the graph.
    """
    if reduction not in REDUCTIONS:
        raise ValueError(f"reduction must be one of {REDUCTIONS}, got {reduction!r}")
    weight = _dynamic_weights(valid, dynamic, dynamic_multiplier).unsqueeze(1).expand_as(target)
    # Exclude invalid coordinates before arithmetic; ``0 * NaN`` is still NaN.
    difference = torch.where(
        weight.bool(), prediction.float() - target.float(), torch.zeros_like(prediction)
    )
    squared = difference.square()
    numerator = (squared * weight).flatten(1).sum(1)
    denominator = weight.flatten(1).sum(1)
    if reduction == "batch_pooled":
        return numerator.sum() / denominator.sum().clamp_min(1.0) * float(scale)
    supported = denominator > 0
    if not bool(supported.any()):
        return numerator.sum() * 0.0
    return (numerator[supported] / denominator[supported]).mean() * float(scale)


def _fourrc_gradient_loss(
    prediction: Tensor, target: Tensor, valid: Tensor, *, scales: int = 4
) -> Tensor:
    """4RC multi-scale spatial gradient loss on one sample.

    Inputs are ``[1,T,H,W,3]`` and ``[1,T,H,W]``.  This is algebraically
    identical on residuals and on trajectories formed by adding the same
    query pointmap, because 4RC differentiates ``prediction - target``.
    """
    total = prediction.sum() * 0.0
    frames = int(prediction.shape[1])
    for branch_start, branch_end, branch_multiplier in (
        (0, 1, 1),
        (1, frames, max(0, frames - 1)),
    ):
        if branch_start >= branch_end:
            continue
        branch_pred = prediction[:, branch_start:branch_end].reshape(
            -1, prediction.shape[2], prediction.shape[3], 3
        )
        branch_target = target[:, branch_start:branch_end].reshape_as(branch_pred)
        branch_valid = valid[:, branch_start:branch_end].reshape(
            -1, prediction.shape[2], prediction.shape[3]
        )
        branch_loss = prediction.sum() * 0.0
        for level in range(int(scales)):
            step = 2**level
            pred_l = branch_pred[:, ::step, ::step]
            target_l = branch_target[:, ::step, ::step]
            valid_l = branch_valid[:, ::step, ::step]
            diff = pred_l - target_l
            channels = int(diff.shape[-1])
            mask = valid_l[..., None].expand_as(diff)
            denominator = mask.sum()
            if int(denominator.item()) == 0:
                continue
            dx = (diff[:, :, 1:] - diff[:, :, :-1]).abs()
            mx = mask[:, :, 1:] & mask[:, :, :-1]
            dy = (diff[:, 1:] - diff[:, :-1]).abs()
            my = mask[:, 1:] & mask[:, :-1]
            numerator = (dx * mx).clamp(max=100).sum() + (dy * my).clamp(max=100).sum()
            branch_loss = branch_loss + numerator / denominator.to(diff.dtype)
            if channels != 3:
                raise AssertionError("4RC track gradient requires XYZ")
        branch_loss = branch_loss / float(scales)
        total = total + branch_loss * float(branch_multiplier)
    return total


def _trim_fourrc(values: Tensor, quantile: float) -> Tensor:
    """Exact small-tensor branch of 4RC's guarded 95% tail filter."""
    if float(quantile) <= 0.0 or values.numel() <= 1000:
        return values
    values = values.clamp(max=100)
    threshold = torch.quantile(values.detach().float(), float(quantile), interpolation="nearest")
    selected = values < threshold.to(values.dtype)
    if int(selected.sum().item()) > 1000:
        return values[selected]
    return values


def fourrc_track_residual_loss(
    prediction: Tensor,
    target: Tensor,
    valid: Tensor,
    *,
    valid_quantile: float = 0.95,
    gradient_weight: float = 1.0,
    temporal_weight: float = 1.0,
) -> tuple[Tensor, dict[str, Tensor]]:
    """4RC tracking objective applied to TrackCraft-normalized residuals.

    The released-style recipe is confidence-neutral and averages examples
    independently.  Each example receives vector-Euclidean point error,
    four-scale spatial error-gradient matching, and adjacent-frame XYZ L1
    matching.  Query residual remains supervised (not hard-clamped).

    This mirrors 4RC's *head activation and tracking loss*.  It intentionally
    does not claim an end-to-end 4RC reproduction: TrackCraft normalization,
    GT query anchor, inputs, and disabled geometry/camera branches remain the
    registered calibration pipeline.
    """
    if prediction.ndim != 5 or tuple(prediction.shape) != tuple(target.shape):
        raise ValueError("prediction/target must share [B,3,T,H,W]")
    if tuple(valid.shape) != (
        prediction.shape[0], prediction.shape[2], prediction.shape[3], prediction.shape[4]
    ):
        raise ValueError("valid must be [B,T,H,W]")
    pred = prediction.permute(0, 2, 3, 4, 1).float()
    gt = target.permute(0, 2, 3, 4, 1).float()
    valid = valid.bool()
    totals, points, gradients, temporals = [], [], [], []
    for index in range(int(pred.shape[0])):
        pred_i = pred[index : index + 1]
        gt_i = gt[index : index + 1]
        valid_i = valid[index : index + 1]
        error = torch.linalg.vector_norm(pred_i - gt_i, dim=-1)
        first = _trim_fourrc(error[:, :1][valid_i[:, :1]], valid_quantile)
        other = _trim_fourrc(error[:, 1:][valid_i[:, 1:]], valid_quantile)
        supported = [values for values in (first, other) if values.numel() > 0]
        point = (
            torch.cat(supported).mean()
            if supported
            else pred_i.sum() * 0.0
        )
        gradient = _fourrc_gradient_loss(pred_i, gt_i, valid_i)
        temporal = pred_i.sum() * 0.0
        if int(pred_i.shape[1]) > 1:
            pair_valid = valid_i[:, 1:] & valid_i[:, :-1]
            pair_count = pair_valid.sum()
            if int(pair_count.item()) > 0:
                pred_diff = pred_i[:, 1:] - pred_i[:, :-1]
                gt_diff = gt_i[:, 1:] - gt_i[:, :-1]
                temporal = (pred_diff - gt_diff).abs()[pair_valid].sum() / pair_count
        total = point + float(gradient_weight) * gradient + float(temporal_weight) * temporal
        totals.append(total)
        points.append(point)
        gradients.append(gradient)
        temporals.append(temporal)
    details = {
        "loss_point": torch.stack(points).mean(),
        "loss_gradient": torch.stack(gradients).mean(),
        "loss_temporal": torch.stack(temporals).mean(),
    }
    return torch.stack(totals).mean(), details


__all__ = [
    "OBJECTIVES",
    "dynamic_pixel_mask",
    "REDUCTIONS",
    "fourrc_track_residual_loss",
    "masked_residual_loss",
    "vdpm_pointmap_loss",
    "vdpm_confidence_pointmap_loss",
]
