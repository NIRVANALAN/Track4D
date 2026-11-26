"""Explicit prepared-window contract and objective for MoT fine-tuning.

Prepared tensors share the first-camera gauge. Targets are query-indexed
trajectories, not per-frame visible surface point maps. No evaluation data is
selected implicitly, and no geometry/Sim(3) fit occurs in the objective.
"""

from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from .loss import dynamic_pixel_mask, vdpm_confidence_pointmap_loss


class WindowDataset(torch.utils.data.Dataset):
    def __init__(self, manifest):
        import json

        self.manifest = Path(manifest).resolve()
        spec = json.loads(self.manifest.read_text())
        if spec["schema"] != "track4d-mot-window-v1" or spec["split"] != "train":
            raise ValueError(
                "Require an explicit train-split track4d-mot-window-v1 manifest"
            )
        if spec["coordinate_system"] != "camera_first":
            raise ValueError(
                "All geometry and targets must share first-camera coordinates"
            )
        self.paths = [(self.manifest.parent / p).resolve() for p in spec["samples"]]
        if not self.paths or len(set(self.paths)) != len(self.paths):
            raise ValueError("Empty or duplicate sample membership")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        with np.load(self.paths[i], allow_pickle=False) as d:
            x = {
                k: torch.from_numpy(d[k].copy())
                for k in (
                    "rgb",
                    "geometry",
                    "target",
                    "valid",
                    "visible",
                    "visibility_known",
                    "frame_ids",
                )
            }
        t, c, h, w = x["rgb"].shape
        if t != 11 or c != 3 or h % 32 or w % 32:
            raise ValueError("RGB must be [11,3,H,W] with H,W divisible by 32")
        if x["geometry"].shape != (3, t, h, w) or x["target"].shape != (3, t, h, w):
            raise ValueError("Geometry and target must be [3,11,H,W]")
        for k in ("valid", "visible", "visibility_known"):
            if x[k].shape != (t, h, w) or not torch.all((x[k] == 0) | (x[k] == 1)):
                raise ValueError(f"{k} must be a binary [11,H,W] tensor")
            x[k] = x[k].bool()
        if not x["valid"].any() or not x["visibility_known"].any():
            raise ValueError("Need nonempty XYZ and visibility supervision")
        if (x["valid"] & ~x["valid"][:1]).any():
            raise ValueError(
                "Every supervised trajectory needs a valid frame-0 GT anchor"
            )
        if not (x["rgb"].isfinite().all() and x["geometry"].isfinite().all()):
            raise ValueError("Nonfinite RGB or geometry")
        if not x["target"].permute(1, 2, 3, 0)[x["valid"]].isfinite().all():
            raise ValueError("Nonfinite supported targets")
        if x["rgb"].min() < 0 or x["rgb"].max() > 1:
            raise ValueError("RGB must be in [0,1]")
        if x["frame_ids"].shape != (t,) or not torch.all(
            x["frame_ids"][1:] > x["frame_ids"][:-1]
        ):
            raise ValueError("Need explicit strictly increasing frame IDs")
        # Unsupported target coordinates must not poison arithmetic/backward.
        x["target"] = torch.where(x["valid"][None], x["target"], 0).float()
        return x


class InfiniteWindowSampler(torch.utils.data.Sampler):
    """One persistent DataLoader iterator, deterministic rank-sharded epochs."""

    def __init__(self, size, seed, rank=0, world_size=1, start=0):
        self.size, self.seed = size, seed
        self.rank, self.world_size, self.start = rank, world_size, start

    def __iter__(self):
        position = self.start * self.world_size + self.rank
        epoch, permutation = -1, None
        while True:
            e, offset = divmod(position, self.size)
            if e != epoch:
                epoch = e
                permutation = np.random.default_rng(self.seed + epoch).permutation(
                    self.size
                )
            yield int(permutation[offset])
            position += self.world_size


def objective(
    outputs,
    target,
    valid,
    visible,
    visibility_known,
    *,
    alpha,
    dynamic_multiplier,
    dynamic_threshold,
    visibility_weight,
):
    # Loss-side GT anchor preserves residual_target_anchor semantics. Deployment
    # continues to add residuals to the supplied backend anchor.
    pred = outputs["residual"] + target[:, :, :1]
    dynamic = dynamic_pixel_mask(target - target[:, :, :1], valid, dynamic_threshold)
    track = vdpm_confidence_pointmap_loss(
        pred,
        target,
        outputs["confidence_logits"],
        valid,
        alpha,
        confidence_is_logits=True,
        dynamic=dynamic,
        dynamic_multiplier=dynamic_multiplier,
    )
    logits = outputs["visibility_logits"]
    if logits.shape != visible.shape:
        raise ValueError(f"Visibility shape mismatch: {logits.shape} / {visible.shape}")
    vis = F.binary_cross_entropy_with_logits(
        logits[visibility_known].float(), visible[visibility_known].float()
    )
    return track + visibility_weight * vis, dict(
        track=track.detach(), visibility=vis.detach()
    )


def adapter_state(model):
    """Save precisely the public loader layout, excluding frozen base weights."""
    result = {}
    for prefix, module in (
        ("mot.", model.mot),
        ("omega_head.", model.omega_head),
        ("pointmap_patch_encoder.", model.pointmap_patch_encoder),
    ):
        result.update(
            {
                prefix + k: v.detach().cpu().contiguous()
                for k, v in module.state_dict().items()
            }
        )
    names = {k for k, p in model.pipe.dit.named_parameters() if p.requires_grad}
    result.update(
        {
            k: v.detach().cpu().contiguous()
            for k, v in model.pipe.dit.state_dict().items()
            if k in names
        }
    )
    if len(result) != 1475:
        raise ValueError(f"Expected 1475 trained tensors, got {len(result)}")
    return result
