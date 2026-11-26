"""
Adapter to convert Stream3R multi-view dataset format to WanVideo format.

Stream3R format (list of view dicts):
    [
        {'img': PIL.Image, 'depthmap': np.array, 'camera_pose': np.array, ...},
        {'img': PIL.Image, 'depthmap': np.array, 'camera_pose': np.array, ...},
        ...
    ]

WanVideo format (single dict):
    {
        'video': [PIL.Image, PIL.Image, ...],  # list of RGB frames
        'disp_video': [PIL.Image, PIL.Image, ...],  # list of depth/disparity/log-depth frames
        'prompt': str,
        'track': torch.Tensor,  # (3, T, H, W), normalized 3D tracks in cam1 frame (optional; preferred for tracking datasets)
        'xyz_video_cond': torch.Tensor,  # (3, T, H, W), cam1-aligned XYZ from depth/camera (optional; for RGB+XYZ conditioning)
        'xyz_video_valid_mask': torch.Tensor,  # (1, T, H, W), validity for xyz_video_cond (optional)
        'pointmap': torch.Tensor,  # (3, T, H, W), normalized point map in cam1 frame (optional)
        'raymap': torch.Tensor,  # (6, T, H, W), normalized Plücker ray map in cam1 frame (optional)
        'common_scale': float,  # Common scale factor used for pre-normalization (optional)
    }

Normalization Strategy (following VGGT/Depth Anything 3):

The adapter implements a two-stage normalization:

Stage 1: Common Scale Pre-normalization
   "Prior to loss computation, all ground-truth signals are normalized by a common
   scale factor. This scale is defined as the mean l2 norm of the valid reprojected
   point maps P" (VGGT/Depth Anything 3)

   - common_scale = reduce(||p||_2 for all valid points p)
     where reduce is configurable (`mean` by default, robust variants optional)
   - For log_depth mode: apply common_scale to points/rays (depth keeps s_seq log stats)
   - For non-log modes: apply common_scale to depth/points/rays

Stage 2: Modality-Specific Normalization

1. Disparity Mode (depth_mode="disparity"):
   - Background (depth=0) → disparity = -1
   - Foreground (depth>0):
     * Invert: disparity = 1 / (depth_prenorm + eps)
     * Normalize across sequence to [-1, 1] (robust percentile bounds)
   - Store as uint8: (disparity + 1) / 2 * 255

2. Depth Mode (depth_mode="depth"):
   - Normalize depth_prenorm directly to [-1, 1] (affine-invariant, percentile-based)
   - Preserves depth ordering (useful for certain architectures)

3. Log-Depth Mode (depth_mode="log_depth"):
   - Depth: log_depth = log(depth_prenorm + eps), normalize to [-1, 1] using global stats
   - Points: Apply inverse inv_log transform (signed log1p) to pre-normalized points,
     then map to [-1, 1] using global affine stats
   - Rays: Use the same scale as point normalization for origin normalization
   - At inference: depth = exp(denormalize(model_output)) * s_seq

4. Point Maps (non-log modes):
   - Apply bbox2 normalization on points_prenorm with percentile-based bounds
   - Computes its own (s, t) from z-coordinates
   - Output: (3, T, H, W) in approx [-2, 2] range

5. Ray Maps:
   - Use same (s, t) as pointmap (either from log-depth or from point bbox2)
   - Output: (6, T, H, W) Plücker coordinates [dir, origin×dir]

All modes store normalized values as uint8 RGB images (depth) or float tensors (points/rays).
"""

import json
import os
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from pdb import set_trace as st
from torch.utils.data import Dataset

# Stream3R/DUSt3R geometry utilities
from diffsynth.data.stream3r.dust3r.utils.geometry import geotrf as dust3r_geotrf
from diffsynth.data.stream3r.dust3r.utils.geometry import inv as dust3r_inv


# DiffSynth geometry utilities (relative import from diffsynth.core.data)
from ...utils.geometry import (
    normalize_scalar_sequence_bbox2,
    normalize_pointcloud_logspace_global,
    normalize_pointcloud_bbox2,
    plucker_from_origin_dir_bbox2,
    compute_track_residual,
)


def build_geometry_depth_valid_mask(
    views,
    foreground_mask_datasets: str | list[str] | tuple[str, ...] | None = None,
) -> torch.Tensor:
    """Return the exact ``(T,H,W)`` mask used by the geometry depth head.

    Every source first uses its loader-provided ``valid_mask`` so sky, missing
    sensor returns, and loader-specific far-depth rejection never enter the
    auxiliary depth loss.  Datasets listed in ``foreground_mask_datasets``
    additionally require a positive per-frame object segmentation label.  The
    latter is currently required for Kubric, whose rendered background depth is
    not a valid target for this experiment.
    """
    if not views:
        raise ValueError("geometry depth supervision requires at least one view")
    if foreground_mask_datasets is None:
        patterns: tuple[str, ...] = ()
    elif isinstance(foreground_mask_datasets, str):
        patterns = tuple(
            value.strip().lower()
            for value in foreground_mask_datasets.split(",")
            if value.strip()
        )
    else:
        patterns = tuple(
            str(value).strip().lower()
            for value in foreground_mask_datasets
            if str(value).strip()
        )

    labels = [str(view.get("dataset", "")).strip().lower() for view in views]
    use_foreground = any(pattern in label for pattern in patterns for label in labels)
    masks = []
    for frame_index, view in enumerate(views):
        if "depthmap" not in view or "valid_mask" not in view:
            raise KeyError(
                "geometry depth supervision requires per-view 'depthmap' and "
                f"loader 'valid_mask'; missing at frame {frame_index}"
            )
        depth = torch.as_tensor(np.asarray(view["depthmap"]), dtype=torch.float32)
        valid = torch.as_tensor(np.asarray(view["valid_mask"]), dtype=torch.bool)
        if valid.shape != depth.shape:
            raise ValueError(
                f"geometry valid_mask shape {tuple(valid.shape)} does not match "
                f"depthmap {tuple(depth.shape)} at frame {frame_index}"
            )
        valid = valid & torch.isfinite(depth) & (depth > 0)
        if view.get("has_gt_depth", True) is False:
            # Some sparse-track datasets use rendered depth only to lift 2D
            # annotations into 3D. Match their reference recipe by retaining
            # camera/track supervision while disabling dense depth loss.
            valid = torch.zeros_like(valid)

        if use_foreground:
            if "segm" not in view:
                raise KeyError(
                    "foreground-only geometry depth supervision requires a per-frame "
                    f"'segm' map; missing at frame {frame_index} for dataset {labels[frame_index]!r}"
                )
            segm = torch.as_tensor(np.asarray(view["segm"]), dtype=torch.long)
            if segm.shape != depth.shape:
                raise ValueError(
                    f"segm shape {tuple(segm.shape)} does not match depthmap "
                    f"{tuple(depth.shape)} at frame {frame_index}"
                )
            valid = valid & (segm > 0)
        masks.append(valid)
    result = torch.stack(masks)
    explicitly_depthless = all(
        view.get("has_gt_depth", True) is False for view in views
    )
    if not bool(result.any()) and not explicitly_depthless:
        raise ValueError("geometry depth supervision mask contains zero valid pixels")
    return result

# Stream3R components are now local to this project
# No need to add external paths


class Stream3RDatasetAdapter(Dataset):
    """
    Wraps a Stream3R dataset to output WanVideo-compatible format.

    Converts multi-view images (in video order) to video frames, and depth maps to disp_video.

    Provides three processing modes for depth:
    1. Disparity mode (depth_mode="disparity"): Converts depth to disparity (1/depth) with affine-invariant normalization
    2. Depth mode (depth_mode="depth"): Normalizes depth values directly with affine-invariant normalization
    3. Log-depth mode (depth_mode="log_depth"): Converts depth to log-space depth (for models like Depth Anything 3)

    All modes use sequence-wise normalization for temporal consistency.
    """

    @staticmethod
    def _canonical_common_scale_stat(scale_stat: str) -> str:
        scale_stat = str(scale_stat or "mean").strip().lower()
        if scale_stat in {"avg_dis", "avg_dist", "average_distance"}:
            return "mean"
        return scale_stat

    @staticmethod
    def _reduce_point_norms(norms: torch.Tensor, scale_stat: str) -> float:
        if norms.numel() == 0:
            return 1.0

        scale_stat = Stream3RDatasetAdapter._canonical_common_scale_stat(scale_stat)
        if scale_stat.startswith("query_"):
            scale_stat = scale_stat[len("query_"):]
        trimmed = norms
        if scale_stat in ("q02_q98_mean", "q02_q98_median"):
            q_low = torch.quantile(norms, 0.02)
            q_high = torch.quantile(norms, 0.98)
            trimmed = norms[(norms >= q_low) & (norms <= q_high)]
            if trimmed.numel() == 0:
                trimmed = norms

        if scale_stat in ("median", "q02_q98_median"):
            return float(trimmed.median().item())
        if scale_stat in ("mean", "q02_q98_mean"):
            return float(trimmed.mean().item())
        if scale_stat in ("query_p60",):
            return float(torch.quantile(norms, 0.60).item())
        raise ValueError(f"Unsupported common_scale_stat: {scale_stat!r}")

    def __init__(
        self,
        stream3r_dataset,
        default_prompt="A 3D scene with multiple views",
        depth_to_disparity=True,
        normalize_depth=True,
        depth_mode=None,
        logdepth_stats_path=None,
        pointmap_stats_path=None,
        repeat=1,
        prediction_type="depth",
        prefer_track: bool = False,
        return_xyz_video_condition: bool = False,
        query_pointmap_only: bool = False,
        xyz_video_condition_aug_prob: float = 0.0,
        xyz_video_condition_noise_std: float = 0.0,
        xyz_video_condition_z_noise_std: float = 0.0,
        xyz_video_condition_frame_scale_std: float = 0.0,
        xyz_video_condition_dropout_prob: float = 0.0,
        rgb_noise_prob: float = 0.0,
        rgb_noise_sigma_min: float = 5.0,
        rgb_noise_sigma_max: float = 20.0,
        predict_track_residual: bool = False,
        residual_target_xyz_source: str = "clean",
        return_camera_motion_condition: bool = False,
        return_geometry_supervision: bool = False,
        geometry_depth_foreground_datasets: str | list[str] | tuple[str, ...] | None = None,
        return_track_video_target: bool = False,
        return_depth_video_target: bool = False,
        track_video_loss_mask_datasets: str | list[str] | tuple[str, ...] | None = None,
        track_loss_mask_datasets: str | list[str] | tuple[str, ...] | None = None,
        common_scale_stat: str = "mean",
        track_supervision_sampling_mask_source: str = "segm",
        return_track_motion_weight_mask: bool = False,
        track_motion_mask_percentile: float = 65.0,
        track_motion_mask_threshold: float = 0.0,
        return_clip_membership: bool = False,
    ):
        """
        Args:
            stream3r_dataset: A Stream3R dataset instance (e.g., Objaverse_Multi)
            default_prompt: Default text prompt for training
            depth_to_disparity: Whether to convert depth to disparity (1/depth) [DEPRECATED: use depth_mode instead]
            normalize_depth: Whether to normalize disp/depth to [-1, 1] range
            depth_mode: Depth processing mode: "disparity", "depth", or "log_depth"
                       If None, falls back to depth_to_disparity for backward compatibility
                       NOTE: When prediction_type="pointmap", depth_mode is automatically set to "depth"
                       to avoid log_depth normalization on depth maps (which are not the prediction target)
            logdepth_stats_path: Path to JSON file with global log-depth statistics (for log_depth mode)
                                Required when depth_mode="log_depth" and prediction_type="depth"
            pointmap_stats_path: Optional path to JSON file with global pointmap stats
                                 (pointmap_q_low/high) for inv_log normalization.
                                 Required when prediction_type="pointmap"
            repeat: Number of times to repeat the dataset (for epoch-based training)
            prediction_type: What the model is predicting: "depth" or "pointmap"
                            - "depth": Predict depth/disparity maps (uses depth_mode for normalization)
                            - "pointmap": Predict 3D point maps (uses pointmap normalization, depth is just reference)
            predict_track_residual: If True, compute track residual (track - xyz_video_cond) as the target.
                                   Requires return_xyz_video_condition=True and prefer_track=True.
                                   The residual will be normalized using the same method as track.
            residual_target_xyz_source: Only used when predict_track_residual=True.
                - "augmented": compute residual against the *augmented* xyz_video_cond
                  (after optional xyz noise/dropout). This keeps residual/conditioning consistent.
                - "clean" (default): compute residual against the clean xyz_video_cond (before augmentation),
                  while still returning augmented xyz_video_cond for conditioning. This is intentionally
                  inconsistent and mainly useful for ablations.

        Note: common_scale is ALWAYS applied to both depth maps and pointmaps upfront,
              then normalization functions operate on pre-scaled data with s_seq=1.0
        """
        self.dataset = stream3r_dataset
        self.default_prompt = default_prompt
        self.normalize_depth = normalize_depth
        self.repeat = repeat
        self.prefer_track = bool(prefer_track)
        self.return_xyz_video_condition = bool(return_xyz_video_condition)
        self.query_pointmap_only = bool(query_pointmap_only)
        self.predict_track_residual = bool(predict_track_residual)
        self.return_camera_motion_condition = bool(return_camera_motion_condition)
        self.return_geometry_supervision = bool(return_geometry_supervision)
        self.return_clip_membership = bool(return_clip_membership)
        if geometry_depth_foreground_datasets is None:
            self.geometry_depth_foreground_datasets = tuple()
        elif isinstance(geometry_depth_foreground_datasets, str):
            self.geometry_depth_foreground_datasets = tuple(
                value.strip().lower()
                for value in geometry_depth_foreground_datasets.split(",")
                if value.strip()
            )
        else:
            self.geometry_depth_foreground_datasets = tuple(
                str(value).strip().lower()
                for value in geometry_depth_foreground_datasets
                if str(value).strip()
            )
        if self.return_geometry_supervision and not self.return_camera_motion_condition:
            raise ValueError(
                "return_geometry_supervision=True requires return_camera_motion_condition=True "
                "so every frame has calibrated pose/intrinsics"
            )
        self.return_track_video_target = bool(return_track_video_target)
        self.return_depth_video_target = bool(return_depth_video_target)
        self.track_supervision_sampling_mask_source = str(track_supervision_sampling_mask_source or "segm").strip().lower()
        if self.track_supervision_sampling_mask_source not in {"segm", "motion", "auto", "none"}:
            raise ValueError(
                "track_supervision_sampling_mask_source must be one of "
                f"'segm', 'motion', 'auto', or 'none'; got {self.track_supervision_sampling_mask_source!r}"
            )
        self.return_track_motion_weight_mask = bool(return_track_motion_weight_mask)
        self.track_motion_mask_percentile = float(track_motion_mask_percentile)
        self.track_motion_mask_threshold = float(track_motion_mask_threshold)
        if track_video_loss_mask_datasets is None:
            self.track_video_loss_mask_datasets = set()
        elif isinstance(track_video_loss_mask_datasets, str):
            self.track_video_loss_mask_datasets = {
                x.strip().lower() for x in track_video_loss_mask_datasets.split(",") if x and x.strip()
            }
        else:
            self.track_video_loss_mask_datasets = {
                str(x).strip().lower() for x in track_video_loss_mask_datasets if str(x).strip()
            }
        if track_loss_mask_datasets is None:
            self.track_loss_mask_datasets = set()
        elif isinstance(track_loss_mask_datasets, str):
            self.track_loss_mask_datasets = {
                x.strip().lower() for x in track_loss_mask_datasets.split(",") if x and x.strip()
            }
        else:
            self.track_loss_mask_datasets = {
                str(x).strip().lower() for x in track_loss_mask_datasets if str(x).strip()
            }
        if self.track_loss_mask_datasets:
            labels = ", ".join(sorted(self.track_loss_mask_datasets))
            print(f"[Stream3RAdapter] Track (domain-1) loss will be masked for dataset labels: {labels}")
        self.xyz_video_condition_aug_prob = float(xyz_video_condition_aug_prob)
        self.xyz_video_condition_noise_std = float(xyz_video_condition_noise_std)
        self.xyz_video_condition_z_noise_std = float(xyz_video_condition_z_noise_std)
        self.xyz_video_condition_frame_scale_std = float(xyz_video_condition_frame_scale_std)
        self.xyz_video_condition_dropout_prob = float(xyz_video_condition_dropout_prob)
        self.rgb_noise_prob = float(rgb_noise_prob)
        self.rgb_noise_sigma_min = float(rgb_noise_sigma_min)
        self.rgb_noise_sigma_max = float(rgb_noise_sigma_max)
        if not (0.0 <= self.rgb_noise_prob <= 1.0):
            raise ValueError(f"rgb_noise_prob must be in [0,1], got {self.rgb_noise_prob}")
        if self.rgb_noise_sigma_min < 0 or self.rgb_noise_sigma_max < self.rgb_noise_sigma_min:
            raise ValueError(
                "rgb_noise_sigma_min/max must satisfy 0 <= min <= max, got "
                f"{self.rgb_noise_sigma_min}, {self.rgb_noise_sigma_max}"
            )
        if self.rgb_noise_prob > 0:
            print(
                "[Stream3RAdapter] RGB pixel Gaussian-noise augmentation enabled: "
                f"prob={self.rgb_noise_prob}, sigma=[{self.rgb_noise_sigma_min}, {self.rgb_noise_sigma_max}] uint8"
            )
        common_scale_stat = self._canonical_common_scale_stat(common_scale_stat)
        _valid_stats = (
            "mean", "median", "q02_q98_mean", "q02_q98_median",
            "query_mean", "query_median", "query_p60",
            "dynamic_mean", "dynamic_q60",
        )
        if common_scale_stat not in _valid_stats:
            raise ValueError(
                f"common_scale_stat must be one of {_valid_stats}, got {common_scale_stat!r}"
            )
        self.common_scale_stat = common_scale_stat

        residual_target_xyz_source = str(residual_target_xyz_source or "clean").lower().strip()
        if residual_target_xyz_source not in ("augmented", "clean"):
            raise ValueError(
                f"residual_target_xyz_source must be 'augmented' or 'clean', got {residual_target_xyz_source!r}"
            )
        self.residual_target_xyz_source = residual_target_xyz_source

        # Validate and store prediction type
        if prediction_type not in ["depth", "pointmap"]:
            raise ValueError(f"prediction_type must be 'depth' or 'pointmap', got {prediction_type}")
        self.prediction_type = prediction_type

        # Validate residual prediction requirements
        if self.predict_track_residual:
            if not self.return_xyz_video_condition:
                raise ValueError("predict_track_residual=True requires return_xyz_video_condition=True")
            if not self.prefer_track:
                raise ValueError("predict_track_residual=True requires prefer_track=True")
            print(f"[Stream3RAdapter] Residual prediction mode enabled: predicting (track - xyz_video_cond)")
            print(f"[Stream3RAdapter] residual_target_xyz_source={self.residual_target_xyz_source!r} (training only)")

        if self.return_track_video_target and self.return_depth_video_target:
            raise ValueError("return_track_video_target and return_depth_video_target are mutually exclusive")
        if self.return_track_video_target and not self.prefer_track:
            raise ValueError("return_track_video_target=True requires prefer_track=True")
        if self.return_depth_video_target:
            if not self.return_xyz_video_condition:
                raise ValueError("return_depth_video_target=True requires return_xyz_video_condition=True (uses per-frame pointmap as target)")
            print("[Stream3RAdapter] Depth video target enabled: per-frame pointmap (xyz in cam1/common_scale) as track_video slot")
        if self.track_video_loss_mask_datasets and not self.return_track_video_target:
            print(
                "[Stream3RAdapter] track_video_loss_mask_datasets is set but return_track_video_target=False; "
                "track-video masking will have no effect."
            )
        if self.track_video_loss_mask_datasets:
            labels = ", ".join(sorted(self.track_video_loss_mask_datasets))
            print(f"[Stream3RAdapter] Track-video loss will be masked for dataset labels: {labels}")

        # Handle backward compatibility: if depth_mode is not specified, use depth_to_disparity
        if depth_mode is None:
            self.depth_mode = "disparity" if depth_to_disparity else "depth"
            self.depth_to_disparity = depth_to_disparity  # Keep for existing code
        else:
            if depth_mode not in ["disparity", "depth", "log_depth"]:
                raise ValueError(f"depth_mode must be 'disparity', 'depth', or 'log_depth', got {depth_mode}")
            self.depth_mode = depth_mode
            self.depth_to_disparity = (depth_mode == "disparity")  # Set for backward compatibility

        # IMPORTANT: When predicting pointmap, depth maps are just reference/conditioning,
        # not the prediction target. Use simple "depth" mode instead of "log_depth" to avoid
        # unnecessary log normalization on depth maps.
        if self.prediction_type == "pointmap" and self.depth_mode == "log_depth":
            print(f"[Stream3RAdapter] WARNING: prediction_type='pointmap' but depth_mode='log_depth'")
            print(f"[Stream3RAdapter] Overriding depth_mode to 'depth' for pointmap prediction")
            print(f"[Stream3RAdapter] (Depth maps are reference only, pointmap uses separate normalization)")
            self.depth_mode = "depth"
            self.depth_to_disparity = False

        # Load global log-depth statistics if in log_depth mode
        self.logdepth_stats = None
        self.logdepth_stats_path = logdepth_stats_path
        if self.depth_mode == "log_depth" and logdepth_stats_path is not None:
            stats_path = Path(logdepth_stats_path).expanduser()
            if not stats_path.exists():
                raise FileNotFoundError(f"Log-depth stats file not found: {stats_path}")

            with open(stats_path, 'r') as f:
                self.logdepth_stats = json.load(f)

            print(f"[Stream3RAdapter] Loaded log-depth stats from {stats_path}")
            print(f"  q_low: {self.logdepth_stats['q_low']:.6f}")
            print(f"  q_high: {self.logdepth_stats['q_high']:.6f}")
            print(f"  eps: {self.logdepth_stats['eps']}")

        # Load pointmap statistics independently (used for pointmap normalization).
        self.pointmap_stats = None
        self.pointmap_stats_path = pointmap_stats_path
        pointmap_source = None
        if pointmap_stats_path is not None:
            stats_path = Path(pointmap_stats_path).expanduser()
            if not stats_path.exists():
                raise FileNotFoundError(f"Pointmap stats file not found: {stats_path}")
            with open(stats_path, "r") as f:
                self.pointmap_stats = json.load(f)
            pointmap_source = stats_path
        elif self.logdepth_stats is not None:
            # Backward compatibility: reuse logdepth stats if they include pointmap_q_low/high.
            if "pointmap_q_low" in self.logdepth_stats and "pointmap_q_high" in self.logdepth_stats:
                self.pointmap_stats = self.logdepth_stats
                pointmap_source = Path(self.logdepth_stats_path).expanduser()

        if self.pointmap_stats is not None:
            q_low = self.pointmap_stats.get("pointmap_q_low", None)
            q_high = self.pointmap_stats.get("pointmap_q_high", None)
            if q_low is not None and q_high is not None:
                print(f"[Stream3RAdapter] Loaded pointmap stats from {pointmap_source}")
                print(f"  pointmap_q_low: {q_low}")
                print(f"  pointmap_q_high: {q_high}")
        else:
            # Per-sequence normalization mode (when pointmap_stats is None)
            if self.prediction_type == "pointmap":
                if self.predict_track_residual:
                    print(
                        "[Stream3RAdapter] Using per-sequence pointmap normalization for xyz/conditioning "
                        "(no global pointmap stats provided)"
                    )
                    print("  Residual track normalization is configured separately by the inference pipeline")
                else:
                    print(f"[Stream3RAdapter] Using per-sequence pointmap normalization (no global stats provided)")
                    print(f"  Will compute q_low/q_high independently for each sequence")

    def _build_motion_track_outputs(self, pts_list, valid_list, query_idx: int) -> dict:
        if not pts_list or not valid_list or len(pts_list) < 2:
            return {}
        track_thwc = torch.cat(pts_list, dim=0).float()  # (T,H,W,3), already / common_scale when called
        valid_thw = torch.cat(valid_list, dim=0).bool()
        t, h, w, _ = track_thwc.shape
        q = int(max(0, min(t - 1, int(query_idx))))
        ref = track_thwc[q].unsqueeze(0)
        disp_thw = torch.linalg.norm(track_thwc - ref, dim=-1)
        disp_thw = torch.where(valid_thw, disp_thw, torch.zeros_like(disp_thw))
        valid_any_hw = valid_thw.any(dim=0) & valid_thw[q]
        score_hw = disp_thw.max(dim=0).values
        score_hw = torch.where(valid_any_hw, score_hw, torch.zeros_like(score_hw))

        if self.track_motion_mask_threshold > 0:
            moving_hw = score_hw > float(self.track_motion_mask_threshold)
        else:
            vals = score_hw[valid_any_hw & torch.isfinite(score_hw) & (score_hw > 0)]
            if vals.numel() == 0:
                moving_hw = torch.zeros((h, w), dtype=torch.bool, device=score_hw.device)
            else:
                percentile = max(0.0, min(100.0, float(self.track_motion_mask_percentile))) / 100.0
                thresh = torch.quantile(vals, percentile)
                moving_hw = score_hw >= thresh
        moving_hw = moving_hw & valid_any_hw
        score_1thw = score_hw.unsqueeze(0).expand(t, h, w).contiguous().unsqueeze(0)
        moving_1thw = moving_hw.unsqueeze(0).expand(t, h, w).contiguous().unsqueeze(0)
        return {
            "track_motion_score": score_1thw,
            "track_motion_candidate_mask": moving_1thw,
        }

    def _add_track_sampling_outputs(self, out: dict, views, track_query_idx: int, motion_outputs: dict | None = None) -> None:
        if "track_valid_mask" not in out:
            return
        source = self.track_supervision_sampling_mask_source
        query_segm = None
        query_view = views[int(track_query_idx)]
        if "segm" in query_view:
            query_segm = torch.as_tensor(np.asarray(query_view["segm"]))
            if query_segm.ndim == 3 and query_segm.shape[-1] == 1:
                query_segm = query_segm[..., 0]
            if query_segm.ndim == 2:
                valid_t = out["track_valid_mask"][0].bool()  # (T,H,W)
                if tuple(query_segm.shape) == tuple(valid_t.shape[-2:]):
                    out["track_query_segm"] = query_segm.to(device=valid_t.device, dtype=torch.long)
                else:
                    query_segm = None
            else:
                query_segm = None
        if source == "none":
            pass
        elif source in {"motion", "auto"} and motion_outputs and "track_motion_candidate_mask" in motion_outputs:
            out["track_supervision_sampling_mask"] = motion_outputs["track_motion_candidate_mask"].to(
                device=out["track_valid_mask"].device,
                dtype=torch.bool,
            )
        elif source in {"segm", "auto"}:
            if query_segm is not None:
                valid_t = out["track_valid_mask"][0].bool()  # (T,H,W)
                dyn_q = (query_segm > 0).to(dtype=torch.bool, device=valid_t.device)
                dyn_q = dyn_q & valid_t[int(track_query_idx)]
                out["track_supervision_sampling_mask"] = (
                    dyn_q.unsqueeze(0).expand_as(valid_t).clone().unsqueeze(0)
                )

        if motion_outputs and self.return_track_motion_weight_mask:
            if "track_motion_score" in motion_outputs:
                out["track_motion_score"] = motion_outputs["track_motion_score"].to(
                    device=out["track_valid_mask"].device,
                    dtype=torch.float32,
                )
            if "track_motion_candidate_mask" in motion_outputs:
                out["track_motion_weight_mask"] = motion_outputs["track_motion_candidate_mask"].to(
                    device=out["track_valid_mask"].device,
                    dtype=torch.float32,
                )

    def _maybe_augment_xyz_video_condition(
        self,
        xyz_scaled_thwc: torch.Tensor,
        xyz_valid_1thw: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply optional noise/dropout to `xyz_video_cond` to mimic real-world depth/pose predictions.

        Expected inputs:
          - xyz_scaled_thwc: (T,H,W,3) float32, already /common_scale and cam1-aligned
          - xyz_valid_1thw: (1,T,H,W) bool
        """
        if self.xyz_video_condition_aug_prob <= 0:
            return xyz_scaled_thwc, xyz_valid_1thw
        if (
            self.xyz_video_condition_noise_std <= 0
            and self.xyz_video_condition_z_noise_std <= 0
            and self.xyz_video_condition_frame_scale_std <= 0
            and self.xyz_video_condition_dropout_prob <= 0
        ):
            return xyz_scaled_thwc, xyz_valid_1thw

        if torch.rand((), device=xyz_scaled_thwc.device) >= float(self.xyz_video_condition_aug_prob):
            return xyz_scaled_thwc, xyz_valid_1thw

        xyz = xyz_scaled_thwc
        valid = xyz_valid_1thw

        if self.xyz_video_condition_frame_scale_std > 0:
            t = int(xyz.shape[0])
            # Log-normal-ish per-frame multiplicative jitter (temporal flicker).
            scales = torch.exp(torch.randn((t,), device=xyz.device, dtype=xyz.dtype) * float(self.xyz_video_condition_frame_scale_std))
            xyz = xyz * scales.view(t, 1, 1, 1)

        if self.xyz_video_condition_noise_std > 0:
            xyz = xyz + torch.randn_like(xyz) * float(self.xyz_video_condition_noise_std)

        if self.xyz_video_condition_z_noise_std > 0:
            xyz_z = xyz[..., 2] + torch.randn_like(xyz[..., 2]) * float(self.xyz_video_condition_z_noise_std)
            xyz = torch.stack([xyz[..., 0], xyz[..., 1], xyz_z], dim=-1)

        if self.xyz_video_condition_dropout_prob > 0:
            drop = torch.rand_like(valid.to(dtype=torch.float32)) < float(self.xyz_video_condition_dropout_prob)
            valid = valid & (~drop)
            # Zero-out invalid pixels so downstream normalization ignores them if mask is missing/incorrect.
            invalid_thw = (~valid[0]).unsqueeze(-1)  # (T,H,W,1)
            xyz = torch.where(invalid_thw, torch.zeros_like(xyz), xyz)

        return xyz, valid

    def __len__(self):
        return len(self.dataset) * self.repeat

    @staticmethod
    def _img_tensor_to_pil(img: torch.Tensor) -> Image.Image:
        """
        Convert a Stream3R ImgNorm tensor (C,H,W) in [-1,1] to a PIL RGB image.
        """
        if img.ndim != 3:
            raise ValueError(f"Expected image tensor with shape (C,H,W), got {tuple(img.shape)}")
        img_array = (img.permute(1, 2, 0).detach().cpu().numpy() * 0.5 + 0.5) * 255.0
        img_array = img_array.clip(0, 255).astype(np.uint8)
        return Image.fromarray(img_array, mode="RGB")

    def _maybe_augment_rgb_frame(self, img: Image.Image) -> Image.Image:
        """
        TrackCraft3r-style pixel-space RGB noise augmentation.

        TrackCraft3r applies per-frame independent Gaussian noise in uint8 RGB
        space with probability 0.15 and sigma sampled from [5,20]. Defaults here
        are disabled, so existing Track4D runs remain unchanged.
        """
        if self.rgb_noise_prob <= 0:
            return img
        if np.random.random() >= self.rgb_noise_prob:
            return img
        arr = np.asarray(img.convert("RGB"))
        sigma = float(np.random.uniform(self.rgb_noise_sigma_min, self.rgb_noise_sigma_max))
        noise = np.random.normal(0.0, sigma, arr.shape).astype(np.float32)
        noisy = np.clip(arr.astype(np.float32) + noise, 0, 255).astype(np.uint8)
        return Image.fromarray(noisy, mode="RGB")

    @staticmethod
    def _coerce_intrinsics_to_k(intrinsics: np.ndarray) -> np.ndarray:
        intr = np.asarray(intrinsics, dtype=np.float32)
        if intr.shape == (3, 3):
            return intr
        if intr.shape == (4,):
            fx, fy, cx, cy = [float(v) for v in intr]
            return np.array(
                [
                    [fx, 0.0, cx],
                    [0.0, fy, cy],
                    [0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
        raise ValueError(f"Unsupported intrinsics shape {intr.shape}; expected (3,3) or (4,)")

    def _process_depth_sequence_affine_invariant(self, depthmaps, output_range=(-1, 1)):
        """
        Convert sequence of depth maps to affine-invariant depth in specified range.

        Process:
        1. Background (depth=0) → min_output
        2. Foreground (depth>0): normalize across sequence to [min_output, max_output]

        Args:
            depthmaps: list of numpy arrays, each of shape (H, W)
            output_range: tuple (min, max) for output range (default: (-1, 1))

        Returns:
            list of PIL.Image: Depth maps in specified range (stored as RGB uint8)
        """
        min_output, max_output = output_range

        # Stack all depth maps (vectorized)
        depth_stack = np.stack(depthmaps, axis=0)  # (T, H, W)

        # Identify background and foreground
        fg_mask = depth_stack > 0  # Foreground mask

        # Initialize output (full array operation)
        depth_normalized = np.full_like(depth_stack, min_output, dtype=np.float32)

        if fg_mask.any():
            fg_depths = depth_stack[fg_mask]
            min_val = fg_depths.min()
            max_val = fg_depths.max()

            if max_val > min_val:
                # Normalize foreground to [min_output, max_output] (vectorized)
                depth_normalized[fg_mask] = ((fg_depths - min_val) / (max_val - min_val)) * (max_output - min_output) + min_output
            else:
                # All same depth
                depth_normalized[fg_mask] = (min_output + max_output) * 0.5

        # Convert to uint8 for storage (vectorized)
        # Map [min_output, max_output] → [0, 255]
        depth_uint8 = ((depth_normalized - min_output) / (max_output - min_output) * 255.0).clip(0, 255).astype(np.uint8)

        # Convert to list of PIL Images - minimize memory copies
        depth_images = []
        for depth_frame in depth_uint8:
            # Use np.repeat for efficient channel replication
            depth_rgb = np.repeat(depth_frame[:, :, np.newaxis], 3, axis=2)
            depth_images.append(Image.fromarray(depth_rgb, mode='RGB'))

        return depth_images

    def _process_depth_sequence_to_disparity(self, depthmaps, disp_p_low=0.5, disp_p_high=99.5):
        """
        Convert sequence of depth maps to disparity with percentile-based normalization.

        Following "We target relative depth estimation, so we normalize the disparity
        values to the range of [0, 1] by the maximum and minimum disparity values
        in the sequence" (then rescale to [-1, 1] for VAE).

        Uses the centralized function from diffsynth.utils.geometry:
        normalize_depth_disparity_percentile()

        Process:
        1. Convert depth to disparity: disp = 1 / depth
        2. Compute percentile-based min/max (e.g., 2% and 98% to avoid outliers)
        3. Normalize to [-1, 1]: normalized = 2 * (disp - disp_min) / (disp_max - disp_min) - 1

        Args:
            depthmaps: list of numpy arrays, each of shape (H, W)
            disp_p_low: Lower percentile for disparity normalization (default: 2.0)
            disp_p_high: Upper percentile for disparity normalization (default: 98.0)

        Returns:
            list of PIL.Image: Disparity maps in [-1, 1] range (stored as RGB uint8)
        """
        from diffsynth.utils.geometry import normalize_depth_disparity_percentile

        # Convert numpy arrays to torch tensors
        depth_tensors = []
        valid_tensors = []
        for depthmap in depthmaps:
            if isinstance(depthmap, np.ndarray):
                depth_t = torch.from_numpy(depthmap).float()
            else:
                depth_t = torch.tensor(depthmap, dtype=torch.float32)

            # Depth validity mask (depth > 0)
            valid_t = depth_t > 0

            # Add batch dimension: (H, W) -> (1, H, W)
            depth_tensors.append(depth_t.unsqueeze(0))
            valid_tensors.append(valid_t.unsqueeze(0))

        # Apply centralized disparity normalization with percentile support
        normalized_disparity, disp_min, disp_max = normalize_depth_disparity_percentile(
            depth_tensors,
            valid_tensors,
            compute_percentiles=True,
            p_low=disp_p_low,
            p_high=disp_p_high,
            invalid_value=-1.0,
            clamp_min=-1.0,
            clamp_max=1.0,
        )

        # normalized_disparity is (1, T, H, W) in [-1, 1]
        # Remove batch dimension: (1, T, H, W) -> (T, H, W)
        normalized_disparity = normalized_disparity.squeeze(0)

        # Convert to numpy for PIL conversion
        disparity_np = normalized_disparity.cpu().numpy()  # (T, H, W)

        # Convert to uint8 [0, 255] for PIL Image storage (vectorized)
        # Map [-1, 1] → [0, 255]
        disparity_uint8 = ((disparity_np + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

        # Convert to list of PIL Images (RGB format) - minimize memory copies
        disparity_images = []
        for disp_frame in disparity_uint8:
            # Use np.repeat for efficient channel replication
            disp_rgb = np.repeat(disp_frame[:, :, np.newaxis], 3, axis=2)
            disparity_images.append(Image.fromarray(disp_rgb, mode='RGB'))

        return disparity_images

    @staticmethod
    def _compute_common_scale_from_points(pts_list, valid_list, scale_stat="mean"):
        """
        Compute common scale factor from valid point-cloud norms.

        This follows VGGT/Depth Anything 3 approach:
        "Prior to loss computation, all ground-truth signals are normalized by a common
        scale factor. This scale is defined as the mean l2 norm of the valid reprojected
        point maps P"

        Args:
            pts_list: List of point tensors, each (1, H, W, 3)
            valid_list: List of valid masks, each (1, H, W)

        Returns:
            float: Common scale factor reduced from valid point norms
        """
        # Stack all points and valid masks (single concatenation)
        pts_all = torch.cat(pts_list, dim=0)  # (T, H, W, 3)
        valid_all = torch.cat(valid_list, dim=0)  # (T, H, W)

        # Get all valid points in single vectorized operation
        pts_valid = pts_all[valid_all]  # (N, 3) where N is total number of valid points

        if pts_valid.numel() == 0:
            return 1.0  # Fallback if no valid points

        # Compute L2 norms and reduce in single pass
        norms = torch.norm(pts_valid, p=2, dim=-1)  # (N,)
        common_scale = Stream3RDatasetAdapter._reduce_point_norms(norms, scale_stat)
        return common_scale

    def _compute_sequence_scale_dust3r(self, depthmaps, valid_masks, scale_stat="median"):
        """
        Compute per-sequence scale s_seq using dust3r's avg_dis approach.

        This computes the average L2 distance (norm) of valid depth values.

        Args:
            depthmaps: list of numpy arrays (H, W)
            valid_masks: list of boolean numpy arrays (H, W)
            scale_stat: "mean" or "median" of valid depths

        Returns:
            s_seq: float, sequence scale
        """
        if scale_stat == "mean":
            # Mean of all valid depths
            sum_depth = 0.0
            count_depth = 0

            for depth, valid in zip(depthmaps, valid_masks):
                d_valid = depth[valid]
                if d_valid.size > 0:
                    sum_depth += d_valid.sum()
                    count_depth += d_valid.size

            if count_depth == 0:
                return 1.0  # Fallback

            s_seq = sum_depth / count_depth

        elif scale_stat == "median":
            # Collect all valid depths (sample if too many)
            all_depths = []
            max_samples = 200000  # Cap total samples

            for depth, valid in zip(depthmaps, valid_masks):
                d_valid = depth[valid]
                if d_valid.size > 0:
                    all_depths.append(d_valid)

            if not all_depths:
                return 1.0  # Fallback

            all_depths = np.concatenate(all_depths)
            if all_depths.size > max_samples:
                indices = np.random.choice(all_depths.size, max_samples, replace=False)
                all_depths = all_depths[indices]

            s_seq = np.median(all_depths)

        else:
            raise ValueError(f"Invalid scale_stat: {scale_stat}")

        return float(s_seq)

    def _process_depth_sequence_to_logdepth(self, depthmaps, return_st=False):
        """
        Convert sequence of depth maps to log-space depth with global normalization.

        This implements the normalization pipeline from instruction_logdepth.md:
        1. Compute per-sequence scale s_seq (dust3r avg_dis: mean/median of valid depths)
        2. Normalize by s_seq: d_norm = d / s_seq
        3. Apply log transform: y = log(d_norm + eps)
        4. Clip to global percentiles: y_clip = clip(y, q_low, q_high)
        5. Map to [-1, 1]: target = 2 * (y_clip - q_low) / (q_high - q_low) - 1

        Args:
            depthmaps: list of numpy arrays, each of shape (H, W)
            return_st: If True, return (frames, s_seq, None) for compatibility

        Returns:
            If return_st=False: list of PIL.Image (Log-depth maps normalized to [-1, 1])
            If return_st=True: (list of PIL.Image, s_seq, None)
        """
        # Validate that statistics are loaded
        if self.logdepth_stats is None:
            raise RuntimeError(
                "Log-depth statistics not loaded. When using depth_mode='log_depth', "
                "you must provide logdepth_stats_path to Stream3RDatasetAdapter. "
                "Generate statistics using compute_logdepth_stats.py first."
            )
        # Stack all depth maps
        depth_stack = np.stack(depthmaps, axis=0)  # (T, H, W)

        # Identify foreground (depth>0)
        fg_mask = depth_stack > 0

        # Step 1: Compute per-sequence scale s_seq (dust3r avg_dis)
        s_seq = self._compute_sequence_scale_dust3r(
            depthmaps, [fg_mask[i] for i in range(len(depthmaps))],
            scale_stat=self.logdepth_stats['scale_stat']
        )

        # Step 2: Normalize by s_seq
        d_norm = depth_stack / s_seq

        # Step 3: Apply log transform
        eps = self.logdepth_stats['eps']
        y = np.zeros_like(depth_stack, dtype=np.float32)
        y[fg_mask] = np.log(d_norm[fg_mask] + eps)

        # Step 4: Clip to global percentiles
        q_low = self.logdepth_stats['q_low']
        q_high = self.logdepth_stats['q_high']
        y_clip = np.clip(y, q_low, q_high)

        # Step 5: Map to [-1, 1]
        target = np.full_like(depth_stack, -1.0, dtype=np.float32)  # Background = -1
        target[fg_mask] = 2.0 * (y_clip[fg_mask] - q_low) / (q_high - q_low) - 1.0

        # Clamp to ensure exact [-1, 1] range
        target = np.clip(target, -1.0, 1.0)

        # Convert to uint8 [0, 255] for PIL Image storage
        # Map [-1, 1] → [0, 255]
        target_uint8 = ((target + 1.0) * 127.5).clip(0, 255).astype(np.uint8)

        # Convert to list of PIL Images (RGB format)
        log_depth_images = []
        for frame in target_uint8:
            # Use np.repeat for efficient channel replication
            frame_rgb = np.repeat(frame[:, :, np.newaxis], 3, axis=2)
            log_depth_images.append(Image.fromarray(frame_rgb, mode='RGB'))

        if return_st:
            # Return s_seq and global stats for point normalization
            # Format: (images, s_seq, global_stats_dict)
            global_stats = {
                'q_low': q_low,
                'q_high': q_high,
                'eps': eps,
            }
            return log_depth_images, s_seq, global_stats
        else:
            return log_depth_images

    def __getitem__(self, idx):
        """
        Get item in WanVideo format.

        Returns:
            dict: {
                'video': list of PIL.Image (RGB frames),
                'disp_video': list of PIL.Image (depth/disparity frames),
                'prompt': str
            }
        """
        # Support Stream3R samplers that yield tuple indices:
        # (sample_idx, aspect_ratio_id, view_count) or similar.
        index_suffix = None
        if isinstance(idx, tuple):
            base_idx = int(idx[0])
            index_suffix = tuple(idx[1:])
        else:
            base_idx = int(idx)

        # Handle repeat by mapping to actual dataset index.
        actual_base_idx = base_idx % len(self.dataset)
        actual_idx = (actual_base_idx, *index_suffix) if index_suffix else actual_base_idx

        # Get multi-view data from Stream3R dataset
        views = self.dataset[actual_idx]

        # Convert to WanVideo format
        video_frames = []
        depthmaps = []
        pts_list = []
        valid_list = []
        track_video_pts_list = []
        track_video_valid_list = []
        xyz_pts_list = []
        xyz_valid_list = []
        ray_origin_list = []
        ray_dir_list = []
        camera_pose_list = []
        camera_intrinsics_list = []
        track_motion_outputs = {}

        # Geometry target selection:
        # - If tracks are available, treat them as the prediction target (video -> track trajectories).
        # - Otherwise fall back to per-frame point maps (pts3d/valid_mask).
        worker_info = torch.utils.data.get_worker_info()
        worker_id = int(worker_info.id) if worker_info is not None else 0
        local_rank = int(os.environ.get("LOCAL_RANK", os.environ.get("RANK", "0")))
        should_log_debug = (
            os.environ.get("TRACK4D_STREAM3R_ADAPTER_DEBUG", "0") == "1"
            and worker_id == 0
            and local_rank == 0
        )
        # Debug: always log first sample to verify track data
        if should_log_debug and not hasattr(self, '_logged_first_sample'):
            self._logged_first_sample = True
            print(f"[Stream3RAdapter DEBUG] First sample keys: {list(views[0].keys())}")
            print(f"[Stream3RAdapter DEBUG] prefer_track={self.prefer_track}, has_track={'track' in views[0]}, has_track_valid_mask={'track_valid_mask' in views[0]}")

        use_track = self.prefer_track and ("track" in views[0] and "track_valid_mask" in views[0])

        primary_track_key = "track"
        primary_track_valid_key = "track_valid_mask"
        secondary_track_key = None
        secondary_track_valid_key = None
        secondary_is_prenormalized = False
        if self.return_track_video_target and use_track:
            # Auto-detect "joint tracking" layout where:
            # - `track_dynamic_world` is dynamic GT track (for residual target),
            # - `track` is the frame0-colorized track-video target.
            if "track_video_prenormalized" in views[0]:
                # Preloaded track_video already quantile-normalized to [-1,1] by preprocessing.
                # Skip all geometric transforms and normalization downstream.
                secondary_track_key = "track_video_prenormalized"
                if "track_video_valid_mask" in views[0]:
                    secondary_track_valid_key = "track_video_valid_mask"
                elif "trackvid_valid_mask" in views[0]:
                    secondary_track_valid_key = "trackvid_valid_mask"
                else:
                    secondary_track_valid_key = "track_valid_mask"
                secondary_is_prenormalized = True
                # Still need dynamic track as primary for residual target
                if "track_dynamic_world" in views[0]:
                    primary_track_key = "track_dynamic_world"
                    primary_track_valid_key = "track_dynamic_valid_mask" if "track_dynamic_valid_mask" in views[0] else "track_valid_mask"
            elif "track_dynamic_world" in views[0]:
                primary_track_key = "track_dynamic_world"
                primary_track_valid_key = "track_dynamic_valid_mask" if "track_dynamic_valid_mask" in views[0] else "track_valid_mask"
                secondary_track_key = "track"
                secondary_track_valid_key = "track_valid_mask"
            elif "track_video" in views[0]:
                secondary_track_key = "track_video"
                secondary_track_valid_key = "track_video_valid_mask" if "track_video_valid_mask" in views[0] else "track_valid_mask"
            else:
                raise KeyError(
                    "return_track_video_target=True but dataset sample lacks a secondary track target. "
                    "Expected either (`track_dynamic_world` + `track`) or explicit `track_video` keys. "
                    "For Kubric preloaded frame0-colorized data, use a config with "
                    "KubricMultiCameraProcessed_XYZVidFrame0GT_Preloaded(..., preserve_original_track=True)."
                )

        # Get track query frame index (which frame the tracks are anchored to)
        track_query_idx = 0
        if use_track and "track_query_idx" in views[0]:
            track_query_idx = int(views[0].get("track_query_idx", 0))
            track_query_idx = max(0, min(track_query_idx, len(views) - 1))

        # Debug: log track mode status (only once per dataset instance)
        if should_log_debug and not hasattr(self, '_logged_track_mode'):
            self._logged_track_mode = True
            print(f"[Stream3RAdapter] use_track={use_track} (prefer_track={self.prefer_track}, "
                  f"has_track_in_views={'track' in views[0]}, predict_residual={self.predict_track_residual}, "
                  f"track_query_idx={track_query_idx})")

        # ! 0. Use camera-1 as the canonical frame (matches PMDiff's normalization logic).
        # PMDiff computes:
        #   in_camera1 = inv(views[0]['camera_pose'])      # world -> cam1
        #   pts3d_cam1 = geotrf(in_camera1, pts3d_world)  # express all points in cam1 coordinates
        first_pose = views[0]["camera_pose"]
        assert first_pose is not None, "camera_pose must be present in first view"
        first_pose = np.asarray(first_pose, dtype=np.float32)
        assert first_pose.shape == (4, 4), f"Expected camera_pose shape (4,4), got {first_pose.shape}"
        in_camera1 = dust3r_inv(torch.from_numpy(first_pose).to(torch.float32))  # (4,4)

        for view in views:
            # Extract RGB image (already PIL.Image after transform)
            # Note: Stream3R applies transforms that convert to tensor or normalized image
            # We need to handle this carefully
            img = view['img']

            # If img is a tensor (from ImgNorm transform), convert back to PIL
            if isinstance(img, torch.Tensor):
                img = self._img_tensor_to_pil(img)
            elif isinstance(img, Image.Image):
                img = img.convert("RGB")
            else:
                img = Image.fromarray(np.asarray(img)).convert("RGB")

            img = self._maybe_augment_rgb_frame(img)

            video_frames.append(img)

            # Collect depth maps for sequence-wise processing
            depthmaps.append(view['depthmap'])

            if self.return_camera_motion_condition:
                pose = view.get("camera_pose", None)
                intr = view.get("camera_intrinsics", view.get("intrinsics", None))
                if pose is None or intr is None:
                    raise KeyError(
                        "return_camera_motion_condition=True requires per-view 'camera_pose' and "
                        "'camera_intrinsics' (or 'intrinsics')."
                    )
                pose = np.asarray(pose, dtype=np.float32)
                if pose.shape != (4, 4):
                    raise ValueError(f"Expected camera_pose shape (4,4), got {pose.shape}")
                intr_k = self._coerce_intrinsics_to_k(np.asarray(intr))
                camera_pose_list.append(pose)
                camera_intrinsics_list.append(intr_k)

            # Geometry (if present): pts3d and ray_map are produced by BaseMultiViewDataset.
            # ! 1. We normalize points/rays in the first-camera frame for consistency.
            if use_track:
                if primary_track_key not in view or primary_track_valid_key not in view:
                    raise KeyError(
                        f"use_track=True but a view is missing {primary_track_key!r} or {primary_track_valid_key!r}"
                    )
                pts_world = view[primary_track_key]
                valid = view[primary_track_valid_key]
            elif "pts3d" in view and "valid_mask" in view:
                pts_world = view["pts3d"]
                valid = view["valid_mask"]
            else:
                pts_world = None
                valid = None

            if pts_world is not None and valid is not None:
                pts_world = torch.as_tensor(pts_world, dtype=torch.float32)
                valid = torch.as_tensor(valid, dtype=torch.bool)
                if pts_world.ndim != 3 or pts_world.shape[-1] != 3:
                    raise ValueError(f"Expected pts3d shape (H,W,3), got {tuple(pts_world.shape)}")
                if valid.shape != pts_world.shape[:2]:
                    raise ValueError(f"valid_mask shape {tuple(valid.shape)} does not match pts3d spatial {tuple(pts_world.shape[:2])}")

                # ! Align to cam1 and also compute self-cam coordinates (PMDiff parity).
                pts3d_cam1 = dust3r_geotrf(in_camera1, pts_world)  # (H,W,3)
                pose = view.get("camera_pose", None)
                if pose is not None:
                    pose = torch.as_tensor(pose, dtype=torch.float32)
                    _ = dust3r_geotrf(dust3r_inv(pose), pts_world)  # pts3d_selfcam (computed for PMDiff parity)

                pts_list.append(pts3d_cam1.unsqueeze(0))  # (1,H,W,3)
                valid_list.append(valid.unsqueeze(0))  # (1,H,W)

            if secondary_track_key is not None:
                if secondary_track_key not in view:
                    raise KeyError(f"return_track_video_target=True but missing secondary key {secondary_track_key!r}")
                sec_valid_key = secondary_track_valid_key if (secondary_track_valid_key is not None and secondary_track_valid_key in view) else primary_track_valid_key
                if sec_valid_key not in view:
                    raise KeyError(f"return_track_video_target=True but missing valid key {sec_valid_key!r}")

                sec_world = torch.as_tensor(view[secondary_track_key], dtype=torch.float32)
                sec_valid = torch.as_tensor(view[sec_valid_key], dtype=torch.bool)
                if sec_world.ndim != 3 or sec_world.shape[-1] != 3:
                    raise ValueError(f"Expected secondary track shape (H,W,3), got {tuple(sec_world.shape)}")
                if sec_valid.shape != sec_world.shape[:2]:
                    raise ValueError(
                        f"secondary valid mask shape {tuple(sec_valid.shape)} does not match secondary track spatial {tuple(sec_world.shape[:2])}"
                    )
                if secondary_is_prenormalized:
                    # Already normalized to [-1,1] by preprocessing; skip geometric transform
                    sec_cam1 = sec_world
                else:
                    sec_cam1 = dust3r_geotrf(in_camera1, sec_world)
                track_video_pts_list.append(sec_cam1.unsqueeze(0))
                track_video_valid_list.append(sec_valid.unsqueeze(0))

            # Optional: conditioning XYZ derived from depth/camera (always uses pts3d/valid_mask, not track).
            if self.return_xyz_video_condition:
                if "pts3d" not in view or "valid_mask" not in view:
                    raise KeyError("return_xyz_video_condition=True but a view is missing 'pts3d' or 'valid_mask'")
                cond_world = torch.as_tensor(view["pts3d"], dtype=torch.float32)
                cond_valid = torch.as_tensor(view["valid_mask"], dtype=torch.bool)
                if cond_world.ndim != 3 or cond_world.shape[-1] != 3:
                    raise ValueError(f"Expected pts3d shape (H,W,3), got {tuple(cond_world.shape)}")
                if cond_valid.shape != cond_world.shape[:2]:
                    raise ValueError(
                        f"valid_mask shape {tuple(cond_valid.shape)} does not match pts3d spatial {tuple(cond_world.shape[:2])}"
                    )
                cond_cam1 = dust3r_geotrf(in_camera1, cond_world)  # (H,W,3)
                xyz_pts_list.append(cond_cam1.unsqueeze(0))  # (1,H,W,3)
                xyz_valid_list.append(cond_valid.unsqueeze(0))  # (1,H,W)

            if "ray_map" in view:
                ray_map = torch.as_tensor(view["ray_map"], dtype=torch.float32)
                if ray_map.ndim != 3 or ray_map.shape[-1] != 6:
                    raise ValueError(f"Expected ray_map shape (H,W,6), got {tuple(ray_map.shape)}")
                ray_origin_list.append(ray_map[..., :3].unsqueeze(0))  # (1,H,W,3)
                ray_dir_list.append(ray_map[..., 3:].unsqueeze(0))  # (1,H,W,3)

        if self.query_pointmap_only:
            if not self.return_xyz_video_condition:
                raise ValueError(
                    "query_pointmap_only=True requires return_xyz_video_condition=True"
                )
            if not xyz_pts_list or len(xyz_pts_list) != len(views):
                raise RuntimeError(
                    "query-pointmap-only adapter did not collect one pointmap per input view"
                )
            query_xyz = xyz_pts_list[int(track_query_idx)]
            query_valid = xyz_valid_list[int(track_query_idx)]
            # Preserve the existing (3,T,H,W) downstream interface while making
            # its semantic content explicit: every frame carries the same query
            # anchor. No target-frame dense geometry enters the model or scale.
            xyz_pts_list = [query_xyz for _ in views]
            xyz_valid_list = [query_valid for _ in views]
            for local_idx, view in enumerate(views):
                if bool(view.get("query_pointmap_only", False)) and bool(
                    view.get("query_pointmap_depth_loaded", False)
                ) != (local_idx == int(track_query_idx)):
                    raise RuntimeError(
                        "sparse loader query-depth marker disagrees with track_query_idx"
                    )

        # Preserve calibrated planar-Z labels before the pointmap/common-scale
        # normalization below. Auxiliary discriminative geometry heads apply
        # their own valid-mean normalization, matching the online trainer.
        geometry_depth_raw = np.stack(depthmaps).copy() if self.return_geometry_supervision else None

        # ! 2. normalization - by common_scale
        # Pre-normalization strategy:
        # - Depth (log_depth): keep depthmaps in raw scale for log-depth stats.
        # - Depth (non-log): optionally pre-normalize by common_scale.
        # - Points/rays: pre-normalize only when using bbox2 (non-log without pointmap stats).
        common_scale = None
        # For query_* common-scale stats: use only the actual track query frame.
        query_scale_idx = int(max(0, min(int(track_query_idx), len(views) - 1)))
        _query_only = self.common_scale_stat.startswith("query_")

        if self.common_scale_stat in {"dynamic_mean", "dynamic_q60"}:
            # Dynamic-region common scale: use only dynamically-moving query-frame
            # points for the scale estimate.  Requires GT tracks (pts_list) to
            # compute the motion mask.
            from diffsynth.utils.geometry import compute_dynamic_mask, compute_dynamic_common_scale

            # Prefer xyz_pts_list (conditioning pointmap) for the scale source,
            # fall back to pts_list (GT track) if xyz isn't available.
            if self.return_xyz_video_condition and xyz_pts_list and xyz_valid_list:
                _xyz_q = xyz_pts_list[query_scale_idx]   # (1,H,W,3)
                _val_q = xyz_valid_list[query_scale_idx]  # (1,H,W)
            elif pts_list and valid_list:
                _xyz_q = pts_list[query_scale_idx]
                _val_q = valid_list[query_scale_idx]
            else:
                _xyz_q = None

            if _xyz_q is not None and pts_list and len(pts_list) >= 2:
                track_thwc = torch.cat(pts_list, dim=0)   # (T,H,W,3)
                dyn_mask = compute_dynamic_mask(track_thwc)  # (H,W)
                dynamic_reduce_stat = "query_p60" if self.common_scale_stat == "dynamic_q60" else "mean"
                common_scale = compute_dynamic_common_scale(
                    _xyz_q.squeeze(0),                     # (H,W,3)
                    _val_q.squeeze(0),                     # (H,W)
                    dyn_mask,
                    reduce_stat=dynamic_reduce_stat,
                )
            else:
                # Not enough frames or no points — fall back to full-scene mean.
                if pts_list and valid_list:
                    common_scale = self._compute_common_scale_from_points(
                        pts_list, valid_list, scale_stat="mean",
                    )
        elif _query_only:
            if self.return_xyz_video_condition and xyz_pts_list and xyz_valid_list:
                _pts = [xyz_pts_list[query_scale_idx]]
                _val = [xyz_valid_list[query_scale_idx]]
            elif pts_list and valid_list:
                _pts = [pts_list[query_scale_idx]]
                _val = [valid_list[query_scale_idx]]
            else:
                _pts = None
            if _pts is not None:
                common_scale = self._compute_common_scale_from_points(
                    _pts, _val, scale_stat=self.common_scale_stat,
                )
        else:
            if self.return_xyz_video_condition and xyz_pts_list and xyz_valid_list:
                _pts = xyz_pts_list
                _val = xyz_valid_list
            elif pts_list and valid_list:
                _pts = pts_list
                _val = valid_list
            else:
                _pts = None
            if _pts is not None:
                common_scale = self._compute_common_scale_from_points(
                    _pts, _val, scale_stat=self.common_scale_stat,
                )

        if common_scale is not None and common_scale > 0:
            # ! STRATEGY: Always apply common_scale to depth and pts3d upfront
            # Then all normalization functions operate on pre-scaled data with s_seq=1.0
            # This ensures consistent preprocessing regardless of normalization method

            # Normalize depth maps (convert to numpy arrays if needed)
            depthmaps_normalized = []
            for depthmap in depthmaps:
                if isinstance(depthmap, np.ndarray):
                    depthmaps_normalized.append(depthmap / common_scale)
                else:
                    # Handle torch tensors or other types
                    depthmaps_normalized.append(np.array(depthmap) / common_scale)
            depthmaps = depthmaps_normalized

            # Normalize pointmaps and rays by common_scale
            # This is the first step before log transform and percentile normalization
            # The common_scale normalization should ALWAYS be applied, regardless of whether
            # we have global stats or use per-sequence percentiles
            pts_list = [pts / common_scale for pts in pts_list]
            if track_video_pts_list and not secondary_is_prenormalized:
                track_video_pts_list = [pts / common_scale for pts in track_video_pts_list]
            if xyz_pts_list:
                xyz_pts_list = [pts / common_scale for pts in xyz_pts_list]

            if use_track and (
                self.track_supervision_sampling_mask_source in {"motion", "auto"}
                or self.return_track_motion_weight_mask
            ):
                track_motion_outputs = self._build_motion_track_outputs(pts_list, valid_list, int(track_query_idx))

            # IMPORTANT: When xyz augmentation is enabled, we apply it here in the dataset adapter
            # (before residual target construction) to keep conditioning and target consistent.
            #
            # We keep both the clean (scaled) and augmented versions so residual GT can optionally
            # be computed against either (ablation controlled by self.residual_target_xyz_source).
            xyz_pts_list_clean = None
            xyz_valid_list_clean = None
            if self.return_xyz_video_condition and xyz_pts_list and xyz_valid_list:
                xyz_pts_list_clean = list(xyz_pts_list)  # list[(1,H,W,3)] already /common_scale
                xyz_valid_list_clean = list(xyz_valid_list)  # list[(1,H,W)]

                xyz_scaled_thwc = torch.cat(xyz_pts_list_clean, dim=0)  # (T,H,W,3)
                xyz_valid_1thw = torch.cat(xyz_valid_list_clean, dim=0).unsqueeze(0)  # (1,T,H,W)
                xyz_scaled_thwc_aug, xyz_valid_1thw_aug = self._maybe_augment_xyz_video_condition(xyz_scaled_thwc, xyz_valid_1thw)

                # Convert back to per-frame lists used by downstream code paths (this is what we return).
                xyz_pts_list = [f.unsqueeze(0) for f in xyz_scaled_thwc_aug.unbind(dim=0)]  # list[(1,H,W,3)]
                xyz_valid_list = [f.unsqueeze(0) for f in xyz_valid_1thw_aug[0].unbind(dim=0)]  # list[(1,H,W)]

            # RESIDUAL MODE: Compute residual in scaled space (NO normalization yet).
            # `self.residual_target_xyz_source` controls whether we subtract the augmented or clean xyz.
            # IMPORTANT: We subtract query frame's xyz from ALL frames, since track[t] represents where
            # query frame pixels move to over time. For static scenes, track[t] ≈ xyz[query] → residual ≈ 0.
            if self.predict_track_residual and use_track and xyz_pts_list:
                if self.residual_target_xyz_source == "clean":
                    if xyz_pts_list_clean is None:
                        raise RuntimeError("residual_target_xyz_source='clean' but xyz_pts_list_clean is None")
                    xyz_for_residual = xyz_pts_list_clean
                else:
                    xyz_for_residual = xyz_pts_list

                # Shared residual definition (must match inference/visualization):
                # residual[t] = track[t] - xyz_query, where xyz_query is xyz at query frame.
                track_thwc = torch.cat(pts_list, dim=0)  # (T,H,W,3)
                xyz_thwc = torch.cat(xyz_for_residual, dim=0)  # (T,H,W,3)
                residual_thwc = compute_track_residual(track_thwc, xyz_thwc, int(track_query_idx))  # (T,H,W,3)

                # Replace pts_list with residual list so downstream code processes residual.
                # IMPORTANT: We do NOT normalize here - let WanVideoUnit_TrackVideo do it.
                pts_list = [f.unsqueeze(0) for f in residual_thwc.unbind(dim=0)]  # list[(1,H,W,3)]

                # Debug: compute residual statistics to verify it's working (commented out for production)
                # residual_tensor = residual_thwc  # (T, H, W, 3)
                # residual_magnitude = torch.sqrt((residual_tensor ** 2).sum(dim=-1))  # (T, H, W)

                # # Also check if clean and augmented xyz differ
                # if xyz_pts_list_clean is not None and self.residual_target_xyz_source == "clean":
                #     clean_tensor = torch.cat(xyz_pts_list_clean, dim=0)
                #     aug_tensor = torch.cat(xyz_pts_list, dim=0)
                #     xyz_diff = torch.sqrt(((clean_tensor - aug_tensor) ** 2).sum(dim=-1)).mean().item()
                #     print(f"[RESIDUAL DEBUG] xyz_clean vs xyz_aug L2 diff: {xyz_diff:.6f}")

                # # Check query frame residual (should be near-zero for static scenes)
                # query_residual_mag = residual_magnitude[track_query_idx].mean().item()
                # print(f"[RESIDUAL DEBUG] Computed residual: shape={residual_tensor.shape}, "
                #       f"mean_magnitude={residual_magnitude.mean().item():.6f}, "
                #       f"query_frame_idx={track_query_idx}, query_mean_magnitude={query_residual_mag:.6f}, "
                #       f"max_magnitude={residual_magnitude.max().item():.6f}, "
                #       f"residual_target_xyz_source={self.residual_target_xyz_source}")

            # Normalize ray origins (ray directions are unit vectors, don't scale)
            if ray_origin_list:
                ray_origin_list = [ray_origin / common_scale for ray_origin in ray_origin_list]

        if not track_motion_outputs and use_track and (
            self.track_supervision_sampling_mask_source in {"motion", "auto"}
            or self.return_track_motion_weight_mask
        ):
            track_motion_outputs = self._build_motion_track_outputs(pts_list, valid_list, int(track_query_idx))

        # Step 3: Process all depth maps with modality-specific normalization
        # NOTE: Only perform depth normalization when prediction_type is "depth".
        # When prediction_type is "pointmap", depth maps are just for reference/conditioning,
        # so we use a simple normalization or skip it entirely.
        # (depth maps are now ALWAYS pre-normalized by common_scale at line 620)
        logdepth_s_seq = None
        logdepth_global_stats = None

        # Initialize depth normalization variables
        depth_normalized_tensor = None
        depth_stats_dict = {}

        if self.prediction_type == "depth":
            # Prediction target is depth/disparity: Apply full modality-specific normalization
            if self.depth_mode == "disparity":
                # Convert to disparity (1/depth) with percentile-based normalization
                # NOTE: depthmaps are already pre-normalized by common_scale at line 621
                from diffsynth.utils.geometry import normalize_depth_disparity_percentile

                depth_tensors = []
                valid_tensors = []
                for depthmap in depthmaps:
                    if isinstance(depthmap, np.ndarray):
                        depth_t = torch.from_numpy(depthmap).float()
                    else:
                        depth_t = torch.tensor(depthmap, dtype=torch.float32)

                    # Depth validity mask (depth > 0)
                    valid_t = depth_t > 0

                    # Add batch dimension: (H, W) -> (1, H, W)
                    depth_tensors.append(depth_t.unsqueeze(0))
                    valid_tensors.append(valid_t.unsqueeze(0))

                # Apply disparity normalization with percentile support
                normalized_disparity, disp_min, disp_max = normalize_depth_disparity_percentile(
                    depth_tensors,
                    valid_tensors,
                    compute_percentiles=True,
                    p_low=2.0,  # Ignore first 2% outliers
                    p_high=98.0,  # Ignore last 2% outliers
                    invalid_value=-1.0, # infinite disparity for invalid pixels
                    clamp_min=-1.0,
                    clamp_max=1.0,
                )

                # Store normalization stats
                depth_normalized_tensor = normalized_disparity  # (1, T, H, W) in [-1, 1]
                depth_stats_dict = {
                    "disp_min": disp_min,
                    "disp_max": disp_max,
                    "depth_valid_mask": torch.stack(valid_tensors, dim=1),  # (1, T, H, W)
                    "depth_raw": torch.stack([d.squeeze(0) for d in depth_tensors], dim=0),  # (T, H, W)
                }

                # Convert normalized disparity to PIL images for visualization
                # Map [-1, 1] to [0, 255]
                disp_uint8 = ((normalized_disparity[0] + 1.0) * 127.5).clamp(0, 255).byte().numpy()
                depth_frames = []
                for frame in disp_uint8:
                    # Replicate to RGB channels
                    frame_rgb = np.repeat(frame[:, :, np.newaxis], 3, axis=2)
                    depth_frames.append(Image.fromarray(frame_rgb, mode='RGB'))

            elif self.depth_mode == "log_depth":
                # Convert to log-space depth with normalization following the pointmap strategy
                # This implements: log transform → normalization to [-1, 1]
                # NOTE: depthmaps are already pre-normalized by common_scale at line 621
                # So we use s_seq=1.0 (depth already scaled)

                # Convert depthmaps to tensors
                from diffsynth.utils.geometry import normalize_depth_logspace_global

                depth_tensors = []
                valid_tensors = []
                for depthmap in depthmaps:
                    if isinstance(depthmap, np.ndarray):
                        depth_t = torch.from_numpy(depthmap).float()
                    else:
                        depth_t = torch.tensor(depthmap, dtype=torch.float32)

                    # Depth validity mask (depth > 0)
                    valid_t = depth_t > 0

                    # Add batch dimension: (H, W) -> (1, H, W)
                    depth_tensors.append(depth_t.unsqueeze(0))
                    valid_tensors.append(valid_t.unsqueeze(0))

                # Check if using global stats or per-sequence mode
                if self.logdepth_stats is not None:
                    # GLOBAL STATS MODE: Use precomputed q_low/q_high
                    depth_q_low = self.logdepth_stats['q_low']
                    depth_q_high = self.logdepth_stats['q_high']

                    normalized_depth = normalize_depth_logspace_global(
                        depth_tensors,
                        valid_tensors,
                        s_seq=1.0,  # Depth already divided by common_scale at line 621
                        q_low=depth_q_low,  # Use global stats
                        q_high=depth_q_high,  # Use global stats
                        invalid_value=-1.0,
                        clamp_min=-1.0,
                        clamp_max=1.0,
                        compute_percentiles=False,  # Don't compute, use provided
                    )  # Returns (1, T, H, W)
                else:
                    # PER-SEQUENCE MODE: Compute q_low/q_high from this sequence
                    normalized_depth, depth_q_low, depth_q_high = normalize_depth_logspace_global(
                        depth_tensors,
                        valid_tensors,
                        s_seq=1.0,  # Depth already divided by common_scale at line 621
                        q_low=None,  # Compute per-sequence
                        q_high=None,  # Compute per-sequence
                        invalid_value=-1.0,
                        clamp_min=-1.0,
                        clamp_max=1.0,
                        compute_percentiles=True,
                        p_low=0.0,  # No clipping
                        p_high=100.0,  # No clipping
                    )  # Returns (1, T, H, W), q_low, q_high

                # Store normalization stats and raw depth for VAE roundtrip testing
                # Will be added to output dict later
                depth_normalized_tensor = normalized_depth  # (1, T, H, W) in [-1, 1]
                depth_q_low_val = depth_q_low
                depth_q_high_val = depth_q_high
                depth_valid_mask = torch.stack(valid_tensors, dim=1)  # (1, T, H, W)
                depth_raw_tensors = torch.stack([d.squeeze(0) for d in depth_tensors], dim=0)  # (T, H, W)

                # Convert normalized depth to PIL images for visualization (same as pointmap processing)
                # Map [-1, 1] to [0, 255]
                depth_uint8 = ((normalized_depth[0] + 1.0) * 127.5).clamp(0, 255).byte().numpy()
                depth_frames = []
                for frame in depth_uint8:
                    # Replicate to RGB channels
                    frame_rgb = np.repeat(frame[:, :, np.newaxis], 3, axis=2)
                    depth_frames.append(Image.fromarray(frame_rgb, mode='RGB'))

            else:  # depth_mode == "depth"
                # Use depth directly with affine-invariant normalization
                # This is useful if you want to preserve depth ordering instead of disparity
                depth_frames = self._process_depth_sequence_affine_invariant(depthmaps, output_range=(-1, 1))
        else:  # prediction_type == "pointmap"
            # Prediction target is pointmap: depth maps are just for reference/conditioning
            # Use simple normalization (just convert to PIL images for visualization)
            depth_frames = self._process_depth_sequence_affine_invariant(depthmaps, output_range=(-1, 1))

        # ! setup output
        out = {
            'video': video_frames,
            # 'disp_video': depth_frames,
            'prompt': self.default_prompt,
            'info-dataset_label_instance': f"{views[0]['dataset']}-{views[0]['label']}-{views[0]['instance']}",
        }
        out["source_rgb_decode_skipped"] = bool(views[0].get("source_rgb_decode_skipped", False))
        if self.return_clip_membership:
            # Cache-only provenance. Keep this optional so normal training
            # batches do not collate 49 path strings on every iteration.
            out["info-clip-frame-labels"] = [str(view["label"]) for view in views]
            out["info-clip-frame-instances"] = [str(view["instance"]) for view in views]
            cache_video_ids = [view.get("cache_source_video_id") for view in views]
            cache_frame_stems = [view.get("cache_source_frame_stem") for view in views]
            if all(value is not None for value in cache_video_ids + cache_frame_stems):
                out["info-clip-cache-source-video-ids"] = [
                    str(value) for value in cache_video_ids
                ]
                out["info-clip-cache-source-frame-stems"] = [
                    str(value) for value in cache_frame_stems
                ]
        if self.return_geometry_supervision:
            # Raw, post-crop geometry for auxiliary discriminative heads.  Keep
            # it separate from normalized xyz_video_cond: depth is planar Z in
            # each frame's own camera and camera poses remain OpenCV c2w.
            geometry_depth = torch.as_tensor(geometry_depth_raw, dtype=torch.float32)
            geometry_valid = build_geometry_depth_valid_mask(
                views, self.geometry_depth_foreground_datasets
            )
            if len(camera_pose_list) != len(depthmaps) or len(camera_intrinsics_list) != len(depthmaps):
                raise RuntimeError(
                    "return_geometry_supervision=True but calibrated geometry is incomplete"
                )
            out["geometry_depth_raw"] = geometry_depth
            out["geometry_depth_valid_mask"] = geometry_valid
            out["geometry_camera_pose_c2w"] = torch.as_tensor(
                np.stack(camera_pose_list), dtype=torch.float32
            )
            out["geometry_camera_intrinsics"] = torch.as_tensor(
                np.stack(camera_intrinsics_list), dtype=torch.float32
            )
        dataset_label = str(views[0].get("dataset", "")).strip().lower()
        # This scalar is also consumed by the discriminative ViT/DPT trainer.
        # Keep it independent of the optional VAE-video targets so a geometry
        # source can explicitly stop tracking gradients without disabling its
        # depth/camera losses.
        track_loss_mask = 0.0 if dataset_label in self.track_loss_mask_datasets else 1.0
        out["track_loss_mask"] = torch.tensor(track_loss_mask, dtype=torch.float32)
        if self.return_track_video_target or self.return_depth_video_target:
            track_video_loss_mask = 0.0 if dataset_label in self.track_video_loss_mask_datasets else 1.0
            out["track_video_loss_mask"] = torch.tensor(track_video_loss_mask, dtype=torch.float32)

        # Store common scale for reference
        assert common_scale is not None
        out["common_scale"] = float(common_scale)
        out["common_scale_stat"] = str(self.common_scale_stat)
        out["query_pointmap_only"] = bool(self.query_pointmap_only)
        dataset_label = str(views[0].get("dataset", type(self.dataset).__name__)) if views else type(self.dataset).__name__
        out["dataset_label"] = dataset_label
        out["loss_weight"] = torch.tensor(1.0, dtype=torch.float32)
        # TrackCraft3r LPIPS is dense-image supervision. Kubric-style dense
        # pointmaps can use it; sparse curated-track datasets (PO/SV/Waymo) skip it.
        out["is_dense"] = torch.tensor(1.0 if "kubric" in dataset_label.lower() else 0.0, dtype=torch.float32)
        filter_views = [view for view in views if "track" in view]
        filter_metadata_present = [
            "dynamic_filter_retained_fraction" in view for view in filter_views
        ]
        if any(filter_metadata_present):
            if not all(filter_metadata_present):
                raise RuntimeError(
                    "dynamic-filter metadata must be present on every tracked frame"
                )
            selections = {
                str(view["dynamic_filter_selection"]) for view in filter_views
            }
            applied_values = {
                bool(view["dynamic_filter_applied"]) for view in filter_views
            }
            if len(selections) != 1 or len(applied_values) != 1:
                raise RuntimeError(
                    "dynamic-filter selection/applied contract must be clip-consistent"
                )
            out["dynamic_filter_retained_fraction_per_frame"] = torch.tensor(
                [
                    float(view["dynamic_filter_retained_fraction"])
                    for view in filter_views
                ],
                dtype=torch.float32,
            )
            out["dynamic_filter_applied"] = torch.tensor(
                float(next(iter(applied_values))), dtype=torch.float32
            )
            out["dynamic_filter_selection"] = next(iter(selections))

        # Store depth normalization data if prediction_type is "depth"
        if self.prediction_type == "depth":
            out["depth_normalized"] = depth_normalized_tensor  # (1, T, H, W) in [-1, 1]
            if self.depth_mode == "log_depth":
                out["depth_q_low"] = depth_q_low_val
                out["depth_q_high"] = depth_q_high_val
                out["depth_valid_mask"] = depth_valid_mask  # (1, T, H, W)
                out["depth_raw"] = depth_raw_tensors  # (T, H, W) raw depth before normalization
            elif self.depth_mode == "disparity":
                # out["depth_normalized"] = depth_normalized_tensor  # (1, T, H, W) in [-1, 1] - normalized disparity
                out["disp_min"] = depth_stats_dict["disp_min"]
                out["disp_max"] = depth_stats_dict["disp_max"]
                out["depth_valid_mask"] = depth_stats_dict["depth_valid_mask"]  # (1, T, H, W)
                out["depth_raw"] = depth_stats_dict["depth_raw"]  # (T, H, W) raw depth before normalization

        # ! domain_specific noramlization for pointmap, raymap, depth
        # Add normalized point map + Plücker ray map if geometry is available.
        # This follows VGGT/Depth Anything 3 normalization + PMDiff's bbox2:
        # 1. All modalities pre-normalized by common_scale (mean L2 norm of valid points)
        # 2. Then modality-specific normalization:
        #    - If log_depth mode: Use global percentile statistics (same as depth)
        #    - Otherwise: Use bbox2 normalization independently
        if pts_list and valid_list:
            # Concatenate pts_list (already scaled by common_scale at line 630)
            # This is pts_scaled = original / common_scale
            pts_scaled = torch.cat(pts_list, dim=0)  # (T, H, W, 3)

            # Tracking target: keep raw (cam1-aligned, common_scale-predivided) XYZ for downstream
            # sequence-wise normalization (done right before VAE encoding in WanVideoUnit_TrackVideo).
            if use_track:
                out["track"] = pts_scaled.permute(3, 0, 1, 2).contiguous()  # (3,T,H,W)
                out["track_valid_mask"] = torch.cat(valid_list, dim=0).unsqueeze(0)  # (1,T,H,W)
                # Always expose the query frame index when tracks are used.
                # This is needed for random-query training/inference (e.g., query-impulse conditioning).
                out["track_query_idx"] = int(track_query_idx)
                track_2d_present = ["track_2d" in view for view in views]
                if any(track_2d_present):
                    required_2d = (
                        "track_2d",
                        "track_2d_valid_mask",
                        "track_2d_visibility",
                    )
                    if not all(
                        all(key in view for key in required_2d) for view in views
                    ):
                        raise KeyError(
                            "2D track targets must be present on every frame with "
                            "track_2d, track_2d_valid_mask, and track_2d_visibility"
                        )
                    track_2d = torch.as_tensor(
                        np.stack([view["track_2d"] for view in views]),
                        dtype=torch.float32,
                    )
                    out["track_2d"] = track_2d.permute(3, 0, 1, 2).contiguous()
                    out["track_2d_valid_mask"] = torch.as_tensor(
                        np.stack([view["track_2d_valid_mask"] for view in views])
                    ).bool().unsqueeze(0)
                    out["track_2d_visibility"] = torch.as_tensor(
                        np.stack([view["track_2d_visibility"] for view in views])
                    ).bool().unsqueeze(0)
                    visibility_sources = {
                        str(view["track_2d_visibility_source"])
                        for view in views
                        if "track_2d_visibility_source" in view
                    }
                    if len(visibility_sources) != 1:
                        raise ValueError(
                            "2D visibility provenance must be present and identical "
                            f"for every frame; got {sorted(visibility_sources)}"
                        )
                    out["track_2d_visibility_source"] = next(iter(visibility_sources))
                # Store residual mode flag for debugging/visualization
                if self.predict_track_residual:
                    out["predict_track_residual"] = True
                if self.return_xyz_video_condition:
                    if not xyz_pts_list or not xyz_valid_list:
                        raise RuntimeError("return_xyz_video_condition=True but no xyz points were collected.")
                    xyz_scaled = torch.cat(xyz_pts_list, dim=0)  # (T,H,W,3) already / common_scale
                    xyz_valid = torch.cat(xyz_valid_list, dim=0).unsqueeze(0)  # (1,T,H,W)
                    out["xyz_video_cond"] = xyz_scaled.permute(3, 0, 1, 2).contiguous()  # (3,T,H,W)
                    out["xyz_video_valid_mask"] = xyz_valid  # (1,T,H,W)
                    # Signal to downstream pipeline units that dataset-level augmentation
                    # (if configured) has already been applied, so it should not be applied again.
                    out["xyz_video_cond_augmented_in_dataset"] = bool(
                        self.xyz_video_condition_aug_prob > 0
                        and (
                            self.xyz_video_condition_noise_std > 0
                            or self.xyz_video_condition_z_noise_std > 0
                            or self.xyz_video_condition_frame_scale_std > 0
                            or self.xyz_video_condition_dropout_prob > 0
                        )
                    )
                if track_video_pts_list and track_video_valid_list:
                    track_video_scaled = torch.cat(track_video_pts_list, dim=0)  # (T,H,W,3)
                    track_video_valid = torch.cat(track_video_valid_list, dim=0).unsqueeze(0)  # (1,T,H,W)
                    out["track_video"] = track_video_scaled.permute(3, 0, 1, 2).contiguous()  # (3,T,H,W)
                    out["track_video_valid_mask"] = track_video_valid  # (1,T,H,W)
                    if secondary_is_prenormalized:
                        out["track_video_prenormalized"] = True
                # Depth video target: output raw depth (Z in cam1 / common_scale) as track_video.
                # Log-space percentile normalization happens downstream in the pipeline, NOT here.
                # This keeps the shared data adapter unchanged for other projects.
                if self.return_depth_video_target and xyz_pts_list and xyz_valid_list and "track_video" not in out:
                    xyz_stacked = torch.cat(xyz_pts_list, dim=0)  # (T,H,W,3) already / common_scale
                    depth_z = xyz_stacked[..., 2:3]  # (T,H,W,1) raw depth / common_scale
                    depth_3ch = depth_z.expand(-1, -1, -1, 3)  # (T,H,W,3) replicate for VAE
                    depth_valid = torch.cat(xyz_valid_list, dim=0)  # (T,H,W)
                    depth_valid = depth_valid & (xyz_stacked[..., 2] > 0)  # exclude behind-camera points
                    out["track_video"] = depth_3ch.permute(3, 0, 1, 2).contiguous()  # (3,T,H,W)
                    out["track_video_valid_mask"] = depth_valid.unsqueeze(0)  # (1,T,H,W)
                    out["depth_video_raw"] = True  # Signal: needs log+percentile normalization in pipeline
                if self.return_camera_motion_condition:
                    if len(camera_pose_list) != len(video_frames) or len(camera_intrinsics_list) != len(video_frames):
                        raise RuntimeError(
                            "return_camera_motion_condition=True but failed to collect camera pose/intrinsics for all frames."
                        )
                    c2w_t44 = np.stack(camera_pose_list, axis=0).astype(np.float32)
                    intrinsics_k = np.asarray(camera_intrinsics_list[0], dtype=np.float32)
                    # Tracking datasets are self-motion sequences; source/target share the same camera trajectory.
                    camera_dict = {"c2w_opencv": c2w_t44, "intrinsics": intrinsics_k}
                    out["source_camera"] = dict(camera_dict)
                    out["target_camera"] = dict(camera_dict)
                if use_track and "track" in out and "track_valid_mask" in out:
                    self._add_track_sampling_outputs(out, views, int(track_query_idx), track_motion_outputs)
                return out

            # If prediction_type is "depth", skip expensive pointmap normalization
            # Just use pre-scaled pointmaps (divided by common_scale)
            if self.prediction_type == "depth":
                # Minimal processing: use pts_scaled directly (no log-space normalization)
                normed_pts = pts_scaled  # (T, H, W, 3) - just divided by common_scale
                point_q_low = None
                point_q_high = None
                s_ret = common_scale
                t_ret = 0.0  # No offset
            else:
                # prediction_type == "pointmap": Do full log-space normalization
                point_stats = self.pointmap_stats
                point_q_low = None
                point_q_high = None

                if point_stats is not None:
                    # Use global stats for pointmap normalization
                    point_q_low = point_stats["pointmap_q_low"]
                    point_q_high = point_stats["pointmap_q_high"]
                else:
                    # Per-sequence mode: will compute percentiles during normalization
                    compute_percentiles = True
                    p_low = 0
                    p_high = 100

                # Normalize with log transform and percentile clipping
                # NOTE: pts_list is already divided by common_scale at line 630,
                # so we pass s_seq=1.0 to avoid double normalization
                if point_stats is None:
                    # Per-sequence mode: compute percentiles within normalization function
                    normed_pts, point_q_low, point_q_high = normalize_pointcloud_logspace_global(
                        pts_list,
                        valid_list,
                        s_seq=1.0,  # Already scaled, don't divide again!
                        q_low=None,
                        q_high=None,
                        invalid_value=1.0,
                        clamp_min=-1.0,
                        clamp_max=1.0,
                        compute_percentiles=True,
                        p_low=p_low,
                        p_high=p_high,
                    )  # (T,H,W,3), q_low, q_high
                else:
                    # Global stats mode: use precomputed percentiles
                    normed_pts = normalize_pointcloud_logspace_global(
                        pts_list,
                        valid_list,
                        s_seq=1.0,  # Already scaled, don't divide again!
                        q_low=point_q_low,
                        q_high=point_q_high,
                        invalid_value=1.0,
                        clamp_min=-1.0,
                        clamp_max=1.0,
                        compute_percentiles=False,
                    )  # (T,H,W,3)

                s_ret = common_scale
                t_ret = point_q_low

            # elif per_sequence_normalize:

            # ! pmdiff normalization - not used here by default
            # else:
            #     # raise NotImplementedError("pmdiff normalization?")
            #     # Use standard bbox2 normalization (computes its own s, t from points) - like marigold
            #     normed_pts, s_ret, t_ret = normalize_pointcloud_bbox2(
            #         pts_list,
            #         valid_list,
            #         alpha=1.0,
            #         beta=1.0,
            #         lower_bound_ratio=0.02,
            #         upper_bound_ratio=0.98,
            #         return_st=True,
            #     )  # (T,H,W,3)

            if use_track:
                # normed_pts is either:
                # - normalized absolute track (normal mode)
                # - normalized residual (residual mode - residual was computed before normalization)
                out["track"] = normed_pts.permute(3, 0, 1, 2).contiguous()  # (3,T,H,W)
                out["track_valid_mask"] = torch.cat(valid_list, dim=0).unsqueeze(0)  # (1,T,H,W)
            else:
                out["pointmap"] = normed_pts.permute(3, 0, 1, 2).contiguous()  # (3,T,H,W)
                out["pointmap_valid_mask"] = torch.cat(valid_list, dim=0).unsqueeze(0)  # (1,T,H,W)

            # Store normalization parameters (can be scalar or 3-element list for per-channel)
            out["pointmap_s_ret"] = float(s_ret)  # s_ret is always scalar
            out["pointmap_t_ret"] = t_ret  # Can be scalar or list [x, y, z]
            out["pointmap_q_low"] = point_q_low  # Store q_low for reference
            out["pointmap_q_high"] = point_q_high  # Store q_high for reference

            # Compatibility with PMDiff naming (convert to scalar if needed)
            out["s_ret"] = float(s_ret)
            # If t_ret is a list (per-channel), take first element for PMDiff compatibility
            if isinstance(t_ret, (list, tuple)):
                out["t_ret"] = float(t_ret[0])
            else:
                out["t_ret"] = float(t_ret)

            # Store canonicalized (camera1 coordinate) pointmaps scaled by common_scale
            # This is pts_scaled = original / common_scale (before log transform and percentile clipping)
            # Useful for visualization and statistics computation
            out["pointmap_cam1_raw"] = pts_scaled  # (T,H,W,3) already computed above

            if ray_origin_list and ray_dir_list and len(ray_origin_list) == len(pts_list):
                ray_origin = torch.cat(ray_origin_list, dim=0)  # (T,H,W,3)
                ray_dir = torch.cat(ray_dir_list, dim=0)  # (T,H,W,3)
                # NOTE: ray_origin is already divided by common_scale at line 633
                # So pass s=1.0 to avoid double normalization (same as pointmap fix)
                # t_ret should be 0.0 for pointmap mode (no offset since we use common_scale, not bbox2)
                plucker = plucker_from_origin_dir_bbox2(
                    ray_origin,
                    ray_dir,
                    s=1.0,  # Already scaled, don't divide again!
                    t=0.0,  # No offset for inv_log normalization (unlike bbox2's affine transform)
                    rescale_moment=1.0,
                    clamp_moment=1.2,
                )  # (T,H,W,6)
                out["raymap"] = plucker.permute(3, 0, 1, 2).contiguous()  # (6,T,H,W)

        # Store xyz_video_cond (already scaled by common_scale)
        # Note: In residual mode, the residual was already computed BEFORE normalization (at line 761-773)
        # So xyz_video_cond should be stored as-is (scaled, not normalized) for inference to add back
        if self.return_xyz_video_condition and xyz_pts_list and xyz_valid_list and "xyz_video_cond" not in out:
            xyz_scaled = torch.cat(xyz_pts_list, dim=0)  # (T,H,W,3) already / common_scale
            out["xyz_video_cond"] = xyz_scaled.permute(3, 0, 1, 2).contiguous()  # (3,T,H,W)
            out["xyz_video_valid_mask"] = torch.cat(xyz_valid_list, dim=0).unsqueeze(0)  # (1,T,H,W)

        if track_video_pts_list and track_video_valid_list and "track_video" not in out:
            track_video_scaled = torch.cat(track_video_pts_list, dim=0)  # (T,H,W,3)
            out["track_video"] = track_video_scaled.permute(3, 0, 1, 2).contiguous()  # (3,T,H,W)
            out["track_video_valid_mask"] = torch.cat(track_video_valid_list, dim=0).unsqueeze(0)  # (1,T,H,W)
            if secondary_is_prenormalized:
                out["track_video_prenormalized"] = True

        # Depth video fallback: output raw depth (Z / common_scale), normalization in pipeline
        if self.return_depth_video_target and xyz_pts_list and xyz_valid_list and "track_video" not in out:
            xyz_stacked = torch.cat(xyz_pts_list, dim=0)
            depth_z = xyz_stacked[..., 2:3]
            depth_3ch = depth_z.expand(-1, -1, -1, 3)
            depth_valid = torch.cat(xyz_valid_list, dim=0) & (xyz_stacked[..., 2] > 0)
            out["track_video"] = depth_3ch.permute(3, 0, 1, 2).contiguous()
            out["track_video_valid_mask"] = depth_valid.unsqueeze(0)
            out["depth_video_raw"] = True

        if self.return_camera_motion_condition and "source_camera" not in out:
            if len(camera_pose_list) != len(video_frames) or len(camera_intrinsics_list) != len(video_frames):
                raise RuntimeError(
                    "return_camera_motion_condition=True but failed to collect camera pose/intrinsics for all frames."
                )
            c2w_t44 = np.stack(camera_pose_list, axis=0).astype(np.float32)
            intrinsics_k = np.asarray(camera_intrinsics_list[0], dtype=np.float32)
            camera_dict = {"c2w_opencv": c2w_t44, "intrinsics": intrinsics_k}
            out["source_camera"] = dict(camera_dict)
            out["target_camera"] = dict(camera_dict)

        if use_track and "track" in out and "track_valid_mask" in out:
            self._add_track_sampling_outputs(out, views, int(track_query_idx), track_motion_outputs)

        return out

    def set_epoch(self, epoch):
        """Forward epoch setting to underlying dataset if it supports it."""
        if hasattr(self.dataset, 'set_epoch'):
            self.dataset.set_epoch(epoch)


def create_stream3r_dataloader_for_wan(
    train_datasets_str,
    batch_size=1,
    num_workers=4,
    pin_memory=True,
    shuffle=True,
    drop_last=True,
    default_prompt="A 3D scene with multiple views",
    depth_to_disparity=True,
    normalize_depth=True,
    persistent_workers=False,
    multiprocessing_context=None,
):
    """
    Create a DataLoader that outputs WanVideo-compatible batches from Stream3R datasets.

    Args:
        train_datasets_str: Dataset string specification (e.g., "Objaverse_Multi(...)")
        batch_size: Batch size
        num_workers: Number of data loading workers
        pin_memory: Whether to pin memory
        shuffle: Whether to shuffle data
        drop_last: Whether to drop last incomplete batch
        default_prompt: Default text prompt
        depth_to_disparity: Convert depth to disparity
        normalize_depth: Normalize depth values
        persistent_workers: Whether to keep workers alive between epochs
        multiprocessing_context: Multiprocessing context (e.g., 'spawn')

    Returns:
        torch.utils.data.DataLoader
    """
    # Import here to avoid circular dependencies
    from diffsynth.data.stream3r.dust3r.datasets_cut3r import get_data_loader

    # Create the base Stream3R dataset using their factory
    base_dataset = eval(train_datasets_str)
    if hasattr(base_dataset, "set_epoch"):
        base_dataset.set_epoch(0)

    # Wrap with adapter
    adapted_dataset = Stream3RDatasetAdapter(
        base_dataset,
        default_prompt=default_prompt,
        depth_to_disparity=depth_to_disparity,
        normalize_depth=normalize_depth,
    )

    # Create DataLoader
    # Note: We use a simple DataLoader here, not the Stream3R get_data_loader,
    # because we want standard batching behavior for WanVideo
    from torch.utils.data import DataLoader, DistributedSampler
    import torch.distributed as dist

    sampler = None
    if dist.is_initialized():
        sampler = DistributedSampler(
            adapted_dataset,
            shuffle=shuffle,
            drop_last=drop_last,
        )
        shuffle = False  # Sampler handles shuffling

    dataloader = DataLoader(
        adapted_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last,
        persistent_workers=persistent_workers,
        multiprocessing_context=multiprocessing_context,
        collate_fn=wan_collate_fn,
    )

    return dataloader


def wan_collate_fn(batch):
    """
    Custom collate function for WanVideo training.

    Input batch is a list of dicts:
        [
            {'video': [PIL.Image, ...], 'disp_video': [PIL.Image, ...], 'prompt': str},
            {'video': [PIL.Image, ...], 'disp_video': [PIL.Image, ...], 'prompt': str},
            ...
        ]

    Output: A single sample preserves the historical dict contract. For a real
            batch, tensor fields are stacked while per-sample frame lists,
            strings, and metadata remain Python lists.
    """
    if len(batch) == 1:
        return batch[0]

    out = {}
    keys = batch[0].keys()
    for key in keys:
        values = [sample[key] for sample in batch]
        first = values[0]
        if torch.is_tensor(first):
            out[key] = torch.stack(values, dim=0)
        elif isinstance(first, bool):
            out[key] = first if all(bool(v) == bool(first) for v in values) else [bool(v) for v in values]
        elif isinstance(first, (int, float, bool)):
            out[key] = torch.tensor(values)
        else:
            # Keep PIL frame lists, strings, and metadata as per-sample Python lists.
            out[key] = values
    return out


if __name__ == "__main__":
    # Test the adapter
    print("Testing Stream3RDatasetAdapter...")

    # This would require the actual dataset to be available
    # Example usage:
    # from diffsynth.data.stream3r.dust3r.datasets_cut3r import Objaverse_Multi
    # dataset = Objaverse_Multi(
    #     split='train',
    #     ROOT='/path/to/data',
    #     resolution=[[256, 256]],
    #     num_views=6,
    # )
    # adapted = Stream3RDatasetAdapter(dataset)
    # sample = adapted[0]
    # print(f"Video frames: {len(sample['video'])}")
    # print(f"Depth frames: {len(sample['disp_video'])}")
    # print(f"Prompt: {sample['prompt']}")
