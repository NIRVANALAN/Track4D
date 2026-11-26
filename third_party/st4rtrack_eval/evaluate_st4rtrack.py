import argparse
import glob
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from third_party.st4rtrack_eval.tapvid3d_io import (
    load_tapvid3d_recon_npz,
    load_tapvid3d_tracks_npz,
)
from third_party.st4rtrack_eval.track_eval_util import (
    compute_average_pts_within_thresh,
    get_visibility_from_depth,
)
from tqdm import tqdm

from pdb import set_trace as st


@dataclass(frozen=True)
class EvalConfig:
    pred_root: str
    data_root: str
    datasets: Tuple[str, ...]
    num_frames_track: int
    num_frames_recon: int
    dyn_static: bool
    compute_sim3: bool
    output_txt: str
    output_json: Optional[str]


def _maybe_load_npz_or_npy(path: str):
    if path.endswith(".npy"):
        return np.load(path)
    if path.endswith(".npz"):
        return np.load(path, allow_pickle=True)
    raise ValueError(f"Unsupported prediction file: {path}")


def _as_thwc(arr: np.ndarray) -> np.ndarray:
    """Convert common prediction tensor layouts to (T,H,W,3)."""
    arr = np.asarray(arr)
    if arr.ndim != 4:
        raise ValueError(f"Expected 4D array for tracks, got shape {arr.shape}")
    # (3,T,H,W)
    if arr.shape[0] == 3 and arr.shape[-1] != 3:
        return np.transpose(arr, (1, 2, 3, 0))
    # (T,3,H,W)
    if arr.shape[1] == 3 and arr.shape[-1] != 3:
        return np.transpose(arr, (0, 2, 3, 1))
    # (T,H,W,3)
    if arr.shape[-1] == 3:
        return arr
    raise ValueError(f"Unrecognized track tensor layout: {arr.shape}")


def _load_pred_thwc(
    pred_path: str,
    prefer_keys: List[str],
    require_prefer_key: bool = False,
) -> np.ndarray:
    data = _maybe_load_npz_or_npy(pred_path)
    if isinstance(data, np.lib.npyio.NpzFile):
        for k in prefer_keys:
            if k in data.files:
                return _as_thwc(data[k])
        if require_prefer_key:
            raise KeyError(
                f"Missing required prediction keys {prefer_keys} in {pred_path}. Keys: {data.files}"
            )
        # common fallbacks used in this repo and St4RTrack
        for k in ("pred_track_norm", "pred_track", "pred_tracks", "pred", "tracks", "pts3d"):
            if k in data.files:
                return _as_thwc(data[k])
        raise KeyError(f"No supported prediction keys found in {pred_path}. Keys: {data.files}")
    return _as_thwc(data)


def _find_prediction_file(pred_root: str, data_type: str, video_name: str) -> Optional[str]:
    """Best-effort mapping from GT (data_type, video_name) -> prediction file."""
    candidates = [
        os.path.join(pred_root, data_type, f"{video_name}.npz"),
        os.path.join(pred_root, data_type, f"{video_name}.npy"),
        os.path.join(pred_root, data_type, video_name, "pred_track_norm.npz"),
        os.path.join(pred_root, data_type, video_name, "pred_track.npz"),
        os.path.join(pred_root, data_type, video_name, "pred_track_norm.npy"),
        os.path.join(pred_root, data_type, video_name, "pred_track.npy"),
        os.path.join(pred_root, f"{video_name}.npz"),
        os.path.join(pred_root, f"{video_name}.npy"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    # fallback: recursive match, deterministic order
    globbed = sorted(glob.glob(os.path.join(pred_root, "**", f"{video_name}*.npz"), recursive=True))
    if globbed:
        return globbed[0]
    globbed = sorted(glob.glob(os.path.join(pred_root, "**", f"{video_name}*.npy"), recursive=True))
    if globbed:
        return globbed[0]
    return None


def _motion_amplitude_summary(
    gt_tracks: np.ndarray,
    pred_tracks: np.ndarray,
    trajectory_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Measure predicted motion amplitude without conflating it with EPE.

    Ratios are ratios of means over identical finite point/time membership,
    rather than means of unstable pointwise ratios. Frame zero is excluded
    from query-displacement means because both sides are zero there.
    """
    gt_tracks = np.asarray(gt_tracks, dtype=np.float32)
    pred_tracks = np.asarray(pred_tracks, dtype=np.float32)
    if gt_tracks.shape != pred_tracks.shape or gt_tracks.ndim != 3 or gt_tracks.shape[-1] != 3:
        raise ValueError(
            "motion amplitude expects matching (T,N,3) tracks, got "
            f"{gt_tracks.shape} and {pred_tracks.shape}"
        )
    _, num_tracks, _ = gt_tracks.shape
    keep = np.ones(num_tracks, dtype=bool)
    if trajectory_mask is not None:
        trajectory_mask = np.asarray(trajectory_mask, dtype=bool)
        if trajectory_mask.shape != (num_tracks,):
            raise ValueError(
                f"trajectory_mask must have shape {(num_tracks,)}, got {trajectory_mask.shape}"
            )
        keep &= trajectory_mask
    if not bool(keep.any()):
        return {}

    gt_tracks = gt_tracks[:, keep]
    pred_tracks = pred_tracks[:, keep]
    finite = np.isfinite(gt_tracks).all(axis=-1) & np.isfinite(pred_tracks).all(axis=-1)
    finite &= finite[0:1]

    def _mean_pair(gt_values: np.ndarray, pred_values: np.ndarray, valid: np.ndarray):
        valid = np.asarray(valid, dtype=bool)
        count = int(valid.sum())
        if count == 0:
            return float("nan"), float("nan"), float("nan"), 0
        gt_mean = float(np.asarray(gt_values, dtype=np.float64)[valid].mean())
        pred_mean = float(np.asarray(pred_values, dtype=np.float64)[valid].mean())
        ratio = pred_mean / gt_mean if gt_mean > 1e-12 else float("nan")
        return gt_mean, pred_mean, float(ratio), count

    query_gt = np.linalg.norm(gt_tracks - gt_tracks[0:1], axis=-1)
    query_pred = np.linalg.norm(pred_tracks - pred_tracks[0:1], axis=-1)
    q_gt, q_pred, q_ratio, q_count = _mean_pair(query_gt[1:], query_pred[1:], finite[1:])

    final_gt = query_gt[-1]
    final_pred = query_pred[-1]
    f_gt, f_pred, f_ratio, f_count = _mean_pair(final_gt, final_pred, finite[-1])

    step_gt = np.linalg.norm(gt_tracks[1:] - gt_tracks[:-1], axis=-1)
    step_pred = np.linalg.norm(pred_tracks[1:] - pred_tracks[:-1], axis=-1)
    step_valid = finite[1:] & finite[:-1]
    p_gt, p_pred, p_ratio, p_count = _mean_pair(step_gt, step_pred, step_valid)

    return {
        "query_displacement_gt_mean": q_gt,
        "query_displacement_pred_mean": q_pred,
        "query_displacement_ratio": q_ratio,
        "query_displacement_num_values": int(q_count),
        "final_displacement_gt_mean": f_gt,
        "final_displacement_pred_mean": f_pred,
        "final_displacement_ratio": f_ratio,
        "final_displacement_num_values": int(f_count),
        "path_step_gt_mean": p_gt,
        "path_step_pred_mean": p_pred,
        "path_step_ratio": p_ratio,
        "path_step_num_values": int(p_count),
        "num_trajectories": int(keep.sum()),
    }


def _named_motion_amplitude_metrics(
    gt_tracks: np.ndarray,
    pred_tracks: np.ndarray,
    *,
    alignment: str,
    trajectory_mask: Optional[np.ndarray] = None,
    dynamic: bool = False,
) -> Dict[str, float]:
    summary = _motion_amplitude_summary(gt_tracks, pred_tracks, trajectory_mask)
    suffix = f"_{alignment}" + ("_dyn" if dynamic else "")
    return {f"motion_{name}{suffix}": value for name, value in summary.items()}


def _query_frame_error_summary(
    gt_tracks: np.ndarray,
    pred_tracks_aligned: np.ndarray,
    trajectory_mask: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Measure aligned query-frame scaffold error and its EPE contribution.

    The contribution is ``sum_n e[0,n] / sum_{t,n} e[t,n]`` over identical
    finite trajectory membership. It is the actual share of the mean-EPE
    numerator, not the misleading ratio ``query_epe / sequence_epe``.
    """
    gt_tracks = np.asarray(gt_tracks, dtype=np.float32)
    pred_tracks_aligned = np.asarray(pred_tracks_aligned, dtype=np.float32)
    if (gt_tracks.shape != pred_tracks_aligned.shape or gt_tracks.ndim != 3
            or gt_tracks.shape[-1] != 3):
        raise ValueError(
            "query-frame error expects matching (T,N,3) tracks, got "
            f"{gt_tracks.shape} and {pred_tracks_aligned.shape}"
        )
    num_frames, num_tracks, _ = gt_tracks.shape
    keep = np.ones(num_tracks, dtype=bool)
    if trajectory_mask is not None:
        trajectory_mask = np.asarray(trajectory_mask, dtype=bool)
        if trajectory_mask.shape != (num_tracks,):
            raise ValueError(
                f"trajectory_mask must have shape {(num_tracks,)}, got "
                f"{trajectory_mask.shape}"
            )
        keep &= trajectory_mask
    if not bool(keep.any()):
        return {}

    gt_tracks = gt_tracks[:, keep]
    pred_tracks_aligned = pred_tracks_aligned[:, keep]
    finite = (np.isfinite(gt_tracks).all(axis=-1)
              & np.isfinite(pred_tracks_aligned).all(axis=-1))
    finite &= finite[0:1]
    errors = np.linalg.norm(pred_tracks_aligned - gt_tracks, axis=-1).astype(np.float64)
    query_valid = finite[0]
    query_count = int(query_valid.sum())
    total_count = int(finite.sum())
    query_sum = float(errors[0][query_valid].sum()) if query_count else 0.0
    total_sum = float(errors[finite].sum()) if total_count else 0.0
    query_mean = query_sum / query_count if query_count else float("nan")
    total_mean = total_sum / total_count if total_count else float("nan")
    contribution = query_sum / total_sum if total_sum > 1e-12 else float("nan")
    uniform_time_share = 1.0 / float(num_frames) if num_frames > 0 else float("nan")
    excess_vs_uniform = (contribution / uniform_time_share
                         if np.isfinite(contribution) and uniform_time_share > 0
                         else float("nan"))
    return {
        "epe_mean": float(query_mean),
        "error_sum": float(query_sum),
        "num_values": int(query_count),
        "sequence_epe_mean_same_membership": float(total_mean),
        "sequence_error_sum_same_membership": float(total_sum),
        "sequence_num_values_same_membership": int(total_count),
        "error_fraction_of_sequence": float(contribution),
        "uniform_time_share": float(uniform_time_share),
        "excess_factor_vs_uniform": float(excess_vs_uniform),
        "num_trajectories": int(keep.sum()),
    }


def _named_query_frame_error_metrics(
    gt_tracks: np.ndarray,
    pred_tracks_aligned: np.ndarray,
    *,
    alignment: str,
    trajectory_mask: Optional[np.ndarray] = None,
    dynamic: bool = False,
) -> Dict[str, float]:
    summary = _query_frame_error_summary(gt_tracks, pred_tracks_aligned, trajectory_mask)
    suffix = f"_{alignment}" + ("_dyn" if dynamic else "")
    return {f"query_floor_{name}{suffix}": value for name, value in summary.items()}


def _eval_track_sequence(
    gt: Dict,
    pred_thwc: np.ndarray,
    dyn_static: bool,
    compute_sim3: bool,
):
    T_gt = gt["num_frames"]
    T_pred = pred_thwc.shape[0]
    T = min(T_gt, T_pred)

    visibility = gt["visibility"][:T]  # (T,N)
    visibility_mask = visibility[0]  # (N,)
    if int(visibility_mask.sum()) == 0:
        return None

    tracks_uv = gt["tracks_uv"][:T]
    tracks_xyz_world = gt["tracks_xyz_world"][:T]

    query_uv = np.asarray(tracks_uv[0, visibility_mask], dtype=np.float32)  # (M,2) in GT image space
    gt_tracks_filtered = np.asarray(tracks_xyz_world[:, visibility_mask], dtype=np.float32)  # (T,M,3)

    # map query_uv -> pred resolution
    h_gt, w_gt = gt["image_hw"]
    h_pred, w_pred = int(pred_thwc.shape[1]), int(pred_thwc.shape[2])
    query_uv = query_uv * np.array([w_pred / float(w_gt), h_pred / float(h_gt)], dtype=np.float32)

    oob_mask = (
        (query_uv[:, 0] >= 0)
        & (query_uv[:, 0] < w_pred)
        & (query_uv[:, 1] >= 0)
        & (query_uv[:, 1] < h_pred)
    )
    if int(oob_mask.sum()) == 0:
        return None
    if int(oob_mask.sum()) < int(query_uv.shape[0]):
        query_uv = query_uv[oob_mask]
        gt_tracks_filtered = gt_tracks_filtered[:, oob_mask]

    # Use np.round() to match the rounding used in build_query_anchored_track_field
    # (wan_vae_autoencode_st4rtrack.py). Using truncation (astype(int64) without round)
    # causes 1-pixel offset that samples from empty pixels, leading to huge errors.
    x_idx = np.clip(np.round(query_uv[:, 0]).astype(np.int64), 0, w_pred - 1)
    y_idx = np.clip(np.round(query_uv[:, 1]).astype(np.int64), 0, h_pred - 1)
    pred_tracks_filtered = pred_thwc[:T, y_idx, x_idx]  # (T,M,3)

    # dynamic mask (based on GT motion)
    dyn_mask = None
    if dyn_static:
        total_motion = gt_tracks_filtered[1:] - gt_tracks_filtered[:-1]
        total_motion_norm = np.linalg.norm(total_motion, axis=-1).sum(0)
        dyn_mask = total_motion_norm > 0.01

    intrinsics = gt["intrinsics"]

    # per-traj, optional sim3
    avg_pertraj, _, frac_pertraj, _, epe_pertraj = compute_average_pts_within_thresh(
        gt_tracks_filtered,
        pred_tracks_filtered,
        scaling="per_traj",
        intrinsics_params=intrinsics,
        compute_epe=True,
    )
    if compute_sim3:
        avg_sim3, _, frac_sim3, _, epe_sim3 = compute_average_pts_within_thresh(
            gt_tracks_filtered,
            pred_tracks_filtered,
            scaling="sim3",
            intrinsics_params=intrinsics,
            compute_epe=True,
        )
    else:
        avg_sim3, frac_sim3, epe_sim3 = float("nan"), {}, float("nan")

    # global + sim3_closed
    avg_global, _, frac_global, _, epe_global = compute_average_pts_within_thresh(
        gt_tracks_filtered,
        pred_tracks_filtered,
        scaling="global",
        intrinsics_params=intrinsics,
        compute_epe=True,
    )
    avg_sim3_closed, pred_sim3_closed, frac_sim3_closed, _, epe_sim3_closed = compute_average_pts_within_thresh(
        gt_tracks_filtered,
        pred_tracks_filtered,
        scaling="sim3_closed",
        intrinsics_params=intrinsics,
        compute_epe=True,
    )

    # dynamic subset (sim3_closed + global, optional sim3)
    avg_sim3_closed_dyn = float("nan")
    frac_sim3_closed_dyn = {}
    epe_sim3_closed_dyn = float("nan")
    avg_global_dyn = float("nan")
    frac_global_dyn = {}
    epe_global_dyn = float("nan")
    avg_sim3_dyn = float("nan")
    frac_sim3_dyn = {}
    epe_sim3_dyn = float("nan")

    if dyn_static and dyn_mask is not None and int(dyn_mask.sum()) > 0:
        avg_sim3_closed_dyn, _, frac_sim3_closed_dyn, _, epe_sim3_closed_dyn = compute_average_pts_within_thresh(
            gt_tracks_filtered[:, dyn_mask],
            pred_tracks_filtered[:, dyn_mask],
            scaling="sim3_closed",
            intrinsics_params=intrinsics,
            compute_epe=True,
        )
        avg_global_dyn, _, frac_global_dyn, _, epe_global_dyn = compute_average_pts_within_thresh(
            gt_tracks_filtered[:, dyn_mask],
            pred_tracks_filtered[:, dyn_mask],
            scaling="global",
            intrinsics_params=intrinsics,
            compute_epe=True,
        )
        if compute_sim3:
            avg_sim3_dyn, _, frac_sim3_dyn, _, epe_sim3_dyn = compute_average_pts_within_thresh(
                gt_tracks_filtered[:, dyn_mask],
                pred_tracks_filtered[:, dyn_mask],
                scaling="sim3",
                intrinsics_params=intrinsics,
                compute_epe=True,
            )

    motion_metrics = {}
    motion_metrics.update(
        _named_motion_amplitude_metrics(
            gt_tracks_filtered, pred_tracks_filtered, alignment="raw"
        )
    )
    motion_metrics.update(
        _named_motion_amplitude_metrics(
            gt_tracks_filtered, pred_sim3_closed, alignment="sim3_closed"
        )
    )
    query_floor_metrics = {}
    query_floor_metrics.update(
        _named_query_frame_error_metrics(
            gt_tracks_filtered, pred_sim3_closed, alignment="sim3_closed"
        )
    )
    if dyn_static and dyn_mask is not None and int(dyn_mask.sum()) > 0:
        motion_metrics.update(
            _named_motion_amplitude_metrics(
                gt_tracks_filtered,
                pred_tracks_filtered,
                alignment="raw",
                trajectory_mask=dyn_mask,
                dynamic=True,
            )
        )
        motion_metrics.update(
            _named_motion_amplitude_metrics(
                gt_tracks_filtered,
                pred_sim3_closed,
                alignment="sim3_closed",
                trajectory_mask=dyn_mask,
                dynamic=True,
            )
        )

        query_floor_metrics.update(
            _named_query_frame_error_metrics(
                gt_tracks_filtered,
                pred_sim3_closed,
                alignment="sim3_closed",
                trajectory_mask=dyn_mask,
                dynamic=True,
            )
        )

    return {
        "apd_global": float(avg_global),
        "apd_pertraj": float(avg_pertraj),
        "apd_sim3": float(avg_sim3),
        "apd_sim3_closed": float(avg_sim3_closed),
        "apd_sim3_closed_dyn": float(avg_sim3_closed_dyn),
        "apd_global_dyn": float(avg_global_dyn),
        "apd_sim3_dyn": float(avg_sim3_dyn),
        "epe_global": float(epe_global),
        "epe_pertraj": float(epe_pertraj),
        "epe_sim3": float(epe_sim3),
        "epe_sim3_closed": float(epe_sim3_closed),
        "epe_sim3_closed_dyn": float(epe_sim3_closed_dyn),
        "epe_global_dyn": float(epe_global_dyn),
        "epe_sim3_dyn": float(epe_sim3_dyn),
        "fractions_global": {str(k): float(v) for k, v in frac_global.items()},
        "fractions_pertraj": {str(k): float(v) for k, v in frac_pertraj.items()},
        "fractions_sim3": {str(k): float(v) for k, v in frac_sim3.items()},
        "fractions_sim3_closed": {str(k): float(v) for k, v in frac_sim3_closed.items()},
        "fractions_sim3_closed_dyn": {str(k): float(v) for k, v in frac_sim3_closed_dyn.items()},
        "fractions_global_dyn": {str(k): float(v) for k, v in frac_global_dyn.items()},
        "fractions_sim3_dyn": {str(k): float(v) for k, v in frac_sim3_dyn.items()},
        "num_points_visible_t0": int(visibility_mask.sum()),
        "num_points_used": int(pred_tracks_filtered.shape[1]),
        "num_frames_used": int(T),
        **motion_metrics,
        **query_floor_metrics,
    }


def _eval_recon_sequence(
    gt: Dict,
    pred_thwc: np.ndarray,
    compute_sim3: bool,
):
    # visibility from depth (matches St4RTrack)
    depth_map = gt["depth_map"]
    T_gt = gt["num_frames"]
    T_pred = pred_thwc.shape[0]
    T = min(T_gt, T_pred)
    gt_xyz = gt["recon_xyz_world"][:T]  # (T,H,W,3)
    depth_map = depth_map[:T]
    visibility = get_visibility_from_depth(depth_map)  # (T,H,W)

    # resample pred -> GT resolution if needed
    if pred_thwc.shape[1:3] != gt_xyz.shape[1:3]:
        import torch
        import torch.nn.functional as F

        pred = torch.from_numpy(pred_thwc[:T]).permute(0, 3, 1, 2)  # (T,3,H,W)
        pred = F.interpolate(pred, size=gt_xyz.shape[1:3], mode="bilinear", align_corners=False)
        pred_thwc = pred.permute(0, 2, 3, 1).cpu().numpy()

    gt_f = gt_xyz[visibility]  # (K,3)
    pred_f = pred_thwc[:T][visibility]
    if gt_f.shape[0] == 0:
        return None

    gt_f = np.expand_dims(gt_f, 0)  # (1,K,3)
    pred_f = np.expand_dims(pred_f, 0)  # (1,K,3)

    intrinsics = gt["intrinsics"]
    avg_global, _, frac_global, _, epe_global = compute_average_pts_within_thresh(
        gt_f,
        pred_f,
        scaling="global",
        intrinsics_params=intrinsics,
        compute_epe=True,
    )
    avg_sim3_closed, _, frac_sim3_closed, _, epe_sim3_closed = compute_average_pts_within_thresh(
        gt_f,
        pred_f,
        scaling="sim3_closed",
        intrinsics_params=intrinsics,
        compute_epe=True,
    )
    if compute_sim3:
        avg_sim3, _, frac_sim3, _, epe_sim3 = compute_average_pts_within_thresh(
            gt_f,
            pred_f,
            scaling="sim3",
            intrinsics_params=intrinsics,
            compute_epe=True,
        )
    else:
        avg_sim3, frac_sim3, epe_sim3 = float("nan"), {}, float("nan")

    return {
        "apd_global": float(avg_global),
        "apd_sim3": float(avg_sim3),
        "apd_sim3_closed": float(avg_sim3_closed),
        "epe_global": float(epe_global),
        "epe_sim3": float(epe_sim3),
        "epe_sim3_closed": float(epe_sim3_closed),
        "fractions_global": {str(k): float(v) for k, v in frac_global.items()},
        "fractions_sim3": {str(k): float(v) for k, v in frac_sim3.items()},
        "fractions_sim3_closed": {str(k): float(v) for k, v in frac_sim3_closed.items()},
        "num_visible_pixels": int(visibility.sum()),
        "num_frames_used": int(T),
    }


def _aggregate_results(per_seq: List[Dict]) -> Dict:
    if not per_seq:
        return {}
    agg: Dict[str, List[float]] = {}
    for r in per_seq:
        for k, v in r.items():
            if isinstance(v, (int, float)) and np.isfinite(v):
                agg.setdefault(k, []).append(float(v))
    result = {k: float(np.mean(vs)) for k, vs in agg.items()}

    # The historical ratio key is the macro mean of per-sequence ratios. Keep
    # it for compatibility, but also report the actual ratio of means across
    # every matched point/time observation. The distinction matters for clips
    # with tiny GT motion: their unstable per-sequence ratios can dominate the
    # macro mean even though they contribute almost no motion mass.
    for movement in ("query_displacement", "final_displacement", "path_step"):
        for alignment in ("raw", "sim3_closed"):
            for dynamic_suffix in ("", "_dyn"):
                prefix = f"motion_{movement}"
                gt_key = f"{prefix}_gt_mean_{alignment}{dynamic_suffix}"
                pred_key = f"{prefix}_pred_mean_{alignment}{dynamic_suffix}"
                count_key = f"{prefix}_num_values_{alignment}{dynamic_suffix}"
                ratio_key = f"{prefix}_ratio_{alignment}{dynamic_suffix}"
                weighted = [
                    (float(row[gt_key]), float(row[pred_key]), float(row[count_key]))
                    for row in per_seq
                    if all(key in row for key in (gt_key, pred_key, count_key))
                    and np.isfinite(row[gt_key])
                    and np.isfinite(row[pred_key])
                    and np.isfinite(row[count_key])
                    and float(row[count_key]) > 0
                ]
                if not weighted:
                    continue
                gt_sum = sum(gt_mean * count for gt_mean, _, count in weighted)
                pred_sum = sum(pred_mean * count for _, pred_mean, count in weighted)
                result[f"{ratio_key}_pooled"] = (
                    float(pred_sum / gt_sum) if gt_sum > 1e-12 else float("nan")
                )
    return result


def run_eval(cfg: EvalConfig) -> Dict:
    results: Dict[str, Dict] = {
        "config": {
            "pred_root": cfg.pred_root,
            "data_root": cfg.data_root,
            "datasets": list(cfg.datasets),
            "num_frames_track": cfg.num_frames_track,
            "num_frames_recon": cfg.num_frames_recon,
            "dyn_static": cfg.dyn_static,
            "compute_sim3": cfg.compute_sim3,
        },
        "datasets": {},
    }

    for data_type in cfg.datasets:
        gt_dir = os.path.join(cfg.data_root, data_type)
        gt_npzs = sorted(glob.glob(os.path.join(gt_dir, "*.npz")))
        if not gt_npzs:
            results["datasets"][data_type] = {"error": f"no GT .npz found under {gt_dir}"}
            continue

        per_seq_track = []
        per_seq_recon = []
        missing = []
        skipped_track = []
        skipped_recon = []

        for gt_path in tqdm(gt_npzs):
            video_name = os.path.splitext(os.path.basename(gt_path))[0]
            pred_path = _find_prediction_file(cfg.pred_root, data_type, video_name)
            if pred_path is None:
                missing.append(video_name)
                continue

            # Decide GT type by keys
            gt_npz = np.load(gt_path, allow_pickle=True)
            has_recon = "depth_map" in gt_npz.files
            has_tracks = "tracks_XYZ" in gt_npz.files

            if has_tracks:
                try:
                    gt = load_tapvid3d_tracks_npz(gt_path, num_frames=cfg.num_frames_track)
                    pred_thwc = _load_pred_thwc(
                        pred_path,
                        prefer_keys=["pred_track", "pred_track_thwc", "pred_track_norm"],
                        require_prefer_key=False,
                    )
                    seq_res = _eval_track_sequence(gt, pred_thwc, dyn_static=cfg.dyn_static, compute_sim3=cfg.compute_sim3)
                    if seq_res is None:
                        skipped_track.append({"video_name": video_name, "pred_path": pred_path, "error": "no valid points to evaluate"})
                    else:
                        per_seq_track.append({"video_name": video_name, "pred_path": pred_path, **seq_res})
                except Exception as e:
                    skipped_track.append({"video_name": video_name, "pred_path": pred_path, "error": str(e)})

            if has_recon:
                try:
                    gt = load_tapvid3d_recon_npz(gt_path, num_frames=cfg.num_frames_recon)
                    pred_thwc = _load_pred_thwc(
                        pred_path,
                        prefer_keys=["pred_recon", "pred_recon_thwc", "pred_pts3d"],
                        require_prefer_key=True,
                    )
                    seq_res = _eval_recon_sequence(gt, pred_thwc, compute_sim3=cfg.compute_sim3)
                    if seq_res is None:
                        skipped_recon.append({"video_name": video_name, "pred_path": pred_path, "error": "no valid pixels to evaluate"})
                    else:
                        per_seq_recon.append({"video_name": video_name, "pred_path": pred_path, **seq_res})
                except Exception as e:
                    skipped_recon.append({"video_name": video_name, "pred_path": pred_path, "error": str(e)})

        results["datasets"][data_type] = {
            "num_gt_sequences": int(len(gt_npzs)),
            "missing_predictions": missing,
            "track": {
                "num_evaluated": int(len(per_seq_track)),
                "skipped": skipped_track,
                "mean": _aggregate_results(per_seq_track),
                "per_sequence": per_seq_track,
            },
            "recon": {
                "num_evaluated": int(len(per_seq_recon)),
                "skipped": skipped_recon,
                "mean": _aggregate_results(per_seq_recon),
                "per_sequence": per_seq_recon,
            },
        }

    return results


def _format_results_txt(results: Dict) -> str:
    lines = []
    cfg = results.get("config", {})
    lines.append("=== St4RTrack Benchmark Evaluation (from saved predictions) ===")
    lines.append(f"pred_root: {cfg.get('pred_root')}")
    lines.append(f"data_root: {cfg.get('data_root')}")
    lines.append(f"datasets: {cfg.get('datasets')}")
    lines.append(f"num_frames_track: {cfg.get('num_frames_track')}")
    lines.append(f"num_frames_recon: {cfg.get('num_frames_recon')}")
    lines.append(f"dyn_static: {cfg.get('dyn_static')}")
    lines.append(f"compute_sim3: {cfg.get('compute_sim3')}")
    lines.append("")

    for data_type, dres in results.get("datasets", {}).items():
        lines.append(f"[{data_type}]")
        if "error" in dres:
            lines.append(f"  ERROR: {dres['error']}")
            lines.append("")
            continue

        lines.append(f"  num_gt_sequences: {dres.get('num_gt_sequences')}")
        if dres.get("missing_predictions"):
            lines.append(f"  missing_predictions: {len(dres['missing_predictions'])}")

        for section_name in ("track", "recon"):
            sec = dres.get(section_name, {})
            if not sec:
                continue
            lines.append(f"  [{section_name}]")
            lines.append(f"    num_evaluated: {sec.get('num_evaluated', 0)}")
            if sec.get("skipped"):
                lines.append(f"    skipped: {len(sec['skipped'])}")
            mean = sec.get("mean", {})
            if not mean:
                lines.append("    (no aggregated metrics)")
                continue

            if section_name == "track":
                keys = [
                    "apd_global",
                    "apd_pertraj",
                    "apd_sim3_closed",
                    "apd_sim3_closed_dyn",
                    "apd_global_dyn",
                    "epe_global",
                    "epe_pertraj",
                    "epe_sim3_closed",
                    "epe_sim3_closed_dyn",
                    "epe_global_dyn",
                    "motion_query_displacement_gt_mean_raw",
                    "motion_query_displacement_pred_mean_raw",
                    "motion_query_displacement_ratio_raw",
                    "motion_final_displacement_ratio_raw",
                    "motion_path_step_ratio_raw",
                    "motion_query_displacement_ratio_raw_dyn",
                    "motion_query_displacement_ratio_raw_dyn_pooled",
                    "motion_final_displacement_ratio_raw_dyn",
                    "motion_final_displacement_ratio_raw_dyn_pooled",
                    "motion_path_step_ratio_raw_dyn",
                    "motion_path_step_ratio_raw_dyn_pooled",
                    "motion_query_displacement_ratio_sim3_closed",
                    "motion_query_displacement_ratio_sim3_closed_pooled",
                    "motion_query_displacement_ratio_sim3_closed_dyn",
                    "motion_query_displacement_ratio_sim3_closed_dyn_pooled",
                    "query_floor_epe_mean_sim3_closed",
                    "query_floor_error_fraction_of_sequence_sim3_closed",
                    "query_floor_excess_factor_vs_uniform_sim3_closed",
                    "query_floor_epe_mean_sim3_closed_dyn",
                    "query_floor_error_fraction_of_sequence_sim3_closed_dyn",
                    "query_floor_excess_factor_vs_uniform_sim3_closed_dyn",
                ]
            else:
                keys = [
                    "apd_global",
                    "apd_sim3_closed",
                    "epe_global",
                    "epe_sim3_closed",
                ]
            for k in keys:
                if k in mean:
                    lines.append(f"    {k}: {mean[k]:.6f}")

        lines.append("")

    return "\n".join(lines) + "\n"


def main():
    p = argparse.ArgumentParser(description="Evaluate St4RTrack benchmark metrics from saved prediction NPZ files.")
    p.add_argument("--pred_root", required=True, help="Root directory containing saved predictions.")
    p.add_argument(
        "--data_root",
        required=True,
        help="Root directory containing St4RTrack benchmark GT (.npz) files (worldtrack_release).",
    )
    p.add_argument(
        "--datasets",
        nargs="+",
        default=["adt_mini", "po_mini", "pstudio_mini", "ds_mini", "tum"],
        help="Datasets to evaluate.",
    )
    p.add_argument("--num_frames_track", type=int, default=64, help="Max frames for trajectory datasets.")
    p.add_argument("--num_frames_recon", type=int, default=128, help="Max frames for reconstruction datasets (e.g. TUM).")
    p.add_argument("--no_dyn_static", action="store_true", help="Disable dynamic-subset metrics.")
    p.add_argument("--compute_sim3", action="store_true", help="Also compute RANSAC Sim3 metrics (slow).")
    p.add_argument("--output_txt", required=True, help="Where to write the human-readable results .txt file.")
    p.add_argument("--output_json", default=None, help="Optional JSON output path (full details).")
    p.add_argument("--parse_args_only", action="store_true")
    args = p.parse_args()
    if args.parse_args_only:
        print(
            "[parse_args_only] St4RTrack evaluator "
            f"datasets={args.datasets} frames={args.num_frames_track}"
        )
        return

    cfg = EvalConfig(
        pred_root=os.path.abspath(args.pred_root),
        data_root=os.path.abspath(args.data_root),
        datasets=tuple(args.datasets),
        num_frames_track=int(args.num_frames_track),
        num_frames_recon=int(args.num_frames_recon),
        dyn_static=not bool(args.no_dyn_static),
        compute_sim3=bool(args.compute_sim3),
        output_txt=os.path.abspath(args.output_txt),
        output_json=os.path.abspath(args.output_json) if args.output_json else None,
    )

    results = run_eval(cfg)
    txt = _format_results_txt(results)

    os.makedirs(os.path.dirname(cfg.output_txt), exist_ok=True)
    with open(cfg.output_txt, "w", encoding="utf-8") as f:
        f.write(txt)
    print(txt, end="")

    if cfg.output_json:
        os.makedirs(os.path.dirname(cfg.output_json), exist_ok=True)
        with open(cfg.output_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
