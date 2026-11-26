# NumPy-only scoring: tensor-like inputs are handled through duck typing below.
# No metric formula changed; the unused Torch/tqdm imports are omitted so saved
# prediction replay does not require installing the inference stack.
import numpy as np

# -----------------------------------------------------------------------------
# Fixed metric thresholds used by St4RTrack for APD (Average Percentage within Δ)
# -----------------------------------------------------------------------------
PIXEL_TO_FIXED_METRIC_THRESH = {
    1: 0.1,
    2: 0.3,
    4: 0.5,
    8: 1.0,
}


def get_visibility_from_depth(depth_maps: np.ndarray, max_depth: float = 5.0) -> np.ndarray:
    """Return visibility mask from depth maps.

    Args:
        depth_maps: (T,H,W) float array in meters.
        max_depth: maximum depth considered visible.
    Returns:
        visibility: (T,H,W) bool array.
    """
    visibility = np.ones_like(depth_maps, dtype=np.bool_)
    visibility = visibility & (depth_maps > 0.1) & (depth_maps < max_depth)
    return visibility


def get_pointwise_threshold_multiplier(gt_tracks: np.ndarray, intrinsics_params: np.ndarray) -> np.ndarray:
    """
    Computes a per-point multiplier to turn a "pixel threshold" into a
    "world-space threshold" based on camera intrinsics.

    - gt_tracks: (T, N, 3) ground truth (X, Y, Z).
    - intrinsics_params: [fx, fy, cx, cy] (but we only use fx, fy).
      We often do sqrt(fx * fy) as a single measure of focal length.

    Returns:
      A (T, N) array, each entry is (Z_gt / mean_focal_length).
    """
    fx, fy, cx, cy = intrinsics_params
    mean_focal_length = np.sqrt(fx * fy + 1e-12)  # single scalar
    # (T, N) => Z_gt / mean_focal_length
    multiplier = gt_tracks[..., 2] / mean_focal_length
    return multiplier


def _estimate_sim3_closed_form(A: np.ndarray, B: np.ndarray):
    """Closed-form Sim(3) estimation via SVD, aligning A->B.

    Finds s, R, t minimizing || B - (s R A + t) ||.
    """
    centroidA = A.mean(axis=0, keepdims=True)
    centroidB = B.mean(axis=0, keepdims=True)
    A_ = A - centroidA
    B_ = B - centroidB

    H = A_.T @ B_
    U, S, Vt = np.linalg.svd(H)
    R_ = Vt.T @ U.T

    if np.linalg.det(R_) < 0:
        Vt[-1, :] *= -1
        R_ = Vt.T @ U.T

    varA = (A_ ** 2).sum()
    s_ = np.sum(S) / (varA + 1e-12)
    t_ = centroidB[0] - s_ * (R_ @ centroidA[0])
    return s_, R_, t_


def estimate_sim3(
    A: np.ndarray,
    B: np.ndarray,
    ransac: bool = True,
    ransac_iterations: int = 1000,
    inlier_threshold: float = 0.05,
    refine_with_inliers: bool = True,
):
    """Estimate a global Sim(3) that aligns A->B.

    Args:
        A: (N,3) source points.
        B: (N,3) target points.
        ransac: robust estimation via RANSAC if True.
    Returns:
        (s, R, t)
    """
    A = np.asarray(A)
    B = np.asarray(B)
    if A.shape != B.shape or A.ndim != 2 or A.shape[1] != 3:
        raise ValueError("A and B must have shape (N,3) and match.")
    N = A.shape[0]
    if N < 3:
        raise ValueError("Need >=3 points to estimate Sim(3).")

    if not ransac:
        return _estimate_sim3_closed_form(A, B)

    best_inliers_count = -1
    best_model = None
    best_inliers_mask = None

    rng = np.random.default_rng()
    # for _ in tqdm(range(ransac_iterations)):
    for _ in range(ransac_iterations):
        subset_idx = rng.choice(N, size=3, replace=False)
        A_subset = A[subset_idx]
        B_subset = B[subset_idx]
        try:
            s_m, R_m, t_m = _estimate_sim3_closed_form(A_subset, B_subset)
        except np.linalg.LinAlgError:
            continue
        A_transformed = s_m * (R_m @ A.T).T + t_m
        dists = np.linalg.norm(A_transformed - B, axis=1)
        inliers_mask = dists < inlier_threshold
        inliers_count = int(inliers_mask.sum())
        if inliers_count > best_inliers_count:
            best_inliers_count = inliers_count
            best_inliers_mask = inliers_mask
            best_model = (s_m, R_m, t_m)

    if best_model is None:
        return _estimate_sim3_closed_form(A, B)

    if refine_with_inliers and best_inliers_mask is not None and int(best_inliers_mask.sum()) >= 3:
        return _estimate_sim3_closed_form(A[best_inliers_mask], B[best_inliers_mask])

    return best_model


def _compute_scale_factor_global(gt_points: np.ndarray, pred_points: np.ndarray) -> float:
    gt_flat = gt_points.reshape(-1, 3)
    pred_flat = pred_points.reshape(-1, 3)
    gt_norm = np.linalg.norm(gt_flat, axis=-1)
    pred_norm = np.linalg.norm(pred_flat, axis=-1)
    eps = 1e-12
    gt_norm = np.maximum(gt_norm, eps)
    pred_norm = np.maximum(pred_norm, eps)
    return float(np.median(gt_norm) / max(float(np.median(pred_norm)), eps))


def _scale_per_trajectory(gt_points: np.ndarray, pred_points: np.ndarray) -> np.ndarray:
    T, N, _ = gt_points.shape
    # Always compute in float32 to avoid float16 overflow when predictions are stored as float16.
    scaled_pred = np.zeros(pred_points.shape, dtype=np.float32)
    eps = 1e-12
    for i in range(N):
        gt_traj = gt_points[:, i].astype(np.float32, copy=False)
        pred_traj = pred_points[:, i].astype(np.float32, copy=False)
        gt_norm = np.maximum(np.linalg.norm(gt_traj, axis=-1), eps)
        pred_norm = np.maximum(np.linalg.norm(pred_traj, axis=-1), eps)
        scale_i = float(np.median(gt_norm) / max(float(np.median(pred_norm)), eps))
        scaled_pred[:, i] = pred_traj * scale_i
    return scaled_pred


def compute_average_pts_within_thresh(
    gt_points,
    pred_points,
    scaling: str = "global",
    intrinsics_params=None,
    pred_aligned=None,
    compute_epe: bool = True,
    compute_sim3_ransac: bool = True,
):
    """Compute APD fractions (fixed metric thresholds) and EPE after alignment.

    This mirrors the behavior used in St4RTrack's `track_eval_util.py`:
    - `global`: median-norm global scale
    - `per_traj`: per-trajectory median-norm scale
    - `sim3`: robust Sim(3) (optional; expensive)
    - `sim3_closed`: closed-form Sim(3)

    Args:
        gt_points: (T,N,3)
        pred_points: (T,N,3)
        scaling: alignment mode.
        pred_aligned: optionally provide already-aligned pred points.
    Returns:
        avg_pts_within, pred_aligned, fractions_dict, (s,R,t), epe
    """
    if hasattr(gt_points, "detach"):
        gt_points = gt_points.detach().cpu().numpy()
    if hasattr(pred_points, "detach"):
        pred_points = pred_points.detach().cpu().numpy()

    gt_points = np.asarray(gt_points)
    pred_points = np.asarray(pred_points)
    # Normalize computation dtype to float32 for stability/perf.
    if gt_points.dtype != np.float32:
        gt_points = gt_points.astype(np.float32, copy=False)
    if pred_points.dtype != np.float32:
        pred_points = pred_points.astype(np.float32, copy=False)

    s_, R_, t_ = None, None, None
    if pred_aligned is None:
        if scaling == "global":
            scale = _compute_scale_factor_global(gt_points, pred_points)
            pred_aligned = pred_points * scale
            s_, R_, t_ = float(scale), np.eye(3), np.zeros(3)
        elif scaling == "per_traj":
            pred_aligned = _scale_per_trajectory(gt_points, pred_points)
            s_, R_, t_ = 1.0, np.eye(3), np.zeros(3)
        elif scaling == "sim3":
            T, N, _ = gt_points.shape
            gt_flat = gt_points.reshape(-1, 3)
            pred_flat = pred_points.reshape(-1, 3)
            if pred_flat.shape[0] > 16384:
                random_idx = np.random.choice(pred_flat.shape[0], size=16384, replace=False)
                gt_flat_sampled = gt_flat[random_idx]
                pred_flat_sampled = pred_flat[random_idx]
            else:
                gt_flat_sampled = gt_flat
                pred_flat_sampled = pred_flat
            s_, R_, t_ = estimate_sim3(
                pred_flat_sampled, gt_flat_sampled, ransac=bool(compute_sim3_ransac)
            )
            pred_aligned_flat = s_ * (R_ @ pred_flat.T).T + t_
            pred_aligned = pred_aligned_flat.reshape(T, N, 3)
        elif scaling == "sim3_closed":
            T, N, _ = gt_points.shape
            gt_flat = gt_points.reshape(-1, 3)
            pred_flat = pred_points.reshape(-1, 3)
            s_, R_, t_ = estimate_sim3(pred_flat, gt_flat, ransac=False)
            pred_aligned_flat = s_ * (R_ @ pred_flat.T).T + t_
            pred_aligned = pred_aligned_flat.reshape(T, N, 3)
        else:
            raise ValueError(f"Unknown scaling: {scaling}")

    dists = np.linalg.norm(pred_aligned - gt_points, axis=-1)  # (T,N)

    fractions = {}
    total_points = int(dists.size)
    for thr, fixed_threshold in PIXEL_TO_FIXED_METRIC_THRESH.items():
        within_dist = dists <= float(fixed_threshold)
        fractions[int(thr)] = float(within_dist.sum()) / float(total_points) if total_points > 0 else float("nan")

    avg_pts_within = float(np.mean(list(fractions.values()))) if fractions else float("nan")

    if compute_epe:
        valid_distances = dists[np.isfinite(dists)]
        epe = float(valid_distances.mean()) if valid_distances.size > 0 else float("inf")
        return avg_pts_within, pred_aligned, fractions, (s_, R_, t_), epe

    return avg_pts_within, pred_aligned, fractions, (s_, R_, t_)
