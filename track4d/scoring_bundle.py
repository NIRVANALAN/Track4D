"""Exact selected-query replay of the released closed-form Sim(3) scorer.

Stores all evaluated query trajectories and all 49 timestamps, losslessly.
This reproduces scoring from saved predictions, not model execution.
"""

import numpy as np
from third_party.st4rtrack_eval.track_eval_util import compute_average_pts_within_thresh


def selected_queries(gt, prediction):
    t = min(gt["num_frames"], len(prediction))
    if t != 49:
        raise ValueError("Release scoring bundle requires exactly 49 frames")
    visible = gt["visibility"][0]
    uv = gt["tracks_uv"][0, visible].astype(np.float32)
    target = gt["tracks_xyz_world"][:t, visible].astype(np.float32)
    hg, wg = gt["image_hw"]
    _, h, w, _ = prediction.shape
    uv = uv * np.array([w / float(wg), h / float(hg)], dtype=np.float32)
    keep = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    if not keep.any():
        return None
    uv = uv[keep]
    target = target[:, keep]
    x = np.clip(np.round(uv[:, 0]).astype(np.int64), 0, w - 1)
    y = np.clip(np.round(uv[:, 1]).astype(np.int64), 0, h - 1)
    return target, prediction[:t, y, x].astype(np.float32), np.stack((x, y), -1)


def score(gt, pred, intrinsics):
    if gt.shape != pred.shape or gt.ndim != 3 or gt.shape[0] != 49 or gt.shape[-1] != 3:
        raise ValueError("Require matching [49,N,3] selected trajectories")

    def evaluate(g, p):
        apd, _, _, _, epe = compute_average_pts_within_thresh(
            g, p, scaling="sim3_closed", intrinsics_params=intrinsics, compute_epe=True
        )
        return dict(epe=float(epe), apd=float(apd))

    result = {"all": evaluate(gt, pred)}
    dynamic = np.linalg.norm(gt[1:] - gt[:-1], axis=-1).sum(0) > 0.01
    if dynamic.any():
        result["dynamic"] = evaluate(gt[:, dynamic], pred[:, dynamic])
    return result
