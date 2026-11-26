"""Visualize the 3D track (dense field) projected to 2D, CoTracker/CoWTracker-style overlay on the video.

For sparse datasets (synthverse/PO) the residual debug panel is ~all grey (0.5% valid). Instead, take
the valid query points, reconstruct their absolute 3D trajectory (xyz_cond[:,q] + residual), transform
camera-q -> camera-t via the per-frame poses, project with K (scale-invariant), and paint the 2D
tracks on the rgb video using CoWTracker's paint_point_track.

Usage: python scripts/viz_3d_track_to_2d_cotracker.py [data_config] [out.mp4] [n_points]
"""
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "examples/wanvideo/model_inference"))

os.environ.setdefault("TRACK4D_FLASH_ATTN_PROVIDER", "fa2")
os.environ.setdefault("DISABLE_FLASH_ATTN_3", "1")
from scripts.train.attention_provider import configure_attention_provider

configure_attention_provider()

cowtracker_root = os.environ.get("COWTRACKER_ROOT")
if cowtracker_root:
    sys.path.insert(0, cowtracker_root)

import imageio
import numpy as np
import torch
from infer_vdpm_track_kubric_xyz import _load_stream3r_dataset_from_config  # noqa
from diffsynth.core.data.stream3r_adapter import Stream3RDatasetAdapter  # noqa

try:
    from cowtracker.utils.visualization import paint_point_track  # noqa
except ModuleNotFoundError as exc:
    raise ModuleNotFoundError(
        "CoWTracker is required for this optional visualization. Install it "
        "as a package or set COWTRACKER_ROOT to its checkout."
    ) from exc


def _rgb_frames(video, H, W):
    """-> (T,H,W,3) uint8 from the adapter 'video' list (PIL or array, possibly [-1,1])."""
    out = []
    for f in video:
        a = np.asarray(f).astype(np.float32)
        if a.ndim == 3 and a.shape[0] in (1, 3) and a.shape[-1] not in (1, 3):
            a = a.transpose(1, 2, 0)
        if a.max() <= 1.5:
            a = (a * 0.5 + 0.5) if a.min() < -0.01 else a
            a = a * 255.0
        out.append(np.clip(a, 0, 255).astype(np.uint8))
    return np.stack(out)


def main():
    pos = [a for a in sys.argv[1:] if not a.startswith("--")]
    flags = {a.split("=", 1)[0]: (a.split("=", 1)[1] if "=" in a else "") for a in sys.argv[1:] if a.startswith("--")}
    cfg = pos[0] if len(pos) > 0 else "configs/track4d_v17_overfit_synthverse2_256x256_random13.yaml"
    out = pos[1] if len(pos) > 1 else "/tmp/track3d_to_2d.mp4"
    npts = int(pos[2]) if len(pos) > 2 else 400
    pred_npz = flags.get("--pred_npz") or None      # qjit sample_NNN.npz -> paint the PREDICTED track (not GT)
    clip_idx = int(flags.get("--clip", "0"))        # which dataset clip; MUST match the sample npz index
    split = flags.get("--split", "train")           # MUST match the split the sample npz was produced from
    base = _load_stream3r_dataset_from_config(cfg, split=split)
    ds = Stream3RDatasetAdapter(base, default_prompt="", depth_to_disparity=False, normalize_depth=True,
        depth_mode="depth", repeat=1, prediction_type="pointmap", prefer_track=True,
        return_xyz_video_condition=True, predict_track_residual=True, return_camera_motion_condition=True,
        common_scale_stat="mean")
    if hasattr(ds, "set_epoch"):
        ds.set_epoch(0)
    s = ds[clip_idx]
    track = np.asarray(s["track"], np.float32)            # (3,T,H,W) residual
    xyz_q = np.asarray(s["xyz_video_cond"], np.float32)[:, int(s.get("track_query_idx", 0))]  # (3,H,W) camera-q
    m = np.asarray(s["track_valid_mask"], bool)[0]        # (T,H,W)
    K = np.asarray(s["source_camera"]["intrinsics"], np.float32)          # (3,3)
    c2w = np.asarray(s["source_camera"]["c2w_opencv"], np.float32)        # (T,4,4)
    scale = float(s.get("common_scale") or 1.0)
    _, T, H, W = track.shape
    q = int(s.get("track_query_idx", 0))
    abs_track = xyz_q[:, None] + track                    # (3,T,H,W) abs 3D in camera-q frame (GT)
    if pred_npz:                                           # paint the qjit PREDICTION instead of GT
        pa = np.load(pred_npz)["pred_abs"].astype(np.float32)   # (1,3,T,H,W) or (3,T,H,W), camera-q /common_scale
        if pa.ndim == 5:
            pa = pa[0]
        if tuple(pa.shape) != tuple(abs_track.shape):
            raise ValueError(f"pred_abs {pa.shape} != GT abs_track {abs_track.shape}; ensure --clip matches the sample npz index")
        abs_track = pa
        print(f"using PRED abs_track from {pred_npz}")

    # pick valid query points (subsample)
    ys, xs = np.where(m[q])
    if len(ys) == 0:
        print("no valid query points"); return
    sel = np.random.RandomState(0).choice(len(ys), size=min(npts, len(ys)), replace=False)
    ys, xs = ys[sel], xs[sel]
    P = len(ys)

    pts = np.zeros((P, T, 2), np.float32)
    vis = np.zeros((P, T), bool)
    w2c = np.linalg.inv(c2w)
    for t in range(T):
        Xq = abs_track[:, t, ys, xs]                      # (3,P) camera-q, normalized
        # camera-q -> camera-t: R*Xq + t_metric/scale  (t scaled to match normalized points)
        M = w2c[t] @ c2w[q]
        R, tr = M[:3, :3], M[:3, 3] / max(scale, 1e-9)
        Xt = R @ Xq + tr[:, None]                          # (3,P) camera-t
        Z = Xt[2]
        u = K[0, 0] * Xt[0] / Z + K[0, 2]
        v = K[1, 1] * Xt[1] / Z + K[1, 2]
        pts[:, t, 0] = u; pts[:, t, 1] = v
        vis[:, t] = m[t, ys, xs] & (Z > 1e-4)
    # sanity: at query frame projected pts should match (xs,ys)
    err = np.abs(pts[:, q, 0] - xs).mean() + np.abs(pts[:, q, 1] - ys).mean()
    print(f"query-frame reproj err: {err:.2f}px (should be ~0)  scale={scale:.3f}  P={P} pts, {vis.mean()*100:.0f}% visible")

    frames = _rgb_frames(s["video"], H, W)
    painted = paint_point_track(frames, pts, vis)
    if (np.array(painted.shape[1:3]) % 16).any():  # macro_block warning avoidance
        pass
    imageio.mimwrite(out, list(painted.astype(np.uint8)), fps=8, quality=8, macro_block_size=1)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
