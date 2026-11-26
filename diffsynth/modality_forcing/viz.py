"""Robust sample-strip MP4 for JiT runs (depth / track / joint), matching the v17 pixel_token_residual_diag
look: [ rgb | <field>_gt | <field>_pred | <field>_err ] with column labels, per frame -> one mp4.

- track: signed K-space RESIDUAL colorize + error MAGNITUDE (Spectral_r) via the proven infer_vdpm helpers
  (same as debug_latents' residual_diag).
- depth: Spectral_r depth (median-normalized) + abs error.
Never raises (best-effort); used by the sample-only path so every JiT run drops a viewable mp4 + metrics.jsonl.
"""
from __future__ import annotations
import os, sys
import numpy as np

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_MID = os.path.join(_REPO, "examples", "wanvideo", "model_inference")
if _MID not in sys.path:
    sys.path.insert(0, _MID)


def _to_t(x):
    import torch
    return x.detach().float().cpu() if isinstance(x, torch.Tensor) else torch.as_tensor(np.asarray(x), dtype=torch.float32)


def _rgb_frames(rgb, n, H, W=None):
    """rgb -> list of (H,H,3) uint8 arrays, or None."""
    try:
        if rgb is None:
            return None
        from PIL import Image
        W = H if W is None else int(W)
        if isinstance(rgb, (list, tuple)) and len(rgb) and hasattr(rgb[0], "size"):
            ims = [im.convert("RGB").resize((W, H)) for im in rgb[:n]]
            return [np.asarray(im) for im in ims]
        a = _to_t(rgb).numpy()
        if a.ndim == 5: a = a[0]
        if a.ndim == 4 and a.shape[0] == 3: a = np.transpose(a, (1, 2, 3, 0))   # (3,T,H,W)->(T,H,W,3)
        elif a.ndim == 4 and a.shape[1] == 3: a = np.transpose(a, (0, 2, 3, 1))
        else: return None
        if a.min() < -0.01: a = (a + 1) / 2
        return [np.asarray(Image.fromarray(np.clip(f*255,0,255).astype(np.uint8)).resize((W, H))) for f in a[:n]]
    except Exception:
        return None


def _depth_cols(pred, gt, valid):
    import matplotlib
    cm = matplotlib.colormaps.get_cmap("Spectral_r"); cmt = matplotlib.colormaps.get_cmap("turbo")
    def _thw(x):                                                  # (B,1,T,H,W)/(1,T,H,W)/(T,H,W) -> (T,H,W)
        a = _to_t(x).numpy()
        while a.ndim > 3: a = a[0]
        return a
    p, g, v = _thw(pred), _thw(gt), _thw(valid) > 0
    s = float(np.median(g[v])) if v.any() else 1.0
    col = lambda d: (cm(np.clip(d/max(s*2,1e-6),0,1))[...,:3]*255).astype(np.uint8)
    err = np.abs(p-g); e95 = float(np.percentile(err[v],95)) if v.any() else 1.0
    et = (cmt(np.clip(err/max(e95,1e-6),0,1))[...,:3]*255).astype(np.uint8); et[~v] = 0
    valid_rgb = np.zeros((*v.shape, 3), dtype=np.uint8)
    valid_rgb[v] = np.array([40, 230, 80], dtype=np.uint8)
    return [("depth_gt", col(g)), ("depth_pred", col(p)), ("depth_err", et), ("depth_valid", valid_rgb)]


def _query_condition_cols(query_condition, frames):
    """Render signed-log query XYZ and validity, repeated across the video."""
    q = _to_t(query_condition).numpy()
    if q.ndim == 4:
        q = q[0]
    if q.ndim != 3 or q.shape[0] != 4:
        raise ValueError(f"query_condition must be (B,4,H,W) or (4,H,W), got {q.shape}")
    xyz = np.transpose(q[:3], (1, 2, 0))
    xyz_rgb = (np.clip(0.5 + 0.5 * np.tanh(xyz), 0.0, 1.0) * 255).astype(np.uint8)
    valid_rgb = np.zeros((*q.shape[1:], 3), dtype=np.uint8)
    valid_rgb[q[3] > 0.5] = np.array([40, 230, 80], dtype=np.uint8)
    return [
        ("query_log_xyz", np.repeat(xyz_rgb[None], int(frames), axis=0)),
        ("query_valid", np.repeat(valid_rgb[None], int(frames), axis=0)),
    ]



def _track_cols(pred_resid, gt_resid, valid):
    """K-space residual (3,T,H,W) -> signed residual colorize + err magnitude (reference residual_diag look).
    Render the FULL frame (bg residual=0 -> gray; moving -> vivid color); the colorizer clamps to [-1,1]."""
    from infer_vdpm_track_kubric_xyz import _signed_unit_residual_to_rgb_frames, _error_to_rgb_frames
    import torch
    pr, gr = _to_t(pred_resid), _to_t(gt_resid)                  # K-space (B,3,T,H,W)
    if pr.ndim == 5: pr, gr = pr[0], gr[0]                       # -> (3,T,H,W)
    vv = _to_t(valid)
    while vv.ndim > 3: vv = vv[0]                                # -> (T,H,W)
    v = vv
    err = (pr - gr).pow(2).sum(0).clamp_min(0).sqrt()          # (T,H,W)
    gtf = [np.asarray(im) for im in _signed_unit_residual_to_rgb_frames(gr, v)]
    pf = [np.asarray(im) for im in _signed_unit_residual_to_rgb_frames(pr, v)]
    ef = [np.asarray(im) for im in _error_to_rgb_frames(err, v)]
    return [("track_gt", np.stack(gtf)), ("track_pred", np.stack(pf)), ("track_err", np.stack(ef))]



def _project_absolute_tracks(abs_track, valid, camera_pose_c2w, camera_intrinsics, common_scale):
    """Project frame-0-coordinate absolute 3D tracks into target RGB frames."""
    import torch
    xyz = _to_t(abs_track)
    vv = _to_t(valid)
    while vv.ndim > 3:
        vv = vv[0]
    c2w = _to_t(camera_pose_c2w)
    intr = _to_t(camera_intrinsics)
    while c2w.ndim > 3:
        c2w = c2w[0]
    while intr.ndim > 3:
        intr = intr[0]
    scale = float(_to_t(common_scale).reshape(-1)[0])
    T, H, W = xyz.shape[:3]
    stride = max(4, int(round((H * W / 1200.0) ** 0.5)))
    ys, xs = torch.arange(0, H, stride), torch.arange(0, W, stride)
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    yy, xx = yy.reshape(-1), xx.reshape(-1)
    xyz = xyz[:, yy, xx]
    vis = vv[:, yy, xx] > 0.5
    rel = torch.linalg.inv(c2w) @ c2w[:1]
    rel = rel.clone()
    rel[:, :3, 3] /= max(scale, 1e-8)
    cam = torch.einsum("tij,tnj->tni", rel[:, :3, :3], xyz) + rel[:, None, :3, 3]
    z = cam[..., 2]
    uvw = torch.einsum("tij,tnj->tni", intr, cam)
    uv = uvw[..., :2] / z.clamp_min(1e-8)[..., None]
    inside = ((z > 1e-6) & torch.isfinite(uv).all(-1)
              & (uv[..., 0] >= 0) & (uv[..., 0] < W)
              & (uv[..., 1] >= 0) & (uv[..., 1] < H))
    return uv.numpy(), (vis & inside).numpy()


def _paint_trajectory_frames(rgb_frames, tracks, visible, trail=12):
    """CoTracker/CoWTracker-style colored 2D trajectory trails."""
    from PIL import Image, ImageDraw
    import matplotlib
    colors = (matplotlib.colormaps.get_cmap("gist_rainbow")(
        np.linspace(0.0, 1.0, tracks.shape[1], endpoint=False))[:, :3] * 255).astype(np.uint8)
    out = []
    for t, rgb in enumerate(rgb_frames):
        canvas = Image.fromarray((np.asarray(rgb).astype(np.float32) * 0.55).astype(np.uint8))
        draw = ImageDraw.Draw(canvas)
        start = max(0, t - int(trail))
        for p in range(tracks.shape[1]):
            color = tuple(int(x) for x in colors[p])
            segment = []
            for q in range(start, t + 1):
                if visible[q, p]:
                    segment.append(tuple(float(x) for x in tracks[q, p]))
                elif len(segment) >= 2:
                    draw.line(segment, fill=color, width=2)
                    segment = []
                else:
                    segment = []
            if len(segment) >= 2:
                draw.line(segment, fill=color, width=2)
            if visible[t, p]:
                x, y = tracks[t, p]
                draw.ellipse((x-2, y-2, x+2, y+2), fill=color)
        out.append(np.asarray(canvas))
    return np.stack(out)


def save_geometry_tracking_mp4(path, rgb, pred_abs, gt_abs, track_valid,
                               pred_depth, gt_depth, depth_valid, depth_supervision,
                               camera_pose_c2w, camera_intrinsics, common_scale,
                               query_condition=None, fps=10):
    """Projected GT/predicted 2D tracks plus depth and mask diagnostics."""
    try:
        import imageio.v2 as imageio
        from PIL import Image
        from diffsynth.diffusion.debug_latents import _draw_column_captions
        pred, gt = _to_t(pred_abs), _to_t(gt_abs)
        if pred.ndim == 5:
            pred, gt = pred[0], gt[0]
        T, H, W = pred.shape[:3]
        rgbf = _rgb_frames(rgb, T, H, W)
        pred_uv, pred_vis = _project_absolute_tracks(
            pred, track_valid, camera_pose_c2w, camera_intrinsics, common_scale)
        gt_uv, gt_vis = _project_absolute_tracks(
            gt, track_valid, camera_pose_c2w, camera_intrinsics, common_scale)
        track_gt = _paint_trajectory_frames(rgbf, gt_uv, gt_vis)
        track_pred = _paint_trajectory_frames(rgbf, pred_uv, pred_vis)
        panels = _depth_cols(pred_depth, gt_depth, depth_valid)
        supervised = _to_t(depth_supervision).numpy()
        while supervised.ndim > 3:
            supervised = supervised[0]
        sup_rgb = np.zeros((*supervised.shape, 3), dtype=np.uint8)
        sup_rgb[supervised > 0] = np.array([40, 230, 80], dtype=np.uint8)
        panels.append(("depth_supervision", sup_rgb))
        if query_condition is not None:
            panels.extend(_query_condition_cols(query_condition, T))
        labels = ["rgb", "track_gt_2d", "track_pred_2d"] + [p[0] for p in panels]
        rows = []
        for t in range(T):
            cols = [rgbf[t], track_gt[t], track_pred[t]]
            cols += [np.asarray(Image.fromarray(panel[1][t]).resize((W, H))) for panel in panels]
            rows.append(np.asarray(_draw_column_captions(
                Image.fromarray(np.concatenate(cols, axis=1)), labels)))
        pad_h, pad_w = (-rows[0].shape[0]) % 16, (-rows[0].shape[1]) % 16
        if pad_h or pad_w:
            rows = [np.pad(row, ((0,pad_h),(0,pad_w),(0,0)), mode="constant") for row in rows]
        imageio.mimsave(path, rows, fps=int(fps), macro_block_size=16)
        return True
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[viz] save_geometry_tracking_mp4 failed: {e}")
        return False


def save_sample_mp4(path, rgb, items, fps=10):
    """items: list of (kind, pred, gt, valid); kind in {'depth','track'} (track pred/gt = K-space residual)."""
    try:
        import imageio.v2 as imageio
        from PIL import Image
        from diffsynth.diffusion.debug_latents import _draw_column_captions
        panels = []
        for kind, pred, gt, valid in items:
            panels += (_depth_cols(pred, gt, valid) if kind == "depth" else _track_cols(pred, gt, valid))
        if not panels:
            return False
        T = min(p[1].shape[0] for p in panels); H = panels[0][1].shape[1]
        rgbf = _rgb_frames(rgb, T, H)
        labels = (["rgb"] if rgbf is not None else []) + [p[0] for p in panels]
        rows = []
        for t in range(T):
            cols = ([rgbf[t]] if rgbf is not None else []) + [np.asarray(Image.fromarray(p[1][t]).resize((H, H))) for p in panels]
            frame = Image.fromarray(np.concatenate(cols, axis=1))
            rows.append(np.asarray(_draw_column_captions(frame, labels)))
        # Keep the codec-friendly macroblock contract without allowing imageio
        # to resize the rendered panels (the caption bar makes height 284).
        frame_h, frame_w = rows[0].shape[:2]
        pad_h, pad_w = (-frame_h) % 16, (-frame_w) % 16
        if pad_h or pad_w:
            rows = [np.pad(row, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant") for row in rows]
        imageio.mimsave(path, rows, fps=int(fps), macro_block_size=16)
        return True
    except Exception as e:
        import traceback; traceback.print_exc()
        print(f"[viz] save_sample_mp4 failed: {e}")
        return False
