"""Render a saved dense MoT prediction in its supplied native camera gauge.

The camera NPZ must provide cameras_c2w, intrinsics, query_xy. Intrinsics must
already match the prediction raster; poses must use the prediction's gauge.
No ground truth, similarity fitting, model execution or rescoring occurs.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from track4d.mot.visualization import project_tracks, render_video


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prediction", required=True)
    p.add_argument("--rgb_cache", required=True)
    p.add_argument("--cameras", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--fps", type=int, default=12)
    p.add_argument("--trail", type=int, default=12)
    args = p.parse_args()
    with np.load(args.prediction, allow_pickle=False) as data:
        prediction = data["pred_track"]  # [3,T,H,W], not a historical RTV layout
    with np.load(args.rgb_cache, allow_pickle=False) as data:
        rgb = data["images"].transpose(0, 2, 3, 1)
    with np.load(args.cameras, allow_pickle=False) as data:
        cameras, k, xy = data["cameras_c2w"], data["intrinsics"], data["query_xy"]
    if prediction.ndim != 4 or prediction.shape[0] != 3 or not np.isfinite(prediction).all():
        raise ValueError("expected finite MoT pred_track [3,T,H,W]")
    _, frames, h, w = prediction.shape
    if len(rgb) != frames or xy.ndim != 2 or xy.shape[1] != 2:
        raise ValueError("RGB frame count/query layout mismatch")
    x, y = xy.T.astype(int)
    if not np.array_equal(xy, np.stack((x, y), -1)) or not (
            (x >= 0).all() and (x < w).all() and (y >= 0).all() and (y < h).all()):
        raise ValueError("queries must be integer pixels inside the prediction raster")
    sparse = prediction[:, :, y, x].transpose(1, 2, 0)
    uv, support = project_tracks(sparse, k, cameras, (h, w))
    # Display-only RGB resize; predictions and query sampling are unchanged.
    rgb = np.stack([cv2.resize(frame, (w, h), interpolation=cv2.INTER_LINEAR) for frame in rgb])
    rgb = (rgb*255).round().clip(0, 255).astype(np.uint8)
    render_video(rgb, uv, support, xy, args.output, fps=args.fps, trail=args.trail)
    Path(args.output).with_suffix(".json").write_text(json.dumps(dict(vars(args),
        frames=frames, queries=len(xy), scoring="none; qualitative native projection",
        support="finite positive depth and in-frame; not learned or GT visibility",
        in_frame_per_frame=support.sum(1).tolist()), indent=2))


if __name__ == "__main__":
    main()
