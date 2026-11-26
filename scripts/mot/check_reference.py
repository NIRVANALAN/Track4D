"""Compare native MoT outputs with a saved sparse reference, without fitting.

This is an implementation-parity Gate, not EPE/APD or a benchmark oracle.
The reference NPZ contains tracks [T,N,3] and integer query_xy [N,2].
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def compare(prediction, tracks, query_xy, *, atol, rtol):
    if prediction.ndim != 4 or prediction.shape[0] != 3:
        raise ValueError("prediction must be [3,T,H,W]")
    _, frames, h, w = prediction.shape
    if query_xy.ndim != 2 or query_xy.shape[1] != 2 or tracks.shape != (frames, len(query_xy), 3):
        raise ValueError("reference frame/query shape mismatch")
    x, y = query_xy.T.astype(int)
    if not np.array_equal(query_xy, np.stack((x, y), -1)) or not (
            (x >= 0).all() and (x < w).all() and (y >= 0).all() and (y < h).all()):
        raise ValueError("reference queries must be integer pixels in the prediction raster")
    actual = prediction[:, :, y, x].transpose(1, 2, 0).astype(np.float64)
    reference = tracks.astype(np.float64)
    if not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError("nonfinite prediction/reference")
    error = actual-reference
    close = np.isclose(actual, reference, atol=atol, rtol=rtol)
    return dict(passed=bool(close.all()), frames=frames, queries=len(query_xy),
        atol=atol, rtol=rtol, mismatched_elements=int((~close).sum()),
        max_absolute_error=float(np.abs(error).max()),
        mean_absolute_error=float(np.abs(error).mean()),
        rmse=float(np.sqrt(np.mean(error**2))),
        per_frame_max_absolute_error=np.abs(error).max(axis=(1, 2)).tolist(),
        protocol="native coordinates; identical saved query pixels; no alignment/refit")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prediction", required=True)
    p.add_argument("--reference", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--atol", type=float, default=2e-5)
    p.add_argument("--rtol", type=float, default=2e-5)
    args = p.parse_args()
    if args.atol < 0 or args.rtol < 0:
        raise ValueError("tolerances must be nonnegative")
    out = Path(args.output)
    if out.exists():
        raise FileExistsError(out)
    with np.load(args.prediction, allow_pickle=False) as data:
        prediction = data["pred_track"]
    with np.load(args.reference, allow_pickle=False) as data:
        row = compare(prediction, data["tracks"], data["query_xy"], atol=args.atol, rtol=args.rtol)
    row.update(prediction=str(args.prediction), reference=str(args.reference),
        prediction_sha256=sha256(args.prediction), reference_sha256=sha256(args.reference))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(row, indent=2))
    print(json.dumps(row, indent=2))
    if not row["passed"]:
        raise SystemExit("MoT native-coordinate reference parity failed; inspect saved report")


if __name__ == "__main__":
    main()
