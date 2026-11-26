"""Recompute all-point/dynamic EPE/APD from exact saved query tensors on CPU."""

import os

os.environ.setdefault("TRACK4D_FLASH_ATTN_PROVIDER", "fa2")
os.environ.setdefault("DISABLE_FLASH_ATTN_3", "1")
from scripts.train.attention_provider import configure_attention_provider

configure_attention_provider()
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from track4d.scoring_bundle import score


def check_metrics(actual, expected, *, epe_atol, apd_atol, context):
    """Check references without changing the scorer or its returned values."""
    for key, value in expected.items():
        np.testing.assert_allclose(
            actual[key], value, rtol=0,
            atol=apd_atol if key == "apd" else epe_atol,
            err_msg=f"{context}: {key}",
        )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--variant", nargs="+")
    p.add_argument("--check", action="store_true")
    p.add_argument("--epe-atol", type=float, default=1e-6,
                   help="Absolute reference-check tolerance for EPE; never changes scoring")
    p.add_argument("--apd-atol", type=float, default=1e-6,
                   help="Absolute reference-check tolerance for APD fractions; never changes scoring")
    args = p.parse_args()
    if any(not np.isfinite(v) or v < 0 for v in (args.epe_atol, args.apd_atol)):
        p.error("Reference-check tolerances must be finite and nonnegative")
    root = Path(args.root)
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest["schema"] != "track4d-scoring-bundle-v1":
        raise ValueError("Unknown bundle schema")
    print(manifest["protocol"])
    if args.check:
        print(f"[check tolerances] EPE={args.epe_atol:g}; APD fraction={args.apd_atol:g}; rtol=0")
    print(
        "| Model / backend | Dataset | Sequences | All EPE / APD | Dynamic EPE / APD |"
    )
    print("| --- | --- | ---: | --- | --- |")
    for name in args.variant or manifest["variants"]:
        for ds, record in manifest["variants"][name]["datasets"].items():
            rows = []
            for case in record["cases"]:
                path = root / case["file"]
                if hashlib.sha256(path.read_bytes()).hexdigest() != case["sha256"]:
                    raise ValueError(f"Corrupt payload: {path}")
                with np.load(path, allow_pickle=False) as d:
                    row = score(d["gt"], d["pred"], d["intrinsics"])
                if args.check:
                    for group, metrics in case["expected"].items():
                        check_metrics(row[group], metrics,
                                      epe_atol=args.epe_atol, apd_atol=args.apd_atol,
                                      context=f"{name}/{ds}/{case['file']}/{group}")
                rows.append(row)
            means = {
                g: {
                    k: float(np.mean([r[g][k] for r in rows if g in r]))
                    for k in ("epe", "apd")
                }
                for g in ("all", "dynamic")
                if any(g in r for r in rows)
            }
            if args.check:
                check_metrics(means["all"], record["expected_all"],
                              epe_atol=args.epe_atol, apd_atol=args.apd_atol,
                              context=f"{name}/{ds}/all macro")

            def cell(g):
                return (
                    f"{means[g]['epe']:.6f} / {means[g]['apd']:.6f}"
                    if g in means
                    else "N/A"
                )

            print(
                f'| {name} | {ds} | {len(rows)} | {cell("all")} | {cell("dynamic")} |',
                flush=True,
            )
    if args.check:
        print(
            "[PASS] Recomputed from saved trajectories; checked per sequence and macro. No model inference."
        )


if __name__ == "__main__":
    main()
