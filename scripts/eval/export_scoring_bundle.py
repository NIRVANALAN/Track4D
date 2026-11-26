"""Export exact sampled prediction/GT tensors with historical score checks.

Input JSON: variants -> name -> {pred_root, gt_root, metrics, datasets}.
Dataset selection is explicit. Export never runs inference or changes scores.
"""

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
from third_party.st4rtrack_eval.tapvid3d_io import load_tapvid3d_tracks_npz
from third_party.st4rtrack_eval.evaluate_st4rtrack import (
    _load_pred_thwc,
    _eval_track_sequence,
)
from track4d.scoring_bundle import selected_queries, score


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--sources", required=True)
    p.add_argument("--output", required=True)
    args = p.parse_args()
    source = json.loads(Path(args.sources).read_text())
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    result = dict(
        schema="track4d-scoring-bundle-v1",
        protocol="49 frames; query-0 visible and in bounds; rounded nearest sampling; all timestamps; closed-form Sim(3); APD fractions; per-sequence macro mean; dynamic subset refits independently",
        variants={},
    )
    for variant, config in source["variants"].items():
        reference = json.loads(Path(config["metrics"]).read_text())["datasets"]
        datasets = {}
        for ds in config["datasets"]:
            expected = reference[ds]["track"]
            refs = {r["video_name"]: r for r in expected["per_sequence"]}
            cases = []
            skipped = []
            gtpaths = sorted((Path(config["gt_root"]) / ds).glob("*.npz"))
            if len(gtpaths) != 50:
                raise ValueError(f"{ds}: require 50 GT sequences")
            for path in gtpaths:
                predpath = Path(config["pred_root"]) / ds / path.name
                if not predpath.is_file():
                    raise FileNotFoundError(predpath)
                gt = load_tapvid3d_tracks_npz(str(path), num_frames=49)
                pred = _load_pred_thwc(str(predpath), ["pred_track"])
                selected = selected_queries(gt, pred)
                if selected is None:
                    if (
                        ds != "adt_mini"
                        or path.stem != "Apartment_release_decoration_skeleton_seq139_8"
                    ):
                        raise ValueError(f"Unexpected empty support: {path}")
                    skipped.append(path.stem)
                    continue
                target, tracks, xy = selected
                actual = score(target, tracks, gt["intrinsics"])
                current_dense = _eval_track_sequence(gt, pred, True, False)
                historical = refs[path.stem]
                deltas = {}
                for group, suffix in [("all", ""), ("dynamic", "_dyn")]:
                    if group not in actual:
                        continue
                    for key, value in actual[group].items():
                        metric = f"{key}_sim3_closed{suffix}"
                        np.testing.assert_allclose(
                            value, current_dense[metric], rtol=0, atol=1e-6
                        )
                        deltas[f"{group}_{key}"] = value - historical[metric]
                dest = out / variant / ds / path.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    dest,
                    gt=target,
                    pred=tracks,
                    intrinsics=gt["intrinsics"],
                    query_xy=xy,
                )
                with np.load(dest, allow_pickle=False) as d:
                    replay = score(d["gt"], d["pred"], d["intrinsics"])
                for group, values in actual.items():
                    for key, value in values.items():
                        np.testing.assert_allclose(
                            replay[group][key], value, rtol=0, atol=1e-6
                        )
                cases.append(
                    dict(
                        sequence=path.stem,
                        file=str(dest.relative_to(out)),
                        sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                        expected=replay,
                        delta_from_historical=deltas,
                    )
                )
            if len(cases) != (49 if ds == "adt_mini" else 50):
                raise ValueError(f"Incomplete {ds}")
            mean = expected["mean"]
            fresh = {
                k: float(np.mean([r["expected"]["all"][k] for r in cases]))
                for k in ("epe", "apd")
            }
            datasets[ds] = dict(
                cases=cases,
                skipped=skipped,
                expected_all=fresh,
                historical_all=dict(
                    epe=mean["epe_sim3_closed"], apd=mean["apd_sim3_closed"]
                ),
                historical_max_abs_delta={
                    k: max(
                        abs(c["delta_from_historical"][k])
                        for c in cases
                        if k in c["delta_from_historical"]
                    )
                    for k in sorted(
                        {k for c in cases for k in c["delta_from_historical"]}
                    )
                },
            )
            print(
                f"[bundle] {variant} {ds}: {len(cases)} sequences verified", flush=True
            )
        result["variants"][variant] = dict(
            datasets=datasets,
            source_metrics_sha256=hashlib.sha256(
                Path(config["metrics"]).read_bytes()
            ).hexdigest(),
            checkpoint="MoT recovery1000",
            note="Fresh scores verified against current dense scorer and lossless NPZ roundtrip; historical deltas retained explicitly.",
        )
        (out / "manifest.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
