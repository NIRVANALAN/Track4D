"""Strict MoT inference from prepared RGB + geometry caches.

Run from the repository root via scripts/train/launch_v2v.py.
Small gates and full WorldTrack scoring are deliberately distinct modes.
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
import time


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("wan_root", "t5_path", "vae_path", "tokenizer_path", "checkpoint",
                 "cache_root", "output_root"):
        p.add_argument("--"+name, required=True)
    p.add_argument("--datasets", nargs="+", required=True)
    p.add_argument("--primary_resolution", nargs=2, type=int, required=True)
    p.add_argument("--adt_resolution", nargs=2, type=int, required=True)
    p.add_argument("--lora_rank", type=int, required=True)
    p.add_argument("--lora_targets", required=True)
    p.add_argument("--motion_hidden_dim", type=int, required=True)
    p.add_argument("--motion_ffn_dim", type=int, required=True)
    p.add_argument("--tap_layers", nargs=4, type=int, required=True)
    p.add_argument("--max_depth", type=float, required=True)
    p.add_argument("--limit", type=int, required=True, help="0 = full; positive = per-dataset Gate only")
    p.add_argument("--gt_root", required=True)
    p.add_argument("--score", type=int, choices=[0, 1], required=True)
    p.add_argument("--parse_args_only", action="store_true")
    return p


def main():
    args = parser().parse_args()
    if args.limit < 0 or (args.score and args.limit != 0):
        raise ValueError("scoring requires full membership: limit=0")
    if args.parse_args_only:
        print("[MoT] parser passed; full scoring cannot use a truncated Gate")
        return
    import numpy as np
    import torch
    from track4d.mot.model import MoTTracker
    from track4d.mot.protocol import load_cache, predict, windows
    out = Path(args.output_root)
    out.mkdir(parents=True, exist_ok=False)
    paths = sorted(Path(args.wan_root).glob("diffusion_pytorch_model*.safetensors"))
    if len(paths) != 3:
        raise ValueError("expected the three Wan2.2-TI2V-5B DiT shards")
    print(f"[MoT] checkpoint={args.checkpoint} datasets={args.datasets} limit={args.limit} "
          f"resolution={args.primary_resolution} CUDA_VISIBLE_DEVICES={os.environ.get('CUDA_VISIBLE_DEVICES')}", flush=True)
    torch.manual_seed(0)
    model = MoTTracker(model_paths=[[str(p) for p in paths], args.t5_path, args.vae_path],
        tokenizer_path=args.tokenizer_path, lora_rank=args.lora_rank,
        lora_targets=args.lora_targets, motion_hidden_dim=args.motion_hidden_dim,
        motion_ffn_dim=args.motion_ffn_dim, tap_layers=args.tap_layers, max_depth=args.max_depth)
    strict = model.load_checkpoint(args.checkpoint)
    print("[MoT strict checkpoint]", strict, flush=True)
    model.prepare_inference()
    contract = dict(vars(args), status="model initialized", strict_load=strict,
        checkpoint_sha256=sha256(args.checkpoint), windows=windows(),
        host=os.uname().nodename, gpu=torch.cuda.get_device_name(),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"), slurm_step_id=os.environ.get("SLURM_STEP_ID"),
        scoring_protocol="query-0-visible trajectories; all 49 timestamps; one closed Sim3; no per-frame visibility filter",
        cases=[])
    def record():
        (out/"contract.json").write_text(json.dumps(contract, indent=2))
    record()
    for ds in args.datasets:
        membership = sorted((Path(args.cache_root)/ds).glob("*.npz"))
        if args.score:
            gt_names = sorted(p.name for p in (Path(args.gt_root)/ds).glob("*.npz"))
            if len(gt_names) != 50 or [p.name for p in membership] != gt_names:
                raise ValueError(f"{ds}: missing/extra caches relative to fixed 50 GT clips")
        if not membership:
            raise FileNotFoundError(f"no cache files for {ds}")
        resolution = args.adt_resolution if ds == "adt_mini" else args.primary_resolution
        for path in membership[:args.limit] if args.limit else membership:
            begin = time.monotonic()
            rgb, xyz, valid, scale = load_cache(path, resolution)
            prediction = predict(model, rgb, xyz, scale).numpy()
            folder = out/ds
            folder.mkdir(exist_ok=True)
            np.savez_compressed(folder/path.name, pred_track=prediction, source_cache=str(path))
            contract["cases"].append(dict(dataset=ds, sequence=path.stem,
                source=str(path), source_sha256=sha256(path), shape=list(prediction.shape),
                finite=bool(np.isfinite(prediction).all()), seconds=time.monotonic()-begin))
            record()
            print(f"[MoT prediction] {ds}/{path.stem} finite=true shape={prediction.shape}", flush=True)
    if args.score:
        from third_party.st4rtrack_eval.evaluate_st4rtrack import EvalConfig, run_eval, _format_results_txt
        cfg = EvalConfig(str(out), args.gt_root, tuple(args.datasets), 49, 49, True, True,
            str(out/"metrics.txt"), str(out/"metrics.json"))
        metrics = run_eval(cfg)
        (out/"metrics.json").write_text(json.dumps(metrics, indent=2))
        (out/"metrics.txt").write_text(_format_results_txt(metrics))
        for ds, row in metrics["datasets"].items():
            skipped = row["track"]["skipped"]
            permitted = (ds == "adt_mini" and len(skipped) == 1
                and skipped[0]["video_name"] == "Apartment_release_decoration_skeleton_seq139_8"
                and skipped[0]["error"] == "no valid points to evaluate")
            if (row["missing_predictions"] or row["track"]["num_evaluated"] != (49 if permitted else 50)
                    or (skipped and not permitted)):
                raise RuntimeError(f"incomplete benchmark support: {ds}")
    contract["status"] = "evaluated" if args.score else "inference Gate completed; NOT benchmark scores"
    record()


if __name__ == "__main__":
    main()
