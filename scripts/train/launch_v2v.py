#!/usr/bin/env python
"""OmegaConf-driven launcher for Track4D experiments.

One YAML = one reproducible command; no env-var bash sprawl. ``run.script``
selects the Python entry point (the legacy Wan trainer by default, or the v1.7
frozen/online VDM probe trainer). ``train:`` keys map 1:1 to that entry point's
argparse flags (bool true -> flag present; false/null -> omitted), so the
launcher cannot silently maintain a second set of training defaults.

``run:`` is deliberately infrastructure-only: Accelerate, visible GPUs,
multi-node rendezvous, and process environment. Any YAML field can be
overridden from the CLI as an OmegaConf dotlist.

Usage:
    python scripts/train/launch_v2v.py <config.yaml> [dot.list=overrides ...]

Examples:
    python scripts/train/launch_v2v.py configs/experiments/v16_explicit_only_dptlite_sl1_lpips_k20_learnedtoken_49f.yaml
    python scripts/train/launch_v2v.py configs/experiments/...yaml run.gpus=2,3 train.num_frames=13
    python scripts/train/launch_v2v.py configs/experiments/...yaml run.parse_args_only=true   # smoke test
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys

from omegaconf import OmegaConf

from track4d.hf import resolve_hf_references

TRAIN_SCRIPT = "examples/wanvideo/model_training/train_wan_v2v.py"


def _validate_dotlist_overrides(overrides: list[str]) -> None:
    """Reject Hydra's ``+key=value`` syntax, which OmegaConf treats literally."""
    invalid = [item for item in overrides if item.startswith("+")]
    if invalid:
        joined = ", ".join(invalid)
        raise ValueError(
            "launch_v2v accepts OmegaConf dotlist overrides without Hydra's '+' "
            f"prefix; use 'train.key=value', not: {joined}"
        )


def _train_args(train_cfg: dict) -> list[str]:
    # This mechanical conversion is the config/argparse contract: experiment
    # YAML owns defaults, while the trainer parser owns type validation.
    args: list[str] = []
    for key, value in train_cfg.items():
        flag = f"--{key}"
        if value is None:
            continue
        if isinstance(value, bool):
            if value:
                args.append(flag)
        elif isinstance(value, (list, tuple)):
            args.append(flag)
            args.extend(str(v) for v in value)
        else:
            args.extend([flag, str(value)])
    return args


def main() -> None:
    if len(sys.argv) < 2 or sys.argv[1] in {"-h", "--help"}:
        sys.exit(__doc__)
    cfg = OmegaConf.load(sys.argv[1])
    if len(sys.argv) > 2:
        _validate_dotlist_overrides(sys.argv[2:])
        cfg = OmegaConf.merge(cfg, OmegaConf.from_dotlist(sys.argv[2:]))
    container = OmegaConf.to_container(cfg, resolve=True)
    # Keep infrastructure and model/data arguments separate. In particular,
    # only the latter are forwarded to the chosen training script.
    run = container.get("run") or {}
    train = container.get("train") or {}

    repo_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    env = os.environ.copy()
    for key, value in (run.get("env") or {}).items():
        env.setdefault(str(key), str(value))
    gpus = str(run.get("gpus") or env.get("CUDA_VISIBLE_DEVICES", "0"))
    env["CUDA_VISIBLE_DEVICES"] = gpus
    env["PYTHONPATH"] = repo_root + os.pathsep + env.get("PYTHONPATH", "")

    env_parse_only = env.get("TRACK4D_PARSE_ARGS_ONLY", "").strip().lower()
    parse_args_only = bool(run.get("parse_args_only", False)) or env_parse_only in {"1", "true", "yes", "on"}
    if not parse_args_only:
        train = resolve_hf_references(
            train,
            on_resolve=lambda uri, local: print(f"[launch_v2v] resolved {uri} -> {local}"),
        )

    # Single-process inference does not need an Accelerate launcher. Existing
    # training/RTV/NCMV configs retain the unchanged default path below.
    if bool(run.get("direct", False)):
        if int(run.get("num_processes") or 1) != 1 or int(run.get("num_machines") or 1) != 1:
            raise ValueError("run.direct requires one process on one machine")
        cmd = [sys.executable, str(run.get("script", TRAIN_SCRIPT))] + _train_args(train)
        if parse_args_only:
            cmd.append("--parse_args_only")
        print(f"[launch_v2v] config={sys.argv[1]} CUDA_VISIBLE_DEVICES={gpus}", flush=True)
        print("[launch_v2v] direct " + " ".join(shlex.quote(c) for c in cmd), flush=True)
        os.chdir(repo_root)
        sys.exit(subprocess.call(cmd, env=env))

    # Build the exact command before running it so the sbatch log records a
    # replayable Accelerate invocation.
    cmd = ["accelerate", "launch"]
    if run.get("accelerate_config"):
        cmd += ["--config_file", str(run["accelerate_config"])]
    if run.get("num_processes") is not None:
        cmd += ["--num_processes", str(run["num_processes"])]
    if run.get("num_machines") is not None:
        cmd += ["--num_machines", str(run["num_machines"])]
    machine_rank = run.get("machine_rank")
    if machine_rank is None and int(run.get("num_machines") or 1) > 1:
        # One launcher process is started per Slurm node.  Accelerate requires
        # a distinct machine rank even when its YAML has a static rank 0.
        machine_rank = env.get("SLURM_NODEID")
    if machine_rank is not None:
        cmd += ["--machine_rank", str(machine_rank)]
    if run.get("rdzv_backend"):
        cmd += ["--rdzv_backend", str(run["rdzv_backend"])]
    if run.get("main_process_ip"):
        cmd += ["--main_process_ip", str(run["main_process_ip"])]
    if run.get("main_process_port") is not None:              # 0 = auto-pick a free port (avoids 29500 clashes)
        cmd += ["--main_process_port", str(run["main_process_port"])]
    cmd.append(str(run.get("script", TRAIN_SCRIPT)))          # run.script overrides the target (e.g. online-LoRA probe)
    cmd += _train_args(train)
    # Keep the documented shell smoke switch working in addition to Hydra's
    # ``run.parse_args_only=true`` override. This must append the flag before
    # Accelerate starts children; the trainer exits after argparse validation,
    # before model/data/GPU construction.
    if parse_args_only:
        cmd.append("--parse_args_only")

    print(f"[launch_v2v] config={sys.argv[1]}  CUDA_VISIBLE_DEVICES={gpus}")
    print("[launch_v2v] " + " ".join(shlex.quote(c) for c in cmd))
    os.chdir(repo_root)
    sys.exit(subprocess.call(cmd, env=env))


if __name__ == "__main__":
    main()
