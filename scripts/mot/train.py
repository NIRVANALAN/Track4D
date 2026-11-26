"""Fine-tune the released MoT on explicit, prepared training windows.

This is a portable supervised continuation, not a reconstruction of the
historical eight-source curriculum. See docs/MOT_TRAINING.md.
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
import random
import time


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "wan_root",
        "t5_path",
        "vae_path",
        "tokenizer_path",
        "checkpoint",
        "manifest",
        "output_root",
    ):
        p.add_argument("--" + name, required=True)
    p.add_argument(
        "--resume",
        default="",
        help="Trusted local checkpoint directory; includes optimizer/RNG",
    )
    for name in (
        "lora_rank",
        "motion_hidden_dim",
        "motion_ffn_dim",
        "max_steps",
        "save_every",
        "seed",
        "num_workers",
    ):
        p.add_argument("--" + name, required=True, type=int)
    p.add_argument("--tap_layers", nargs=4, type=int, required=True)
    p.add_argument("--lora_targets", required=True)
    for name in (
        "max_depth",
        "learning_rate",
        "weight_decay",
        "max_grad_norm",
        "confidence_alpha",
        "dynamic_multiplier",
        "dynamic_threshold",
        "visibility_weight",
    ):
        p.add_argument("--" + name, required=True, type=float)
    p.add_argument("--parse_args_only", action="store_true")
    return p


def main():
    args = parser().parse_args()
    if (
        args.max_steps <= 0
        or args.save_every <= 0
        or args.num_workers < 0
        or args.visibility_weight <= 0
    ):
        raise ValueError(
            "Require positive steps, save interval, visibility objective and nonnegative workers"
        )
    if args.parse_args_only:
        print(
            "[MoT training] parser passed; explicit train manifest; GT-query anchor objective"
        )
        return
    import numpy as np
    import torch
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs
    from safetensors.torch import save_file
    from track4d.mot.model import MoTTracker
    from track4d.mot.protocol import normalize
    from track4d.mot.training import (
        WindowDataset,
        InfiniteWindowSampler,
        objective,
        adapter_state,
    )

    acc = Accelerator(
        mixed_precision="bf16",
        kwargs_handlers=[
            DistributedDataParallelKwargs(
                find_unused_parameters=False, broadcast_buffers=False
            )
        ],
    )
    rank = acc.process_index
    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed + rank)
    dataset = WindowDataset(args.manifest)
    # Scan every registered sample before constructing the expensive model.
    shapes = [list(dataset[i]["rgb"].shape) for i in range(len(dataset))]

    def digest(path):
        h = hashlib.sha256()
        with Path(path).open("rb") as f:
            for b in iter(lambda: f.read(8 << 20), b""):
                h.update(b)
        return h.hexdigest()

    identity = dict(
        manifest=digest(args.manifest),
        samples={str(p): digest(p) for p in dataset.paths},
    )
    out = Path(args.output_root)
    if acc.is_main_process:
        out.mkdir(parents=True, exist_ok=False)
    acc.wait_for_everyone()
    shards = sorted(Path(args.wan_root).glob("diffusion_pytorch_model*.safetensors"))
    if len(shards) != 3:
        raise ValueError("Expected three Wan2.2-TI2V-5B shards")
    model = MoTTracker(
        model_paths=[[str(p) for p in shards], args.t5_path, args.vae_path],
        tokenizer_path=args.tokenizer_path,
        lora_rank=args.lora_rank,
        lora_targets=args.lora_targets,
        motion_hidden_dim=args.motion_hidden_dim,
        motion_ffn_dim=args.motion_ffn_dim,
        tap_layers=args.tap_layers,
        max_depth=args.max_depth,
        gradient_checkpointing=True,
    )
    weights = (
        Path(args.resume) / "adapter.safetensors"
        if args.resume
        else Path(args.checkpoint)
    )
    loaded = model.load_checkpoint(weights)
    model.prepare_inference(str(acc.device))
    model.train()
    model.pipe.vae.eval()
    model.pipe.text_encoder.eval()
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
        foreach=False,
    )
    start = 0
    if args.resume:
        state = torch.load(
            Path(args.resume) / f"state_rank{rank}.pt",
            map_location="cpu",
            weights_only=False,
        )
        if (
            state["data_identity"] != identity
            or state["world_size"] != acc.num_processes
        ):
            raise ValueError(
                "Exact resume requires identical data bytes and world size"
            )
        for key in (
            "seed",
            "learning_rate",
            "weight_decay",
            "max_grad_norm",
            "confidence_alpha",
            "dynamic_multiplier",
            "dynamic_threshold",
            "visibility_weight",
            "tap_layers",
            "lora_rank",
        ):
            if state["args"][key] != vars(args)[key]:
                raise ValueError(f"Resume contract changed: {key}")
        optimizer.load_state_dict(state["optimizer"])
        start = state["step"]
        random.setstate(state["python_rng"])
        np.random.set_state(state["numpy_rng"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state(state["cuda_rng"], acc.device)
        print(f"[resume rank={rank}] exact next optimizer step={start+1}", flush=True)
    if start >= args.max_steps:
        raise ValueError("max_steps must exceed the resumed optimizer step")
    model, optimizer = acc.prepare(model, optimizer)
    sampler = InfiniteWindowSampler(
        len(dataset), args.seed, rank, acc.num_processes, start
    )
    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=1,
        sampler=sampler,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        pin_memory=True,
        generator=torch.Generator().manual_seed(args.seed + rank),
    )
    iterator = iter(loader)
    contract = dict(
        args=vars(args),
        identity=identity,
        shapes=shapes,
        strict_load=loaded,
        world_size=acc.num_processes,
        effective_batch=acc.num_processes,
        start_step=start,
        checkpoint_sha256=digest(weights),
        steps=[],
        job_id=os.environ.get("SLURM_JOB_ID"),
        step_id=os.environ.get("SLURM_STEP_ID"),
        host=os.uname().nodename,
        device=str(acc.device),
        gpu=torch.cuda.get_device_name(acc.device),
    )
    if acc.is_main_process:
        (out / "contract.json").write_text(json.dumps(contract, indent=2))
    for step in range(start, args.max_steps):
        begin = time.monotonic()
        batch = next(iterator)
        wait_ms = (time.monotonic() - begin) * 1000
        raw = acc.unwrap_model(model)
        rgb = batch["rgb"].to(acc.device, dtype=torch.bfloat16)
        _, t, _, h, w = rgb.shape
        with torch.no_grad(), acc.autocast():
            video = (rgb * 2 - 1).transpose(1, 2).reshape(1, 3, t, h, w)
            flat = video.transpose(1, 2).reshape(t, 3, 1, h, w)
            latents = raw.pipe.vae.encode(flat, device=str(acc.device), tiled=False)
            latents = latents.reshape(
                1, t, latents.shape[1], *latents.shape[-2:]
            ).transpose(1, 2)
            maps, mean, radius = normalize(
                batch["geometry"][0].to(acc.device), args.max_depth
            )
            target = (
                batch["target"].to(acc.device) - mean[None, :, None, None, None]
            ) / radius
        with acc.autocast():
            outputs = model(latents, maps, raw.null_context)
            loss, parts = objective(
                outputs,
                target,
                batch["valid"].to(acc.device),
                batch["visible"].to(acc.device),
                batch["visibility_known"].to(acc.device),
                alpha=args.confidence_alpha,
                dynamic_multiplier=args.dynamic_multiplier,
                dynamic_threshold=args.dynamic_threshold,
                visibility_weight=args.visibility_weight,
            )
        if not torch.isfinite(loss):
            raise RuntimeError("Nonfinite loss")
        acc.backward(loss)
        groups = {
            "world": raw.pipe.dit,
            "motion": raw.mot,
            "xyz": raw.pointmap_patch_encoder,
            "readout": raw.omega_head,
        }
        audit = {}
        if step == start:
            for name, module in groups.items():
                active = [p for p in module.parameters() if p.requires_grad]
                missing = [
                    n
                    for n, p in module.named_parameters()
                    if p.requires_grad and p.grad is None
                ]
                if missing:
                    raise RuntimeError(f"Disconnected {name} trainables: {missing}")
                norm = sum(
                    p.grad.detach().float().square().sum() for p in active
                ).sqrt()
                if not torch.isfinite(norm) or norm <= 0:
                    raise RuntimeError(f"Invalid {name} gradients")
                audit[name] = float(norm)
            if any(p.grad is not None for p in raw.parameters() if not p.requires_grad):
                raise RuntimeError("Frozen parameter received gradients")
        norm = acc.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], args.max_grad_norm
        )
        if not torch.isfinite(norm):
            raise RuntimeError("Nonfinite gradient norm")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        torch.cuda.synchronize(acc.device)
        row = dict(
            step=step + 1,
            loss=float(loss.detach()),
            **{k: float(v) for k, v in parts.items()},
            data_wait_ms=wait_ms,
            seconds=time.monotonic() - begin,
            gradients=audit,
            peak_allocated_MiB=torch.cuda.max_memory_allocated(acc.device) / 2**20,
        )
        print("[optimizer] " + json.dumps(dict(rank=rank, **row)), flush=True)
        if acc.is_main_process:
            contract["steps"].append(row)
            (out / "contract.json").write_text(json.dumps(contract, indent=2))
        if (step + 1) % args.save_every == 0 or step + 1 == args.max_steps:
            folder = out / f"step-{step+1:06d}"
            if acc.is_main_process:
                folder.mkdir(exist_ok=False)
            acc.wait_for_everyone()
            if acc.is_main_process:
                save_file(adapter_state(raw), str(folder / "adapter.safetensors"))
            torch.save(
                dict(
                    step=step + 1,
                    optimizer=optimizer.state_dict(),
                    args=vars(args),
                    world_size=acc.num_processes,
                    data_identity=identity,
                    python_rng=random.getstate(),
                    numpy_rng=np.random.get_state(),
                    cpu_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state(acc.device),
                ),
                folder / f"state_rank{rank}.pt",
            )
            acc.wait_for_everyone()
    if acc.is_main_process:
        contract["status"] = "completed"
        (out / "contract.json").write_text(json.dumps(contract, indent=2))
    acc.end_training()


if __name__ == "__main__":
    main()
