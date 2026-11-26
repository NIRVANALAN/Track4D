import torch
import os
import json
import re
import time
import traceback
from tqdm import tqdm
from accelerate import Accelerator
from .training_module import DiffusionTrainingModule
from .logger import ModelLogger
from .logging import create_logger
from .model_printing import print_trainable_parameters_verification
from typing import Optional


def _unwrap_model(accelerator, model):
    """Unwrap plain single-process/DDP models without importing DeepSpeed."""
    state = getattr(accelerator, "state", None)
    if (
        getattr(state, "deepspeed_plugin", None) is None
        and getattr(state, "fsdp_plugin", None) is None
    ):
        return model.module if hasattr(model, "module") else model
    return accelerator.unwrap_model(model)


def normalize_optional_profiler_dir(raw=None):
    """Treat empty/null-like launcher values as a disabled profiler path."""
    if raw is None:
        raw = os.environ.get("TRACK4D_TORCH_PROFILER_DIR", "")
    value = str(raw or "").strip()
    return "" if value.lower() in {"", "none", "null", "false", "0"} else value


def _normalize_wandb_tags(raw):
    if raw is None:
        return None
    parts = [raw] if isinstance(raw, str) else list(raw)
    tags = []
    for part in parts:
        if part is None:
            continue
        for token in re.split(r"[,\s]+", str(part).strip()):
            if token:
                tags.append(token)
    return tags or None


def _append_validation_metrics_jsonl(model_logger: ModelLogger, step: int, payload: dict) -> None:
    """Persist validation metrics locally so running jobs can be inspected without W&B."""
    output_path = getattr(model_logger, "output_path", None)
    if not output_path:
        return
    os.makedirs(output_path, exist_ok=True)
    row = {"step": int(step), **payload}
    path = os.path.join(output_path, "validation_metrics.jsonl")
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")


def _validation_metric_allowlist() -> set[str] | None:
    """Return the validation metric names to keep, or None to keep all.

    By default keep the compact README-style tracking readout instead of every
    diagnostic scalar emitted by the explicit 3D loss.
    """
    raw = os.environ.get(
        "TRACK4D_VALIDATION_METRIC_ALLOWLIST",
        "motion_epe_metric,motion_apd_metric_mean,motion_epe_scaled_metric,motion_apd_scaled_mean",
    )
    raw = str(raw).strip()
    if raw in {"", "*", "all", "ALL"}:
        return None
    return {part.strip() for part in re.split(r"[,\s]+", raw) if part.strip()}


def _build_lr_scheduler(optimizer, args):
    scheduler_type = str(getattr(args, "lr_scheduler_type", "constant") if args is not None else "constant")
    warmup_steps = max(int(getattr(args, "lr_warmup_steps", 0) if args is not None else 0), 0)
    warmup_start_lr = float(getattr(args, "lr_warmup_start_lr", 1e-6) if args is not None else 1e-6)
    base_lr = float(optimizer.param_groups[0].get("lr", 1.0))
    warmup_start_factor = min(max(warmup_start_lr / max(base_lr, 1e-12), 0.0), 1.0)

    if scheduler_type == "constant":
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)

    def warmup_factor(step):
        if warmup_steps <= 0:
            return 1.0
        progress = min(max(float(step) / float(warmup_steps), 0.0), 1.0)
        return warmup_start_factor + (1.0 - warmup_start_factor) * progress

    if scheduler_type == "constant_with_warmup":
        def lr_lambda(step):
            if step < warmup_steps:
                return warmup_factor(step)
            return 1.0
        return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    raise ValueError(f"Unsupported lr_scheduler_type: {scheduler_type}")


def _set_epoch_for_dataloader(dataloader, epoch: int) -> None:
    """
    Best-effort epoch propagation for DDP shuffling.

    Stream3R datasets/samplers require calling `set_epoch(epoch)` to reshuffle both:
    - `dataset` (e.g., "N @ dataset" ResizedDataset mapping)
    - `sampler` / `batch_sampler` (e.g., BatchedRandomSampler / DistributedSampler)
    """
    if dataloader is None:
        return

    dataset = getattr(dataloader, "dataset", None)
    if dataset is not None and hasattr(dataset, "set_epoch"):
        try:
            dataset.set_epoch(epoch)
        except TypeError:
            pass

    for attr in ("sampler", "batch_sampler"):
        sampler = getattr(dataloader, attr, None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            try:
                sampler.set_epoch(epoch)
            except TypeError:
                pass

        inner = getattr(sampler, "sampler", None)
        if inner is not None and hasattr(inner, "set_epoch"):
            try:
                inner.set_epoch(epoch)
            except TypeError:
                pass


def _run_validation_loss(
    accelerator: Accelerator,
    model: DiffusionTrainingModule,
    val_dataloader: torch.utils.data.DataLoader,
    max_batches: int,
    timestep_id: Optional[int] = None,
):
    if val_dataloader is None or max_batches <= 0:
        return None

    was_training = model.training
    model.eval()
    losses = []
    metric_sums = {}
    metric_counts = {}

    try:
        with torch.no_grad():
            for batch_id, data in enumerate(val_dataloader):
                if batch_id >= max_batches:
                    break
                if isinstance(data, dict):
                    data = dict(data)
                    data["__track4d_is_validation"] = True
                    if timestep_id is not None:
                        data["__track4d_validation_timestep_id"] = int(timestep_id)
                elif isinstance(data, list) and data and isinstance(data[0], dict):
                    data = [dict(item, __track4d_is_validation=True) for item in data]
                    if timestep_id is not None:
                        data = [dict(item, __track4d_validation_timestep_id=int(timestep_id)) for item in data]
                loss = model(data)
                if loss is not None:
                    losses.append(loss.detach().float().reshape(()))
                unwrapped_model = _unwrap_model(accelerator, model)
                if hasattr(unwrapped_model, "consume_latest_log_metrics"):
                    try:
                        metrics = unwrapped_model.consume_latest_log_metrics()
                    except Exception:
                        metrics = None
                    if isinstance(metrics, dict):
                        for key, value in metrics.items():
                            if value is None:
                                continue
                            if torch.is_tensor(value):
                                if value.numel() != 1:
                                    continue
                                scalar = value.detach().float().to(device=accelerator.device).reshape(())
                            else:
                                scalar = torch.tensor(float(value), device=accelerator.device, dtype=torch.float32)
                            if key not in metric_sums:
                                metric_sums[key] = scalar
                                metric_counts[key] = 1
                            else:
                                metric_sums[key] = metric_sums[key] + scalar
                                metric_counts[key] = metric_counts[key] + 1
    finally:
        if was_training:
            model.train()

    if len(losses) == 0:
        return None

    local_loss = torch.stack(losses).mean().reshape(1).to(device=accelerator.device)
    gathered = accelerator.gather(local_loss)
    reduced_metrics = {}
    for key, value_sum in metric_sums.items():
        count = max(int(metric_counts.get(key, 1)), 1)
        local_metric = (value_sum / float(count)).reshape(1)
        gathered_metric = accelerator.gather(local_metric)
        reduced_metrics[key] = gathered_metric.mean().item()
    return gathered.mean().item(), reduced_metrics


def _iter_named_val_dataloaders(val_dataloader):
    if val_dataloader is None:
        return []
    if isinstance(val_dataloader, dict):
        return [(str(name), loader) for name, loader in val_dataloader.items()]
    if isinstance(val_dataloader, (list, tuple)):
        named = []
        for idx, item in enumerate(val_dataloader):
            if isinstance(item, (list, tuple)) and len(item) == 2:
                named.append((str(item[0]), item[1]))
            else:
                named.append((f"val{idx}", item))
        return named
    return [("loss", val_dataloader)]


def launch_training_task(
    accelerator: Accelerator,
    dataset: Optional[torch.utils.data.Dataset],
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    learning_rate: float = 1e-5,
    weight_decay: float = 1e-2,
    adam_beta1: float = 0.9,
    adam_beta2: float = 0.999,
    num_workers: int = 1,
    save_steps: int = None,
    num_epochs: int = 1,
    args = None,
    train_dataloader: Optional[torch.utils.data.DataLoader] = None,
    val_dataloader: Optional[torch.utils.data.DataLoader] = None,
):
    if args is not None:
        learning_rate = args.learning_rate
        weight_decay = args.weight_decay
        adam_beta1 = args.adam_beta1
        adam_beta2 = args.adam_beta2
        num_workers = args.dataset_num_workers
        save_steps = args.save_steps
        num_epochs = args.num_epochs
        max_train_steps = getattr(args, "max_train_steps", None)
        validation_steps = args.validation_steps
        validation_batches = args.validation_batches
        validation_timestep_id = args.validation_timestep_id
        max_grad_norm = float(getattr(args, "max_grad_norm", 0.0) or 0.0)

        # Auto-calculate save_steps if not explicitly set
        if save_steps is None and getattr(args, 'save_every_n_epochs', 0) > 0:
            # Calculate steps per epoch (optimizer steps, not iterations)
            if train_dataloader is not None:
                dataset_size = len(train_dataloader.dataset)
            elif dataset is not None:
                dataset_size = len(dataset)
            else:
                dataset_size = None

            if dataset_size is not None:
                grad_accum = getattr(args, 'gradient_accumulation_steps', 1)
                num_gpus = accelerator.num_processes
                global_batch_size = num_gpus * grad_accum  # per_device_batch_size is always 1 for Wan
                steps_per_epoch = dataset_size // global_batch_size
                save_steps = steps_per_epoch * args.save_every_n_epochs

                if accelerator.is_main_process:
                    print(f"[Auto-calculated save_steps] Dataset size: {dataset_size}, Global batch size: {global_batch_size}")
                    print(f"[Auto-calculated save_steps] Steps per epoch: {steps_per_epoch}, Save every {args.save_every_n_epochs} epochs -> save_steps: {save_steps}")
        if accelerator.is_main_process:
            print(
                "[Checkpoint config] "
                f"output_path={getattr(model_logger, 'output_path', None)} "
                f"save_steps={save_steps} "
                f"max_keep={getattr(model_logger, 'max_checkpoints_to_keep', None)} "
                f"milestone_steps={getattr(model_logger, 'checkpoint_milestone_steps', None)} "
                f"initial_step={getattr(model_logger, 'num_steps', None)}"
            )
    else:
        max_train_steps = None
        validation_steps = 0
        validation_batches = 0
        validation_timestep_id = None
        max_grad_norm = 0.0

    # Initialize WandB logger (only on main process)
    wandb_logger = None
    if accelerator.is_main_process and args is not None and getattr(args, 'use_wandb', False):
        # Reuse logger if the caller already provided one (avoids double-init).
        wandb_logger = getattr(model_logger, "wandb_logger", None)

    if accelerator.is_main_process and args is not None and getattr(args, 'use_wandb', False) and wandb_logger is None:
        wandb_config = {
            'learning_rate': learning_rate,
            'weight_decay': weight_decay,
            'num_epochs': num_epochs,
            'save_steps': save_steps,
            'num_workers': num_workers,
        }
        # Add all args to config
        if args is not None:
            wandb_config.update({k: v for k, v in vars(args).items() if not k.startswith('_')})

        wandb_tags = _normalize_wandb_tags(getattr(args, 'wandb_tags', None))
        wandb_dir = os.environ.get("WANDB_DIR") or getattr(args, "output_path", None) or getattr(model_logger, "output_path", None)

        wandb_logger = create_logger(
            enabled=True,
            project=getattr(args, 'wandb_project', 'wanvideo-training'),
            name=getattr(args, 'wandb_name', None),
            entity=getattr(args, 'wandb_entity', None),
            tags=wandb_tags,
            notes=getattr(args, 'wandb_notes', None),
            config=wandb_config,
            dir=wandb_dir,
        )

        model_logger.wandb_logger = wandb_logger

    # Watch model if requested
    if wandb_logger is not None and getattr(args, 'wandb_watch_model', False):
        wandb_logger.watch_model(
            model,
            log='all' if getattr(args, 'wandb_log_gradients', False) else 'parameters',
            log_freq=getattr(args, 'wandb_log_freq', 100)
        )

    optimizer = torch.optim.AdamW(model.trainable_modules(), lr=learning_rate, betas=(adam_beta1, adam_beta2), weight_decay=weight_decay)
    scheduler = _build_lr_scheduler(optimizer, args)
    if accelerator.is_main_process and args is not None:
        print(
            "[LR scheduler] "
            f"type={getattr(args, 'lr_scheduler_type', 'constant')} "
            f"warmup_steps={getattr(args, 'lr_warmup_steps', 0)} "
            f"warmup_start_lr={getattr(args, 'lr_warmup_start_lr', 1e-6)} "
            f"base_lr={learning_rate}"
        )
    if train_dataloader is None:
        if dataset is None:
            raise ValueError("Either `dataset` or `train_dataloader` must be provided.")
        prefetch_factor = 6 if num_workers > 0 else None
        train_dataloader = torch.utils.data.DataLoader(
            dataset,
            shuffle=True,
            collate_fn=lambda x: x[0],
            num_workers=num_workers,
            prefetch_factor=prefetch_factor,
            persistent_workers=num_workers > 0,
        )

    raw_dataloader = train_dataloader
    raw_val_dataloader = val_dataloader
    named_val_dataloaders = _iter_named_val_dataloaders(val_dataloader)
    if named_val_dataloaders:
        prepared = accelerator.prepare(
            model,
            optimizer,
            train_dataloader,
            scheduler,
            *[loader for _name, loader in named_val_dataloaders],
        )
        model, optimizer, dataloader, scheduler = prepared[:4]
        val_dataloader = [
            (name, loader)
            for (name, _raw_loader), loader in zip(named_val_dataloaders, prepared[4:])
        ]
    else:
        model, optimizer, dataloader, scheduler = accelerator.prepare(model, optimizer, train_dataloader, scheduler)

    print_trainable_parameters_verification(accelerator, model, args)

    # EMA (MiniT2I/JiT: evaluate & checkpoint from EMA weights). Off by default; --use_ema to enable.
    use_ema = bool(getattr(args, "use_ema", False)) if args is not None else False
    ema_decay = float(getattr(args, "ema_decay", 0.9999)) if args is not None else 0.9999
    ema_params = None
    ema_live = []
    if use_ema:
        ema_live = [p for p in model.parameters() if p.requires_grad]
        ema_params = [p.detach().clone() for p in ema_live]
        if accelerator.is_main_process:
            print(f"[EMA] enabled (decay={ema_decay}) over {len(ema_params)} trainable tensors; eval + checkpoints use EMA.")

    @torch.no_grad()
    def _ema_update():
        for e, p in zip(ema_params, ema_live):
            e.mul_(ema_decay).add_(p.detach(), alpha=1.0 - ema_decay)

    @torch.no_grad()
    def _ema_swap_in():
        backup = [p.detach().clone() for p in ema_live]
        for p, e in zip(ema_live, ema_params):
            p.data.copy_(e)
        return backup

    @torch.no_grad()
    def _ema_swap_out(backup):
        for p, b in zip(ema_live, backup):
            p.data.copy_(b)

    # Overfit GT cache: replay the first loaded batch every step. The fixed-overfit sample is
    # deterministic (1 scene, fixed window), and the only per-step randomness that matters (diffusion
    # timestep + noise) is drawn in the loss — so the dataloader's disk read + track/xyz compute can
    # happen ONCE and training becomes GPU-bound instead of IO-bound. Off by default.
    _overfit_cache_batch = bool(getattr(args, "overfit_cache_batch", False)) if args is not None else False
    _overfit_cache_n = int(getattr(args, "overfit_cache_n_batches", 1) or 1) if args is not None else 1
    _cached_batches = None
    if _overfit_cache_batch and accelerator.is_main_process:
        print(f"[overfit_cache_batch] caching the first {_overfit_cache_n} batch(es) and cycling them every step "
              f"(set --overfit_cache_n_batches >= #overfit_samples/batch_size, else samples are never trained).")

    try:
        optimizer.zero_grad()
        reached_max_steps = False
        profile_steps = int(os.environ.get("TRACK4D_PROFILE_STEPS", "0") or 0)
        profile_iter_count = 0
        profile_prev_iter_end = time.perf_counter()

        torch_profiler = None
        torch_profiler_dir = normalize_optional_profiler_dir()
        if torch_profiler_dir and accelerator.is_local_main_process:
            os.makedirs(torch_profiler_dir, exist_ok=True)
            torch_profiler = torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                schedule=torch.profiler.schedule(wait=0, warmup=1, active=1, repeat=1),
                on_trace_ready=torch.profiler.tensorboard_trace_handler(torch_profiler_dir),
                record_shapes=True,
                profile_memory=True,
                with_stack=False,
            )
            torch_profiler.start()
            print(f"[torch_profiler] traces -> {torch_profiler_dir}")

        def _profile_sync():
            if torch.cuda.is_available():
                torch.cuda.synchronize()

        for epoch_id in range(num_epochs):
            _set_epoch_for_dataloader(raw_dataloader, epoch_id)
            _set_epoch_for_dataloader(dataloader, epoch_id)
            # Keep validation deterministic across epochs by default. Some
            # Stream3R validation datasets implement set_epoch() by remapping
            # repeated samples/windows, which makes validation curves jump at
            # epoch boundaries instead of tracking model progress.
            if int(os.environ.get("TRACK4D_VALIDATION_SET_EPOCH", "0") or 0) == 1:
                for _name, raw_loader in _iter_named_val_dataloaders(raw_val_dataloader):
                    _set_epoch_for_dataloader(raw_loader, epoch_id)
                for _name, prepared_loader in _iter_named_val_dataloaders(val_dataloader):
                    _set_epoch_for_dataloader(prepared_loader, epoch_id)

            # Create progress bar that tracks optimizer steps (not iterations)
            # Calculate expected optimizer steps for this epoch
            grad_accum = getattr(accelerator, "gradient_accumulation_steps", 1)
            total_batches = len(dataloader)
            expected_opt_steps = total_batches // grad_accum

            # Overfit GT cache: load one real batch, then replay it (skips the dataloader's per-step disk
            # read + track/xyz compute). The dataloader iterator is created ONCE on the first epoch.
            if _overfit_cache_batch:
                if _cached_batches is None:
                    _it = iter(dataloader)
                    _cached_batches = [next(_it) for _ in range(max(1, _overfit_cache_n))]
                    _uniform = bool(getattr(args, "overfit_cache_uniform", False)) if args is not None else False
                    if _uniform:
                        # UNIFORM overfit: split the cached batches into per-sample (bs=1) sub-batches, keep ONE
                        # per distinct sample (scene), then rebuild balanced batches at the configured batch
                        # size when possible. This keeps every scene equally represented without silently
                        # collapsing a real bs32 run into bs1 microbatches.
                        def _split(bt):
                            _si = bt.get("info-dataset_label_instance", bt.get("sample_info", None))
                            n = len(_si) if isinstance(_si, (list, tuple)) else (
                                next((v.shape[0] for v in bt.values() if torch.is_tensor(v) and v.ndim), 1))
                            out = []
                            for i in range(n):
                                s = {}
                                for k, v in bt.items():
                                    if torch.is_tensor(v) and v.shape[:1] == (n,):
                                        s[k] = v[i:i + 1]
                                    elif isinstance(v, (list, tuple)) and len(v) == n:
                                        s[k] = [v[i]]
                                    else:
                                        s[k] = v
                                out.append(s)
                            return out
                        _seen, _uniq = set(), []
                        for _bt in _cached_batches:
                            for _s in _split(_bt):
                                _sid = str((_s.get("info-dataset_label_instance") or [""])[0])
                                if _sid not in _seen:
                                    _seen.add(_sid); _uniq.append(_s)
                        _min_distinct = int(getattr(args, "overfit_cache_uniform_min_distinct", 0) or 0) if args is not None else 0
                        if _min_distinct > 0 and len(_uniq) < _min_distinct:
                            raise RuntimeError(
                                f"overfit_cache_uniform found only {len(_uniq)} distinct sample(s), "
                                f"but overfit_cache_uniform_min_distinct={_min_distinct}. "
                                "Increase --overfit_cache_n_batches or use a deterministic fixed-sample batch."
                            )
                        def _batch_size_of(bt):
                            _si = bt.get("info-dataset_label_instance", bt.get("sample_info", None))
                            if isinstance(_si, (list, tuple)):
                                return len(_si)
                            return next((int(v.shape[0]) for v in bt.values()
                                         if torch.is_tensor(v) and v.ndim > 0), 1)

                        def _merge(samples):
                            merged = {}
                            for k in samples[0].keys():
                                vals = [s[k] for s in samples]
                                v0 = vals[0]
                                if torch.is_tensor(v0):
                                    if v0.ndim > 0 and v0.shape[0] == 1 and all(
                                        torch.is_tensor(v) and v.shape[1:] == v0.shape[1:] for v in vals
                                    ):
                                        merged[k] = torch.cat(vals, dim=0)
                                    else:
                                        merged[k] = v0
                                elif isinstance(v0, (list, tuple)) and all(isinstance(v, (list, tuple)) for v in vals):
                                    out = []
                                    for v in vals:
                                        out.extend(list(v))
                                    merged[k] = out
                                else:
                                    merged[k] = v0
                            return merged

                        _requested_bs = int(getattr(args, "overfit_cache_uniform_batch_size", 0) or 0) if args is not None else 0
                        _target_bs = max(1, _requested_bs if _requested_bs > 0 else _batch_size_of(_cached_batches[0]))
                        if _target_bs >= len(_uniq) and len(_uniq) > 0:
                            _balanced = [_uniq[i % len(_uniq)] for i in range(_target_bs)]
                            _cached_batches = [_merge(_balanced)]
                        else:
                            _cached_batches = _uniq
                        if accelerator.is_main_process:
                            _eff_bs = _batch_size_of(_cached_batches[0])
                            print(f"[overfit_cache_batch] UNIFORM: {len(_uniq)} distinct samples, "
                                  f"balanced_cached_batch_size={_eff_bs}, scenes={sorted(_seen)}", flush=True)
                    elif accelerator.is_main_process:                    # log cached scene composition (verify N-sample)
                        from collections import Counter as _Counter
                        _scenes = []
                        for _bt in _cached_batches:
                            _si = _bt.get("info-dataset_label_instance", _bt.get("sample_info", []))
                            _scenes += [str(s) for s in (_si if isinstance(_si, (list, tuple)) else [_si])]
                        print(f"[overfit_cache_batch] cached {len(_scenes)} samples; scene composition: "
                              f"{dict(_Counter(_scenes))}", flush=True)
                _data_source = (_cached_batches[i % len(_cached_batches)] for i in range(total_batches))
            else:
                _data_source = dataloader

            # Only render a progress bar on the (local) main process. Otherwise, multi-GPU runs
            # will print multiple interleaved tqdm bars (often looks like "two loss values").
            pbar = tqdm(
                _data_source,
                total=total_batches,
                desc=f"Epoch {epoch_id+1}/{num_epochs}",
                postfix={"opt_step": model_logger.num_steps, "exp_steps_this_epoch": expected_opt_steps},
                disable=not accelerator.is_local_main_process,
            )

            # Track gradient accumulation manually for DeepSpeed
            is_deepspeed = str(accelerator.state.distributed_type) == "DistributedType.DEEPSPEED"
            deepspeed_accum_counter = 0
            # Track mean loss over micro-steps so the progress bar reflects per-optimizer-step loss.
            micro_loss_sum = None
            micro_loss_count = 0
            micro_metric_sums = {}
            micro_metric_counts = {}

            for data in pbar:
                profile_this_iter = profile_iter_count < profile_steps
                profile_data_ready = time.perf_counter()
                profile_data_wait = profile_data_ready - profile_prev_iter_end
                profile_forward_time = 0.0
                profile_backward_time = 0.0
                profile_optimizer_time = 0.0
                profile_debug_time = 0.0
                profile_logger_time = 0.0

                # DeepSpeed handles gradient accumulation internally via config,
                # so skip accelerator.accumulate() context to avoid no_sync conflicts
                use_accumulate_context = not is_deepspeed

                if use_accumulate_context:
                    context_manager = accelerator.accumulate(model)
                else:
                    # No-op context manager for DeepSpeed
                    from contextlib import nullcontext
                    context_manager = nullcontext()

                with context_manager:
                    if profile_this_iter:
                        _profile_sync()
                        profile_forward_t0 = time.perf_counter()
                    if dataset is not None and getattr(dataset, "load_from_cache", False):
                        loss = model({}, inputs=data)
                    else:
                        loss = model(data)
                    if profile_this_iter:
                        _profile_sync()
                        profile_forward_time = time.perf_counter() - profile_forward_t0
                        profile_backward_t0 = time.perf_counter()
                    accelerator.backward(loss)
                    if profile_this_iter:
                        _profile_sync()
                        profile_backward_time = time.perf_counter() - profile_backward_t0
                    if loss is not None:
                        # Accumulate loss in fp32 for stability (per-rank). We reduce across ranks at optimizer step.
                        if micro_loss_sum is None:
                            micro_loss_sum = loss.detach().float()
                        else:
                            micro_loss_sum = micro_loss_sum + loss.detach().float()
                        micro_loss_count += 1
                    # Accumulate optional auxiliary metrics emitted by the training module.
                    unwrapped_model = _unwrap_model(accelerator, model)
                    if hasattr(unwrapped_model, "consume_latest_log_metrics"):
                        try:
                            micro_metrics = unwrapped_model.consume_latest_log_metrics()
                        except Exception:
                            micro_metrics = None
                        if isinstance(micro_metrics, dict):
                            for key, value in micro_metrics.items():
                                if value is None:
                                    continue
                                if torch.is_tensor(value):
                                    if value.numel() != 1:
                                        continue
                                    v = value.detach().float().to(device=accelerator.device)
                                else:
                                    v = torch.tensor(float(value), device=accelerator.device, dtype=torch.float32)
                                if key not in micro_metric_sums:
                                    micro_metric_sums[key] = v
                                    micro_metric_counts[key] = 1
                                else:
                                    micro_metric_sums[key] = micro_metric_sums[key] + v
                                    micro_metric_counts[key] = micro_metric_counts[key] + 1

                    # Determine if we should step the optimizer
                    # For DDP: use accelerator.sync_gradients (set by accelerator.accumulate())
                    # For DeepSpeed: manually track gradient accumulation steps
                    if is_deepspeed:
                        deepspeed_accum_counter += 1
                        should_step = (deepspeed_accum_counter % grad_accum == 0)
                    else:
                        should_step = accelerator.sync_gradients

                    # Only step optimizer/scheduler when gradients should be synced
                    # (i.e., not during intermediate gradient accumulation micro-steps)
                    if should_step:
                        if profile_this_iter:
                            _profile_sync()
                            profile_optimizer_t0 = time.perf_counter()
                        # Compute mean loss for this optimizer step:
                        # - average across micro-steps (grad accumulation)
                        # - then average across ranks (data parallel)
                        step_loss = None
                        if micro_loss_sum is not None and micro_loss_count > 0:
                            local_step_loss = micro_loss_sum / float(micro_loss_count)
                            gathered = accelerator.gather(local_step_loss.reshape(1))
                            step_loss = gathered.mean().item()
                        step_extra_metrics = None
                        if len(micro_metric_sums) > 0:
                            reduced_metrics = {}
                            for key, value_sum in micro_metric_sums.items():
                                count = max(int(micro_metric_counts.get(key, 1)), 1)
                                local_metric = (value_sum / float(count)).reshape(1)
                                gathered_metric = accelerator.gather(local_metric)
                                reduced_metrics[key] = gathered_metric.mean().item()
                            step_extra_metrics = reduced_metrics

                        if max_grad_norm > 0.0:
                            accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)

                        optimizer.step()
                        scheduler.step()
                        optimizer.zero_grad()
                        if ema_params is not None:
                            _ema_update()
                        # One-time after warmup: return the startup/cuDNN-autotuning reserved-memory
                        # peak to the OS so nvidia-smi reflects the true steady-state footprint right
                        # away (the caching allocator otherwise holds the cached peak until the first
                        # checkpoint's empty_cache). Costs a single allocator round-trip, once.
                        if (
                            torch.cuda.is_available()
                            and model_logger.num_steps == int(getattr(args, "warmup_empty_cache_step", 10))
                        ):
                            torch.cuda.empty_cache()
                        if profile_this_iter:
                            _profile_sync()
                            profile_optimizer_time = time.perf_counter() - profile_optimizer_t0

                        # Update progress bar with current optimizer step count.
                        # Track4D direct 3D losses are often small MSE values in
                        # normalized /common_scale coordinates, so fixed 4-decimal
                        # formatting can misleadingly look like "zero".
                        cur_lr = float(optimizer.param_groups[0]["lr"])
                        if step_extra_metrics is None:
                            step_extra_metrics = {}
                        step_extra_metrics["lr"] = cur_lr  # -> wandb via on_step_end
                        postfix = {"opt_step": model_logger.num_steps, "lr": f"{cur_lr:.2e}"}
                        if step_loss is None:
                            postfix["loss"] = "N/A"
                        elif abs(float(step_loss)) < 1e-3:
                            postfix["loss"] = f"{step_loss:.3e}"
                        else:
                            postfix["loss"] = f"{step_loss:.4f}"
                        if step_extra_metrics is not None:
                            if "motion_epe_metric" in step_extra_metrics:
                                postfix["epe_m"] = f"{step_extra_metrics['motion_epe_metric']:.4f}"
                            if "motion_apd_metric_mean" in step_extra_metrics:
                                postfix["apd_m"] = f"{step_extra_metrics['motion_apd_metric_mean']:.4f}"
                            if "motion_epe_scaled_metric" in step_extra_metrics:
                                postfix["epe_s"] = f"{step_extra_metrics['motion_epe_scaled_metric']:.4f}"
                        pbar.set_postfix(postfix)

                        # Optional: latent debug logging (V2V flow-matching).
                        if (
                            accelerator.is_main_process
                            and args is not None
                            and getattr(args, "debug_latents", False)
                            and int(getattr(args, "debug_latents_every", 1000)) > 0
                            and model_logger.num_steps % int(getattr(args, "debug_latents_every", 1000)) == 0
                        ):
                            if profile_this_iter:
                                _profile_sync()
                                profile_debug_t0 = time.perf_counter()
                            if getattr(args, "task", None) == "sft:v2v":
                                try:
                                    # Free up memory before VAE decoding
                                    torch.cuda.empty_cache()

                                    from .debug_latents import log_flowmatch_v2v_latents

                                    unwrapped = _unwrap_model(accelerator, model)
                                    output_root = os.path.join(
                                        model_logger.output_path,
                                        str(getattr(args, "debug_latents_outdir", "debug_latents")),
                                    )
                                    # Handle both list and dict data formats
                                    debug_data = data[0] if isinstance(data, list) else data
                                    debug_meta = log_flowmatch_v2v_latents(
                                        unwrapped,
                                        debug_data,
                                        output_root=output_root,
                                        global_step=model_logger.num_steps,
                                        fps=int(getattr(args, "debug_latents_fps", 16)),
                                        quality=int(getattr(args, "debug_latents_quality", 5)),
                                        max_frames=getattr(args, "debug_latents_max_frames", None),
                                        tiled_decode=bool(getattr(args, "debug_latents_vae_tiled", True)),
                                        tile_size=tuple(getattr(args, "debug_latents_vae_tile_size", (30, 52))),
                                        tile_stride=tuple(getattr(args, "debug_latents_vae_tile_stride", (15, 26))),
                                    )
                                    step_dir = os.path.join(output_root, f"step-{int(model_logger.num_steps):06d}")
                                    combined_rel = None
                                    if isinstance(debug_meta, dict):
                                        combined_rel = ((debug_meta.get("paths") or {}).get("combined_mp4"))
                                    if combined_rel:
                                        print(f"[debug_latents] Wrote {os.path.join(output_root, combined_rel)}")
                                    else:
                                        print(f"[debug_latents] Wrote {step_dir}")
                                    # Clean up after VAE decoding
                                    torch.cuda.empty_cache()
                                except Exception as e:
                                    print(f"[debug_latents] Failed at step {model_logger.num_steps}: {e}")
                                    traceback.print_exc()
                                    torch.cuda.empty_cache()
                            else:
                                print("[debug_latents] Ignoring: --debug_latents currently supports --task sft:v2v only.")

                            # Custom per-module debug visualization hook
                            if hasattr(unwrapped, "log_debug_visualization"):
                                try:
                                    unwrapped.log_debug_visualization(
                                        debug_data, output_root, model_logger.num_steps,
                                        fps=int(getattr(args, "debug_latents_fps", 16)),
                                        quality=int(getattr(args, "debug_latents_quality", 5)),
                                    )
                                except Exception as e:
                                    print(f"[debug_vis] Failed at step {model_logger.num_steps}: {e}")
                                    traceback.print_exc()
                            if profile_this_iter:
                                _profile_sync()
                                profile_debug_time = time.perf_counter() - profile_debug_t0

                        # If validation and/or a checkpoint will run this step, evaluate & save from EMA
                        # weights (swap them in, restore the raw training weights afterwards).
                        _ema_backup = None
                        if ema_params is not None and (
                            (val_dataloader is not None and validation_steps > 0
                             and (model_logger.num_steps + 1) % validation_steps == 0)
                            or (save_steps is not None and (model_logger.num_steps + 1) % save_steps == 0)
                        ):
                            _ema_backup = _ema_swap_in()

                        if (
                            val_dataloader is not None
                            and validation_steps > 0
                            and (model_logger.num_steps + 1) % validation_steps == 0
                        ):
                            val_losses = {}
                            val_metrics_by_name = {}
                            for val_name, val_loader in _iter_named_val_dataloaders(val_dataloader):
                                val_result = _run_validation_loss(
                                    accelerator,
                                    model,
                                    val_loader,
                                    validation_batches,
                                    validation_timestep_id,
                                )
                                if val_result is not None:
                                    val_loss, val_metrics = val_result
                                    val_losses[str(val_name)] = float(val_loss)
                                    val_metrics_by_name[str(val_name)] = dict(val_metrics or {})
                            if val_losses:
                                if step_extra_metrics is None:
                                    step_extra_metrics = {}
                                mean_val_loss = float(sum(val_losses.values()) / len(val_losses))
                                step_extra_metrics["validation/loss"] = mean_val_loss
                                for val_name, val_loss in val_losses.items():
                                    key = "validation/loss" if val_name == "loss" else f"validation/loss/{val_name}"
                                    step_extra_metrics[key] = val_loss
                                validation_metric_allowlist = _validation_metric_allowlist()
                                metric_names = sorted({
                                    metric_name
                                    for metrics in val_metrics_by_name.values()
                                    for metric_name in metrics.keys()
                                })
                                if validation_metric_allowlist is not None:
                                    metric_names = [
                                        metric_name for metric_name in metric_names
                                        if metric_name in validation_metric_allowlist
                                    ]
                                for metric_name in metric_names:
                                    values = [
                                        metrics[metric_name]
                                        for metrics in val_metrics_by_name.values()
                                        if metric_name in metrics
                                    ]
                                    if not values:
                                        continue
                                    step_extra_metrics[f"validation/{metric_name}"] = float(sum(values) / len(values))
                                    for val_name, metrics in val_metrics_by_name.items():
                                        if metric_name not in metrics:
                                            continue
                                        key = (
                                            f"validation/{metric_name}"
                                            if val_name == "loss"
                                            else f"validation/{metric_name}/{val_name}"
                                        )
                                        step_extra_metrics[key] = float(metrics[metric_name])
                                if accelerator.is_main_process:
                                    validation_flat = {
                                        str(key): float(value)
                                        for key, value in step_extra_metrics.items()
                                        if str(key).startswith("validation/")
                                    }
                                    _append_validation_metrics_jsonl(
                                        model_logger,
                                        model_logger.num_steps + 1,
                                        {
                                            "mean_loss": float(mean_val_loss),
                                            "losses": {str(k): float(v) for k, v in val_losses.items()},
                                            "metrics": {
                                                str(name): {
                                                    str(k): float(v)
                                                    for k, v in metrics.items()
                                                    if validation_metric_allowlist is None or str(k) in validation_metric_allowlist
                                                }
                                                for name, metrics in val_metrics_by_name.items()
                                            },
                                            "flat": validation_flat,
                                        },
                                    )
                                    details = " ".join(
                                        f"{name}={loss:.6f}" for name, loss in val_losses.items()
                                    )
                                    metric_details = []
                                    for name in (
                                        "motion_epe_metric",
                                        "motion_apd_metric_mean",
                                        "motion_epe_scaled_metric",
                                        "motion_apd_scaled_mean",
                                        "motion_track3r_conf_loss",
                                    ):
                                        key = f"validation/{name}"
                                        if key in step_extra_metrics:
                                            metric_details.append(f"{name}={step_extra_metrics[key]:.6f}")
                                    print(
                                        f"[validation] step={model_logger.num_steps + 1} "
                                        f"batches={validation_batches} mean={mean_val_loss:.6f} {details} "
                                        + " ".join(metric_details)
                                    )

                        # Log metrics and gradients via model_logger (includes WandB if configured)
                        # Use reduced per-step loss if available (matches tqdm), otherwise fall back to local last-micro loss.
                        log_loss = None
                        if step_loss is not None:
                            log_loss = torch.tensor(step_loss, device=accelerator.device)
                        else:
                            log_loss = loss
                        if profile_this_iter:
                            _profile_sync()
                            profile_logger_t0 = time.perf_counter()
                        model_logger.on_step_end(
                            accelerator,
                            model,
                            save_steps,
                            loss=log_loss,
                            epoch_id=epoch_id,
                            extra_metrics=step_extra_metrics,
                        )
                        if _ema_backup is not None:
                            _ema_swap_out(_ema_backup)
                        if profile_this_iter:
                            _profile_sync()
                            profile_logger_time = time.perf_counter() - profile_logger_t0

                        if max_train_steps is not None and model_logger.num_steps >= int(max_train_steps):
                            reached_max_steps = True
                            if accelerator.is_main_process:
                                print(f"\n[Training] Reached max_train_steps={int(max_train_steps)}. Stopping training.")
                            break

                        # Reset micro-step loss accumulator after the optimizer step.
                        micro_loss_sum = None
                        micro_loss_count = 0
                        micro_metric_sums = {}
                        micro_metric_counts = {}

                if profile_this_iter and accelerator.is_local_main_process:
                    total_profiled = (
                        profile_data_wait
                        + profile_forward_time
                        + profile_backward_time
                        + profile_optimizer_time
                        + profile_debug_time
                        + profile_logger_time
                    )
                    print(
                        "[train_profile] "
                        f"micro_iter={profile_iter_count} "
                        f"data_wait={profile_data_wait:.3f}s "
                        f"forward_preprocess_loss={profile_forward_time:.3f}s "
                        f"backward={profile_backward_time:.3f}s "
                        f"optimizer={profile_optimizer_time:.3f}s "
                        f"debug_latents={profile_debug_time:.3f}s "
                        f"logger={profile_logger_time:.3f}s "
                        f"accounted={total_profiled:.3f}s"
                    )
                if torch_profiler is not None:
                    torch_profiler.step()
                profile_iter_count += 1
                profile_prev_iter_end = time.perf_counter()

            if reached_max_steps:
                break

            if save_steps is None:
                model_logger.on_epoch_end(accelerator, model, epoch_id)

        model_logger.on_training_end(accelerator, model, save_steps)
    finally:
        if "torch_profiler" in locals() and torch_profiler is not None:
            torch_profiler.stop()
            for sort_key, filename in (
                ("self_cuda_time_total", "operators_by_self_cuda.txt"),
                ("cuda_time_total", "operators_by_total_cuda.txt"),
                ("self_cpu_time_total", "operators_by_self_cpu.txt"),
            ):
                table = torch_profiler.key_averages(group_by_input_shape=True).table(
                    sort_by=sort_key,
                    row_limit=200,
                )
                with open(os.path.join(torch_profiler_dir, filename), "w", encoding="utf-8") as f:
                    f.write(table)
            print(f"[torch_profiler] operator tables -> {torch_profiler_dir}")
        # Finish WandB logging
        if wandb_logger:
            wandb_logger.finish()


def launch_data_process_task(
    accelerator: Accelerator,
    dataset: torch.utils.data.Dataset,
    model: DiffusionTrainingModule,
    model_logger: ModelLogger,
    num_workers: int = 8,
    args = None,
):
    if args is not None:
        num_workers = args.dataset_num_workers

    dataloader = torch.utils.data.DataLoader(dataset, shuffle=False, collate_fn=lambda x: x[0], num_workers=num_workers)
    model, dataloader = accelerator.prepare(model, dataloader)

    for data_id, data in enumerate(tqdm(dataloader)):
        with accelerator.accumulate(model):
            with torch.no_grad():
                folder = os.path.join(model_logger.output_path, str(accelerator.process_index))
                os.makedirs(folder, exist_ok=True)
                save_path = os.path.join(model_logger.output_path, str(accelerator.process_index), f"{data_id}.pth")
                data = model(data)
                torch.save(data, save_path)
