from __future__ import annotations

from typing import Any


def _unwrap_model(accelerator: Any, model: Any) -> Any:
    """Unwrap plain single-process/DDP models without importing DeepSpeed."""
    state = getattr(accelerator, "state", None)
    if (
        getattr(state, "deepspeed_plugin", None) is None
        and getattr(state, "fsdp_plugin", None) is None
    ):
        return model.module if hasattr(model, "module") else model
    return accelerator.unwrap_model(model)


def print_trainable_parameters_verification(accelerator: Any, model: Any, args: Any | None) -> None:
    """
    Print a compact summary of trainable parameters (main-process only).

    This is used by `diffsynth/diffusion/runner.py` to keep the training loop readable.
    """
    if not getattr(accelerator, "is_main_process", False):
        return

    print("\n" + "=" * 80)
    print("TRAINABLE PARAMETERS VERIFICATION")
    print("=" * 80)

    unwrapped_model = _unwrap_model(accelerator, model)

    target_modules: list[str] = []
    if args is not None and hasattr(args, "trainable_models") and args.trainable_models:
        for pattern in str(args.trainable_models).split(","):
            pattern = pattern.strip()
            if not pattern:
                continue
            parts = pattern.split(".")
            if not parts:
                continue
            top_level = parts[0]
            if top_level == "pipe" and len(parts) > 1:
                target_modules.append(parts[1])
            else:
                target_modules.append(top_level)
        target_modules = sorted(set(target_modules))

    trainable_params: dict[str, tuple[int, tuple[int, ...]]] = {}
    total_trainable = 0
    total_frozen = 0

    target_module_trainable = 0
    target_module_frozen = 0

    for name, param in unwrapped_model.named_parameters():
        num_params = int(param.numel())
        shape = tuple(int(x) for x in param.shape)

        in_target_module = False
        if target_modules:
            for target in target_modules:
                if f".{target}." in name or name.startswith(f"{target}.") or name.startswith(f"pipe.{target}."):
                    in_target_module = True
                    break

        if getattr(param, "requires_grad", False):
            trainable_params[name] = (num_params, shape)
            total_trainable += num_params
            if in_target_module or not target_modules:
                target_module_trainable += num_params
        else:
            total_frozen += num_params
            if in_target_module or not target_modules:
                target_module_frozen += num_params

    grouped_params: dict[str, list[tuple[str, int, tuple[int, ...]]]] = {}
    for name, (count, shape) in trainable_params.items():
        parts = name.split(".")
        if len(parts) >= 3:
            if "blocks" in parts:
                idx = parts.index("blocks")
                prefix = ".".join(parts[: idx + 3])  # e.g., pipe.dit.blocks.0.self_attn
            else:
                prefix = ".".join(parts[:3])
        else:
            prefix = name

        grouped_params.setdefault(prefix, []).append((name, count, shape))

    print(f"\nTrainable modules ({len(grouped_params)} module groups):")

    block_roots: dict[str, dict[str, Any]] = {}
    non_block_params: dict[str, list[tuple[str, int, tuple[int, ...]]]] = {}

    for prefix in grouped_params.keys():
        parts = prefix.split(".")
        if "blocks" in parts:
            idx = parts.index("blocks")
            if len(parts) > idx + 2:
                block_idx = parts[idx + 1]
                module_name = parts[idx + 2]

                root_key = ".".join(parts[: idx + 1]) + ".*"  # e.g., pipe.dit.blocks.*
                if root_key not in block_roots:
                    block_roots[root_key] = {"blocks": {}, "modules": {}}

                block_roots[root_key]["blocks"].setdefault(block_idx, []).extend(grouped_params[prefix])
                block_roots[root_key]["modules"].setdefault(block_idx, {})
                block_roots[root_key]["modules"][block_idx][module_name] = (
                    block_roots[root_key]["modules"][block_idx].get(module_name, 0)
                    + sum(p[1] for p in grouped_params[prefix])
                )
            else:
                non_block_params[prefix] = grouped_params[prefix]
        else:
            non_block_params[prefix] = grouped_params[prefix]

    def _as_int_or_none(x: str) -> int | None:
        try:
            return int(x)
        except Exception:
            return None

    for root_key in sorted(block_roots.keys()):
        blocks_map = block_roots[root_key]["blocks"]
        modules_map = block_roots[root_key]["modules"]
        block_indices = list(blocks_map.keys())
        if not block_indices:
            continue

        numeric_block_indices = [b for b in block_indices if _as_int_or_none(b) is not None]
        if numeric_block_indices:
            example_block_idx = min(numeric_block_indices, key=lambda b: int(b))
        else:
            example_block_idx = sorted(block_indices)[0]

        example_params = blocks_map[example_block_idx]
        example_total = sum(p[1] for p in example_params)

        def _relative_spec_for_block(block_idx: str, params_: list[tuple[str, int, tuple[int, ...]]]):
            prefix_ = root_key.replace("*", str(block_idx))
            rel = []
            for full_name, numel, shape in params_:
                rel_name = full_name.replace(prefix_ + ".", "", 1)
                rel.append((rel_name, numel, shape))
            rel.sort()
            return rel

        example_spec = _relative_spec_for_block(example_block_idx, example_params)
        mismatched_blocks: list[str] = []
        per_block_totals: dict[str, int] = {}
        for bidx, params in blocks_map.items():
            per_block_totals[bidx] = sum(p[1] for p in params)
            if _relative_spec_for_block(bidx, params) != example_spec:
                mismatched_blocks.append(bidx)

        num_blocks = len(block_indices)
        total_across_blocks = sum(per_block_totals.values())

        # Format block range nicely
        block_range_str = ""
        if numeric_block_indices:
            sorted_blocks = sorted([int(b) for b in numeric_block_indices])
            if len(sorted_blocks) > 1 and sorted_blocks == list(range(sorted_blocks[0], sorted_blocks[-1] + 1)):
                block_range_str = f"[{sorted_blocks[0]}..{sorted_blocks[-1]}]"
            elif len(sorted_blocks) <= 5:
                block_range_str = f"[{', '.join(map(str, sorted_blocks))}]"
            else:
                block_range_str = f"[{sorted_blocks[0]}..{sorted_blocks[-1]}]"
        else:
            block_range_str = f"[{', '.join(block_indices[:5])}{'...' if len(block_indices) > 5 else ''}]"

        print(f"\n  📦 {root_key} — {num_blocks} blocks {block_range_str}:")
        print(f"     Params per block: {example_total:,} × {num_blocks} = {total_across_blocks:,}")

        if mismatched_blocks:
            mismatch_preview = ", ".join(map(str, mismatched_blocks[:5]))
            suffix = "..." if len(mismatched_blocks) > 5 else ""
            print(f"     ⚠ Structure varies across blocks (mismatch: {mismatch_preview}{suffix})")

        module_totals = modules_map.get(example_block_idx, {})
        if module_totals:
            print(f"     Submodules (example from block {example_block_idx}):")
            for module_name, module_total in sorted(module_totals.items(), key=lambda x: (-x[1], x[0])):
                print(f"       • {module_name}: {module_total:,}")

    def _truncate_and_print_params(
        *,
        prefix: str,
        params_list: list[tuple[str, int, tuple[int, ...]]],
        indent: str,
        max_lines: int,
    ) -> None:
        shown = 0
        for param_name, param_count, _shape in params_list:
            if shown >= max_lines:
                break
            short_name = param_name.replace(prefix + ".", indent)
            print(f"     {short_name}: {param_count:,}")
            shown += 1
        omitted = len(params_list) - shown
        if omitted > 0:
            print(f"     {indent}… ({omitted} more)")

    def _try_print_numbered_block_group(
        *,
        prefix: str,
        params_list: list[tuple[str, int, tuple[int, ...]]],
    ) -> bool:
        """Print compact summaries for ModuleList-style block groups.

        Groups such as ``pipe.dit.track_decoder_blocks`` can contain hundreds of
        large leaf tensors. Dumping those leaves makes startup logs unreadable,
        so summarize by numeric block id and example submodule instead.
        """
        block_params: dict[str, list[tuple[str, int, tuple[int, ...]]]] = {}
        module_totals: dict[str, dict[str, int]] = {}
        prefix_dot = prefix + "."
        for full_name, numel, shape in params_list:
            if not full_name.startswith(prefix_dot):
                return False
            rel = full_name[len(prefix_dot):]
            rel_parts = rel.split(".")
            if len(rel_parts) < 2 or _as_int_or_none(rel_parts[0]) is None:
                return False
            block_idx = rel_parts[0]
            module_name = rel_parts[1]
            block_params.setdefault(block_idx, []).append((full_name, numel, shape))
            module_totals.setdefault(block_idx, {})
            module_totals[block_idx][module_name] = module_totals[block_idx].get(module_name, 0) + numel

        if not block_params:
            return False

        sorted_block_indices = sorted((int(k) for k in block_params.keys()))
        if len(sorted_block_indices) > 1 and sorted_block_indices == list(range(sorted_block_indices[0], sorted_block_indices[-1] + 1)):
            block_range = f"[{sorted_block_indices[0]}..{sorted_block_indices[-1]}]"
        else:
            preview = ", ".join(str(x) for x in sorted_block_indices[:5])
            block_range = f"[{preview}{'...' if len(sorted_block_indices) > 5 else ''}]"

        example_idx = str(sorted_block_indices[0])
        example_total = sum(p[1] for p in block_params[example_idx])
        total = sum(sum(p[1] for p in ps) for ps in block_params.values())
        print(f"\n  📦 {prefix} — {len(block_params)} blocks {block_range}:")
        print(f"     Params per block: {example_total:,} × {len(block_params)} = {total:,}")
        print(f"     Submodules (example from block {example_idx}):")
        for module_name, module_total in sorted(module_totals[example_idx].items(), key=lambda x: (-x[1], x[0])):
            print(f"       • {module_name}: {module_total:,}")
        return True

    for prefix in sorted(non_block_params.keys()):
        params_list = non_block_params[prefix]
        if prefix.endswith(".track_decoder_blocks") and _try_print_numbered_block_group(
            prefix=prefix, params_list=params_list
        ):
            continue
        group_total = sum(p[1] for p in params_list)
        print(f"\n  📦 {prefix}:")
        print(f"     Total params: {group_total:,}")
        top_k = 8 if group_total >= 50_000_000 else 25
        params_sorted = sorted(params_list, key=lambda x: (-x[1], x[0]))
        _truncate_and_print_params(prefix=prefix, params_list=params_sorted, indent="    ├─ ", max_lines=top_k)

    print(f"\n{'─' * 80}")
    print(f"Total trainable parameters: {total_trainable:,} ({total_trainable / 1e6:.2f}M)")
    print(f"Total frozen parameters:    {total_frozen:,} ({total_frozen / 1e6:.2f}M)")
    denom = total_trainable + total_frozen
    overall_pct = 100 * total_trainable / denom if denom else 0.0
    print(f"Percentage trainable (overall): {overall_pct:.2f}%")

    if target_modules:
        target_total = target_module_trainable + target_module_frozen
        if target_total > 0:
            print(
                f"Percentage trainable (in requested modules: {', '.join(target_modules)}): "
                f"{100 * target_module_trainable / target_total:.2f}%"
            )
        else:
            print(f"Percentage trainable (in requested modules: {', '.join(target_modules)}): N/A (no parameters found)")

    print("=" * 80 + "\n")


def summarize_loaded_non_lora_params(loaded_params, params_dict=None, header: str = "from checkpoint") -> None:
    """Concise, grouped, rank-guarded summary of loaded non-LoRA params.

    Replaces the per-name flat dump (76 lines, interleaved across DDP ranks) with a
    grouped view mirroring the trainable-modules printer: numbered blocks collapse to
    ``<prefix>.* — N blocks``, flat modules group by their top name. Only rank 0 prints.
    ``params_dict`` (name -> tensor) is optional; if given, per-group elem counts are shown.
    """
    try:
        import torch.distributed as dist
        if dist.is_available() and dist.is_initialized() and dist.get_rank() != 0:
            return
    except Exception:
        pass
    loaded_params = list(loaded_params)
    if not loaded_params:
        return

    groups: dict = {}
    for name in loaded_params:
        key, blk, acc = name.split(".")[0], None, []
        for p in name.split("."):
            if p.isdigit():
                key = ".".join(acc) + ".*"
                blk = int(p)
                break
            acc.append(p)
        g = groups.setdefault(key, {"tensors": 0, "elems": 0, "blocks": set()})
        g["tensors"] += 1
        if params_dict is not None:
            try:
                g["elems"] += int(params_dict[name].numel())
            except Exception:
                pass
        if blk is not None:
            g["blocks"].add(blk)

    total = sum(g["elems"] for g in groups.values())
    suffix = f" ({total:,} elems)" if total else ""
    print(f"  ✓ Loaded {len(loaded_params)} non-LoRA params {header}{suffix} "
          f"across {len(groups)} module groups:")
    for key in sorted(groups, key=lambda k: (-groups[k]["elems"], k)):
        g = groups[key]
        blkinfo = f"{len(g['blocks'])} blocks, " if g["blocks"] else ""
        elems = f", {g['elems']:,} elems" if g["elems"] else ""
        print(f"     \U0001F4E6 {key:<30} {blkinfo}{g['tensors']} tensors{elems}")
