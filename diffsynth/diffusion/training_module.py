import torch, json
from ..core import ModelConfig, load_state_dict
from ..utils.controlnet import ControlNetInput
from peft import LoraConfig, inject_adapter_in_model


class DiffusionTrainingModule(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._first_checkpoint_save = True


    def to(self, *args, **kwargs):
        for name, model in self.named_children():
            model.to(*args, **kwargs)
        return self


    def trainable_modules(self):
        trainable_modules = filter(lambda p: p.requires_grad, self.parameters())
        return trainable_modules


    def trainable_param_names(self):
        trainable_param_names = list(filter(lambda named_param: named_param[1].requires_grad, self.named_parameters()))
        trainable_param_names = set([named_param[0] for named_param in trainable_param_names])
        return trainable_param_names


    def add_lora_to_model(self, model, target_modules, lora_rank, lora_alpha=None, upcast_dtype=None):
        if lora_alpha is None:
            lora_alpha = lora_rank
        if isinstance(target_modules, list) and len(target_modules) == 1:
            target_modules = target_modules[0]
        lora_config = LoraConfig(r=lora_rank, lora_alpha=lora_alpha, target_modules=target_modules)
        model = inject_adapter_in_model(lora_config, model)
        if upcast_dtype is not None:
            for param in model.parameters():
                if param.requires_grad:
                    param.data = param.to(upcast_dtype)
        return model


    def mapping_lora_state_dict(self, state_dict):
        new_state_dict = {}
        for key, value in state_dict.items():
            if "lora_A.weight" in key or "lora_B.weight" in key:
                new_key = key.replace("lora_A.weight", "lora_A.default.weight").replace("lora_B.weight", "lora_B.default.weight")
                new_state_dict[new_key] = value
            elif "lora_A.default.weight" in key or "lora_B.default.weight" in key:
                new_state_dict[key] = value
        return new_state_dict


    def _resolve_model_state_key(self, model_state_keys, key):
        """Best-effort key resolver for checkpoint entries saved with optional prefixes."""
        if key in model_state_keys:
            return key
        candidates = [key]
        for prefix in ("pipe.dit.", "dit.", "module.", "_forward_module.", "model.", "base_model.model."):
            if key.startswith(prefix):
                candidates.append(key[len(prefix):])
        if "." in key:
            candidates.append(key.split(".", 1)[1])
        for cand in candidates:
            if cand in model_state_keys:
                return cand
        return key


    def _adapt_non_lora_params_for_model(self, model, non_lora_params):
        """
        Adapt non-LoRA checkpoint parameters for loading into the current model.

        Special handling for shape mismatches:
        - domain_embedding row-count mismatch:
        - copy overlapping rows from checkpoint (e.g., source_rgb + target_track),
        - keep newly-added modality rows (e.g., target_track_video) as current init.
        - control_patch_embedding mismatch (e.g., in_channels 48 -> 96):
        - copy overlapping tensor region,
        - keep newly-added channels initialized by current model.
        """
        if not non_lora_params:
            return non_lora_params

        model_state = model.state_dict()
        model_state_keys = set(model_state.keys())

        remapped = {}
        for key, value in non_lora_params.items():
            target_key = self._resolve_model_state_key(model_state_keys, key)
            if target_key not in model_state_keys:
                continue
            remapped[target_key] = value

        ckpt_domain_key = None
        for key, value in remapped.items():
            if key.endswith("domain_embedding") and torch.is_tensor(value):
                ckpt_domain_key = key
                break
        model_domain_key = None
        for key in model_state_keys:
            if key.endswith("domain_embedding") and torch.is_tensor(model_state[key]):
                model_domain_key = key
                break

        if ckpt_domain_key is not None and model_domain_key is not None:
            ckpt_domain = remapped[ckpt_domain_key]
            model_domain = model_state[model_domain_key]
            if tuple(ckpt_domain.shape) != tuple(model_domain.shape):
                if (
                    ckpt_domain.ndim == 2
                    and model_domain.ndim == 2
                    and int(ckpt_domain.shape[1]) == int(model_domain.shape[1])
                ):
                    merged = model_domain.detach().clone().to(dtype=ckpt_domain.dtype)
                    rows_to_copy = min(int(ckpt_domain.shape[0]), int(model_domain.shape[0]))
                    merged[:rows_to_copy] = ckpt_domain[:rows_to_copy].to(dtype=merged.dtype)
                    if ckpt_domain_key != model_domain_key and ckpt_domain_key in remapped:
                        remapped.pop(ckpt_domain_key, None)
                    remapped[model_domain_key] = merged
                    print(
                        f"  ℹ️ Partial domain_embedding load: ckpt={tuple(ckpt_domain.shape)} -> "
                        f"model={tuple(model_domain.shape)}, copied first {rows_to_copy} row(s), "
                        "kept newly-added rows initialized."
                    )
                else:
                    remapped.pop(ckpt_domain_key, None)
                    print(
                        f"  ⚠ Skipping incompatible domain_embedding from checkpoint: "
                        f"ckpt={tuple(ckpt_domain.shape)} vs model={tuple(model_domain.shape)}"
                    )

        # Partial-load control_patch_embedding tensors (weight/bias) when shape differs.
        # This keeps compatibility across different control input channel configs.
        for key, value in list(remapped.items()):
            if "control_patch_embedding" not in key or not torch.is_tensor(value):
                continue
            if key not in model_state or not torch.is_tensor(model_state[key]):
                continue

            model_tensor = model_state[key]
            ckpt_tensor = value
            if tuple(ckpt_tensor.shape) == tuple(model_tensor.shape):
                continue

            if ckpt_tensor.ndim != model_tensor.ndim:
                remapped.pop(key, None)
                print(
                    f"  ⚠ Skipping incompatible {key} from checkpoint: "
                    f"ckpt={tuple(ckpt_tensor.shape)} vs model={tuple(model_tensor.shape)}"
                )
                continue

            merged = model_tensor.detach().clone().to(dtype=ckpt_tensor.dtype)
            copy_shape = [min(int(a), int(b)) for a, b in zip(ckpt_tensor.shape, model_tensor.shape)]
            copy_slices = tuple(slice(0, n) for n in copy_shape)
            merged[copy_slices] = ckpt_tensor[copy_slices].to(dtype=merged.dtype)
            remapped[key] = merged
            print(
                f"  ℹ️ Partial {key} load: ckpt={tuple(ckpt_tensor.shape)} -> "
                f"model={tuple(model_tensor.shape)}, copied overlap={tuple(copy_shape)}, "
                "kept remaining model init."
            )

        return remapped


    def export_trainable_state_dict(self, state_dict, remove_prefix=None):
        trainable_param_names = self.trainable_param_names()

        # Add V2V-specific parameters that should always be saved (whether trainable or not)
        # These are critical for V2V inference and may be trainable (when in trainable_models)
        # or non-trainable (when fine-tuning other parts). This ensures they're always saved.
        v2v_params_to_save = []
        for name in state_dict.keys():
            if 'domain_embedding' in name or 'control_patch_embedding' in name:
                v2v_params_to_save.append(name)

        # Include both trainable and V2V-specific params
        all_params_to_save = trainable_param_names.union(set(v2v_params_to_save))
        state_dict = {name: param for name, param in state_dict.items() if name in all_params_to_save}

        if remove_prefix is not None:
            state_dict_ = {}
            for name, param in state_dict.items():
                if name.startswith(remove_prefix):
                    name = name[len(remove_prefix):]
                state_dict_[name] = param
            state_dict = state_dict_

        # Print summary only on first checkpoint save
        if self._first_checkpoint_save:
            self._first_checkpoint_save = False
            self._print_checkpoint_summary(state_dict)

        return state_dict

    def _print_checkpoint_summary(self, state_dict):
        """Print a clean summary of checkpoint parameters, grouping repeated block patterns."""
        keys = sorted(state_dict.keys())

        # Group keys by pattern
        from collections import defaultdict
        pattern_groups = defaultdict(list)
        non_block_keys = []

        block_group_names = {"blocks", "track_decoder_blocks"}
        for key in keys:
            # Group repeated numbered block params, both before and after
            # checkpoint prefix removal:
            #   pipe.dit.blocks.0.self_attn.q...
            #   blocks.0.self_attn.q...
            #   track_decoder_blocks.0.self_attn.q...
            parts = key.split(".")
            for i, part in enumerate(parts[:-2]):
                if part in block_group_names and parts[i + 1].isdigit():
                    block_num = int(parts[i + 1])
                    pattern_parts = parts[:]
                    pattern_parts[i + 1] = "*"
                    pattern_groups[".".join(pattern_parts)].append(block_num)
                    break
            else:
                non_block_keys.append(key)

        # Print summary
        print(f"\n[Checkpoint] Saving {len(keys)} parameters:")

        # Print non-block parameters
        if non_block_keys:
            max_non_block = 25
            for key in non_block_keys[:max_non_block]:
                print(f"  • {key}")
            omitted = len(non_block_keys) - max_non_block
            if omitted > 0:
                print(f"  • … ({omitted} more non-block parameters)")

        # Print block patterns
        for pattern in sorted(pattern_groups.keys()):
            blocks = sorted(pattern_groups[pattern])
            if len(blocks) == 1:
                print(f"  • {pattern.replace('*', str(blocks[0]))}")
            else:
                block_range = f"[{blocks[0]}..{blocks[-1]}]" if blocks == list(range(blocks[0], blocks[-1] + 1)) else f"{blocks}"
                print(f"  • {pattern}  ({len(blocks)} blocks: {block_range})")
        print()


    def transfer_data_to_device(self, data, device, torch_float_dtype=None):
        if data is None:
            return data
        elif isinstance(data, torch.Tensor):
            data = data.to(device)
            if torch_float_dtype is not None and data.dtype in [torch.float, torch.float16, torch.bfloat16]:
                data = data.to(torch_float_dtype)
            return data
        elif isinstance(data, tuple):
            data = tuple(self.transfer_data_to_device(x, device, torch_float_dtype) for x in data)
            return data
        elif isinstance(data, list):
            data = list(self.transfer_data_to_device(x, device, torch_float_dtype) for x in data)
            return data
        elif isinstance(data, dict):
            data = {i: self.transfer_data_to_device(data[i], device, torch_float_dtype) for i in data}
            return data
        else:
            return data

    def parse_vram_config(self, fp8=False, offload=False, device="cpu"):
        if fp8:
            return {
                "offload_dtype": torch.float8_e4m3fn,
                "offload_device": device,
                "onload_dtype": torch.float8_e4m3fn,
                "onload_device": device,
                "preparing_dtype": torch.float8_e4m3fn,
                "preparing_device": device,
                "computation_dtype": torch.bfloat16,
                "computation_device": device,
            }
        elif offload:
            return {
                "offload_dtype": "disk",
                "offload_device": "disk",
                "onload_dtype": "disk",
                "onload_device": "disk",
                "preparing_dtype": torch.bfloat16,
                "preparing_device": device,
                "computation_dtype": torch.bfloat16,
                "computation_device": device,
                "clear_parameters": True,
            }
        else:
            return {}

    def parse_model_configs(self, model_paths, model_id_with_origin_paths, fp8_models=None, offload_models=None, device="cpu"):
        fp8_models = [] if fp8_models is None else fp8_models.split(",")
        offload_models = [] if offload_models is None else offload_models.split(",")
        model_configs = []
        if model_paths is not None:
            model_paths = json.loads(model_paths)
            for path in model_paths:
                vram_config = self.parse_vram_config(
                    fp8=path in fp8_models,
                    offload=path in offload_models,
                    device=device
                )
                model_configs.append(ModelConfig(path=path, **vram_config))
        if model_id_with_origin_paths is not None:
            model_id_with_origin_paths = model_id_with_origin_paths.split(",")
            for model_id_with_origin_path in model_id_with_origin_paths:
                model_id, origin_file_pattern = model_id_with_origin_path.split(":")
                vram_config = self.parse_vram_config(
                    fp8=model_id_with_origin_path in fp8_models,
                    offload=model_id_with_origin_path in offload_models,
                    device=device
                )
                model_configs.append(ModelConfig(model_id=model_id, origin_file_pattern=origin_file_pattern, **vram_config))
        return model_configs


    def expand_trainable_patterns(self, pipe, trainable_models):
        """
        Expand wildcard patterns in trainable_models.

        Supports patterns like:
        - "dit.blocks.*.self_attn" -> expands to all self_attn layers
        - "dit.domain_embedding" -> single parameter
        - "dit.control_adapter" -> single module
        """
        if trainable_models is None:
            return []

        patterns = trainable_models.split(",")
        expanded = []

        for pattern in patterns:
            pattern = pattern.strip()

            # Check if pattern contains wildcard
            if "*" in pattern:
                # Handle dit.blocks.*.module_name pattern
                if ".blocks.*." in pattern:
                    # Extract the base and suffix
                    parts = pattern.split(".blocks.*.")
                    if len(parts) == 2:
                        base_model, suffix = parts
                        # Get the model (e.g., "dit")
                        if hasattr(pipe, base_model):
                            model = getattr(pipe, base_model)
                            if hasattr(model, "blocks"):
                                num_blocks = len(model.blocks)
                                for i in range(num_blocks):
                                    expanded.append(f"{base_model}.blocks.{i}.{suffix}")
                                print(f"Expanded '{pattern}' to {num_blocks} modules")
                            else:
                                print(f"Warning: {base_model} has no 'blocks' attribute")
                        else:
                            print(f"Warning: pipe has no '{base_model}' attribute")
                else:
                    print(f"Warning: Unsupported wildcard pattern: {pattern}")
                    expanded.append(pattern)
            else:
                expanded.append(pattern)

        return expanded

    def switch_pipe_to_training_mode(
        self,
        pipe,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="", lora_rank=32, lora_checkpoint=None, lora_alpha=None,
        preset_lora_path=None, preset_lora_model=None,
        task="sft",
    ):
        # Scheduler
        pipe.scheduler.set_timesteps(1000, training=True)

        # Freeze untrainable models
        # Expand wildcard patterns (e.g., dit.blocks.*.self_attn)
        trainable_model_list = self.expand_trainable_patterns(pipe, trainable_models)
        pipe.freeze_except(trainable_model_list)

        # Preset LoRA
        if preset_lora_path is not None:
            pipe.load_lora(getattr(pipe, preset_lora_model), preset_lora_path)

        # FP8
        # FP8 relies on a model-specific memory management scheme.
        # It is delegated to the subclass.

        # Add LoRA to the base models (supports comma-separated list for multiple models)
        if lora_base_model is not None and not task.endswith(":data_process"):
            lora_base_models = [m.strip() for m in lora_base_model.split(",")]
            for base_model_name in lora_base_models:
                if (not hasattr(pipe, base_model_name)) or getattr(pipe, base_model_name) is None:
                    print(f"No {base_model_name} model in the pipeline. Skipping LoRA patch for this model.")
                    continue
                model = self.add_lora_to_model(
                    getattr(pipe, base_model_name),
                    target_modules=lora_target_modules.split(","),
                    lora_rank=lora_rank,
                    lora_alpha=lora_alpha,
                    upcast_dtype=pipe.torch_dtype,
                )
                if lora_checkpoint is not None:
                    state_dict = load_state_dict(lora_checkpoint)

                    # Separate LoRA weights from non-LoRA parameters (e.g., domain_embedding, control_patch_embedding)
                    # Non-LoRA params need to be loaded separately to ensure they're restored from checkpoint
                    non_lora_params = {}
                    for key, value in state_dict.items():
                        if 'lora_A' not in key and 'lora_B' not in key:
                            non_lora_params[key] = value

                    # Load LoRA weights (with key mapping for PEFT format)
                    lora_state_dict = self.mapping_lora_state_dict(state_dict)
                    load_result = model.load_state_dict(lora_state_dict, strict=False)
                    print(f"LoRA checkpoint loaded for {base_model_name}: {lora_checkpoint}, total {len(lora_state_dict)} keys")
                    if len(load_result[1]) > 0:
                        print(f"Warning, LoRA key mismatch for {base_model_name}! Unexpected keys: {load_result[1]}")

                    # Load non-LoRA parameters separately (critical for V2V models)
                    if len(non_lora_params) > 0:
                        non_lora_params = self._adapt_non_lora_params_for_model(model, non_lora_params)
                        # Get device from model's first parameter
                        model_device = next(model.parameters()).device
                        non_lora_params = {k: v.to(device=model_device, dtype=pipe.torch_dtype) for k, v in non_lora_params.items()}
                        missing_keys, unexpected_keys = model.load_state_dict(non_lora_params, strict=False)

                        # Report loaded parameters
                        loaded_params = [k for k in non_lora_params.keys() if k not in missing_keys]
                        if len(loaded_params) > 0:
                            from diffsynth.diffusion.model_printing import summarize_loaded_non_lora_params
                            summarize_loaded_non_lora_params(loaded_params, non_lora_params)
                setattr(pipe, base_model_name, model)
                print(f"✓ LoRA applied to {base_model_name}")

                # Re-enable gradients for trainable parameters within this model
                # (LoRA injection freezes all base parameters by default)
                wrapped_model = getattr(pipe, base_model_name)

                for trainable_name in trainable_model_list:
                    if trainable_name.startswith(base_model_name + "."):
                        param_name = trainable_name[len(base_model_name) + 1:]

                        # Try to find parameter in wrapped model's named_parameters
                        param_found = False
                        for full_param_name, param in wrapped_model.named_parameters():
                            # Check if this is the parameter we're looking for
                            # It might be nested like: base_model.model.domain_embedding or just domain_embedding
                            if full_param_name.endswith(param_name) or full_param_name == param_name:
                                param.requires_grad_(True)
                                print(f"  ✓ Re-enabled gradients for {trainable_name}")
                                param_found = True
                                break

                        # If not found as a direct parameter, check if it's a module (e.g., control_patch_embedding is a Conv3d)
                        if not param_found:
                            for full_module_name, module in wrapped_model.named_modules():
                                if full_module_name.endswith(param_name) or full_module_name == param_name:
                                    # Enable gradients for all parameters in this module
                                    num_params_enabled = 0
                                    for p in module.parameters():
                                        p.requires_grad_(True)
                                        num_params_enabled += 1
                                    if num_params_enabled > 0:
                                        print(f"  ✓ Re-enabled gradients for {trainable_name} (module with {num_params_enabled} parameters)")
                                        param_found = True
                                    break

                        if not param_found:
                            print(f"  ✗ Warning: Parameter/module {param_name} not found in wrapped model")


    def split_pipeline_units(self, task, pipe, trainable_models=None, lora_base_model=None):
        models_require_backward = []
        if trainable_models is not None:
            models_require_backward += trainable_models.split(",")
        if lora_base_model is not None:
            # Support comma-separated list of lora base models
            models_require_backward += [m.strip() for m in lora_base_model.split(",")]
        if task.endswith(":data_process"):
            _, pipe.units = pipe.split_pipeline_units(models_require_backward)
        elif task.endswith(":train"):
            pipe.units, _ = pipe.split_pipeline_units(models_require_backward)
        return pipe

    def parse_extra_inputs(self, data, extra_inputs, inputs_shared):
        controlnet_keys_map = (
            ("blockwise_controlnet_", "blockwise_controlnet_inputs",),
            ("controlnet_", "controlnet_inputs"),
        )
        controlnet_inputs = {}
        for extra_input in extra_inputs:
            for prefix, name in controlnet_keys_map:
                if extra_input.startswith(prefix):
                    if name not in controlnet_inputs:
                        controlnet_inputs[name] = {}
                    controlnet_inputs[name][extra_input.replace(prefix, "")] = data[extra_input]
                    break
            else:
                inputs_shared[extra_input] = data[extra_input]
        for name, params in controlnet_inputs.items():
            inputs_shared[name] = [ControlNetInput(**params)]
        return inputs_shared
