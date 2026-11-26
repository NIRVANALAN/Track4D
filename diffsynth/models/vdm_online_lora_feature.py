"""Online, LoRA-finetuned Wan2.2-5B feature extractor for the Track4D DPT regression probe.

Replaces the FROZEN pre-extracted layer-20 VDM features (loaded from disk in `probe_vdm_features.py`)
with a LIVE, differentiable forward:

    49-frame RGB video --VAE encode--> latent --add noise @ t,shift--> noised
      --DiT blocks 0..output_layer (LoRA rank R)--> layer-`output_layer` tokens (B, t_lat*gh*gw, dim)

The returned tokens are differentiable, so the probe's 3D-track regression loss finetunes the LoRA
jointly with the ViT-B/DPT head. VAE + text encoder are FROZEN; only the LoRA on blocks 0..output_layer
trains. Blocks past `output_layer` are NEVER computed (no compute, no params). This matches the offline
extractor `scripts/features/extract_kubric_wan_vdm_features.py` (same pipe/VAE/noise/shift/preprocess) so
the probe sees the same feature layout it was tuned on: t=250, sigma_shift=1.0, layer 20, (1,13*16*16,3072).

Self-contained (no fragile `scripts/` imports): the tiny extractor helpers are replicated below so the
online path stays byte-compatible with the cache.
"""
from __future__ import annotations

import gc
import hashlib
from contextlib import nullcontext
from pathlib import Path
from typing import Mapping, Sequence

import torch
import torch.nn as nn
from PIL import Image
from einops import rearrange
from peft import LoraConfig, inject_adapter_in_model

from diffsynth.models.wan_video_dit import sinusoidal_embedding_1d, scaled_temporal_freqs


LATENT_ONLY_I2V_DROPPED_PREFIXES = (
    "img_emb.",
    "vace",
    "pose_patch_embedding.",
    "face_adapter.",
    "face_encoder.",
    "motion_encoder.",
)
LATENT_ONLY_I2V_DROPPED_FRAGMENTS = (
    ".cross_attn.k_img.",
    ".cross_attn.v_img.",
    ".cross_attn.norm_k_img.",
)


def _is_latent_only_i2v_dropped_key(key: str) -> bool:
    """Keep the converter and metadata audit on exactly the same skip set."""
    key = str(key)
    return key.startswith(LATENT_ONLY_I2V_DROPPED_PREFIXES) or any(
        fragment in key for fragment in LATENT_ONLY_I2V_DROPPED_FRAGMENTS
    )


def scene_noise_seed(sk: str) -> int:
    """Deterministic per-scene noise seed from the scene key ("scene_00056_cam1"). SHARED by the offline
    feature extractor (extract_kubric_wan_vdm_features.py) and this online extractor, so that -- with LoRA=0 --
    the live features reproduce the frozen cache's noise realization EXACTLY (aligned A/B: only LoRA trainability
    differs). Stable across processes (sha1, not Python's salted hash)."""
    return int(hashlib.sha1(sk.encode()).hexdigest()[:8], 16)


def prepare_vdm_input(latents, scheduler, timestep, *, input_mode: str, noise=None):
    """Apply the explicit clean/noisy input contract before the DiT forward."""
    if input_mode == "clean":
        return latents
    if input_mode != "noisy":
        raise ValueError(f"input_mode must be noisy|clean, got {input_mode!r}")
    if noise is None:
        raise ValueError("input_mode='noisy' requires an explicit noise tensor")
    return scheduler.add_noise(latents, noise, timestep).to(latents.dtype)


# --------------------------------------------------------------------------------------
# Replicated (pixel-for-pixel) from extract_kubric_wan_vdm_features.py so online == cache.
# --------------------------------------------------------------------------------------
def _resize_to_cover(frame: Image.Image, *, height: int, width: int) -> Image.Image:
    frame = frame.convert("RGB")
    in_w, in_h = frame.size
    scale = max(width / in_w, height / in_h)
    new_w, new_h = round(in_w * scale), round(in_h * scale)
    resample = getattr(Image, "Resampling", Image).BILINEAR
    frame = frame.resize((new_w, new_h), resample=resample)
    left = max(0, (new_w - width) // 2)
    top = max(0, (new_h - height) // 2)
    return frame.crop((left, top, left + width, top + height))


def _load_rgb_frames(camera_dir: Path, *, num_frames: int, height: int, width: int, img_ext: str = "jpg"):
    frames = []
    for i in range(int(num_frames)):
        p = Path(camera_dir) / f"rgb_{i:02d}.{img_ext}"
        if not p.is_file():
            raise FileNotFoundError(f"Missing RGB frame: {p}")
        with Image.open(p) as im:
            frames.append(_resize_to_cover(im, height=int(height), width=int(width)))
    return frames


def _local_model_config(model_root: Path, pattern: str):
    from diffsynth.core import ModelConfig

    paths = sorted(model_root.glob(pattern))
    if not paths:
        raise FileNotFoundError(f"No model files match {model_root / pattern}")
    return ModelConfig(path=[str(path) for path in paths])


def convert_latent_only_i2v_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    *,
    source_in_dim: int = 36,
    runtime_in_dim: int = 16,
) -> dict[str, torch.Tensor]:
    """Project a Wan2.1 I2V checkpoint into the latent-only feature contract.

    Wan2.1-I2V-14B patchifies ``[noisy_latent, image_condition]`` (36
    channels), while this module intentionally consumes only the VAE latent
    stream, like the active 5B feature extractor.  The first 16 patch channels
    are the noisy-video latent channels.  Image-only cross-attention weights
    are removed because the runtime DiT is instantiated with
    ``has_image_input=False``.

    This conversion does *not* load the legacy VDM control patch, domain token,
    NCMV output branch, or a diffusion loss.
    """
    from diffsynth.utils.state_dict_converters.wan_video_dit import (
        WanVideoDiTStateDictConverter,
    )

    converted = WanVideoDiTStateDictConverter(state_dict)
    patch_key = "patch_embedding.weight"
    if patch_key not in converted:
        raise KeyError(f"I2V checkpoint is missing required {patch_key!r}")
    patch_weight = converted[patch_key]
    if int(patch_weight.shape[1]) != int(source_in_dim):
        raise ValueError(
            "I2V patch input mismatch: "
            f"checkpoint={int(patch_weight.shape[1])}, expected={int(source_in_dim)}"
        )
    if not 0 < int(runtime_in_dim) <= int(source_in_dim):
        raise ValueError(
            f"runtime_in_dim must be in [1, {source_in_dim}], got {runtime_in_dim}"
        )
    converted[patch_key] = patch_weight[:, : int(runtime_in_dim)].contiguous()
    return {
        key: value
        for key, value in converted.items()
        if not _is_latent_only_i2v_dropped_key(key)
    }


def normalize_legacy_lora_key(key: str) -> str:
    """Normalize the two PEFT key spellings used by old/new VDM trainers."""
    return (
        str(key)
        .replace("lora_A.weight", "lora_A.default.weight")
        .replace("lora_B.weight", "lora_B.default.weight")
    )


def audit_latent_only_i2v_load(
    model: nn.Module,
    checkpoint_paths: Sequence[str],
    *,
    source_in_dim: int = 36,
    runtime_in_dim: int = 16,
) -> dict[str, int]:
    """Hard-check that the I2V-to-latent-only load cannot leave random weights.

    DiffSynth's generic loader tolerates missing/unexpected tensors so it can
    support optional modules. That behavior is unsafe for this migration:
    every runtime tensor must be present with the expected shape, except for
    the intentional 36->16 patch-input slice. Metadata inspection is cheap and
    does not materialize another copy of the 14B checkpoint.
    """
    from safetensors import safe_open

    source_shapes: dict[str, tuple[int, ...]] = {}
    for path in checkpoint_paths:
        with safe_open(str(path), framework="pt", device="cpu") as handle:
            for raw_key in handle.keys():
                key = str(raw_key)
                if key.startswith("model."):
                    key = key[len("model.") :]
                if _is_latent_only_i2v_dropped_key(key):
                    continue
                source_shapes[key] = tuple(int(dim) for dim in handle.get_slice(raw_key).get_shape())

    runtime_shapes = {
        key: tuple(int(dim) for dim in value.shape)
        for key, value in model.state_dict().items()
    }
    patch_key = "patch_embedding.weight"
    if patch_key not in source_shapes or patch_key not in runtime_shapes:
        raise KeyError(f"migration audit requires {patch_key!r} in source and runtime")
    source_patch = source_shapes[patch_key]
    if len(source_patch) < 2 or source_patch[1] != int(source_in_dim):
        raise ValueError(
            f"migration source patch shape {source_patch} does not have {source_in_dim} input channels"
        )
    source_shapes[patch_key] = (
        source_patch[0],
        int(runtime_in_dim),
        *source_patch[2:],
    )

    missing = sorted(set(runtime_shapes).difference(source_shapes))
    unexpected = sorted(set(source_shapes).difference(runtime_shapes))
    mismatched = sorted(
        (key, source_shapes[key], runtime_shapes[key])
        for key in set(source_shapes).intersection(runtime_shapes)
        if source_shapes[key] != runtime_shapes[key]
    )
    if missing or unexpected or mismatched:
        raise RuntimeError(
            "latent-only I2V checkpoint audit failed: "
            f"missing={missing[:3]} unexpected={unexpected[:3]} "
            f"shape_mismatch={mismatched[:3]}"
        )
    return {
        "runtime_tensors": len(runtime_shapes),
        "source_tensors": len(source_shapes),
        "patch_source_channels": int(source_in_dim),
        "patch_runtime_channels": int(runtime_in_dim),
    }


def _load_wan_pipe(*, device, torch_dtype, vram_limit, sigma_shift,
                   model_id="Wan-AI/Wan2.2-TI2V-5B", vae_pattern="Wan2.2_VAE.pth",
                   model_root=None, tokenizer_path="google/umt5-xxl",
                   dit_input_mode="native", dit_model_root=None,
                   load_text_encoder=True):
    """Load the same Wan assets as the offline extractor, including local 14B roots."""
    from diffsynth.core import ModelConfig
    from diffsynth.pipelines.wan_video import WanVideoPipeline
    if dit_input_mode not in ("native", "latent_only_from_i2v"):
        raise ValueError(
            "dit_input_mode must be native|latent_only_from_i2v, "
            f"got {dit_input_mode!r}"
        )
    if model_root:
        root = Path(model_root)
        if not root.is_dir():
            raise FileNotFoundError(f"Wan model root not found: {root}")
        model_configs = [_local_model_config(root, "diffusion_pytorch_model*.safetensors")]
        if load_text_encoder:
            model_configs.append(_local_model_config(root, "models_t5_umt5-xxl-enc-bf16.pth"))
        model_configs.append(_local_model_config(root, vae_pattern))
        tokenizer_config = None
        if load_text_encoder:
            tokenizer_root = root / tokenizer_path
            if not tokenizer_root.is_dir():
                raise FileNotFoundError(f"Wan tokenizer root not found: {tokenizer_root}")
            tokenizer_config = ModelConfig(path=str(tokenizer_root))
    else:
        model_configs = [
            ModelConfig(model_id=model_id, origin_file_pattern="diffusion_pytorch_model*.safetensors"),
        ]
        if load_text_encoder:
            model_configs.append(
                ModelConfig(model_id=model_id, origin_file_pattern="models_t5_umt5-xxl-enc-bf16.pth")
            )
        model_configs.append(ModelConfig(model_id=model_id, origin_file_pattern=vae_pattern))
        tokenizer_config = (
            ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/")
            if load_text_encoder else None
        )
    if dit_input_mode == "native":
        pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch_dtype, device=device, model_configs=model_configs,
            tokenizer_config=tokenizer_config, audio_processor_config=None, vram_limit=vram_limit)
    else:
        if not model_root:
            raise ValueError("latent_only_from_i2v requires a local --vdm_model_root for T5/VAE/tokenizer assets")
        if not dit_model_root:
            raise ValueError("latent_only_from_i2v requires --vdm_dit_model_root")
        if vram_limit is not None:
            raise ValueError("latent_only_from_i2v does not support vram_limit")
        dit_root = Path(dit_model_root)
        if not dit_root.is_dir():
            raise FileNotFoundError(f"Wan I2V DiT root not found: {dit_root}")

        # Load only T5/VAE/tokenizer through the normal model pool.  Loading
        # model_configs[0] here would first materialize the unrelated T2V DiT.
        pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch_dtype,
            device=device,
            model_configs=model_configs[1:],
            tokenizer_config=tokenizer_config,
            audio_processor_config=None,
            vram_limit=None,
        )
        from diffsynth.core.loader import load_model
        from diffsynth.models.wan_video_dit import WanModel

        dit_config = {
            "has_image_input": False,
            "patch_size": [1, 2, 2],
            "in_dim": 16,
            "dim": 5120,
            "ffn_dim": 13824,
            "freq_dim": 256,
            "text_dim": 4096,
            "out_dim": 16,
            "num_heads": 40,
            "num_layers": 40,
            "eps": 1e-6,
            "require_clip_embedding": False,
            "require_vae_embedding": False,
        }
        dit_paths = _local_model_config(
            dit_root, "diffusion_pytorch_model*.safetensors"
        ).path
        pipe.dit = load_model(
            WanModel,
            dit_paths,
            config=dit_config,
            torch_dtype=torch_dtype,
            device=device,
            state_dict_converter=convert_latent_only_i2v_state_dict,
        )
        pipe._track4d_latent_only_audit = audit_latent_only_i2v_load(
            pipe.dit,
            dit_paths,
            source_in_dim=36,
            runtime_in_dim=16,
        )
        pipe._track4d_source_dit_input_channels = 36
        pipe._track4d_runtime_dit_input_channels = 16
    pipe._track4d_dit_input_mode = str(dit_input_mode)
    pipe.scheduler.set_timesteps(num_inference_steps=1000, denoising_strength=1.0, shift=float(sigma_shift))
    pipe.scheduler._track4d_feature_sigma_shift = float(sigma_shift)
    pipe.dit.eval(); pipe.vae.eval()
    if getattr(pipe, "text_encoder", None) is not None:
        pipe.text_encoder.eval()
    return pipe


def _load_precomputed_prompt_context(path, *, prompt, model_id, device, dtype):
    """Load one shared Wan text context without constructing T5/tokenizer."""
    from safetensors import safe_open

    prompt_sha256 = hashlib.sha256(str(prompt).encode("utf-8")).hexdigest()
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        if set(handle.keys()) != {"context"}:
            raise ValueError(f"{path}: expected only context, got {list(handle.keys())}")
        metadata = handle.metadata() or {}
        expected = {
            "format_version": "track4d_wan_prompt_context_v1",
            "prompt_sha256": prompt_sha256,
            "model_id": str(model_id),
        }
        for name, value in expected.items():
            if metadata.get(name) != value:
                raise ValueError(f"{path}: {name}={metadata.get(name)!r}, expected {value!r}")
        context = handle.get_tensor("context")
    if context.dtype != torch.bfloat16 or context.ndim != 3 or context.shape[0] != 1:
        raise ValueError(
            f"{path}: expected BF16 context shaped (1,L,C), got "
            f"{context.dtype} {tuple(context.shape)}"
        )
    return context.to(device=device, dtype=dtype).contiguous()


def _encode_prompt(pipe, prompt: str) -> torch.Tensor:
    ids, mask = pipe.tokenizer(prompt, return_mask=True, add_special_tokens=True)
    ids = ids.to(pipe.device); mask = mask.to(pipe.device)
    seq_lens = mask.gt(0).sum(dim=1).long()
    prompt_emb = pipe.text_encoder(ids, mask)
    for i, v in enumerate(seq_lens):
        prompt_emb[:, int(v):] = 0
    return prompt_emb.to(dtype=pipe.torch_dtype, device=pipe.device)


class OnlineVDMLoRAFeatures(nn.Module):
    """Live Wan DiT that emits one tap or an ordered channel-wise concatenation of taps."""

    @staticmethod
    def _concat_layer_captures(captures, output_layers):
        """Return requested block tensors in caller order, concatenated on channels."""
        missing = [layer for layer in output_layers if layer not in captures]
        if missing:
            raise RuntimeError(f"Wan forward did not capture requested layers: {missing}")
        if len(output_layers) == 1:
            return captures[output_layers[0]]
        return torch.cat([captures[layer] for layer in output_layers], dim=-1)

    def train(self, mode: bool = True):
        """Toggle the trainable DiT while keeping frozen encoders in eval mode."""
        super().train(mode)
        if hasattr(self, "pipe"):
            if getattr(self.pipe, "vae", None) is not None:
                self.pipe.vae.eval()
            if getattr(self.pipe, "text_encoder", None) is not None:
                self.pipe.text_encoder.eval()
        return self

    def __init__(self, *, device, torch_dtype=torch.bfloat16, output_layer=20, output_layers=None,
                 timestep=250.0, sigma_shift=1.0, lora_rank=64, lora_alpha=None,
                 lora_target_modules=("q", "k", "v", "o", "ffn.0", "ffn.2"), max_lora_block=20,
                 model_id="Wan-AI/Wan2.2-TI2V-5B", vae_pattern="Wan2.2_VAE.pth",
                 model_root=None, tokenizer_path="google/umt5-xxl",
                 dit_input_mode="native", dit_model_root=None, train_lora=True,
                 prompt="", vram_limit=None, use_gradient_checkpointing=True, defer_text_offload=False,
                 input_mode="noisy", enable_lora=True, train_base_modules="none",
                 precomputed_prompt_context=""):
        super().__init__()
        self.device = device
        self.torch_dtype = torch_dtype
        requested_layers = [int(layer) for layer in (output_layers or [output_layer])]
        if not requested_layers:
            raise ValueError("output_layers must contain at least one Wan block index")
        if len(set(requested_layers)) != len(requested_layers):
            raise ValueError(f"output_layers must be unique, got {requested_layers}")
        self.output_layers = tuple(requested_layers)
        self.output_layer = max(self.output_layers)
        self.use_gradient_checkpointing = bool(use_gradient_checkpointing)
        self.input_mode = str(input_mode)
        self.enable_lora = bool(enable_lora)
        self.train_lora = bool(train_lora)
        self.train_base_modules = str(train_base_modules)
        if self.train_base_modules not in ("none", "self_attn", "self_attn_ffn"):
            raise ValueError(
                f"train_base_modules must be none|self_attn|self_attn_ffn, got {self.train_base_modules!r}"
            )
        if self.input_mode not in ("noisy", "clean"):
            raise ValueError(f"input_mode must be noisy|clean, got {input_mode!r}")
        if self.input_mode == "clean" and float(timestep) != 0.0:
            raise ValueError("input_mode='clean' requires timestep=0.0 so the DiT conditioning matches the input")

        self.pipe = _load_wan_pipe(
            device=device,
            torch_dtype=torch_dtype,
            vram_limit=vram_limit,
            sigma_shift=sigma_shift,
            model_id=model_id,
            vae_pattern=vae_pattern,
            model_root=model_root,
            tokenizer_path=tokenizer_path,
            dit_input_mode=dit_input_mode,
            dit_model_root=dit_model_root,
            load_text_encoder=not bool(precomputed_prompt_context),
        )
        self.dit = self.pipe.dit
        n_blocks = len(self.dit.blocks)
        invalid_layers = [layer for layer in self.output_layers if not (0 <= layer < n_blocks)]
        if invalid_layers:
            raise ValueError(
                f"output_layers={invalid_layers} out of range for {n_blocks} DiT blocks"
            )
        # NOTE: model_fn_wan_video only uses the per-token "separated timestep" path when
        # (dit.seperated_timestep AND fuse_vae_embedding_in_latents) — both the offline extractor and this
        # module use fuse=False, so the plain (batch-level) t_mod below is correct even for Wan2.2-5B
        # (which has seperated_timestep=True). No special handling needed.

        # Freeze base DiT/VAE/text; inject LoRA on the DiT.
        self.dit.requires_grad_(False)
        self.pipe.vae.requires_grad_(False); self.pipe.vae.eval()
        if getattr(self.pipe, "text_encoder", None) is not None:
            self.pipe.text_encoder.requires_grad_(False); self.pipe.text_encoder.eval()
        tm = list(lora_target_modules)
        if self.enable_lora:
            self.dit = self.add_lora(
                self.dit,
                tm,
                int(lora_rank),
                int(lora_alpha) if lora_alpha else int(lora_rank),
                torch_dtype,
            )
        self.pipe.dit = self.dit
        # FSDP compatibility: self.pipe (a BasePipeline, i.e. nn.Module) makes the
        # DiT appear TWICE in this module's tree -- self.dit (registered directly)
        # and self.pipe.dit (which *is* self.dit). FSDP's transformer auto-wrap
        # would then try to wrap the same DiTBlocks a second time and trip
        # `assert not isinstance(child, wrapper_cls)`. The frozen VAE/T5 under pipe
        # are also invoked via .encode()/.decode()/_encode_prompt (never
        # __call__), so under FULL_SHARD they'd be sharded but never gathered.
        # Detach the whole pipe from the nn.Module tree; self.dit stays registered
        # directly (so its DiTBlocks are wrapped exactly once), and pipe remains
        # reachable as a plain attribute (object.__setattr__ bypasses
        # nn.Module.__setattr__'s submodule auto-registration). Transparent to the
        # DDP/single-GPU paths: pipe holds only frozen, separately-loaded weights.
        if "pipe" in self._modules:
            _pipe = self.pipe
            del self._modules["pipe"]
            object.__setattr__(self, "pipe", _pipe)
        # Restrict LoRA grads to blocks <= max_lora_block (blocks past it are never computed anyway).
        self.max_lora_block = int(max_lora_block)
        kept, dropped = 0, 0
        for name, p in self.dit.named_parameters():
            if "lora_A" in name or "lora_B" in name:
                bi = self._block_index(name)
                if bi is not None and bi > self.max_lora_block:
                    p.requires_grad_(False); dropped += 1
                elif not self.train_lora:
                    p.requires_grad_(False); dropped += 1
                elif p.requires_grad:
                    kept += 1
        self._n_lora_kept, self._n_lora_dropped = kept, dropped

        # Optional full-weight adaptation is deliberately narrower than the
        # Track4D-360 selective-DiT recipes: only self-attention and
        # FFN base tensors in executed blocks are enabled. LoRA tensors remain
        # governed by train_lora and are checkpointed separately.
        self._trainable_base_names = set()
        for name, parameter in self.dit.named_parameters():
            if self._is_selected_base_parameter(
                name, mode=self.train_base_modules, max_block=self.max_lora_block
            ):
                parameter.requires_grad_(True)
                self._trainable_base_names.add(name)

        # Default (frozen) prompt context. Offload the text encoder UNLESS the caller wants per-scene captions
        # (defer_text_offload=True -> caller does encode_prompt(caption) for each scene, then offload_text_encoder()).
        with torch.no_grad():
            context = (
                _load_precomputed_prompt_context(
                    precomputed_prompt_context,
                    prompt=str(prompt),
                    model_id=str(model_id),
                    device=device,
                    dtype=torch_dtype,
                )
                if precomputed_prompt_context
                else _encode_prompt(self.pipe, str(prompt))
            )
            self.register_buffer("context", context, persistent=False)
        if not defer_text_offload and getattr(self.pipe, "text_encoder", None) is not None:
            self.offload_text_encoder()
        self.register_buffer("timestep_t", torch.tensor([float(timestep)], device=device, dtype=torch.float32),
                             persistent=False)

    def encode_prompt(self, text):
        """Encode a prompt to context (call BEFORE offload_text_encoder). Used for per-scene captions."""
        with torch.no_grad():
            return _encode_prompt(self.pipe, str(text))

    def offload_text_encoder(self):
        if self.pipe.text_encoder is None:
            return
        self.pipe.text_encoder.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    @staticmethod
    def load_caption(kubric_root, label, split="train", default=""):
        """Read the scene's caption.txt (matches the offline extractor's prompt), for --use_caption_prompt parity."""
        import re
        m = re.search(r"(\d{5})_cam(\d+)", str(label))
        if not m:
            return default
        cp = Path(kubric_root) / str(split) / m.group(1) / f"camera_{int(m.group(2))}" / "caption.txt"
        if not cp.is_file():
            return default
        txt = cp.read_text()
        body = txt.split("Caption:", 1)[-1] if "Caption:" in txt else txt
        return " ".join(body.split()) or default

    # ----- LoRA plumbing -----
    @staticmethod
    def add_lora(model, target_modules, lora_rank, lora_alpha, upcast_dtype):
        tm = target_modules[0] if (isinstance(target_modules, list) and len(target_modules) == 1) else target_modules
        model = inject_adapter_in_model(LoraConfig(r=lora_rank, lora_alpha=lora_alpha, target_modules=tm), model)
        if upcast_dtype is not None:
            for p in model.parameters():
                if p.requires_grad:
                    p.data = p.data.to(upcast_dtype)
        return model

    @staticmethod
    def _block_index(name: str):
        # ".../blocks.<i>/..." -> <i>
        parts = name.split("blocks.")
        if len(parts) < 2:
            return None
        head = parts[1].split(".", 1)[0]
        return int(head) if head.isdigit() else None

    @staticmethod
    def _is_selected_base_parameter(name, *, mode, max_block):
        if mode == "none" or "lora_A" in name or "lora_B" in name:
            return False
        block_index = OnlineVDMLoRAFeatures._block_index(name)
        if block_index is None or block_index > int(max_block):
            return False
        if mode == "self_attn":
            return ".self_attn." in name
        if mode == "self_attn_ffn":
            return ".self_attn." in name or ".ffn." in name
        raise ValueError(f"unsupported base-module mode: {mode!r}")

    def base_parameters(self):
        return [
            parameter for name, parameter in self.dit.named_parameters()
            if name in self._trainable_base_names
        ]

    def base_state_dict(self):
        return {
            name: parameter.detach().cpu()
            for name, parameter in self.dit.named_parameters()
            if name in self._trainable_base_names
        }

    def load_base_state_dict(self, state_dict):
        expected = self._trainable_base_names
        missing = sorted(expected.difference(state_dict))
        unexpected = sorted(set(state_dict).difference(expected))
        if missing or unexpected:
            raise KeyError(
                f"selective Wan base checkpoint mismatch: missing={missing[:3]} "
                f"unexpected={unexpected[:3]}"
            )
        current = dict(self.dit.named_parameters())
        with torch.no_grad():
            for name, value in state_dict.items():
                parameter = current[name]
                if tuple(parameter.shape) != tuple(value.shape):
                    raise ValueError(
                        f"selective Wan base shape mismatch for {name}: "
                        f"expected {tuple(parameter.shape)}, got {tuple(value.shape)}"
                    )
                parameter.copy_(value.to(device=parameter.device, dtype=parameter.dtype))
        return len(state_dict)

    def lora_parameters(self):
        return [p for n, p in self.dit.named_parameters() if p.requires_grad and ("lora_A" in n or "lora_B" in n)]

    def lora_state_dict(self):
        # only TRAINED LoRA (blocks 0..max_lora_block); frozen blocks >max are at init + never used -> skip them.
        return {n: p.detach().cpu() for n, p in self.dit.named_parameters()
                if ("lora_A" in n or "lora_B" in n) and p.requires_grad}

    def load_lora_state_dict(self, sd):
        """Load LoRA weights (keys as produced by lora_state_dict) back into the injected adapters."""
        if not self.enable_lora:
            raise RuntimeError("cannot load a LoRA state dict when enable_lora=False")
        expected = {
            n for n, p in self.dit.named_parameters()
            if ("lora_A" in n or "lora_B" in n) and p.requires_grad
        }
        missing_lora = sorted(expected.difference(sd))
        if missing_lora:
            raise KeyError(
                f"LoRA state_dict is missing {len(missing_lora)} trainable adapter keys "
                f"(rank/target/block mismatch?): {missing_lora[:3]}"
            )
        missing, unexpected = self.dit.load_state_dict(sd, strict=False)   # base params: missing (ignored); lora: matched
        unexpected = [k for k in unexpected if ("lora_A" in k or "lora_B" in k)]
        if unexpected:
            raise KeyError(f"LoRA state_dict has {len(unexpected)} keys not in the model (rank/target mismatch?): {unexpected[:3]}")
        return len(sd)

    def load_pretrained_lora_state_dict(self, sd):
        """Load the reusable block adapters from a legacy VDM checkpoint.

        The old multimodal checkpoint also contains
        ``control_patch_embedding`` and ``domain_embedding``.  Those keys are
        deliberately ignored *only* by this named migration method.  Every
        adapter needed by blocks ``0..max_lora_block`` remains mandatory.
        Adapters for later blocks are accepted but skipped because the
        truncated extractor never executes them.
        """
        if not self.enable_lora:
            raise RuntimeError("pretrained LoRA loading requires enable_lora=True")
        normalized = {normalize_legacy_lora_key(key): value for key, value in sd.items()}
        allowed_auxiliary = {
            "control_patch_embedding.weight",
            "control_patch_embedding.bias",
            "domain_embedding",
        }
        unknown_non_lora = sorted(
            key
            for key in normalized
            if "lora_A" not in key and "lora_B" not in key and key not in allowed_auxiliary
        )
        if unknown_non_lora:
            raise KeyError(
                "legacy VDM checkpoint contains unsupported non-LoRA keys: "
                f"{unknown_non_lora[:3]}"
            )
        model_lora = {
            name: parameter
            for name, parameter in self.dit.named_parameters()
            if "lora_A" in name or "lora_B" in name
        }
        required = {
            name
            for name in model_lora
            if (self._block_index(name) is not None and self._block_index(name) <= self.max_lora_block)
        }
        incoming_lora = {
            key: value
            for key, value in normalized.items()
            if "lora_A" in key or "lora_B" in key
        }
        missing = sorted(required.difference(incoming_lora))
        if missing:
            raise KeyError(
                f"legacy VDM checkpoint is missing {len(missing)} required block adapters: {missing[:3]}"
            )
        unsupported_active = sorted(
            key
            for key in incoming_lora
            if self._block_index(key) is not None
            and self._block_index(key) <= self.max_lora_block
            and key not in model_lora
        )
        if unsupported_active:
            raise KeyError(
                "legacy VDM checkpoint has active-block adapters absent from the runtime model: "
                f"{unsupported_active[:3]}"
            )
        loadable = {key: value for key, value in incoming_lora.items() if key in required}
        self.dit.load_state_dict(loadable, strict=False)
        return {
            "loaded": len(loadable),
            "skipped_later_block": len(incoming_lora) - len(loadable),
            "dropped_auxiliary": sorted(set(normalized).intersection(allowed_auxiliary)),
        }

    # ----- RGB loading (49-frame, matches the cache) -----
    @staticmethod
    def load_video_frames(kubric_root, label, *, num_frames=49, height=512, width=512, split="train",
                          img_ext="jpg"):
        """label like '00042_cam0' -> {kubric_root}/{split}/00042/camera_0/rgb_00..48.jpg -> PIL frames."""
        import re
        m = re.search(r"(\d{5})_cam(\d+)", str(label))
        if not m:
            raise ValueError(f"Cannot parse scene/camera from label={label!r}")
        scene_id, cam = m.group(1), int(m.group(2))
        camera_dir = Path(kubric_root) / str(split) / scene_id / f"camera_{cam}"
        return _load_rgb_frames(camera_dir, num_frames=num_frames, height=height, width=width, img_ext=img_ext)

    @property
    def train_dit(self) -> bool:
        """Whether the truncated DiT forward must retain an autograd graph."""
        return bool(self.train_lora or self.train_base_modules != "none")

    def preprocess(self, frames) -> torch.Tensor:
        """PIL frames -> (1,C,T,H,W) in [-1,1] on device (same as the extractor's preprocess_video)."""
        x = self.pipe.preprocess_video(list(frames), torch_dtype=self.torch_dtype, device=self.device)
        return x if x.ndim == 5 else x.unsqueeze(0)

    def offload_vae_for_cached_training(self, *, release_text_encoder: bool = False) -> None:
        """Offload VAE and optionally release T5 after prompt-context encoding."""
        self.pipe.vae.to("cpu")
        self.pipe.vae.eval()
        if release_text_encoder and self.pipe.text_encoder is not None:
            self.pipe.text_encoder.to("cpu")
            self.pipe.text_encoder = None
            gc.collect()
        self._vae_offloaded_for_cached_training = True
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ----- differentiable truncated forward -----
    def _truncated_forward(self, x, timestep, context):
        dit = self.dit
        t = dit.time_embedding(sinusoidal_embedding_1d(dit.freq_dim, timestep).to(x.dtype))
        t_mod = dit.time_projection(t).unflatten(1, (6, dit.dim))
        context = dit.text_embedding(context)
        x = dit.patchify(x)
        b, c, f, h, w = x.shape
        x = rearrange(x, "b c f h w -> b (f h w) c")
        f_freqs = scaled_temporal_freqs(dit.freqs[0], f, getattr(dit, "frame_independent_rope_temporal_scale", 1.0))
        freqs = torch.cat([
            f_freqs.view(f, 1, 1, -1).expand(f, h, w, -1),
            dit.freqs[1][:h].view(1, h, 1, -1).expand(f, h, w, -1),
            dit.freqs[2][:w].view(1, 1, w, -1).expand(f, h, w, -1),
        ], dim=-1).reshape(f * h * w, 1, -1).to(x.device)
        captures = {}
        requested = set(self.output_layers)
        for block_index, block in enumerate(dit.blocks[: self.output_layer + 1]):
            if self.use_gradient_checkpointing and self.training and self.train_dit:
                x = torch.utils.checkpoint.checkpoint(
                    (lambda *a, _b=block: _b(*a)), x, context, t_mod, freqs, use_reentrant=False)
            else:
                x = block(x, context, t_mod, freqs)
            if block_index in requested:
                captures[block_index] = x
        # Preserve user-specified order. A one-layer request is exactly the
        # historical tensor; multiple layers change only the channel dimension.
        tokens = self._concat_layer_captures(captures, self.output_layers)
        return tokens, (f, h, w)

    def forward(
        self,
        video_bcthw=None,
        context=None,
        seed=None,
        *,
        input_latents=None,
    ) -> torch.Tensor:
        """Pixels or cached VAE latents -> differentiable layer-`output_layer` tokens.

        Exactly one of ``video_bcthw`` and ``input_latents`` is required.
        Cached latents use ``(B,C,T_lat,H_lat,W_lat)`` and bypass only the
        frozen VAE; the trainable DiT path remains identical.

        context: optional (B,L,dim) per-sample prompt embeddings (per-scene captions); else the fixed self.context.
        seed: None -> fresh noise each call (stochastic input, high train loss, can't memorize). int or list[int]
        per sample -> DETERMINISTIC per-scene noise (same scene == same feature every step), so the probe fits a
        fixed feature->target map like the frozen pre-extracted cache -> comparable/lower train loss + fair A/B."""
        from diffsynth.pipelines.wan_video_v2v import _vae_encode_video
        if (video_bcthw is None) == (input_latents is None):
            raise ValueError("provide exactly one of video_bcthw or input_latents")
        with torch.no_grad():                                   # VAE + noise are frozen
            if input_latents is not None:
                if not isinstance(input_latents, torch.Tensor) or input_latents.ndim != 5:
                    raise ValueError(
                        "input_latents must be B,C,T,H,W, got "
                        f"{type(input_latents).__name__} "
                        f"{getattr(input_latents, 'shape', None)}"
                    )
                latents = input_latents.to(device=self.device, dtype=self.torch_dtype)
            else:
                if getattr(self, "_vae_offloaded_for_cached_training", False):
                    raise RuntimeError(
                        "pixel input requested after cached-training VAE offload"
                    )
                rgb = video_bcthw.to(device=self.device, dtype=self.torch_dtype)
                latents = _vae_encode_video(
                    self.pipe, rgb, device=self.device, tiled=False,
                    tile_size=(34, 34), tile_stride=(18, 16)
                ).to(self.torch_dtype)
            if self.input_mode == "clean":
                # Do not ask the discrete scheduler for its nearest t=0 entry: Wan's
                # 1000-step grid bottoms out at sigma=0.001. Clean means exact x0.
                noised = prepare_vdm_input(
                    latents, self.pipe.scheduler, self.timestep_t,
                    input_mode=self.input_mode,
                )
            else:
                if seed is None:
                    noise = torch.randn_like(latents)
                else:
                    seeds = [int(seed)] * latents.shape[0] if isinstance(seed, int) else [int(s) for s in seed]
                    noise = torch.empty_like(latents)
                    for i, s in enumerate(seeds):               # same scene -> same noise
                        g = torch.Generator(device=latents.device).manual_seed(s & 0x7fffffff)
                        noise[i] = torch.randn(latents[i].shape, generator=g, device=latents.device).to(latents.dtype)
                noised = prepare_vdm_input(
                    latents, self.pipe.scheduler, self.timestep_t,
                    input_mode=self.input_mode, noise=noise,
                ).to(self.torch_dtype)
        # Attach the autograd graph whenever either adapters or selected base DiT
        # weights are trainable. A fully frozen VDM remains a feature extractor.
        noised = noised.detach().requires_grad_(self.train_dit)
        tb = self.timestep_t.to(self.torch_dtype).expand(noised.shape[0])
        ctx = (context if context is not None else self.context).to(device=self.device, dtype=self.torch_dtype)
        if ctx.shape[0] == 1 and noised.shape[0] > 1:
            ctx = ctx.expand(noised.shape[0], -1, -1)
        grad_context = nullcontext() if self.train_dit else torch.no_grad()
        with grad_context, torch.autocast(
            "cuda", dtype=self.torch_dtype, enabled=str(self.device).startswith("cuda")
        ):
            tokens, _ = self._truncated_forward(noised, tb, ctx)
        return tokens.float()
