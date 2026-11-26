"""
Shared utilities for WanVideo inference scripts.

This module provides:
- Preprocessing functions that match training behavior
- Checkpoint loading utilities (full finetuned and LoRA)
- Argument parsing utilities for consistent CLI interfaces
- Visualization functions for VAE round-trip verification (depth, disparity, pointmap)
"""
import os
import re
import imageio
from PIL import Image
import torchvision.transforms.functional as TF
import numpy as np
import torch
from safetensors.torch import load_file
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from pdb import set_trace as st
from diffsynth.utils.state_dict_converters.wan_video_recammaster import (
    WanVideoReCamMasterStateDictConverter,
)
from diffsynth.models.wan_video_vae import maybe_install_wan_track_decoder_head_from_state_dict


def crop_and_resize(image, target_height, target_width):
    """
    Apply the same crop-and-resize logic as training.

    This matches the training preprocessing in diffsynth/core/data/operators.py:73-82
    to avoid aspect ratio distortion during inference.

    Steps:
    1. Resize image to cover target dimensions (maintains aspect ratio)
    2. Center crop to exact target size

    Args:
        image: PIL Image to process
        target_height: Target height in pixels
        target_width: Target width in pixels

    Returns:
        PIL Image with exact target dimensions
    """
    width, height = image.size
    # Calculate scale to ensure image covers target dimensions
    scale = max(target_width / width, target_height / height)
    # Resize maintaining aspect ratio
    new_height, new_width = round(height * scale), round(width * scale)
    image = TF.resize(
        image,
        (new_height, new_width),
        interpolation=TF.InterpolationMode.BILINEAR
    )
    # Center crop to exact target size
    image = TF.center_crop(image, (target_height, target_width))
    return image


def load_first_frame(video_path, height, width):
    """
    Load only the first frame from video as PIL Image with training-matched preprocessing.

    Args:
        video_path: Path to video file
        height: Target height
        width: Target width

    Returns:
        PIL Image of first frame with exact target dimensions
    """
    reader = imageio.get_reader(video_path)
    frame = reader.get_data(0)
    frame = Image.fromarray(frame)
    # Apply same crop-and-resize logic as training
    frame = crop_and_resize(frame, height, width)
    reader.close()
    return frame


def load_video_frames(video_path, num_frames, height, width):
    """
    Load video frames with training-matched preprocessing.

    IMPORTANT: Matches training behavior by:
    1. Taking FIRST N consecutive frames (not evenly sampling across entire video)
    2. Applying crop-and-resize (not direct resize) to preserve aspect ratio

    This ensures inference preprocessing matches training preprocessing from
    diffsynth/core/data/operators.py:LoadVideo

    Args:
        video_path: Path to video file
        num_frames: Number of frames to load
        height: Target height
        width: Target width

    Returns:
        List of PIL Images with exact target dimensions

    Raises:
        ValueError: If video has fewer frames than requested
    """
    reader = imageio.get_reader(video_path)
    total_frames = reader.count_frames()

    # Match training: take first N consecutive frames (not evenly sampled)
    if total_frames >= num_frames:
        frame_indices = list(range(num_frames))  # [0, 1, 2, ..., num_frames-1]
    else:
        raise ValueError(f"Video {video_path} has only {total_frames} frames, need {num_frames}")

    frames = []
    for idx in frame_indices:
        frame = reader.get_data(idx)
        frame = Image.fromarray(frame)
        # Apply same crop-and-resize logic as training
        frame = crop_and_resize(frame, height, width)
        frames.append(frame)

    reader.close()
    return frames


def get_checkpoint_epoch(checkpoint_path):
    """
    Extract epoch number from checkpoint path.

    Handles various checkpoint naming patterns:
    - epoch-9.safetensors -> "epoch-9"
    - /path/to/epoch-5.pth -> "epoch-5"
    - /path/10epochs_.../epoch-9.safetensors -> "epoch-9"
    - None (pretrained) -> "pretrained"

    Args:
        checkpoint_path: Path to checkpoint file, or None for pretrained

    Returns:
        String like "epoch-9" or "pretrained"
    """
    if checkpoint_path is None or checkpoint_path == "":
        return "pretrained"

    # Extract filename from path
    filename = os.path.basename(checkpoint_path)

    # Try to match epoch-N pattern
    match = re.search(r'epoch-(\d+)', filename, re.IGNORECASE)
    if match:
        return f"epoch-{match.group(1)}"

    # Fallback: use filename without extension
    name_without_ext = os.path.splitext(filename)[0]
    return name_without_ext if name_without_ext else "checkpoint"


def get_checkpoint_epoch_int(checkpoint_path):
    """
    Extract epoch number as int from checkpoint path, or None if not present.
    """
    if checkpoint_path is None or checkpoint_path == "":
        return None
    filename = os.path.basename(checkpoint_path)
    match = re.search(r'epoch-(\d+)', filename, re.IGNORECASE)
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


def get_checkpoint_iteration(checkpoint_path):
    """
    Extract iteration/step number from checkpoint path.

    Handles patterns like:
    - step-2500.safetensors -> "step-2500"
    - epoch-9.safetensors -> "epoch-9"
    - /path/to/step-17500.pth -> "step-17500"

    Args:
        checkpoint_path: Path to checkpoint file, or None for pretrained

    Returns:
        String like "step-17500" or "epoch-9", or None if no iteration found
    """
    if checkpoint_path is None or checkpoint_path == "":
        return None

    filename = os.path.basename(checkpoint_path)

    # Try step-N pattern first (most common)
    match = re.search(r'(step-\d+)', filename, re.IGNORECASE)
    if match:
        return match.group(1)

    # Try epoch-N pattern
    match = re.search(r'(epoch-\d+)', filename, re.IGNORECASE)
    if match:
        return match.group(1)

    return None


def append_iteration_to_output_dir(output_dir, checkpoint_path=None, lora_checkpoint=None):
    """
    Append iteration/step number from checkpoint to output directory.

    Args:
        output_dir: Base output directory path
        checkpoint_path: Full checkpoint path (for full model training)
        lora_checkpoint: LoRA checkpoint path (for LoRA training)

    Returns:
        Updated output directory with iteration suffix (e.g., "output_dir_step-17500")
    """
    # Determine which checkpoint to use
    ckpt = lora_checkpoint if lora_checkpoint else checkpoint_path

    # Extract iteration
    iteration = get_checkpoint_iteration(ckpt)

    # Append iteration if found
    if iteration:
        return f"{output_dir}_{iteration}"
    else:
        return output_dir


def make_gt_gen_diff_frames(gt_frames, gen_frames, diff_scale=4.0):
    """
    Create side-by-side frames: [GT | GEN | DIFF].

    DIFF is abs(GT - GEN) scaled for visibility.
    """
    if len(gt_frames) != len(gen_frames):
        raise ValueError(f"Frame count mismatch: gt={len(gt_frames)} gen={len(gen_frames)}")

    comparison_frames = []
    for gt_frame, gen_frame in zip(gt_frames, gen_frames):
        gt_arr = np.array(gt_frame).astype(np.float32)
        gen_arr = np.array(gen_frame).astype(np.float32)
        diff = np.abs(gt_arr - gen_arr) * float(diff_scale)
        diff = np.clip(diff, 0, 255).astype(np.uint8)

        gt_uint8 = np.clip(gt_arr, 0, 255).astype(np.uint8)
        gen_uint8 = np.clip(gen_arr, 0, 255).astype(np.uint8)
        concat = np.concatenate([gt_uint8, gen_uint8, diff], axis=1)
        comparison_frames.append(Image.fromarray(concat))

    return comparison_frames


# ============================================================================
# Argument Parsing Utilities
# ============================================================================

def add_inference_arguments(parser):
    """
    Add common inference arguments to argument parser.

    DEPRECATED: Use add_essential_inference_arguments for new scripts.
    This function is kept for backward compatibility only.

    Args:
        parser: argparse.ArgumentParser instance

    Returns:
        parser (for chaining)
    """
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=50,
        help="Number of diffusion denoising steps. Default: 50"
    )
    parser.add_argument(
        "--cfg_scale",
        type=float,
        default=5.0,
        help="Classifier-free guidance scale. Default: 5.0"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility. Default: 0"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run inference on (cuda/cpu). Default: cuda"
    )
    return parser


def add_essential_inference_arguments(parser):
    """
    Add only essential user-facing inference arguments.

    Technical diffusion parameters (cfg_scale, num_inference_steps, sigma_shift,
    tiled, tile_size, tile_stride) should be hardcoded in the script as reasonable
    defaults, following the official inference example pattern.

    Args:
        parser: argparse.ArgumentParser instance

    Returns:
        parser (for chaining)
    """
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility. Default: 0"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run inference on (cuda/cpu). Default: cuda"
    )
    return parser


def add_video_output_arguments(parser):
    """
    Add video output quality arguments to argument parser.

    Uses defaults from inference_defaults.py (VIDEO_FPS=16, VIDEO_QUALITY=6).

    Args:
        parser: argparse.ArgumentParser instance

    Returns:
        parser (for chaining)
    """
    from inference_defaults import VIDEO_FPS, VIDEO_QUALITY

    parser.add_argument(
        "--video_quality",
        type=int,
        default=VIDEO_QUALITY,
        help=f"Video quality (1-10): 1=smallest file, 10=largest. Default: {VIDEO_QUALITY}"
    )
    parser.add_argument(
        "--video_fps",
        type=int,
        default=VIDEO_FPS,
        help=f"Video FPS (frames per second). Default: {VIDEO_FPS}"
    )
    return parser


def add_cache_arguments(parser):
    """
    Add cache control arguments for dataset/view list caching.
    """
    parser.add_argument(
        "--use_cache",
        default=True,
        action="store_true",
        help="Use cached target views (speeds up initialization)",
    )
    parser.add_argument(
        "--no_cache",
        dest="use_cache",
        action="store_false",
        help="Disable cache (rebuild target views from scratch)",
    )
    return parser


def add_debug_dataset_arguments(parser):
    """
    Add dataset debugging / labeling args used by NVS inference scripts.
    """
    parser.add_argument(
        "--debug_first_n",
        type=int,
        default=None,
        help="Debug mode: only use first N objects (for overfitting)",
    )
    parser.add_argument(
        "--training_set_size",
        type=int,
        default=None,
        help="Number of objects used for training (to label in-domain vs OOD). "
        "Samples with object index >= training_set_size are labeled as OOD.",
    )
    return parser


def infer_camera_plucker_encoder_mode_from_checkpoint(checkpoint_path: str) -> str:
    """
    Infer Plücker encoder mode by inspecting checkpoint keys.
    - patchify: has `_camera_plucker_patchify_encoder.*`
    - patchify (direct_raymap_add): has `_camera_patchify_conv.*`
    - control_adapter: has `control_adapter.*`
    """
    if not checkpoint_path or not os.path.isfile(checkpoint_path):
        return "control_adapter"
    try:
        from safetensors import safe_open
        with safe_open(checkpoint_path, framework="pt") as f:
            keys = f.keys()
            if any("_camera_plucker_patchify_encoder." in k for k in keys):
                return "patchify"
            if any("_camera_patchify_conv." in k for k in keys):
                return "patchify"
            if any("control_adapter." in k for k in keys):
                return "control_adapter"
    except Exception:
        return "control_adapter"
    return "control_adapter"


def resolve_camera_plucker_encoder_mode(
    *,
    camera_injection_mode: str,
    camera_plucker_encoder_mode: str,
    checkpoint_path: str,
) -> str:
    """
    Resolve `camera_plucker_encoder_mode` when set to 'auto'.
    """
    if camera_injection_mode == "rt_projector":
        return camera_plucker_encoder_mode
    if camera_plucker_encoder_mode != "auto":
        return camera_plucker_encoder_mode
    return infer_camera_plucker_encoder_mode_from_checkpoint(checkpoint_path)


def add_stream3r_dataset_config_arguments(parser):
    """
    Add Stream3R dataset configuration arguments to argument parser.

    This includes arguments for:
    - YAML config-based dataset loading (--data_config)
    - Preprocessed multi-camera dataset (--use_preprocessed)
    - Individual dataset parameters (data_root, split, num_views, resolution, etc.)

    Used by tracking inference scripts (VDPM, tracking visualization).
    All dataset args have default=None to allow config-based or manual specification.

    Args:
        parser: argparse.ArgumentParser instance

    Returns:
        parser (for chaining)
    """
    # YAML config-based loading
    parser.add_argument(
        "--data_config",
        type=str,
        default=None,
        help="Path to dataset YAML config file (alternative to manual dataset args)"
    )
    parser.add_argument(
        "--use_preprocessed",
        action="store_true",
        help="Use KubricMultiCameraProcessed dataset (preprocessed multi-camera data)"
    )

    # Individual dataset parameters (all optional when using --data_config)
    parser.add_argument(
        "--data_root",
        type=str,
        default=None,
        help="Dataset ROOT directory (not needed if using --data_config)"
    )
    parser.add_argument(
        "--split",
        type=str,
        default="train",
        choices=["train", "validation", "test"],
        help="Dataset split. Default: train"
    )
    parser.add_argument(
        "--num_views",
        type=int,
        default=17,
        help="Number of frames (should be 4k+1 for VAE compatibility). Default: 17"
    )
    parser.add_argument(
        "--resolution",
        type=int,
        nargs=2,
        default=[512, 512],
        help="Video resolution as width height. Default: 512 512"
    )

    # Sampling configuration
    parser.add_argument(
        "--num_samples",
        type=int,
        default=8,
        help="Number of samples to run. Default: 8"
    )
    parser.add_argument(
        "--select_idx",
        type=int,
        default=None,
        help="Fixed dataset index for reproducibility (default: random sampling)"
    )
    parser.add_argument(
        "--overfitting",
        action="store_true",
        help="Use dataset overfitting mode (single scene for debugging)"
    )

    # Benchmark configuration (Kubric eval 8-sample set used by VAE upper-bound script)
    parser.add_argument(
        "--benchmark_kubric_eval8",
        action="store_true",
        help="Use the fixed Kubric eval benchmark set: camera_id=0 and dataset indices [0..7] (or fewer if num_samples < 8).",
    )
    parser.add_argument(
        "--benchmark_camera_id",
        type=int,
        default=0,
        help="Camera ID used when --benchmark_kubric_eval8 is set (default: 0).",
    )

    return parser


def add_lora_arguments(parser):
    """
    Add standard LoRA arguments to argument parser.

    Args:
        parser: argparse.ArgumentParser instance

    Returns:
        parser (for chaining)
    """
    parser.add_argument(
        "--lora_checkpoint",
        type=str,
        default=None,
        help="Path to LoRA checkpoint (.safetensors). Mutually exclusive with --checkpoint_path."
    )
    parser.add_argument(
        "--lora_rank",
        type=int,
        default=32,
        help="LoRA rank (must match training config). Default: 32"
    )
    parser.add_argument(
        "--lora_alpha",
        type=float,
        default=1.0,
        help="LoRA alpha (scaling factor for LoRA weights). Default: 1.0"
    )
    return parser


def parse_model_configs(model_paths=None, model_id_with_origin_paths=None, device="cpu"):
    """
    Parse model configs for inference (mirrors training parser logic).
    """
    from diffsynth.core import ModelConfig

    model_configs = []
    if model_paths is not None:
        import json
        if isinstance(model_paths, (list, tuple)):
            if len(model_paths) == 0:
                model_paths = None
            elif len(model_paths) == 1:
                model_paths = model_paths[0]
            else:
                model_paths = json.dumps(list(model_paths))
        if model_paths is not None:
            model_paths = json.loads(model_paths)
            for path in model_paths:
                model_configs.append(ModelConfig(path=path))
    if model_id_with_origin_paths is not None:
        if isinstance(model_id_with_origin_paths, (list, tuple)):
            if len(model_id_with_origin_paths) == 0:
                model_id_with_origin_paths = []
            elif len(model_id_with_origin_paths) == 1:
                model_id_with_origin_paths = model_id_with_origin_paths[0].split(",")
            else:
                expanded = []
                for item in model_id_with_origin_paths:
                    expanded.extend(str(item).split(","))
                model_id_with_origin_paths = expanded
        else:
            model_id_with_origin_paths = model_id_with_origin_paths.split(",")
        for model_id_with_origin_path in model_id_with_origin_paths:
            model_id, origin_file_pattern = model_id_with_origin_path.split(":")
            model_configs.append(ModelConfig(model_id=model_id, origin_file_pattern=origin_file_pattern))
    return model_configs


def _maybe_match_domain_embedding_shape(dit, state_dict):
    """
    If checkpoint provides domain_embedding with a different domain count,
    resize model domain_embedding before state_dict loading.
    """
    domain_key = None
    for key in ("domain_embedding", "dit.domain_embedding", "pipe.dit.domain_embedding"):
        if key in state_dict:
            domain_key = key
            break
    if domain_key is None:
        for key, value in state_dict.items():
            if key.endswith("domain_embedding") and torch.is_tensor(value):
                domain_key = key
                break
    if domain_key is None:
        return None

    value = state_dict[domain_key]
    if (not torch.is_tensor(value)) or value.ndim != 2:
        return None
    ckpt_num_domains = int(value.shape[0])
    if ckpt_num_domains <= 0:
        return None

    current_num_domains = None
    if hasattr(dit, "domain_embedding") and torch.is_tensor(getattr(dit, "domain_embedding")):
        current_num_domains = int(getattr(dit, "domain_embedding").shape[0])
    if current_num_domains == ckpt_num_domains:
        return ckpt_num_domains

    from diffsynth.pipelines.wan_video_v2v import _ensure_domain_embedding
    print(
        f"  ℹ️  Matching domain_embedding domains to checkpoint: "
        f"{current_num_domains if current_num_domains is not None else 'None'} -> {ckpt_num_domains}"
    )
    _ensure_domain_embedding(dit, num_domains=ckpt_num_domains)
    return ckpt_num_domains


def _resolve_dit_state_key(model_state_keys, key):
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
    return None


def _adapt_non_lora_params_for_dit(dit, state_dict):
    if not state_dict:
        return state_dict

    model_state = dit.state_dict()
    model_state_keys = set(model_state.keys())
    remapped = {}

    for key, value in state_dict.items():
        target_key = _resolve_dit_state_key(model_state_keys, key)
        if target_key is not None:
            remapped[target_key] = value

    if "domain_embedding" in remapped and "domain_embedding" in model_state:
        ckpt_domain = remapped["domain_embedding"]
        model_domain = model_state["domain_embedding"]
        if tuple(ckpt_domain.shape) != tuple(model_domain.shape):
            if (
                torch.is_tensor(ckpt_domain)
                and torch.is_tensor(model_domain)
                and ckpt_domain.ndim == 2
                and model_domain.ndim == 2
                and int(ckpt_domain.shape[1]) == int(model_domain.shape[1])
            ):
                merged = model_domain.detach().clone().to(dtype=ckpt_domain.dtype)
                rows_to_copy = min(int(ckpt_domain.shape[0]), int(model_domain.shape[0]))
                merged[:rows_to_copy] = ckpt_domain[:rows_to_copy].to(dtype=merged.dtype)
                remapped["domain_embedding"] = merged
                print(
                    f"  ℹ️ Partial domain_embedding load: ckpt={tuple(ckpt_domain.shape)} -> "
                    f"model={tuple(model_domain.shape)}, copied first {rows_to_copy} row(s), "
                    "kept newly-added rows initialized."
                )
            else:
                remapped.pop("domain_embedding", None)
                print(
                    f"  ⚠ Skipping incompatible domain_embedding from checkpoint: "
                    f"ckpt={tuple(ckpt_domain.shape)} vs model={tuple(model_domain.shape)}"
                )

    for key, value in list(remapped.items()):
        if "control_patch_embedding" not in key or key not in model_state:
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


def load_full_checkpoint(
    pipe,
    checkpoint_path,
    verbose=True,
    camera_injection_mode=None,
    camera_plucker_encoder_mode: str | None = None,
    require_control_patch_embedding=False,
    recammaster_compat: bool | None = None,
):
    """
    Load full finetuned checkpoint into pipeline DiT.

    Args:
        pipe: WanVideoPipeline instance
        checkpoint_path: Path to checkpoint file (.safetensors or .pth)
        verbose: If True, print detailed loading info and verification
        camera_injection_mode: Camera injection mode ('projector', 'add', 'direct_raymap_add', 'rt_projector', or None)
        require_control_patch_embedding: If True, assert that control_patch_embedding was loaded from checkpoint

    Raises:
        FileNotFoundError: If checkpoint doesn't exist
        AssertionError: If require_control_patch_embedding=True but control_patch_embedding not in checkpoint
    """
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"Loading full checkpoint: {checkpoint_path}")

    if checkpoint_path.endswith(".safetensors"):
        state_dict = load_file(checkpoint_path)
    else:
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    # Optional ReCamMaster compatibility (map cam_encoder/projector names)
    if recammaster_compat is None:
        has_recammaster_keys = any(
            re.match(r"^blocks\.\d+\.projector\.", k) or re.match(r"^blocks\.\d+\.cam_encoder\.", k)
            for k in state_dict.keys()
        )
        recammaster_compat = bool(has_recammaster_keys and camera_injection_mode in (None, "rt_projector"))
    if recammaster_compat:
        state_dict = WanVideoReCamMasterStateDictConverter(state_dict)
        print("  ✓ ReCamMaster checkpoint key mapping applied (projector/cam_encoder)")

    # Validate control_patch_embedding if required
    if require_control_patch_embedding:
        has_control_patch_embedding = any('control_patch_embedding' in key for key in state_dict.keys())
        if not has_control_patch_embedding:
            raise AssertionError(
                f"CRITICAL: control_patch_embedding NOT found in checkpoint but is required for control conditioning (e.g., XYZ/impulse)!\n"
                f"  Checkpoint: {checkpoint_path}\n"
                f"  This checkpoint was likely trained WITHOUT the required control-conditioning flags.\n"
                f"  Either:\n"
                f"    1. Use a checkpoint trained with --use_xyz_video_condition, OR\n"
                f"    2. Remove --use_xyz_video_condition from inference script"
            )
        print("  ✓ control_patch_embedding found in checkpoint (required for control conditioning)")

    dit_state_dict = _adapt_non_lora_params_for_dit(pipe.dit, state_dict)

    # Match V2V domain token count (e.g., multimodality checkpoints may use 3 domains).
    _maybe_match_domain_embedding_shape(pipe.dit, dit_state_dict)

    load_result = pipe.dit.load_state_dict(dit_state_dict, strict=False)

    model_state_size = len(pipe.dit.state_dict())
    ckpt_state_size = len(dit_state_dict)
    subset_checkpoint = ckpt_state_size < model_state_size

    missing_keys = list(load_result.missing_keys)
    if recammaster_compat:
        missing_keys = [k for k in missing_keys if k != "domain_embedding"]
    if missing_keys:
        prefix = "  ℹ️ Expected missing frozen DiT keys" if subset_checkpoint else "  ⚠ Missing DiT keys"
        print(f"{prefix}: {len(missing_keys)}")
        if subset_checkpoint:
            print(
                f"     checkpoint provides a trainable subset ({ckpt_state_size} DiT keys) "
                f"out of {model_state_size} total DiT tensors"
            )
        if verbose and not subset_checkpoint:
            for key in missing_keys[:10]:
                print(f"     - {key}")
            if len(missing_keys) > 10:
                print(f"     ... and {len(missing_keys) - 10} more")
    if load_result.unexpected_keys:
        print(f"  ⚠ Unexpected DiT keys: {len(load_result.unexpected_keys)}")
        if verbose:
            for key in load_result.unexpected_keys[:10]:
                print(f"     - {key}")
            if len(load_result.unexpected_keys) > 10:
                print(f"     ... and {len(load_result.unexpected_keys) - 10} more")
    # st()

    # Verify camera control weights were loaded correctly
    if verbose:
        print("\n  🔍 Verifying camera control weights:")

        if camera_injection_mode is None:
            print("     camera control: SKIPPED (Track4D-360 checkpoint does not use camera-control modules here)")
            if hasattr(pipe.dit, 'domain_embedding'):
                domain_emb = pipe.dit.domain_embedding
                print(f"     domain_embedding: shape={tuple(domain_emb.shape)}")
            else:
                print("     ⚠️ WARNING: domain_embedding not found!")
            print("✓ Full checkpoint loaded successfully")
            return {
                "missing_keys": len(load_result.missing_keys),
                "unexpected_keys": len(load_result.unexpected_keys),
                "camera_mode": None,
            }

        # Check control_adapter (skip for modes that don't use it)
        if camera_injection_mode in ("projector", "add"):
            if hasattr(pipe.dit, 'control_adapter') and pipe.dit.control_adapter is not None:
                conv_weight = pipe.dit.control_adapter.conv.weight
                is_zero = conv_weight.abs().max() < 1e-6
                print(f"     control_adapter.conv: shape={tuple(conv_weight.shape)}, is_zero={is_zero}")
                if is_zero:
                    print("     ⚠️ WARNING: control_adapter weights are still zero! Checkpoint may not have loaded correctly.")
            else:
                print("     ⚠️ WARNING: control_adapter not found on dit!")
        elif camera_injection_mode == "direct_raymap_add":
            effective_mode = camera_plucker_encoder_mode
            if effective_mode in (None, "auto"):
                if hasattr(pipe.dit, "control_adapter") and pipe.dit.control_adapter is not None:
                    effective_mode = "control_adapter"
                elif hasattr(pipe.dit, "_camera_patchify_conv"):
                    effective_mode = "patchify"
                else:
                    effective_mode = "unknown"

            if effective_mode == "control_adapter":
                if hasattr(pipe.dit, 'control_adapter') and pipe.dit.control_adapter is not None:
                    conv_weight = pipe.dit.control_adapter.conv.weight
                    is_zero = conv_weight.abs().max() < 1e-6
                    weight_norm = conv_weight.float().cpu().norm().item()
                    print(f"     control_adapter.conv (DIRECT_RAYMAP_ADD): shape={tuple(conv_weight.shape)}, is_zero={is_zero}")
                    print(f"       weight_norm={weight_norm:.6f}")
                    if is_zero:
                        print("     ⚠️ WARNING: control_adapter weights are still zero! Checkpoint may not have loaded correctly.")
                else:
                    print("     ⚠️ WARNING: control_adapter not found on dit (direct_raymap_add + control_adapter expects it).")
            elif effective_mode == "patchify":
                # Check camera patchify layers instead
                if hasattr(pipe.dit, '_camera_patchify_conv'):
                    patchify_weight = pipe.dit._camera_patchify_conv.weight
                    is_zero = patchify_weight.abs().max() < 1e-6
                    weight_norm = patchify_weight.float().cpu().norm().item()
                    print(f"     _camera_patchify_conv (DIRECT_RAYMAP_ADD): shape={tuple(patchify_weight.shape)}, is_zero={is_zero}")
                    print(f"       weight_norm={weight_norm:.6f}")
                    if is_zero:
                        print("     ⚠️ WARNING: _camera_patchify_conv weights are zero! Checkpoint may not have loaded correctly.")
                else:
                    print("     ⚠️ WARNING: _camera_patchify_conv not found on dit (direct_raymap_add + patchify expects it).")
            else:
                print(f"     control_adapter/_camera_patchify_conv: SKIPPED (unknown direct_raymap_add plucker mode: {effective_mode})")
        elif camera_injection_mode == "rt_projector":
            print("     control_adapter: SKIPPED (rt_projector mode uses per-layer pose encoders only)")
        else:
            print(f"     control_adapter: SKIPPED (camera_injection_mode={camera_injection_mode})")

        # Check per-layer camera control on first block (mode-aware)
        if hasattr(pipe.dit, 'blocks') and len(pipe.dit.blocks) > 0:
            block = pipe.dit.blocks[0]

            if camera_injection_mode == "direct_raymap_add":
                if hasattr(block, "cam_encoder"):
                    encoder_weight = block.cam_encoder.weight
                    is_zero = encoder_weight.abs().max() < 1e-6
                    weight_norm = encoder_weight.float().cpu().norm().item()
                    print(f"     blocks.0.cam_encoder (DIRECT_RAYMAP_ADD): shape={tuple(encoder_weight.shape)}, is_zero={is_zero}")
                    print(f"       weight_norm={weight_norm:.6f}")
                    if is_zero:
                        print("     ⚠️ WARNING: cam_encoder is still zero! Checkpoint may not have loaded correctly.")
                else:
                    print("     ⚠️ WARNING: blocks.0.cam_encoder not found (direct_raymap_add expects per-layer encoders).")
            elif camera_injection_mode == "add":
                if hasattr(block, "cam_add_projector"):
                    add_proj_weight = block.cam_add_projector.weight
                    is_zero = add_proj_weight.abs().max() < 1e-6
                    weight_norm = add_proj_weight.float().cpu().norm().item()
                    print(f"     blocks.0.cam_add_projector (ADD): shape={tuple(add_proj_weight.shape)}, is_zero={is_zero}")
                    print(f"       weight_norm={weight_norm:.6f}")
                    if is_zero:
                        print("     ⚠️ WARNING: cam_add_projector is still zero! Checkpoint may not have loaded correctly.")
                else:
                    print("     ⚠️ WARNING: blocks.0.cam_add_projector not found (add mode expects per-layer add projectors).")
            elif camera_injection_mode == "rt_projector":
                if hasattr(block, "camera_projector"):
                    proj_weight = block.camera_projector.weight
                    is_identity = torch.allclose(
                        proj_weight.float().cpu(),
                        torch.eye(proj_weight.shape[0]),
                        atol=1e-4
                    )
                    print(f"     blocks.0.camera_projector (RT_PROJECTOR): shape={tuple(proj_weight.shape)}, is_identity={is_identity}")
                else:
                    print("     ⚠️ WARNING: blocks.0.camera_projector not found (rt_projector expects projector).")

                if hasattr(block, "camera_pose_encoder"):
                    w = block.camera_pose_encoder.weight
                    is_zero = w.abs().max() < 1e-6
                    weight_norm = w.float().cpu().norm().item()
                    print(f"     blocks.0.camera_pose_encoder (RT_PROJECTOR): shape={tuple(w.shape)}, is_zero={is_zero}")
                    print(f"       weight_norm={weight_norm:.6f}")
                    if is_zero:
                        print("     ⚠️ WARNING: camera_pose_encoder is still zero! Checkpoint may not have loaded correctly.")
                else:
                    print("     ⚠️ WARNING: blocks.0.camera_pose_encoder not found (rt_projector expects per-layer pose encoders).")
            else:
                if hasattr(block, "camera_projector"):
                    proj_weight = block.camera_projector.weight
                    is_identity = torch.allclose(
                        proj_weight.float().cpu(),
                        torch.eye(proj_weight.shape[0]),
                        atol=1e-4
                    )
                    diag_mean = proj_weight.float().cpu().diag().mean().item()
                    off_diag_mean = (proj_weight.float().cpu() - torch.diag(proj_weight.float().cpu().diag())).abs().mean().item()
                    print(f"     blocks.0.camera_projector (PROJECTOR): shape={tuple(proj_weight.shape)}, is_identity={is_identity}")
                    print(f"       diagonal_mean={diag_mean:.6f}, off_diagonal_mean_abs={off_diag_mean:.6f}")
                    if is_identity:
                        print("     ⚠️ WARNING: camera_projector is still identity! Checkpoint may not have loaded correctly.")
                elif hasattr(block, "cam_add_projector"):
                    add_proj_weight = block.cam_add_projector.weight
                    is_zero = add_proj_weight.abs().max() < 1e-6
                    weight_norm = add_proj_weight.float().cpu().norm().item()
                    print(f"     blocks.0.cam_add_projector: shape={tuple(add_proj_weight.shape)}, is_zero={is_zero}")
                    print(f"       weight_norm={weight_norm:.6f}")
                elif hasattr(block, "cam_encoder"):
                    encoder_weight = block.cam_encoder.weight
                    is_zero = encoder_weight.abs().max() < 1e-6
                    weight_norm = encoder_weight.float().cpu().norm().item()
                    print(f"     blocks.0.cam_encoder: shape={tuple(encoder_weight.shape)}, is_zero={is_zero}")
                    print(f"       weight_norm={weight_norm:.6f}")
                else:
                    print("     ⚠️ WARNING: No per-layer camera modules found on blocks[0].")

        # Check domain_embedding (skip for rt_projector / ReCamMaster)
        if camera_injection_mode != "rt_projector":
            if hasattr(pipe.dit, 'domain_embedding'):
                domain_emb = pipe.dit.domain_embedding
                print(f"     domain_embedding: shape={tuple(domain_emb.shape)}")
            else:
                print("     ⚠️ WARNING: domain_embedding not found!")

    # Determine which camera control mode was loaded (if any)
    detected_camera_mode = None
    if hasattr(pipe.dit, 'blocks') and len(pipe.dit.blocks) > 0:
        block = pipe.dit.blocks[0]
        if hasattr(block, 'cam_encoder'):
            detected_camera_mode = "direct_raymap_add"
        elif hasattr(block, 'cam_add_projector'):
            detected_camera_mode = "add"
        elif hasattr(block, 'camera_projector'):
            detected_camera_mode = "projector"

    print("✓ Full checkpoint loaded successfully")

    # Return info about what was loaded
    return {
        "missing_keys": len(load_result.missing_keys),
        "unexpected_keys": len(load_result.unexpected_keys),
        "camera_mode": detected_camera_mode,
    }


def _load_vae_params_from_trainable_checkpoint(pipe, state_dict):
    """Load VAE-side trainable params saved in a v1.5 LoRA checkpoint."""
    vae_state = {}
    for key, value in state_dict.items():
        if key.startswith("pipe.vae."):
            vae_state[key[len("pipe.vae."):]] = value
        elif key.startswith("vae."):
            vae_state[key[len("vae."):]] = value
    if not vae_state:
        return

    vae = getattr(pipe, "vae", None)
    if vae is None:
        raise ValueError("Checkpoint contains VAE params but the inference pipeline has no VAE.")

    if maybe_install_wan_track_decoder_head_from_state_dict(vae, vae_state):
        print("  ✓ Installed Wan track decoder head to match checkpoint VAE keys")

    ref_param = next(vae.parameters(), None)
    if ref_param is not None:
        vae_state = {
            key: value.to(device=ref_param.device, dtype=ref_param.dtype)
            for key, value in vae_state.items()
        }
    load_result = vae.load_state_dict(vae_state, strict=False)
    loaded = sorted(set(vae_state.keys()) - set(load_result.unexpected_keys))
    print(f"  ✓ Loaded {len(loaded)} VAE-side trainable parameters from checkpoint")
    if load_result.unexpected_keys:
        print(f"  ⚠ Unexpected VAE keys: {len(load_result.unexpected_keys)}")


def load_lora_checkpoint(pipe, lora_checkpoint_path, lora_rank=32, lora_alpha=1.0, require_control_patch_embedding=False):
    """
    Load LoRA checkpoint into pipeline DiT.

    This function tries two methods:
    1. pipe.load_lora() - native DiffSynth method
    2. PEFT injection - fallback method with key mapping

    Args:
        pipe: WanVideoPipeline instance
        lora_checkpoint_path: Path to LoRA checkpoint (.safetensors or .pth)
        lora_rank: LoRA rank (must match training config). Default: 32
        lora_alpha: LoRA alpha scaling factor. Default: 1.0
        require_control_patch_embedding: If True, assert that control_patch_embedding was loaded from checkpoint

    Raises:
        FileNotFoundError: If checkpoint doesn't exist
        AssertionError: If require_control_patch_embedding=True but control_patch_embedding not in checkpoint
    """
    if not os.path.exists(lora_checkpoint_path):
        raise FileNotFoundError(f"LoRA checkpoint not found: {lora_checkpoint_path}")

    print(f"Loading LoRA checkpoint: {lora_checkpoint_path}")
    print(f"  LoRA config: rank={lora_rank}, alpha={lora_alpha}")

    # Load LoRA state dict
    if lora_checkpoint_path.endswith('.safetensors'):
        lora_state_dict = load_file(lora_checkpoint_path)
        print("  ✓ Loaded as safetensors format")
    else:
        lora_state_dict = torch.load(lora_checkpoint_path, map_location="cpu", weights_only=True)
        print("  ✓ Loaded as PyTorch format")

    # Validate control_patch_embedding if required
    if require_control_patch_embedding:
        has_control_patch_embedding = any('control_patch_embedding' in key for key in lora_state_dict.keys())
        if not has_control_patch_embedding:
            raise AssertionError(
                f"CRITICAL: control_patch_embedding NOT found in checkpoint but is required for control conditioning (e.g., XYZ/impulse)!\n"
                f"  Checkpoint: {lora_checkpoint_path}\n"
                f"  This checkpoint was likely trained WITHOUT the required control-conditioning flags.\n"
                f"  Either:\n"
                f"    1. Use a checkpoint trained with --use_xyz_video_condition, OR\n"
                f"    2. Remove --use_xyz_video_condition from inference script"
            )
        print("  ✓ control_patch_embedding found in checkpoint (required for control conditioning)")

    # Match V2V domain token count before loading (handles multimodality checkpoints with 3 domains).
    _maybe_match_domain_embedding_shape(pipe.dit, lora_state_dict)
    _load_vae_params_from_trainable_checkpoint(pipe, lora_state_dict)
    dit_lora_state_dict = {
        key: value
        for key, value in lora_state_dict.items()
        if not (key.startswith("pipe.vae.") or key.startswith("vae."))
    }

    # Method 1: Try pipe.load_lora() (native DiffSynth method)
    try:
        pipe.load_lora(pipe.dit, state_dict=dit_lora_state_dict, alpha=lora_alpha)
        print("✓ LoRA checkpoint loaded successfully via pipe.load_lora()")

        # Verify control_patch_embedding was actually loaded if required
        if require_control_patch_embedding:
            if hasattr(pipe.dit, 'control_patch_embedding') and pipe.dit.control_patch_embedding is not None:
                print("  ✓ control_patch_embedding verified in model after loading")
            else:
                print("  ⚠ WARNING: control_patch_embedding not found in model after loading!")
        return
    except Exception as e:
        print(f"  ⚠ pipe.load_lora() failed: {e}")
        print("  Attempting alternative PEFT injection...")

    # Method 2: PEFT injection fallback
    from peft import LoraConfig, inject_adapter_in_model

    # Add LoRA adapters to DiT
    target_modules = ["q", "k", "v", "o", "ffn.0", "ffn.2"]  # Match training config
    lora_config = LoraConfig(r=lora_rank, lora_alpha=lora_rank, target_modules=target_modules)
    pipe.dit = inject_adapter_in_model(lora_config, pipe.dit)
    print(f"  ✓ Injected LoRA adapters: {target_modules}")

    # Map state dict keys if needed (lora_A.weight -> lora_A.default.weight)
    mapped_state = {}
    for key, value in dit_lora_state_dict.items():
        if "lora_A.weight" in key or "lora_B.weight" in key:
            new_key = (
                key.replace("lora_A.weight", "lora_A.default.weight")
                .replace("lora_B.weight", "lora_B.default.weight")
            )
            mapped_state[new_key] = value
        else:
            mapped_state[key] = value

    # Load mapped state dict
    load_result = pipe.dit.load_state_dict(mapped_state, strict=False)

    # Report what was loaded
    loaded_non_lora = [k for k in mapped_state.keys() if 'lora_A' not in k and 'lora_B' not in k and k not in load_result.missing_keys]
    if loaded_non_lora:
        print(f"  ✓ Loaded {len(loaded_non_lora)} non-LoRA parameters:")
        for key in loaded_non_lora:
            print(f"    - {key}")

    if load_result.missing_keys:
        print(f"  ⚠ Missing keys: {len(load_result.missing_keys)}")
        # print(f"  ⚠ Missing keys: {load_result.missing_keys}")
        # st()
    if load_result.unexpected_keys:
        print(f"  ⚠ Unexpected keys: {len(load_result.unexpected_keys)}")

    print("✓ LoRA checkpoint loaded successfully via PEFT injection")

    # Verify control_patch_embedding was actually loaded if required
    if require_control_patch_embedding:
        if hasattr(pipe.dit, 'control_patch_embedding') and pipe.dit.control_patch_embedding is not None:
            print("  ✓ control_patch_embedding verified in model after loading")
        else:
            print("  ⚠ WARNING: control_patch_embedding not found in model after loading!")


# ============================================================================
# Visualization Utilities for VAE Round-Trip Verification
# ============================================================================

def _write_mp4(frames, save_path: str, fps: int = 8, quality: int = 5) -> None:
    """
    Write video frames to MP4 file.

    Args:
        frames: List of PIL Images or numpy arrays
        save_path: Output path for MP4 file
        fps: Frames per second (default: 8)
        quality: Video quality 1-10, where 1=smallest file, 10=largest (default: 5)
    """
    writer = imageio.get_writer(save_path, fps=int(fps), quality=int(quality))
    try:
        for frame in frames:
            writer.append_data(np.asarray(frame))
    finally:
        writer.close()


def depth_to_colormap_frames(depth_tensor, valid_mask=None, colormap='viridis'):
    """
    Convert depth tensor to colormap visualization frames.

    Args:
        depth_tensor: (T, H, W) depth in metric units (after denormalization)
        valid_mask: (T, H, W) boolean mask for valid pixels (optional)
        colormap: Matplotlib colormap name (default: 'viridis')

    Returns:
        List of PIL Images with depth visualized as colormap
    """
    import matplotlib.cm as cm
    cmap = cm.get_cmap(colormap)

    # Compute global min/max from valid pixels only
    if valid_mask is not None:
        valid_depths = depth_tensor[valid_mask]
        if len(valid_depths) > 0:
            depth_min = float(valid_depths.min())
            depth_max = float(valid_depths.max())
        else:
            depth_min, depth_max = 0.0, 1.0
    else:
        depth_min = float(depth_tensor.min())
        depth_max = float(depth_tensor.max())

    frames = []
    for t in range(depth_tensor.shape[0]):
        depth_frame = depth_tensor[t]  # (H, W)
        # Normalize to [0, 1] for colormap
        depth_norm = (depth_frame - depth_min) / (depth_max - depth_min + 1e-8)
        depth_norm = torch.clamp(depth_norm, 0, 1)

        # Apply colormap
        depth_norm_np = depth_norm.cpu().numpy()
        colored = cmap(depth_norm_np)[:, :, :3]  # (H, W, 3) - RGB only, no alpha
        colored_uint8 = (colored * 255).astype(np.uint8)

        # Mark invalid pixels as black if valid_mask is provided
        if valid_mask is not None:
            invalid_pixels = (~valid_mask[t]).cpu().numpy()
            colored_uint8[invalid_pixels] = 0

        frames.append(Image.fromarray(colored_uint8))

    return frames


def error_to_heatmap_frames(error_tensor, valid_mask=None, vmax_percentile=95):
    """
    Convert error tensor to heatmap visualization frames.

    Args:
        error_tensor: (T, H, W) error values
        valid_mask: (T, H, W) boolean mask for valid pixels (optional)
        vmax_percentile: Percentile for color scale max (default: 95)

    Returns:
        List of PIL Images with error visualized as heatmap
    """
    import matplotlib.cm as cm
    cmap = cm.get_cmap('hot')

    # Normalize inputs to numpy for consistent indexing/colormap application.
    if isinstance(error_tensor, torch.Tensor):
        error_tensor = error_tensor.detach().float().cpu().numpy()
    else:
        error_tensor = np.asarray(error_tensor, dtype=np.float32)

    if valid_mask is not None:
        if isinstance(valid_mask, torch.Tensor):
            valid_mask = valid_mask.detach().cpu().numpy().astype(bool)
        else:
            valid_mask = np.asarray(valid_mask).astype(bool)

    # Determine color scale from valid pixels only
    if valid_mask is not None:
        valid_errors = error_tensor[valid_mask]
        if len(valid_errors) > 0:
            vmax = np.percentile(valid_errors, vmax_percentile)
        else:
            vmax = 1.0
    else:
        vmax = np.percentile(error_tensor, vmax_percentile)
    vmin = 0

    frames = []
    for t in range(error_tensor.shape[0]):
        error_frame = error_tensor[t]  # (H, W)
        # Normalize to [0, 1]
        error_norm = (error_frame - vmin) / (vmax - vmin + 1e-8)
        error_norm = np.clip(error_norm, 0, 1)
        # Apply colormap
        colored = cmap(error_norm)[:, :, :3]  # (H, W, 3) - RGB only
        colored_uint8 = (colored * 255).astype(np.uint8)

        # Mark invalid pixels as black if valid_mask is provided
        if valid_mask is not None:
            invalid_pixels = ~valid_mask[t]
            colored_uint8[invalid_pixels] = 0

        frames.append(Image.fromarray(colored_uint8))

    return frames


def disparity_to_colormap_frames(disparity_tensor, valid_mask=None, colormap='plasma'):
    """
    Convert normalized disparity tensor to colormap visualization frames.

    Args:
        disparity_tensor: (T, H, W) disparity in [-1, 1] normalized space
        valid_mask: (T, H, W) boolean mask for valid pixels (optional)
        colormap: Matplotlib colormap name (default: 'plasma')

    Returns:
        List of PIL Images with disparity visualized as colormap
    """
    import matplotlib.cm as cm
    cmap = cm.get_cmap(colormap)

    frames = []
    for t in range(disparity_tensor.shape[0]):
        disp_frame = disparity_tensor[t]  # (H, W) in [-1, 1]
        # Normalize to [0, 1] for colormap
        disp_norm = (disp_frame + 1.0) / 2.0
        disp_norm = np.clip(disp_norm, 0, 1)

        # Apply colormap
        colored = cmap(disp_norm)[:, :, :3]  # (H, W, 3) - RGB only, no alpha
        colored_uint8 = (colored * 255).astype(np.uint8)

        # Mark invalid pixels as black if valid_mask is provided
        if valid_mask is not None:
            invalid_pixels = (~valid_mask[t]).cpu().numpy()
            colored_uint8[invalid_pixels] = 0

        frames.append(Image.fromarray(colored_uint8))

    return frames


def tensor_to_rgb_frames(tensor):
    """
    Convert RGB tensor to PIL frames.

    Args:
        tensor: (3, T, H, W) RGB tensor in [-1, 1]

    Returns:
        List of PIL Images
    """
    # Normalize to [0, 1]
    tensor_01 = (tensor + 1.0) / 2.0
    tensor_01 = np.clip(tensor_01, 0, 1)

    # Convert to (T, H, W, 3)
    frames_np = tensor_01.transpose(1, 2, 3, 0)  # (T, H, W, 3)

    frames = []
    for t in range(frames_np.shape[0]):
        frame_uint8 = (frames_np[t] * 255).astype(np.uint8)
        frames.append(Image.fromarray(frame_uint8))

    return frames


def compute_error_stats(original, reconstructed, valid_mask=None):
    """
    Compute error statistics between original and reconstructed data.

    Args:
        original: Original data array (any shape)
        reconstructed: Reconstructed data array (same shape as original)
        valid_mask: Boolean mask for valid pixels (optional, same shape as data)

    Returns:
        Dictionary with error statistics:
        - mae: Mean absolute error
        - mae_std: Standard deviation of absolute error
        - max_abs_error: Maximum absolute error
        - median_abs_error: Median absolute error
        - mean_rel_error_%: Mean relative error in percentage
        - median_rel_error_%: Median relative error in percentage
        - max_rel_error_%: Maximum relative error in percentage (if valid_mask provided)
    """
    if valid_mask is not None:
        if not valid_mask.any():
            return {key: 0.0 for key in ['mae', 'mae_std', 'max_abs_error', 'median_abs_error',
                                          'mean_rel_error_%', 'median_rel_error_%', 'max_rel_error_%']}
        abs_error = np.abs(original[valid_mask] - reconstructed[valid_mask])
        orig_abs = np.abs(original[valid_mask])
    else:
        abs_error = np.abs(original - reconstructed)
        orig_abs = np.abs(original)

    stats = {
        'mae': float(abs_error.mean()),
        'mae_std': float(abs_error.std()),
        'max_abs_error': float(abs_error.max()),
        'median_abs_error': float(np.median(abs_error)),
    }

    # Compute relative error (avoid division by near-zero)
    valid_for_rel = orig_abs > 0.1
    if valid_for_rel.sum() > 0:
        rel_error = abs_error[valid_for_rel] / orig_abs[valid_for_rel] * 100
        stats['mean_rel_error_%'] = float(rel_error.mean())
        stats['median_rel_error_%'] = float(np.median(rel_error))
        stats['max_rel_error_%'] = float(rel_error.max())
    else:
        stats['mean_rel_error_%'] = 0.0
        stats['median_rel_error_%'] = 0.0
        stats['max_rel_error_%'] = 0.0

    return stats


def denormalize_depth_for_display(depth_tensor, depth_min=0.5, depth_max=5.0):
    """
    Convert normalized depth [-1, 1] back to original range [depth_min, depth_max].

    Args:
        depth_tensor: Normalized depth in [-1, 1]
        depth_min: Original minimum depth value (default: 0.5)
        depth_max: Original maximum depth value (default: 5.0)

    Returns:
        Depth in original range
    """
    # Inverse of: (depth - depth_min) / (depth_max - depth_min) * 2 - 1
    depth_01 = (depth_tensor + 1.0) / 2.0  # [-1, 1] → [0, 1]
    depth_original = depth_01 * (depth_max - depth_min) + depth_min  # [0, 1] → [depth_min, depth_max]
    return depth_original


def save_comparison_figure(
    original_depth,
    reconstructed_depth,
    normalized_input,
    reconstructed_normalized,
    sample_idx,
    output_dir,
    frame_indices=None,
    depth_min=0.5,
    depth_max=5.0,
    title_prefix="",
):
    """
    Save a comparison figure showing depth/disparity VAE round-trip quality.

    Creates a grid visualization with 5 rows:
    - Row 1: Original depth (denormalized to [depth_min, depth_max])
    - Row 2: Reconstructed depth (denormalized)
    - Row 3: Absolute error (metric depth)
    - Row 4: Normalized input (what VAE sees)
    - Row 5: Reconstructed normalized (VAE output before denormalization)

    Args:
        original_depth: (T, H, W) original depth in normalized [-1, 1] range
        reconstructed_depth: (T, H, W) reconstructed depth in normalized [-1, 1] range
        normalized_input: (T, H, W) normalized input to VAE (should equal original_depth)
        reconstructed_normalized: (T, H, W) VAE output before denormalization
        sample_idx: Sample index for filename
        output_dir: Output directory
        frame_indices: List of frame indices to visualize (default: [0, T//2, T-1])
        depth_min: Minimum depth for denormalization (default: 0.5)
        depth_max: Maximum depth for denormalization (default: 5.0)
        title_prefix: Prefix for figure title (e.g., "Log Depth", "Disparity")
    """
    os.makedirs(output_dir, exist_ok=True)

    T = original_depth.shape[0]
    if frame_indices is None:
        frame_indices = [0, T // 2, T - 1]

    num_frames = len(frame_indices)
    # 5 rows: orig_depth, recon_depth, error_depth (metric), norm_in, norm_out
    fig, axes = plt.subplots(5, num_frames, figsize=(num_frames * 5, 20))

    if num_frames == 1:
        axes = axes[:, np.newaxis]

    # Denormalize to metric depth [depth_min, depth_max] for display
    orig_depth_metric = denormalize_depth_for_display(original_depth, depth_min, depth_max)
    recon_depth_metric = denormalize_depth_for_display(reconstructed_depth, depth_min, depth_max)

    for col_idx, frame_idx in enumerate(frame_indices):
        # Original depth (metric)
        ax = axes[0, col_idx]
        orig_d = orig_depth_metric[frame_idx].copy()  # (H, W)
        im = ax.imshow(orig_d, cmap='viridis', vmin=depth_min, vmax=depth_max)
        ax.set_title(f'Original Depth (frame {frame_idx})')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046)

        # Reconstructed depth (metric)
        ax = axes[1, col_idx]
        recon_d = recon_depth_metric[frame_idx].copy()
        im = ax.imshow(recon_d, cmap='viridis', vmin=depth_min, vmax=depth_max)
        ax.set_title(f'Reconstructed Depth (frame {frame_idx})')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046)

        # Absolute error (metric depth)
        ax = axes[2, col_idx]
        abs_error = np.abs(orig_d - recon_d)
        vmax_err = np.percentile(abs_error, 95)
        im = ax.imshow(abs_error, cmap='hot', vmin=0, vmax=vmax_err)
        ax.set_title(f'Absolute Error (frame {frame_idx})')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046)

        # Normalized input
        ax = axes[3, col_idx]
        norm_in = normalized_input[frame_idx].copy()
        im = ax.imshow(norm_in, cmap='viridis', vmin=-1, vmax=1)
        ax.set_title(f'Normalized Input (frame {frame_idx})')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046)

        # Reconstructed normalized
        ax = axes[4, col_idx]
        norm_out = reconstructed_normalized[frame_idx].copy()
        im = ax.imshow(norm_out, cmap='viridis', vmin=-1, vmax=1)
        ax.set_title(f'Reconstructed Normalized (frame {frame_idx})')
        ax.axis('off')
        plt.colorbar(im, ax=ax, fraction=0.046)

    if title_prefix:
        fig.suptitle(f'{title_prefix} VAE Round-Trip Comparison', fontsize=16, y=0.995)

    plt.tight_layout()
    save_path = os.path.join(output_dir, f"sample_{sample_idx:04d}_comparison.png")
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    return save_path
