import hashlib, os, sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

# Select exactly one optional FlashAttention provider before importing Torch,
# Accelerate, DiffSynth, Transformers, or xFormers.
from scripts.train.attention_provider import configure_attention_provider

configure_attention_provider()

import torch, argparse, accelerate, warnings, re, inspect
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")
from PIL import Image
from diffsynth.core import UnifiedDataset
from diffsynth.utils.state_dict_converters.wan_video_recammaster import (
    WanVideoReCamMasterStateDictConverter,
)
from diffsynth.core.data.operators import LoadVideo, LoadAudio, ImageCropAndResize, ToAbsolutePath
from diffsynth.diffusion import *
from diffsynth.diffusion.runner import normalize_optional_profiler_dir
from diffsynth.diffusion.track_pixel_tokens import AttentionTrackDetokenizer
from diffsynth.diffusion.v2v_target_latents import ensure_v2v_target_latent_token


def _track_jit_loss_fn(pipe, **inputs):
    # Lazy import keeps the new TrackJiT path out of the default import graph (backward-compatible).
    from diffsynth.diffusion.track_jit_loss import FlowMatchTrackJiTLoss
    return FlowMatchTrackJiTLoss(pipe, **inputs)
from diffsynth.models.wan_video_vae import (
    install_wan_track_decoder_head,
    maybe_install_wan_track_decoder_head_from_state_dict,
)
from safetensors import safe_open
from safetensors.torch import load_file
from typing import Optional
from diffsynth.pipelines.wan_video_v2v import WanVideoPipeline, ModelConfig
from pdb import set_trace as st

os.environ["TOKENIZERS_PARALLELISM"] = "false"

def _load_checkpoint_into_pipe(
    pipe: WanVideoPipeline,
    checkpoint_path: Optional[str],
    camera_injection_mode: Optional[str] = None,
) -> None:
    if not checkpoint_path:
        return
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    if checkpoint_path.endswith(".safetensors"):
        state_dict = load_file(checkpoint_path)
    else:
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    print("✓ Checkpoint loaded: ", checkpoint_path)

    # Optional ReCamMaster compatibility (map cam_encoder/projector names)
    if camera_injection_mode == "rt_projector":
        has_recammaster_keys = any(
            re.match(r"^blocks\.\d+\.projector\.", k) or re.match(r"^blocks\.\d+\.cam_encoder\.", k)
            for k in state_dict.keys()
        )
        if has_recammaster_keys:
            state_dict = WanVideoReCamMasterStateDictConverter(state_dict)
            print("  ✓ ReCamMaster checkpoint key mapping applied (projector/cam_encoder)")

    load_result = pipe.dit.load_state_dict(state_dict, strict=False)
    if load_result.missing_keys:
        print(f"  ⚠ Missing keys: {len(load_result.missing_keys)}")
    if load_result.unexpected_keys:
        print(f"  ⚠ Unexpected keys: {len(load_result.unexpected_keys)}")


def _split_csv_items(csv_text: Optional[str]) -> list[str]:
    if not csv_text:
        return []
    return [x.strip() for x in str(csv_text).split(",") if x and x.strip()]


def _load_precomputed_prompt_context(path, *, prompt: str, model_id: str) -> torch.Tensor:
    prompt_sha256 = hashlib.sha256(str(prompt).encode("utf-8")).hexdigest()
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        if set(handle.keys()) != {"context"}:
            raise ValueError(f"{path}: expected only context, got {list(handle.keys())}")
        metadata = handle.metadata() or {}
        expected = (
            ("format_version", "track4d_wan_prompt_context_v1"),
            ("prompt_sha256", prompt_sha256),
            ("model_id", str(model_id)),
        )
        if any(metadata.get(name) != value for name, value in expected):
            raise ValueError(f"{path}: prompt-context metadata does not match this run")
        context = handle.get_tensor("context")
    if context.dtype != torch.bfloat16 or context.ndim != 3 or context.shape[0] != 1:
        raise ValueError(f"{path}: expected BF16 context shaped (1,L,C), got {context.dtype} {tuple(context.shape)}")
    return context.contiguous()


def _join_csv_items(items: list[str]) -> Optional[str]:
    if not items:
        return None
    return ",".join(items)


def _infer_validation_dataset_name(dataset_entry: str, index: int) -> str:
    text = str(dataset_entry)
    match = re.search(r"@\s*([A-Za-z0-9_]+)\s*\(", text)
    if match:
        name = match.group(1)
    else:
        match = re.search(r"([A-Za-z0-9_]+)\s*\(", text)
        name = match.group(1) if match else f"val{index}"
    replacements = {
        "PointOdyssey_SparseTrack": "pointodyssey",
        "SynthVerse_SparseTrack": "synthverse",
        "Waymo_SparseTrack": "waymo",
        "KubricMultiCameraProcessed_RandomWindow": "kubric_eval",
        "KubricMultiCameraProcessed_81Frames": "kubric81",
        "DL3DV_Multi_WithStaticTrack": "dl3dv",
        "ScanNet_Multi_WithStaticTrack": "scannet",
        "MVS_Synth_Multi_WithStaticTrack": "mvs_synth",
    }
    name = replacements.get(name, name)
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name)).strip("_") or f"val{index}"


def _append_unique_csv(base_csv: Optional[str], additions: list[str]) -> Optional[str]:
    merged = []
    seen = set()
    for item in _split_csv_items(base_csv) + [x.strip() for x in additions if x and x.strip()]:
        if item in seen:
            continue
        seen.add(item)
        merged.append(item)
    return _join_csv_items(merged)


def _remove_csv_items(base_csv: Optional[str], removals: set[str]) -> Optional[str]:
    return _join_csv_items([item for item in _split_csv_items(base_csv) if item not in removals])


def _augment_camera_trainable_models(args):
    """
    Ensure camera-related non-LoRA modules are trainable when camera trajectory conditioning is enabled.

    This keeps camera parameters independently controllable from LoRA and guarantees they are saved in checkpoints
    (export_trainable_state_dict saves trainable params).
    """
    if not bool(getattr(args, "use_camera_motion_condition", False)):
        return

    additions = []

    # For V2V tracking / multimodality tracking we always need domain and control patch params trainable
    # to preserve compatibility of learned control/domain embeddings with LoRA checkpoints.
    if str(getattr(args, "task", "")) == "sft:v2v":
        additions.append("dit.domain_embedding")
        xyz_cond_mode = str(getattr(args, "xyz_video_condition_mode", "xyz"))
        xyz_produces_latents = bool(getattr(args, "use_xyz_video_condition", False)) and xyz_cond_mode != "none"
        if xyz_produces_latents or bool(getattr(args, "use_query_frame_impulse_condition", False)):
            additions.append("dit.control_patch_embedding")

    inj_mode = str(getattr(args, "camera_injection_mode", "projector"))
    plucker_mode = str(getattr(args, "camera_plucker_encoder_mode", "patchify"))

    # rt_projector uses pose features and does not use Plucker encoders/control_adapter.
    if inj_mode != "rt_projector":
        if plucker_mode == "control_adapter":
            additions.append("dit.control_adapter")
        elif plucker_mode == "patchify":
            # Patchify conv is required for both standard patchify and direct_raymap_add patchify.
            additions.append("dit._camera_patchify_conv")
            # Global plucker patchify encoder is required in non-direct modes.
            if inj_mode != "direct_raymap_add":
                additions.append("dit._camera_plucker_patchify_encoder")
        else:
            raise ValueError(
                f"Unsupported camera_plucker_encoder_mode={plucker_mode!r} for training. "
                f"Expected one of: 'control_adapter', 'patchify'."
            )

    if bool(getattr(args, "use_perlayer_camera_control", False)):
        if inj_mode == "add":
            additions.append("dit.blocks.*.cam_add_projector")
        elif inj_mode == "direct_raymap_add":
            additions.extend(["dit.blocks.*.cam_encoder", "dit.blocks.*.camera_projector"])
        elif inj_mode == "rt_projector":
            additions.extend(["dit.blocks.*.camera_projector", "dit.blocks.*.camera_pose_encoder"])
        else:  # projector
            additions.append("dit.blocks.*.camera_projector")

    if bool(getattr(args, "use_pre_dit_camera_injection", False)):
        additions.append("dit.pre_dit_cam_encoder")
    if bool(getattr(args, "use_noise_camera_injection", False)):
        additions.append("dit.noise_cam_encoder")

    before = args.trainable_models
    args.trainable_models = _append_unique_csv(args.trainable_models, additions)
    if args.trainable_models != before:
        print("[CameraTrainables] Auto-augmented --trainable_models for camera conditioning:")
        print(f"  before: {before}")
        print(f"  after:  {args.trainable_models}")


def _augment_vae_trainable_models(args):
    """Enable the smallest VAE adaptation surface for continuous XYZ/residual decoding."""
    if bool(getattr(args, "use_wan_track_decoder_head", False)):
        before = args.trainable_models
        args.trainable_models = _append_unique_csv(args.trainable_models, ["vae.model.decoder.head"])
        if args.trainable_models != before:
            print("[VAETrainables] Auto-augmented --trainable_models for Wan track decoder head:")
            print(f"  before: {before}")
            print(f"  after:  {args.trainable_models}")
        return

    if not args.train_vae_decoder_final_layer:
        return

    before = args.trainable_models
    args.trainable_models = _append_unique_csv(args.trainable_models, ["vae.model.decoder.head.2"])
    if args.trainable_models != before:
        print("[VAETrainables] Auto-augmented --trainable_models for VAE decoder-final-layer tuning:")
        print(f"  before: {before}")
        print(f"  after:  {args.trainable_models}")


def _augment_v2v_target_latent_trainable_models(args):
    mode = str(getattr(args, "v2v_target_latent_init_mode", "gaussian") or "gaussian").strip().lower()
    if mode not in {"learned", "learned_token"}:
        return
    before = args.trainable_models
    args.trainable_models = _append_unique_csv(args.trainable_models, ["dit.v2v_target_latent_token"])
    if args.trainable_models != before:
        print("[V2VTargetLatent] Auto-augmented --trainable_models for learned target latent:")
        print(f"  before: {before}")
        print(f"  after:  {args.trainable_models}")


def _augment_v2v_multimodal_patch_trainable_models(args):
    if str(getattr(args, "v2v_concat_mode", "") or "").strip().lower() != "channel":
        return
    source = str(getattr(args, "v2v_channel_condition_source", "rgb") or "rgb").strip().lower()
    if source not in {"rgb_xyz_cat", "rgb|xyz", "rgb_xyz_concat"}:
        return
    before = args.trainable_models
    args.trainable_models = _append_unique_csv(args.trainable_models, ["dit._multimodal_patch_embeddings.3"])
    if args.trainable_models != before:
        print("[V2VMultiModalPatch] Auto-augmented --trainable_models for RGB|Pj|target channel concat:")
        print(f"  before: {before}")
        print(f"  after:  {args.trainable_models}")


def _augment_track_pixel_detokenizer_trainable_models(args):
    decoder_type = str(getattr(args, "explicit_motion_loss_decoder_type", "vae") or "vae").strip().lower()
    if decoder_type != "track_pixel_attention":
        return
    before = args.trainable_models
    args.trainable_models = _append_unique_csv(args.trainable_models, ["dit.track_pixel_detokenizer"])
    if args.trainable_models != before:
        print("[TrackPixelDetokenizer] Auto-augmented --trainable_models for pixel-space attention detokenizer:")
        print(f"  before: {before}")
        print(f"  after:  {args.trainable_models}")


def _augment_track_pixel_token_diffusion_trainable_models(args):
    required = (
        "track_pixel_token_diffusion",
        "track_pixel_token_temporal_compression",
        "track_decoder_num_layers",
        "track_decoder_type",
        "track_dual_stream_mode",
        "lora_target_modules",
    )
    missing = [name for name in required if not hasattr(args, name)]
    if missing:
        raise AttributeError(
            "Missing required argparse contract fields for pixel-token diffusion: "
            f"{missing}. These must be provided by the Hydra/OmegaConf -> argparse config contract."
        )
    if not bool(args.track_pixel_token_diffusion):
        return
    before = args.trainable_models
    before_lora_targets = str(args.lora_target_modules)
    is_mmdit = str(args.track_dual_stream_mode).lower() == "mmdit"
    is_latent = bool(getattr(args, "track_latent_diffusion", False))
    if is_mmdit:
        args.trainable_models = _remove_csv_items(args.trainable_models, {"dit.domain_embedding"})
    # A: the new pixel-token stream (track_patch_embedding / track_head) must
    # train because the projection and head are randomly initialized. The shared
    # dual-stream path also trains domain_embedding; MMDiT does not use it.
    # The trainable resolver matches REAL module names via endswith(), so these
    # must be the actual attribute names on WanModelV2V (track_patch_embedding,
    # NOT track_in).
    # latent-mmdit reuses the FROZEN pretrained patch_embedding + head (aliases) -> do NOT add them
    # to trainables (that would unfreeze the pretrained projections). LoRA-on-cloned-blocks only.
    track_trainables = [] if is_latent else ["dit.track_patch_embedding"]
    # domain_embedding disambiguates RGB vs track under the SHARED stack. MMDiT's separate per-stream
    # weights already distinguish the modalities, so the mmdit forward does NOT use domain_embedding
    # -> don't train it there (it would be a DDP unused-trainable param). Train it only for 'shared'.
    if not is_mmdit:
        track_trainables.append("dit.domain_embedding")
    # The track-only decoder blocks (modality-forcing depth_decoder_blocks analog)
    # are randomly initialized and must also train when present.
    if int(args.track_decoder_num_layers) > 0:
        track_trainables.append("dit.track_decoder_blocks")
    # MMDiT/MMJiT: inject LoRA only into the cloned track stream from the start.
    # MMDiT: PEFT 0.17.1 does NOT inject when target_modules is a regex string (it matched 0 modules
    # despite re.fullmatch working in isolation). So KEEP the proven suffix list (q,k,v,o,ffn.0,ffn.2),
    # which injects LoRA on BOTH `blocks` and `track_stream_blocks`, then FREEZE the RGB-stream LoRA +
    # track cross-attn LoRA post-injection (freeze loop after split_pipeline_units). Same end state
    # (only track self-attn/FFN LoRA trains), version-independent.
    # Decode head: DPT-lite REPLACES the linear track_head (don't train both -- the unused
    # one would be a DDP unused-parameter crash since forward only routes through one).
    if str(args.track_decoder_type).lower() == "dpt":
        track_trainables.append("dit.track_dpt_head")
    elif not is_latent:
        track_trainables.append("dit.track_head")
    args.trainable_models = _append_unique_csv(args.trainable_models, track_trainables)
    if args.trainable_models != before:
        print("[TrackPixelTokenDiffusion] Auto-augmented --trainable_models for pixel-token dual-stream:")
        print(f"  before: {before}")
        print(f"  after:  {args.trainable_models}")
    if is_mmdit and args.lora_target_modules != before_lora_targets:
        print("[MMDiT] Restricted --lora_target_modules to cloned track stream only:")
        print(f"  before: {before_lora_targets}")
        print(f"  after:  {args.lora_target_modules}")


def _load_vae_params_from_trainable_checkpoint(pipe: WanVideoPipeline, checkpoint_path: Optional[str]) -> None:
    """Restore VAE-side trainable params saved alongside LoRA/DiT trainables."""
    if not checkpoint_path:
        return
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"LoRA checkpoint not found: {checkpoint_path}")

    if checkpoint_path.endswith(".safetensors"):
        state_dict = load_file(checkpoint_path)
    else:
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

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
        raise ValueError(f"Checkpoint contains VAE params but pipeline has no VAE: {checkpoint_path}")

    if maybe_install_wan_track_decoder_head_from_state_dict(vae, vae_state):
        print("  ✓ Installed Wan track decoder head to match checkpoint VAE keys")

    load_result = vae.load_state_dict(vae_state, strict=False)
    loaded = sorted(set(vae_state.keys()) - set(load_result.unexpected_keys))
    print(f"  ✓ Loaded {len(loaded)} VAE-side trainable parameters from checkpoint")
    if load_result.unexpected_keys:
        print(f"  ⚠ Unexpected VAE keys: {len(load_result.unexpected_keys)}")



def get_pipeline_class(model_variant="it2v"):
    """
    Returns the appropriate WanVideoPipeline class based on model_variant.

    Args:
        model_variant: 'it2v' (default) or 'vt2v'

    Returns:
        Tuple of (WanVideoPipeline class, ModelConfig class)
    """
    if model_variant == "vt2v":
        from diffsynth.pipelines.wan_video_v2v import WanVideoPipeline, ModelConfig
        print(f"✓ Using V2V pipeline (wan_video_v2v.py with wan_video_dit_v2v.py)")
    else:  # Default: it2v
        from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
        print(f"✓ Using default pipeline (wan_video.py with wan_video_dit.py)")
    return WanVideoPipeline, ModelConfig


EXPLICIT_MOTION_LOSS_ARG_NAMES = (
    "explicit_motion_loss_weight",
    "explicit_motion_loss_space",
    "explicit_motion_loss_latent_source",
    "explicit_motion_loss_type",
    "explicit_motion_smooth_l1_beta",
    "explicit_motion_lpips_weight",
    "explicit_motion_loss_target_gain",
    "explicit_motion_loss_target_scale_mode",
    "explicit_motion_loss_target_metric_scale_m",
    "explicit_motion_loss_condition_scale_mode",
    "explicit_motion_loss_condition_scale_quantile",
    "explicit_motion_loss_condition_scale_multiplier",
    "explicit_motion_loss_condition_scale_min",
    "explicit_motion_loss_condition_scale_max",
    "explicit_motion_loss_normalized_delta_clip_target",
    "explicit_motion_loss_snr_weight",
    "explicit_motion_loss_snr_sigmoid",
    "explicit_motion_loss_snr_sigmoid_a",
    "explicit_motion_loss_snr_sigmoid_b",
    "explicit_motion_loss_decode_checkpoint",
    "explicit_motion_loss_skip_decode_clamp",
    "explicit_motion_loss_decode_chunk_size",
    "explicit_motion_loss_decoder_type",
    "track_pixel_detokenizer_patch_size",
    "track_pixel_detokenizer_hidden_dim",
    "track_pixel_detokenizer_num_heads",
    "track_pixel_detokenizer_dropout",
    "track_pixel_token_diffusion",
    "track_pixel_token_patch_size",
    "track_pixel_token_temporal_compression",
    "track_jit_diffusion",
    "track_jit_vdm_layer",
    "track_jit_vdm_timestep",
    "track_jit_vdm_model_id",
    "track_jit_vdm_feature_dim",
    "track_jit_cached_feature_root",
    "track_jit_cached_feature_key",
    "track_jit_schedule",
    "track_jit_t_lognorm_mu",
    "track_jit_t_lognorm_sigma",
    "track_jit_zero_t_prob",
    "track_jit_target_modality",
    "track_jit_attn_factorized",
    "track_jit_arch",
    "track_jit_num_layers",
    "track_jit_joint_split_at",
    "track_jit_joint_early_separate",
    "track_jit_modality_forcing",
    "track_jit_supervise_all_pixels",
    "track_jit_decode_head",
    "track_jit_noise_refiner_depth",
    "track_jit_use_local_rgb_vdm_condition",
    "track_jit_num_queries",
    "track_jit_query_local_vdm",
    "track_jit_query_value_embed",
    "track_jit_query_local_rgb_patch",
    "track_jit_query_corr_vdm",
    "track_jit_query_corr_replace_local",
    "track_jit_query_corr_tokens",
    "track_jit_query_corr_mode",
    "track_jit_corr_template_radius",
    "track_jit_corr_search_radius",
    "track_jit_query_corr_inject",
    "track_jit_query_corr_chunk_size",
    "track_jit_num_virtual_tracks",
    "track_jit_query_decoder_mode",
    "track_jit_query_global_cross_attn",
    "track_jit_regression",
    "track_jit_train_dyn_only",
    "track_jit_fixed_query_points",
    "track_jit_fixed_query_seed",
    "track_jit_hard_query_ratio",
    "track_jit_hard_query_percentile",
    "track_jit_motion_loss_weight",
    "track_jit_temporal_loss_weight",
    "track_jit_cfg_dropout_prob",
    "track_jit_eval_query_chunk",
    "track_jit_in_dim",
    "track_jit_patch_size",
    "track_decoder_num_layers",
    "track_decoder_type",
    "track_dual_stream_mode",
    "track_latent_diffusion",
    "track_timestep_shift",
    "track_noise_scale",
    "explicit_motion_loss_motion_weight_mode",
    "explicit_motion_loss_motion_weight_scale",
    "explicit_motion_loss_motion_weight_max",
    "explicit_motion_loss_motion_weight_power",
    "explicit_motion_loss_motion_weight_norm_stat",
    "explicit_motion_loss_confidence_mode",
    "explicit_motion_loss_confidence_alpha",
    "explicit_motion_loss_confidence_valid_range",
    "explicit_motion_loss_confidence_hard_max",
    "explicit_motion_loss_timestep_weight_mode",
    "explicit_motion_loss_velocity_equiv_eps",
)


class WanTrainingModule(DiffusionTrainingModule):
    def __init__(
        self,
        model_paths=None, model_id_with_origin_paths=None,
        tokenizer_path=None, audio_processor_path=None,
        trainable_models=None,
        lora_base_model=None, lora_target_modules="", lora_rank=32, lora_alpha=None, lora_checkpoint=None,
        preset_lora_path=None, preset_lora_model=None,
        use_gradient_checkpointing=True,
        use_gradient_checkpointing_offload=False,
        disable_gradient_checkpointing=False,
        extra_inputs=None,
        fp8_models=None,
        offload_models=None,
        device="cpu",
        task="sft",
        max_timestep_boundary=1.0,
        min_timestep_boundary=0.0,
        v2v_concat_mode="width",
        v2v_channel_patch_embed_mode="add",
        v2v_channel_condition_source="rgb",
        frame_independent_vae: bool = False,
        frame_independent_rope_temporal_scale: float = 1.0,
        train_vae_decoder_final_layer: bool = False,
        use_wan_track_decoder_head: bool = False,
        wan_track_decoder_head_type: str = "auto",
        wan_track_decoder_head_hidden_dim: int = 0,
        wan_track_decoder_head_out_dim: int = 3,
        wan_track_decoder_head_kernel_size: int = 1,
        wan_track_decoder_head_init: str = "zero",
        wan_track_decoder_head_output_activation: str = "none",
        model_variant="it2v",
        checkpoint_path=None,
        use_perlayer_camera_control=False,
        use_pre_dit_camera_injection: bool = False,
        use_noise_camera_injection: bool = False,
        pre_dit_noise_injection_std: float = 0.0,
        camera_injection_mode="projector",  # "projector" (ReCamMaster-style) or "add" (video4spatial_ttt-style)
        use_perlayer_camera_projector=True,  # For direct_raymap_add: add ReCamMaster-style identity projector (default=True)
        camera_targets_only: bool = False,
        camera_plucker_encoder_mode: str = "patchify",  # "patchify" (default, 24D→6D) or "control_adapter" (SimpleAdapter)
        camera_condition_scale: float = 1.0,
        camera_pose_mode: str = "packed",
        camera_pose_dim: Optional[int] = None,
        camera_pose_frame_stride: int = 4,
        recammaster_compat: bool = False,
        multimodality_nvs=False,
        multimodality_tracking=False,
        use_camera_motion_condition: bool = False,
        debug_onehot_camera=False,
        track_xyz_normalization: str = "minmax",
        residual_signed_log_ratio: bool = False,
        track_xyz_quantile_low: float = 0.02,
        track_xyz_quantile_high: float = 0.98,
        use_xyz_video_condition: bool = False,
        xyz_video_condition_scale: float = 1.0,
        xyz_video_condition_mode: str = "xyz",
        xyz_video_condition_cfg_dropout_prob: float = 0.0,
        camera_condition_cfg_dropout_prob: float = 0.0,
        use_query_frame_impulse_condition: bool = False,
        predict_track_residual: bool = False,
        residual_zero_center_normalization: bool = False,
        residual_linear_normalization: bool = False,
        residual_asinh_normalization: bool = False,
        residual_asinh_tau: float = 0.05,
        residual_asinh_range: float = 4.0,
        residual_log_scale_factor: float = 1.0,
        track_supervision_subsample_density: float = 1.0,
        track_supervision_inpaint_mode: str = "nearest",
        track_supervision_gaussian_std: float = 1.0,
        track_supervision_sampling_mode: str = "random",
        track_motion_mask_percentile: float = 65.0,
        track_motion_mask_threshold: float = 0.0,
        explicit_motion_loss_weight: float = 0.0,
        explicit_motion_loss_space: str = "scaled",
        explicit_motion_loss_latent_source: str = "x0_hat",
        explicit_motion_loss_type: str = "mse",
        explicit_motion_smooth_l1_beta: float = 0.1,
        explicit_motion_lpips_weight: float = 0.0,
        explicit_motion_loss_target_gain: float = 1.0,
        explicit_motion_loss_target_scale_mode: str = "none",
        explicit_motion_loss_target_metric_scale_m: float = 0.1,
        explicit_motion_loss_condition_scale_mode: str = "xyz_query_radius",
        explicit_motion_loss_condition_scale_quantile: float = 0.95,
        explicit_motion_loss_condition_scale_multiplier: float = 0.01,
        explicit_motion_loss_condition_scale_min: float = 1e-4,
        explicit_motion_loss_condition_scale_max: float = 1.0,
        explicit_motion_loss_normalized_delta_clip_target: bool = True,
        explicit_motion_loss_snr_weight: bool = True,
        explicit_motion_loss_snr_sigmoid: bool = True,
        explicit_motion_loss_snr_sigmoid_a: float = 1.0,
        explicit_motion_loss_snr_sigmoid_b: float = -5.0,
        explicit_motion_loss_decode_checkpoint: bool = False,
        explicit_motion_loss_skip_decode_clamp: bool = False,
        explicit_motion_loss_decode_chunk_size: int = 0,
        explicit_motion_loss_decoder_type: str = "vae",
        track_pixel_detokenizer_patch_size: int = 16,
        track_pixel_detokenizer_hidden_dim: int = 256,
        track_pixel_detokenizer_num_heads: int = 8,
        track_pixel_detokenizer_dropout: float = 0.0,
        track_pixel_token_diffusion: bool = False,
        track_pixel_token_patch_size: int = 16,
        track_pixel_token_temporal_compression: int = 1,
        track_jit_diffusion: bool = False,
        track_jit_vdm_layer: int = 20,
        track_jit_vdm_timestep: int = 750,
        track_jit_vdm_model_id: str = "diffsynth:current_pipe",
        track_jit_vdm_feature_dim: int = 0,
        track_jit_cached_feature_root: str = "",
        track_jit_cached_feature_key: str = "",
        track_jit_schedule: str = "wan",
        track_jit_t_lognorm_mu: float = -0.8,
        track_jit_t_lognorm_sigma: float = 0.8,
        track_jit_zero_t_prob: float = 0.0,
        track_jit_target_modality: str = "track",
        track_jit_attn_factorized: bool = False,
        track_jit_arch: str = "mmjit",
        track_jit_num_layers: int = 0,
        track_jit_joint_split_at: int = 0,
        track_jit_joint_early_separate: int = 0,
        track_jit_modality_forcing: bool = False,
        track_jit_supervise_all_pixels: bool = False,
        track_jit_decode_head: str = "linear",
        track_jit_noise_refiner_depth: int = 0,
        track_jit_use_local_rgb_vdm_condition: bool = False,
        track_jit_num_queries: int = 1024,
        track_jit_query_local_vdm: bool = True,
        track_jit_query_value_embed: str = "fourier",
        track_jit_query_local_rgb_patch: int = 0,
        track_jit_query_corr_vdm: bool = False,
        track_jit_query_corr_replace_local: bool = True,
        track_jit_query_corr_tokens: int = 256,
        track_jit_query_corr_mode: str = "fullframe",
        track_jit_corr_template_radius: int = 3,
        track_jit_corr_search_radius: int = 3,
        track_jit_query_corr_inject: str = "add",
        track_jit_query_corr_chunk_size: int = 128,
        track_jit_num_virtual_tracks: int = 64,
        track_jit_query_decoder_mode: str = "factorized",
        track_jit_query_global_cross_attn: bool = True,
        track_jit_regression: bool = False,
        track_jit_train_dyn_only: bool = False,
        track_jit_fixed_query_points: bool = False,
        track_jit_fixed_query_seed: int = 0,
        track_jit_hard_query_ratio: float = 0.5,
        track_jit_hard_query_percentile: float = 0.9,
        track_jit_motion_loss_weight: float = 0.0,
        track_jit_temporal_loss_weight: float = 0.0,
        track_jit_cfg_dropout_prob: float = 0.0,
        track_jit_eval_query_chunk: int = 1024,
        track_jit_in_dim: int = 3,
        track_jit_patch_size = (1, 16, 16),
        track_decoder_num_layers: int = 0,
        track_decoder_type: str = "linear",
        track_dual_stream_mode: str = "shared",
        track_latent_diffusion: bool = False,
        track_timestep_shift: float = 0.0,
        track_noise_scale: float = 1.0,
        explicit_motion_loss_motion_weight_mode: str = "none",
        precomputed_prompt_context: str = "",
        explicit_motion_loss_motion_weight_scale: float = 20.0,
        explicit_motion_loss_motion_weight_max: float = 20.0,
        explicit_motion_loss_motion_weight_power: float = 2.0,
        explicit_motion_loss_motion_weight_norm_stat: str = "max",
        explicit_motion_loss_confidence_mode: str = "none",
        explicit_motion_loss_confidence_alpha: float = 1.0,
        explicit_motion_loss_confidence_valid_range: float = -1.0,
        explicit_motion_loss_confidence_hard_max: float = 100.0,
        latent_diffusion_loss_weight: float = 1.0,
        validation_in_explicit_3d_space: bool = True,
        explicit_motion_loss_timestep_weight_mode: str = "snr",
        explicit_motion_loss_velocity_equiv_eps: float = 1e-8,
        normalize_track_with_xyz_cond_stats: bool = False,
        prenormalized_track_video_signed_log: bool = False,
        track_video_loss_mask_datasets: str = "",
        drop_text_prob: float = 0.0,
        cache_default_prompt_embs: bool = False,
        prompt_emb_cache_texts: Optional[list[str]] = None,
        offload_t5_after_prompt_cache: bool = False,
        drop_video_prob: float = 0.0,
        drop_t2v_prob: Optional[float] = None,
        drop_i2v_prob: Optional[float] = None,
        input_video_noise_strength: float = 0.0,
        input_video_noise_random_max: int = 500,
        v2v_target_latent_init_mode: str = "gaussian",
        v2v_target_latent_init_std: float = 0.0,
        v2v_target_latent_noise_std: float = 0.0,
        v2v_first_frame_noise_offset_steps: int = 0,
    ):
        super().__init__()
        if task == "sft:v2v":
            assert model_variant == "vt2v", "V2V training (`--task sft:v2v`) requires `--model_variant vt2v`."
        if model_variant == "vt2v" and task.startswith("sft") and "v2v" not in task and "trackjit" not in task:
            task = "sft:v2v"
            print("✓ V2V model_variant detected: overriding `task` to 'sft:v2v'")
        # Gradient checkpointing: still fully supported, but --disable_gradient_checkpointing turns it OFF
        # and is RESPECTED (the OOM-prevention auto-enable below no longer overrides an explicit disable).
        # Needed e.g. for the small TrackMMJiT, where FlashAttention recompute breaks torch.utils.checkpoint
        # (saved-tensor count mismatch 90 vs 75) and the model is small enough not to need checkpointing.
        if disable_gradient_checkpointing:
            use_gradient_checkpointing = False
            print("[train] gradient checkpointing DISABLED (--disable_gradient_checkpointing).")
        elif not use_gradient_checkpointing:
            warnings.warn("Gradient checkpointing is detected as disabled. To prevent out-of-memory errors, the training framework will forcibly enable gradient checkpointing.")
            use_gradient_checkpointing = True

        # Get the appropriate pipeline class based on model_variant
        WanVideoPipeline, ModelConfig = get_pipeline_class(model_variant)

        # Load models
        precomputed_prompt_context = str(precomputed_prompt_context or "").strip()
        prompt_context_model_id = ""
        if precomputed_prompt_context:
            if float(drop_text_prob) != 0.0:
                raise ValueError("precomputed_prompt_context requires drop_text_prob=0 because no empty T5 context is loaded")
            if not os.path.isfile(precomputed_prompt_context):
                raise FileNotFoundError(f"Precomputed prompt context not found: {precomputed_prompt_context}")
            if not model_id_with_origin_paths:
                raise ValueError("precomputed_prompt_context requires model_id_with_origin_paths")
            prompt_context_model_id = str(model_id_with_origin_paths).split(",", 1)[0].split(":", 1)[0]
            model_id_with_origin_paths = ",".join(
                spec for spec in str(model_id_with_origin_paths).split(",")
                if not any(token in spec.lower() for token in ("models_t5_", "umt5"))
            )
            tokenizer_path = None
            print(
                f"[Wan prompt context] loading shared BF16 context from {precomputed_prompt_context}; "
                "T5/tokenizer model loading disabled"
            )
        model_configs = self.parse_model_configs(model_paths, model_id_with_origin_paths, fp8_models=fp8_models, offload_models=offload_models, device=device)
        # Cached TrackJiT uses precomputed features + a pixel-space target, so the pipe needs NONE of the
        # Wan models: the VDM DiT is replaced by TrackJiT; T5/tokenizer aren't used (no prompt conditioning,
        # prompt cache off); the S2V wav2vec2 audio processor isn't used; and the VAE isn't used either
        # (pixel-space target, no encode/decode). Drop ALL model_configs -> the pipe loads nothing but the
        # scheduler. device/torch_dtype are passed explicitly to from_pretrained, and the trackjit
        # loss/install never touch pipe.vae. Default path unchanged for every other run.
        _trackjit_cached = (task == "sft:trackjit") and bool(str(track_jit_cached_feature_root or "").strip())
        if _trackjit_cached:
            model_configs = []
        if tokenizer_path is not None:
            tokenizer_config = ModelConfig(tokenizer_path)
        elif _trackjit_cached or precomputed_prompt_context:
            tokenizer_config = None
        else:
            tokenizer_config = ModelConfig(model_id="Wan-AI/Wan2.1-T2V-1.3B", origin_file_pattern="google/umt5-xxl/")
        if audio_processor_path is not None:
            audio_processor_config = ModelConfig(audio_processor_path)
        elif _trackjit_cached:
            audio_processor_config = None
        elif "Wan2.2-S2V" in str(model_id_with_origin_paths or ""):
            audio_processor_config = ModelConfig(model_id="Wan-AI/Wan2.2-S2V-14B", origin_file_pattern="wav2vec2-large-xlsr-53-english/")
        else:
            # Ordinary T2V/I2V/TI2V/V2V training has no audio input. Do not
            # construct or download the optional S2V wav2vec processor.
            audio_processor_config = None
        redirect_common_files = os.environ.get("DIFFSYNTH_REDIRECT_COMMON_FILES", "true").strip().lower() not in {"0", "false", "no", "off"}
        if not redirect_common_files:
            print("[Wan local weights] common-file redirect disabled; using the configured local .pth/.safetensors files")
        self.pipe = WanVideoPipeline.from_pretrained(
            torch_dtype=torch.bfloat16, device=device, model_configs=model_configs,
            tokenizer_config=tokenizer_config, audio_processor_config=audio_processor_config,
            redirect_common_files=redirect_common_files,
        ) # 30 seconds to load the model
        self.pipe.offload_t5_after_prompt_cache = bool(offload_t5_after_prompt_cache)
        if precomputed_prompt_context:
            prompt_texts = list(prompt_emb_cache_texts or [])
            if not prompt_texts or not str(prompt_texts[0]).strip():
                raise ValueError("precomputed_prompt_context requires the shared training prompt in prompt_emb_cache_texts")
            prompt = str(prompt_texts[0])
            context = _load_precomputed_prompt_context(
                precomputed_prompt_context,
                prompt=prompt,
                model_id=prompt_context_model_id,
            )
            self.pipe.precomputed_prompt_embs = {prompt: context}
        elif bool(cache_default_prompt_embs):
            self._setup_prompt_emb_cache(prompt_emb_cache_texts or [], bool(offload_t5_after_prompt_cache))
        explicit_motion_loss_decoder_type = str(explicit_motion_loss_decoder_type or "vae").strip().lower()
        if explicit_motion_loss_decoder_type == "track_pixel_attention":
            vae_z = int(getattr(getattr(getattr(self.pipe, "vae", None), "model", None), "z_dim", 0) or getattr(getattr(self.pipe, "dit", None), "in_dim", 0) or 0)
            self.pipe.dit.track_pixel_detokenizer = AttentionTrackDetokenizer(
                in_channels=vae_z,
                out_channels=3,
                patch_size=int(track_pixel_detokenizer_patch_size),
                hidden_dim=int(track_pixel_detokenizer_hidden_dim),
                num_heads=int(track_pixel_detokenizer_num_heads),
                dropout=float(track_pixel_detokenizer_dropout),
            )
            print(
                "✓ Installed TrackPixel attention detokenizer "
                f"(in={vae_z}, patch={int(track_pixel_detokenizer_patch_size)}, "
                f"hidden={int(track_pixel_detokenizer_hidden_dim)}, heads={int(track_pixel_detokenizer_num_heads)})"
            )
        if bool(track_pixel_token_diffusion):
            # A: faithful pixel-token dual-stream -> install track_in/track_head on the DiT.
            track_temporal_compression = int(track_pixel_token_temporal_compression)
            if track_temporal_compression <= 0:
                raise ValueError(
                    f"--track_pixel_token_temporal_compression must be > 0, got {track_temporal_compression}"
                )
            if track_temporal_compression > 1 and bool(frame_independent_vae):
                raise ValueError(
                    "--track_pixel_token_temporal_compression > 1 requires FRAME_INDEPENDENT_VAE=0 "
                    "so clean RGB latents and track tokens share Wan's compressed temporal lattice."
                )
            track_channels = track_temporal_compression * int(track_pixel_token_patch_size) ** 2 * 3
            if not hasattr(self.pipe.dit, "install_track_pixel_stream"):
                raise RuntimeError(
                    "--track_pixel_token_diffusion requires a WanModelV2V dit with install_track_pixel_stream"
                )
            self.pipe.dit.install_track_pixel_stream(
                track_channels, track_decoder_num_layers=int(track_decoder_num_layers),
                track_decoder_type=str(track_decoder_type),
                track_dual_stream_mode=str(track_dual_stream_mode),
                track_latent_diffusion=bool(track_latent_diffusion),
                track_pixel_patch_size=int(track_pixel_token_patch_size),
                track_pixel_temporal_compression=track_temporal_compression,
            )
            print(
                "✓ Installed pixel-token dual-stream "
                f"(track_patch_embedding/track_head, track_channels={track_channels}, "
                f"patch={int(track_pixel_token_patch_size)}, "
                f"temporal_compression={track_temporal_compression}, "
                f"track_decoder_num_layers={int(track_decoder_num_layers)}, "
                f"track_decoder_type={str(track_decoder_type)}, "
                f"track_dual_stream_mode={str(track_dual_stream_mode)})"
            )
        if bool(track_jit_diffusion):
            # TrackJiT: REPLACE the Wan dit with a from-scratch small JiT that diffuses 3D-track tokens,
            # conditioned on FROZEN Wan-VDM features (cross-attn). The pretrained Wan weights are dropped
            # for the predictor (the frozen featurizer keeps this already-loaded DiffSynth Wan). Full-rank from-scratch train
            # (no LoRA): the launcher sets trainable_models='dit' with LoRA off; we also force requires_grad
            # below after switch_pipe_to_training_mode. See docs/2026-06-22_..._trackjit_vdm_feature_feature.md.
            from diffsynth.models.track_jit_dit import TrackJiT, TRACK_JIT_B_CONFIG
            frozen_vdm_dit = self.pipe.dit
            _cfg = dict(TRACK_JIT_B_CONFIG)
            _cfg["patch_size"] = tuple(track_jit_patch_size)
            vdm_feature_dim = int(track_jit_vdm_feature_dim)
            if vdm_feature_dim <= 0:
                vdm_feature_dim = int(getattr(frozen_vdm_dit, "dim", 0))
            if vdm_feature_dim <= 0:
                raise ValueError(
                    "--track_jit_vdm_feature_dim must be > 0 when it cannot be inferred from the frozen Wan DiT."
                )
            if str(track_jit_arch).lower() == "mmjit":
                # True MM-JiT dual-stream (track=img / VDM=txt, separate weights + joint attention).
                from diffsynth.models.track_mmjit import TrackMMJiT, TRACK_MMJIT_B_CONFIG
                _mcfg = dict(TRACK_MMJIT_B_CONFIG)
                _mcfg["patch_size"] = tuple(track_jit_patch_size)
                _mcfg["decode_head"] = str(track_jit_decode_head)
                _mcfg["noise_refiner_depth"] = int(track_jit_noise_refiner_depth)
                _mcfg["use_local_rgb_vdm_condition"] = bool(track_jit_use_local_rgb_vdm_condition)
                if int(track_jit_num_layers) > 0:
                    _mcfg["num_layers"] = int(track_jit_num_layers)  # override arch default (12) for small overfit A/B
                self.pipe.dit = TrackMMJiT(
                    in_dim=int(track_jit_in_dim), vdm_feature_dim=vdm_feature_dim, **_mcfg,
                ).to(device=self.pipe.device, dtype=self.pipe.torch_dtype)
            elif str(track_jit_arch).lower() == "xjit":
                # TrackCrossJiT: single-stream track + per-block cross-attention into the aligned VDM
                # (lighter than dual-stream; the VDM is a fixed KV source). Same _mcfg knobs as mmjit.
                from diffsynth.models.track_xjit import TrackCrossJiT, TRACK_XJIT_B_CONFIG
                _mcfg = dict(TRACK_XJIT_B_CONFIG)
                _mcfg["patch_size"] = tuple(track_jit_patch_size)
                _mcfg["decode_head"] = str(track_jit_decode_head)
                _mcfg["noise_refiner_depth"] = int(track_jit_noise_refiner_depth)
                _mcfg["use_local_rgb_vdm_condition"] = bool(track_jit_use_local_rgb_vdm_condition)
                if int(track_jit_num_layers) > 0:
                    _mcfg["num_layers"] = int(track_jit_num_layers)  # override arch default (12) for small overfit A/B
                _mcfg["attn_factorized"] = bool(track_jit_attn_factorized)  # xjit only: spatial/temporal AA
                self.pipe.dit = TrackCrossJiT(
                    in_dim=int(track_jit_in_dim), vdm_feature_dim=vdm_feature_dim, **_mcfg,
                ).to(device=self.pipe.device, dtype=self.pipe.torch_dtype)
            elif str(track_jit_arch).lower() == "addjit":
                # TrackAddJiT: pure self-attention; the aligned VDM is ADDED at input (no attention to it).
                # Strongest test of "are the aligned VDM features alone enough for 3D tracking?". Same _mcfg.
                from diffsynth.models.track_addjit import TrackAddJiT, TRACK_ADDJIT_B_CONFIG
                _mcfg = dict(TRACK_ADDJIT_B_CONFIG)
                _mcfg["patch_size"] = tuple(track_jit_patch_size)
                _mcfg["decode_head"] = str(track_jit_decode_head)
                _mcfg["noise_refiner_depth"] = int(track_jit_noise_refiner_depth)
                _mcfg["use_local_rgb_vdm_condition"] = bool(track_jit_use_local_rgb_vdm_condition)
                if int(track_jit_num_layers) > 0:
                    _mcfg["num_layers"] = int(track_jit_num_layers)  # override arch default (12) for small overfit A/B
                self.pipe.dit = TrackAddJiT(
                    in_dim=int(track_jit_in_dim), vdm_feature_dim=vdm_feature_dim, **_mcfg,
                ).to(device=self.pipe.device, dtype=self.pipe.torch_dtype)
            elif str(track_jit_arch).lower() == "jointjit":
                # TrackJointJiT: JOINT depth(1)+track(3) generation (in_dim=4, two dpt heads), xjit cross-attn
                # condition + factorized self-attn. modality must be 'joint'. dpt head only.
                from diffsynth.models.track_jointjit import TrackJointJiT, TRACK_JOINTJIT_B_CONFIG
                _mcfg = dict(TRACK_JOINTJIT_B_CONFIG)
                _mcfg["patch_size"] = tuple(track_jit_patch_size)
                _mcfg["decode_head"] = "dpt"
                _mcfg["noise_refiner_depth"] = int(track_jit_noise_refiner_depth)
                _mcfg["use_local_rgb_vdm_condition"] = bool(track_jit_use_local_rgb_vdm_condition)
                if int(track_jit_num_layers) > 0:
                    _mcfg["num_layers"] = int(track_jit_num_layers)
                _mcfg["attn_factorized"] = bool(track_jit_attn_factorized)
                _mcfg["split_at_layer"] = int(track_jit_joint_split_at)
                _mcfg["early_separate_layers"] = int(track_jit_joint_early_separate)
                self.pipe.dit = TrackJointJiT(
                    in_dim=4, vdm_feature_dim=vdm_feature_dim, **_mcfg,
                ).to(device=self.pipe.device, dtype=self.pipe.torch_dtype)
            elif str(track_jit_arch).lower() == "qjit":
                # TrackQueryJiT: SPARSE query points (per-query linear head -> NO checkerboard). The VDM is
                # the cross-attn condition + a grid_sampled local cue; patch_size is irrelevant (no patchify).
                from diffsynth.models.track_qjit import TrackQueryJiT, TRACK_QJIT_B_CONFIG
                _mcfg = dict(TRACK_QJIT_B_CONFIG)
                # token_patch (VDM 16x16 grid) is derived from the cache shape at forward; no patchify here.
                _mcfg["query_local_vdm"] = bool(track_jit_query_local_vdm)
                _mcfg["value_embed"] = str(track_jit_query_value_embed)
                _mcfg["query_local_rgb_patch"] = int(track_jit_query_local_rgb_patch)
                _mcfg["query_corr_vdm"] = bool(track_jit_query_corr_vdm)
                _mcfg["query_corr_replace_local"] = bool(track_jit_query_corr_replace_local)
                _mcfg["query_corr_tokens"] = int(track_jit_query_corr_tokens)
                _mcfg["query_corr_mode"] = str(track_jit_query_corr_mode)
                _mcfg["corr_template_radius"] = int(track_jit_corr_template_radius)
                _mcfg["corr_search_radius"] = int(track_jit_corr_search_radius)
                _mcfg["query_corr_inject"] = str(track_jit_query_corr_inject)
                _mcfg["query_corr_chunk_size"] = int(track_jit_query_corr_chunk_size)
                _mcfg["num_virtual_tracks"] = int(track_jit_num_virtual_tracks)
                _mcfg["query_decoder_mode"] = str(track_jit_query_decoder_mode)
                _mcfg["query_global_cross_attn"] = bool(track_jit_query_global_cross_attn)
                _mcfg["attn_factorized"] = bool(track_jit_attn_factorized)
                if int(track_jit_num_layers) > 0:
                    _mcfg["num_layers"] = int(track_jit_num_layers)
                self.pipe.dit = TrackQueryJiT(
                    in_dim=int(track_jit_in_dim), vdm_feature_dim=vdm_feature_dim, **_mcfg,
                ).to(device=self.pipe.device, dtype=self.pipe.torch_dtype)
            else:
                self.pipe.dit = TrackJiT(
                    in_dim=int(track_jit_in_dim), vdm_feature_dim=vdm_feature_dim, **_cfg,
                ).to(device=self.pipe.device, dtype=self.pipe.torch_dtype)
            if str(track_jit_cached_feature_root or "").strip():
                self.pipe.vdm_feature_provider = None
                del frozen_vdm_dit
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            else:
                from diffsynth.models.vdm_feature_provider import VDMFeatureProvider
                self.pipe.vdm_feature_provider = VDMFeatureProvider(
                    pipe=self.pipe,
                    dit=frozen_vdm_dit,
                    model_id=str(track_jit_vdm_model_id),
                    output_layer=int(track_jit_vdm_layer),
                    timestep=int(track_jit_vdm_timestep),
                    frame_independent_vae=False,
                )
            self._track_jit_diffusion = True
            print(
                "✓ Installed TrackJiT predictor + frozen VDM feature provider "
                f"(in_dim={int(track_jit_in_dim)}, patch={tuple(track_jit_patch_size)}, "
                f"vdm_model={str(track_jit_vdm_model_id)}, "
                f"vdm_dim={vdm_feature_dim}, "
                f"vdm_layer={int(track_jit_vdm_layer)}, vdm_t={int(track_jit_vdm_timestep)}, "
                f"cached_root={str(track_jit_cached_feature_root) or '<online>'}, "
                f"local_rgb_vdm={bool(track_jit_use_local_rgb_vdm_condition)}, "
                f"local_rgb_patch={int(track_jit_query_local_rgb_patch)}, "
                f"params={sum(p.numel() for p in self.pipe.dit.parameters())/1e6:.1f}M)"
            )
        else:
            self._track_jit_diffusion = False
        self.pipe = self.split_pipeline_units(task, self.pipe, trainable_models, lora_base_model)
        v2v_target_latent_init_mode = str(v2v_target_latent_init_mode or "gaussian").strip().lower()
        if v2v_target_latent_init_mode in {"learned", "learned_token"}:
            vae_z = int(getattr(getattr(getattr(self.pipe, "vae", None), "model", None), "z_dim", 16))
            token = ensure_v2v_target_latent_token(
                self.pipe.dit,
                channels=vae_z,
                init_std=float(v2v_target_latent_init_std),
            )
            print(
                "✓ Installed learned V2V target latent token "
                f"shape={tuple(token.shape)} init_std={float(v2v_target_latent_init_std)}"
            )
        if use_wan_track_decoder_head:
            install_wan_track_decoder_head(
                self.pipe.vae,
                out_dim=int(wan_track_decoder_head_out_dim),
                head_type=str(wan_track_decoder_head_type),
                hidden_dim=int(wan_track_decoder_head_hidden_dim),
                kernel_size=int(wan_track_decoder_head_kernel_size),
                init=str(wan_track_decoder_head_init),
                output_activation=str(wan_track_decoder_head_output_activation),
            )
            print(
                "✓ Installed Wan track decoder head after VAE decoder upsampling trunk "
                f"(type={wan_track_decoder_head_type}, hidden={int(wan_track_decoder_head_hidden_dim)}, "
                f"out_dim={int(wan_track_decoder_head_out_dim)}, "
                f"kernel={int(wan_track_decoder_head_kernel_size)}, init={wan_track_decoder_head_init}, "
                f"output_activation={wan_track_decoder_head_output_activation})"
            )

        # Store configs first (needed for initialization logic below)
        self.use_gradient_checkpointing = use_gradient_checkpointing
        self.use_gradient_checkpointing_offload = use_gradient_checkpointing_offload
        self.extra_inputs = extra_inputs.split(",") if extra_inputs is not None else []
        self.fp8_models = fp8_models
        self.task = task
        self.use_perlayer_camera_control = use_perlayer_camera_control
        self.use_pre_dit_camera_injection = bool(use_pre_dit_camera_injection)
        self.use_noise_camera_injection = bool(use_noise_camera_injection)
        self.pre_dit_noise_injection_std = float(pre_dit_noise_injection_std)
        self.camera_injection_mode = camera_injection_mode  # "projector" or "add"
        self.use_perlayer_camera_projector = use_perlayer_camera_projector
        self.camera_targets_only = bool(camera_targets_only)
        self.camera_plucker_encoder_mode = str(camera_plucker_encoder_mode)
        self.camera_condition_scale = float(camera_condition_scale)
        self.camera_pose_mode = str(camera_pose_mode)
        self.camera_pose_dim = camera_pose_dim
        self.camera_pose_frame_stride = int(camera_pose_frame_stride)
        self.recammaster_compat = bool(recammaster_compat)
        self.multimodality_nvs = multimodality_nvs
        self.multimodality_tracking = bool(multimodality_tracking)
        self.use_camera_motion_condition = bool(use_camera_motion_condition)
        self.debug_onehot_camera = debug_onehot_camera
        self.track_xyz_normalization = str(track_xyz_normalization)
        self.residual_signed_log_ratio = bool(residual_signed_log_ratio)
        self.track_xyz_quantile_low = float(track_xyz_quantile_low)
        self.track_xyz_quantile_high = float(track_xyz_quantile_high)
        self.use_xyz_video_condition = bool(use_xyz_video_condition)
        self.xyz_video_condition_scale = float(xyz_video_condition_scale)
        self.xyz_video_condition_mode = str(xyz_video_condition_mode)
        self.xyz_video_condition_cfg_dropout_prob = float(xyz_video_condition_cfg_dropout_prob)
        self.camera_condition_cfg_dropout_prob = float(camera_condition_cfg_dropout_prob)
        self.use_query_frame_impulse_condition = bool(use_query_frame_impulse_condition)
        self.predict_track_residual = bool(predict_track_residual)
        self.residual_zero_center_normalization = bool(residual_zero_center_normalization)
        self.residual_linear_normalization = bool(residual_linear_normalization)
        self.residual_asinh_normalization = bool(residual_asinh_normalization)
        self.residual_asinh_tau = float(residual_asinh_tau)
        self.residual_asinh_range = float(residual_asinh_range)
        self.residual_log_scale_factor = float(residual_log_scale_factor)
        self.track_supervision_subsample_density = float(track_supervision_subsample_density)
        self.track_supervision_inpaint_mode = str(track_supervision_inpaint_mode)
        self.track_supervision_gaussian_std = float(track_supervision_gaussian_std)
        self.track_supervision_sampling_mode = str(track_supervision_sampling_mode)
        self.track_motion_mask_percentile = float(track_motion_mask_percentile)
        self.track_motion_mask_threshold = float(track_motion_mask_threshold)
        self.explicit_motion_loss_weight = float(explicit_motion_loss_weight)
        self.explicit_motion_loss_space = str(explicit_motion_loss_space)
        self.explicit_motion_loss_latent_source = str(explicit_motion_loss_latent_source)
        self.explicit_motion_loss_type = str(explicit_motion_loss_type)
        self.explicit_motion_smooth_l1_beta = float(explicit_motion_smooth_l1_beta)
        self.explicit_motion_lpips_weight = float(explicit_motion_lpips_weight)
        self.explicit_motion_loss_target_gain = float(explicit_motion_loss_target_gain)
        self.explicit_motion_loss_target_scale_mode = str(explicit_motion_loss_target_scale_mode)
        self.explicit_motion_loss_target_metric_scale_m = float(explicit_motion_loss_target_metric_scale_m)
        self.explicit_motion_loss_condition_scale_mode = str(explicit_motion_loss_condition_scale_mode)
        self.explicit_motion_loss_condition_scale_quantile = float(explicit_motion_loss_condition_scale_quantile)
        self.explicit_motion_loss_condition_scale_multiplier = float(explicit_motion_loss_condition_scale_multiplier)
        self.explicit_motion_loss_condition_scale_min = float(explicit_motion_loss_condition_scale_min)
        self.explicit_motion_loss_condition_scale_max = float(explicit_motion_loss_condition_scale_max)
        self.explicit_motion_loss_normalized_delta_clip_target = bool(explicit_motion_loss_normalized_delta_clip_target)
        self.explicit_motion_loss_snr_weight = bool(explicit_motion_loss_snr_weight)
        self.explicit_motion_loss_snr_sigmoid = bool(explicit_motion_loss_snr_sigmoid)
        self.explicit_motion_loss_snr_sigmoid_a = float(explicit_motion_loss_snr_sigmoid_a)
        self.explicit_motion_loss_snr_sigmoid_b = float(explicit_motion_loss_snr_sigmoid_b)
        self.explicit_motion_loss_decode_checkpoint = bool(explicit_motion_loss_decode_checkpoint)
        self.explicit_motion_loss_skip_decode_clamp = bool(explicit_motion_loss_skip_decode_clamp)
        self.explicit_motion_loss_decode_chunk_size = int(explicit_motion_loss_decode_chunk_size)
        self.explicit_motion_loss_decoder_type = str(explicit_motion_loss_decoder_type)
        self.track_pixel_detokenizer_patch_size = int(track_pixel_detokenizer_patch_size)
        self.track_pixel_detokenizer_hidden_dim = int(track_pixel_detokenizer_hidden_dim)
        self.track_pixel_detokenizer_num_heads = int(track_pixel_detokenizer_num_heads)
        self.track_pixel_token_diffusion = bool(track_pixel_token_diffusion)
        self.track_pixel_token_patch_size = int(track_pixel_token_patch_size)
        self.track_pixel_token_temporal_compression = int(track_pixel_token_temporal_compression)
        # TrackJiT args (stored for the explicit-motion-loss contract assertion). patch_size kept AS-IS
        # (argparse list) so str() matches the args value in _assert_explicit_motion_loss_module_values.
        self.track_jit_diffusion = bool(track_jit_diffusion)
        self.track_jit_vdm_layer = int(track_jit_vdm_layer)
        self.track_jit_vdm_timestep = int(track_jit_vdm_timestep)
        self.track_jit_vdm_model_id = str(track_jit_vdm_model_id)
        self.track_jit_vdm_feature_dim = int(track_jit_vdm_feature_dim)
        self.track_jit_cached_feature_root = str(track_jit_cached_feature_root or "")
        self.track_jit_cached_feature_key = str(track_jit_cached_feature_key or "")
        self.track_jit_schedule = str(track_jit_schedule or "wan")
        self.track_jit_t_lognorm_mu = float(track_jit_t_lognorm_mu)
        self.track_jit_t_lognorm_sigma = float(track_jit_t_lognorm_sigma)
        self.track_jit_zero_t_prob = float(track_jit_zero_t_prob)
        self.track_jit_target_modality = str(track_jit_target_modality or "track")
        self.track_jit_attn_factorized = bool(track_jit_attn_factorized)
        self.track_jit_joint_split_at = int(track_jit_joint_split_at)
        self.track_jit_joint_early_separate = int(track_jit_joint_early_separate)
        self.track_jit_modality_forcing = bool(track_jit_modality_forcing)
        self.track_jit_supervise_all_pixels = bool(track_jit_supervise_all_pixels)
        self.track_jit_arch = str(track_jit_arch or "mmjit")
        self.track_jit_num_queries = int(track_jit_num_queries)
        self.track_jit_query_local_vdm = bool(track_jit_query_local_vdm)
        self.track_jit_query_value_embed = str(track_jit_query_value_embed or "fourier")
        self.track_jit_query_local_rgb_patch = int(track_jit_query_local_rgb_patch)
        self.track_jit_query_corr_vdm = bool(track_jit_query_corr_vdm)
        self.track_jit_query_corr_replace_local = bool(track_jit_query_corr_replace_local)
        self.track_jit_query_corr_tokens = int(track_jit_query_corr_tokens)
        self.track_jit_query_corr_mode = str(track_jit_query_corr_mode or "fullframe")
        self.track_jit_corr_template_radius = int(track_jit_corr_template_radius)
        self.track_jit_corr_search_radius = int(track_jit_corr_search_radius)
        self.track_jit_query_corr_inject = str(track_jit_query_corr_inject or "add")
        self.track_jit_query_corr_chunk_size = int(track_jit_query_corr_chunk_size)
        self.track_jit_num_virtual_tracks = int(track_jit_num_virtual_tracks)
        self.track_jit_query_decoder_mode = str(track_jit_query_decoder_mode or "factorized")
        self.track_jit_query_global_cross_attn = bool(track_jit_query_global_cross_attn)
        self.track_jit_regression = bool(track_jit_regression)
        self.track_jit_train_dyn_only = bool(track_jit_train_dyn_only)
        self.track_jit_fixed_query_points = bool(track_jit_fixed_query_points)
        self.track_jit_fixed_query_seed = int(track_jit_fixed_query_seed)
        self.track_jit_hard_query_ratio = float(track_jit_hard_query_ratio)
        self.track_jit_hard_query_percentile = float(track_jit_hard_query_percentile)
        self.track_jit_motion_loss_weight = float(track_jit_motion_loss_weight)
        self.track_jit_temporal_loss_weight = float(track_jit_temporal_loss_weight)
        self.track_jit_cfg_dropout_prob = float(track_jit_cfg_dropout_prob)
        self.track_jit_eval_query_chunk = int(track_jit_eval_query_chunk)
        self.track_jit_num_layers = int(track_jit_num_layers)
        self.track_jit_decode_head = str(track_jit_decode_head or "linear")
        self.track_jit_noise_refiner_depth = int(track_jit_noise_refiner_depth)
        self.track_jit_use_local_rgb_vdm_condition = bool(track_jit_use_local_rgb_vdm_condition)
        self.track_jit_in_dim = int(track_jit_in_dim)
        self.track_jit_patch_size = track_jit_patch_size
        self.track_decoder_num_layers = int(track_decoder_num_layers)
        self.track_decoder_type = str(track_decoder_type)
        self.track_dual_stream_mode = str(track_dual_stream_mode)
        self.track_timestep_shift = float(track_timestep_shift)
        self.track_noise_scale = float(track_noise_scale)
        self.track_pixel_detokenizer_dropout = float(track_pixel_detokenizer_dropout)
        self.explicit_motion_loss_motion_weight_mode = str(explicit_motion_loss_motion_weight_mode)
        self.explicit_motion_loss_motion_weight_scale = float(explicit_motion_loss_motion_weight_scale)
        self.explicit_motion_loss_motion_weight_max = float(explicit_motion_loss_motion_weight_max)
        self.explicit_motion_loss_motion_weight_power = float(explicit_motion_loss_motion_weight_power)
        self.explicit_motion_loss_motion_weight_norm_stat = str(explicit_motion_loss_motion_weight_norm_stat)
        self.explicit_motion_loss_confidence_mode = str(explicit_motion_loss_confidence_mode)
        self.explicit_motion_loss_confidence_alpha = float(explicit_motion_loss_confidence_alpha)
        self.explicit_motion_loss_confidence_valid_range = float(explicit_motion_loss_confidence_valid_range)
        self.explicit_motion_loss_confidence_hard_max = float(explicit_motion_loss_confidence_hard_max)
        self.latent_diffusion_loss_weight = float(latent_diffusion_loss_weight)
        self.validation_in_explicit_3d_space = bool(validation_in_explicit_3d_space)
        self.explicit_motion_loss_timestep_weight_mode = str(explicit_motion_loss_timestep_weight_mode)
        self.explicit_motion_loss_velocity_equiv_eps = float(explicit_motion_loss_velocity_equiv_eps)
        self.normalize_track_with_xyz_cond_stats = bool(normalize_track_with_xyz_cond_stats)
        self.prenormalized_track_video_signed_log = bool(prenormalized_track_video_signed_log)
        self.track_video_loss_mask_datasets = str(track_video_loss_mask_datasets or "")
        self.drop_text_prob = float(drop_text_prob)
        self.cache_default_prompt_embs = bool(cache_default_prompt_embs)
        self.offload_t5_after_prompt_cache = bool(offload_t5_after_prompt_cache)
        self.drop_video_prob = float(drop_video_prob)
        self.drop_t2v_prob = None if drop_t2v_prob is None else float(drop_t2v_prob)
        self.drop_i2v_prob = None if drop_i2v_prob is None else float(drop_i2v_prob)
        self.input_video_noise_strength = float(input_video_noise_strength)
        self.input_video_noise_random_max = int(input_video_noise_random_max)
        self.v2v_first_frame_noise_offset_steps = int(v2v_first_frame_noise_offset_steps)
        if self.v2v_first_frame_noise_offset_steps < 0:
            raise ValueError("v2v_first_frame_noise_offset_steps must be non-negative")
        self.v2v_target_latent_init_mode = v2v_target_latent_init_mode
        self.v2v_target_latent_init_std = float(v2v_target_latent_init_std)
        self.v2v_target_latent_noise_std = float(v2v_target_latent_noise_std)
        if self.camera_injection_mode == "rt_projector" and not self.use_perlayer_camera_control:
            raise ValueError("camera_injection_mode='rt_projector' requires --use_perlayer_camera_control.")
        self.task_to_loss = {
            "sft:data_process": lambda pipe, *args: args,
            "direct_distill:data_process": lambda pipe, *args: args,
            "sft": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "sft:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchSFTLoss(pipe, **inputs_shared, **inputs_posi),
            "sft:v2v": lambda pipe, inputs_shared, inputs_posi, inputs_nega: FlowMatchV2VLoss(pipe, **inputs_shared, **inputs_posi),
            "sft:trackjit": lambda pipe, inputs_shared, inputs_posi, inputs_nega: _track_jit_loss_fn(pipe, **inputs_shared, **inputs_posi),
            "direct_distill": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
            "direct_distill:train": lambda pipe, inputs_shared, inputs_posi, inputs_nega: DirectDistillLoss(pipe, **inputs_shared, **inputs_posi),
        }
        self.max_timestep_boundary = max_timestep_boundary
        self.min_timestep_boundary = min_timestep_boundary
        self.v2v_concat_mode = v2v_concat_mode
        self.v2v_channel_patch_embed_mode = v2v_channel_patch_embed_mode
        self.v2v_channel_condition_source = str(v2v_channel_condition_source)
        self.frame_independent_vae = bool(frame_independent_vae)
        self.frame_independent_rope_temporal_scale = float(frame_independent_rope_temporal_scale)
        # Backward-compatible: only set for frame-independent VAE when != 1.0.
        # Temporal-VAE runs keep the pretrained integer latent-frame RoPE even if
        # the env/config accidentally provides a non-default scale.
        if self.frame_independent_vae and abs(self.frame_independent_rope_temporal_scale - 1.0) > 1e-9:
            _dit = getattr(self.pipe, "dit", None)
            if _dit is not None:
                _dit.frame_independent_rope_temporal_scale = self.frame_independent_rope_temporal_scale
                print(f"✓ Temporal RoPE scaled by {self.frame_independent_rope_temporal_scale} "
                      f"(frame-independent prior alignment)")
        self.train_vae_decoder_final_layer = bool(train_vae_decoder_final_layer)
        self.use_wan_track_decoder_head = bool(use_wan_track_decoder_head)
        self._latest_log_metrics = {}
        if self.multimodality_tracking and str(self.v2v_concat_mode) == "frame":
            raise NotImplementedError(
                "multimodality_tracking with frame-wise concat is not implemented. Use v2v_concat_mode='width'."
            )

        # Initialize camera control components BEFORE switch_pipe_to_training_mode()
        # (because training mode switch needs to access these modules)
        for name in ("dit", "dit2"):
            model = getattr(self.pipe, name, None)
            if model is None:
                continue
            if hasattr(model, "set_v2v_channel_patch_embed_mode"):
                model.set_v2v_channel_patch_embed_mode(v2v_channel_patch_embed_mode)
            elif hasattr(model, "v2v_channel_patch_embed_mode"):
                setattr(model, "v2v_channel_patch_embed_mode", v2v_channel_patch_embed_mode)

            # Optional XYZ-video control: ensure control patch embedding exists BEFORE checkpoint loading / DDP wrapping.
            # This avoids creating parameters during forward and lets checkpoint weights load correctly.
            # Skip when xyz_video_condition_mode="none" — no control latents are produced, so embedding is unused.
            xyz_produces_latents = self.use_xyz_video_condition and self.xyz_video_condition_mode != "none"
            if (xyz_produces_latents or self.use_query_frame_impulse_condition) and hasattr(model, "ensure_control_patch_embedding"):
                n_controls = int(xyz_produces_latents) + int(self.use_query_frame_impulse_condition)
                vae_z = int(getattr(getattr(getattr(self.pipe, "vae", None), "model", None), "z_dim", 16))
                dit_in = int(getattr(model, "in_dim", vae_z))
                control_c = max(int(dit_in), int(vae_z) * max(1, n_controls))
                model.ensure_control_patch_embedding(in_channels=control_c)

            # Add control adapter for camera-conditioned training (NVS and/or tracking) if needed.
            # NOTE: direct_raymap_add mode can use either patchify or control_adapter (controlled by camera_plucker_encoder_mode)
            # rt_projector mode never uses SimpleAdapter
            should_init_camera_control_adapter = (
                ("nvs_video" in self.extra_inputs) or self.use_camera_motion_condition
            ) and self.camera_injection_mode != "rt_projector" and not (
                self.camera_injection_mode == "direct_raymap_add" and self.camera_plucker_encoder_mode == "patchify"
            )
            if should_init_camera_control_adapter:
                if self.camera_plucker_encoder_mode == "patchify":
                    from diffsynth.models.wan_video_camera_controller import (
                        initialize_camera_patchify_layers,
                        initialize_camera_patchify_plucker_encoder,
                    )

                    initialize_camera_patchify_layers(model, vae=self.pipe.vae, patch_size=(2, 2))
                    initialize_camera_patchify_plucker_encoder(model, init_zero=True)
                else:
                    if not hasattr(model, "control_adapter") or model.control_adapter is None:
                        from diffsynth.models.wan_video_camera_controller import initialize_camera_control_adapter

                        # Use shared function for camera control adapter initialization
                        initialize_camera_control_adapter(model, vae=self.pipe.vae, in_dim_control_adapter=24)

                    # Print confirmation message
                    if hasattr(model, "control_adapter") and model.control_adapter is not None:
                        # Auto-detect VAE spatial downsampling factor for logging
                        if hasattr(self.pipe, 'vae'):
                            vae = self.pipe.vae
                            if hasattr(vae, 'spatial_compression_ratio'):
                                downscale_factor = vae.spatial_compression_ratio
                            else:
                                downscale_factor = 16
                        else:
                            downscale_factor = 16
                        print(f"🎥 Initializing camera trajectory conditioning adapter on {name}")
                        print(f"  VAE spatial downsampling: {downscale_factor}x")

            # Add per-layer camera control components based on camera_injection_mode
            if self.use_perlayer_camera_control:
                if self.camera_injection_mode == "add":
                    # "add" mode: direct camera embedding addition (video4spatial_ttt-style)
                    from diffsynth.models.wan_video_camera_controller import initialize_perlayer_camera_adapter_projectors

                    # Initialize zero-initialized projectors for direct addition
                    initialize_perlayer_camera_adapter_projectors(model)

                    if hasattr(model, "blocks") and model.blocks is not None:
                        has_add_projectors = all(hasattr(block, "cam_add_projector") for block in model.blocks)
                        if has_add_projectors:
                            print(f"🎥 Initialized per-layer camera ADD projectors on {name}")
                            print(f"  camera_injection_mode: {self.camera_injection_mode}")
                            print(f"  Added cam_add_projector to {len(model.blocks)} blocks (zero-initialized)")
                elif self.camera_injection_mode == "direct_raymap_add":
                    # "direct_raymap_add" mode: per-layer cam_encoder + camera_projector
                    # Supports two Plücker encoder modes:
                    # - "patchify": patchify layers (24D→6D) + cam_encoder(6→dim) per-layer
                    # - "control_adapter": SimpleAdapter (24D→dim) + cam_encoder(dim→dim) per-layer
                    from diffsynth.models.wan_video_camera_controller import initialize_perlayer_camera_encoders

                    # Determine plucker_dim based on camera_plucker_encoder_mode
                    if self.camera_plucker_encoder_mode == "patchify":
                        # Patchify mode: extract 6D Plücker rays
                        from diffsynth.models.wan_video_camera_controller import initialize_camera_patchify_layers

                        # Initialize camera patchify layers FIRST (24D → 6D conversion)
                        # This must be done BEFORE DDP wrapping to avoid parameter creation during forward pass
                        initialize_camera_patchify_layers(model, vae=self.pipe.vae, patch_size=(2, 2))
                        plucker_dim = 6
                        encoder_desc = "patchify layers (24D → 6D)"
                    elif self.camera_plucker_encoder_mode == "control_adapter":
                        # Control adapter mode: SimpleAdapter already initialized above, outputs dim-dimensional features
                        if not hasattr(model, "control_adapter") or model.control_adapter is None:
                            raise RuntimeError(
                                "camera_plucker_encoder_mode='control_adapter' requires control_adapter to be initialized! "
                                "This should have been initialized above."
                            )
                        # Get model dimension
                        plucker_dim = int(getattr(model, "dim"))
                        encoder_desc = f"control_adapter (SimpleAdapter, 24D → {plucker_dim}D)"
                    else:
                        raise ValueError(
                            f"Unsupported camera_plucker_encoder_mode='{self.camera_plucker_encoder_mode}' for direct_raymap_add. "
                            f"Supported modes: 'patchify', 'control_adapter'"
                        )

                    # Initialize cam_encoder for each block
                    # Add camera_projector (ReCamMaster style) - this is now the default and REQUIRED
                    # add_projector = getattr(self, "use_perlayer_camera_projector", True)
                    add_projector = True # as in ReCamMaster style
                    initialize_perlayer_camera_encoders(model, plucker_dim=plucker_dim, add_projector=add_projector)

                    # Assert that required components exist
                    if hasattr(model, "blocks") and model.blocks is not None:
                        has_encoders = all(hasattr(block, "cam_encoder") for block in model.blocks)
                        has_projectors = all(hasattr(block, "camera_projector") for block in model.blocks)

                        assert has_encoders, "direct_raymap_add mode requires cam_encoder in all blocks!"
                        assert has_projectors, "direct_raymap_add mode requires camera_projector in all blocks (ReCamMaster style)!"

                        # Mode-specific assertions
                        if self.camera_plucker_encoder_mode == "patchify":
                            has_patchify = hasattr(model, "_camera_patchify_conv")
                            assert has_patchify, "direct_raymap_add with patchify mode requires _camera_patchify_conv!"
                        elif self.camera_plucker_encoder_mode == "control_adapter":
                            has_control_adapter = hasattr(model, "control_adapter") and model.control_adapter is not None
                            assert has_control_adapter, "direct_raymap_add with control_adapter mode requires control_adapter!"

                        print(f"🎥 Initialized per-layer camera ENCODERS on {name}")
                        print(f"  camera_injection_mode: {self.camera_injection_mode}")
                        print(f"  camera_plucker_encoder_mode: {self.camera_plucker_encoder_mode}")
                        print(f"  Plücker encoder: {encoder_desc}")
                        print(f"  Added cam_encoder to {len(model.blocks)} blocks ({plucker_dim}D → dim, zero-init)")
                        print(f"  Added camera_projector to {len(model.blocks)} blocks (identity-init, ReCamMaster style)")
                elif self.camera_injection_mode == "rt_projector":
                    # "rt_projector" mode: ReCamMaster-style per-layer projector + per-layer Linear RT encoder (no Plücker rays).
                    from diffsynth.models.wan_video_camera_controller import (
                        initialize_perlayer_camera_projectors,
                        initialize_perlayer_camera_pose_encoders,
                    )

                    initialize_perlayer_camera_projectors(model)
                    pose_dim = self.camera_pose_dim
                    if pose_dim is None:
                        pose_dim = 12 if str(self.camera_pose_mode).lower() == "raw" else 48
                    initialize_perlayer_camera_pose_encoders(model, pose_dim=int(pose_dim), init_scale=0.0)

                    if hasattr(model, "blocks") and model.blocks is not None:
                        has_projectors = all(hasattr(block, "camera_projector") for block in model.blocks)
                        has_pose_encoders = all(hasattr(block, "camera_pose_encoder") for block in model.blocks)
                        if has_projectors and has_pose_encoders:
                            print(f"🎥 Initialized per-layer RT PROJECTOR+ENCODER on {name}")
                            print(f"  camera_injection_mode: {self.camera_injection_mode}")
                            print(f"  Added camera_projector (identity) + camera_pose_encoder (Linear({pose_dim}→dim)) to {len(model.blocks)} blocks")
                else:
                    # "projector" mode (default): ReCamMaster-style with identity-initialized projector
                    from diffsynth.models.wan_video_camera_controller import initialize_perlayer_camera_projectors

                    # Initialize projectors for each DiT block
                    initialize_perlayer_camera_projectors(model)

                    if hasattr(model, "blocks") and model.blocks is not None:
                        has_projectors = all(hasattr(block, "camera_projector") for block in model.blocks)
                        if has_projectors:
                            print(f"🎥 Initialized per-layer camera PROJECTOR on {name}")
                            print(f"  camera_injection_mode: {self.camera_injection_mode}")
                            print(f"  Added camera_projector to {len(model.blocks)} blocks (identity-initialized)")

            # Optional Pre-DiT camera injection encoder (VideoX-Fun style).
            # Must be initialized BEFORE checkpoint loading so weights can be restored.
            if self.use_pre_dit_camera_injection:
                from diffsynth.models.wan_video_camera_controller import initialize_pre_dit_camera_encoder

                initialize_pre_dit_camera_encoder(model)
                if hasattr(model, "pre_dit_cam_encoder") and model.pre_dit_cam_encoder is not None:
                    print(f"🎥 Initialized pre-DiT camera encoder on {name}")

            # Optional "noise" camera encoder: inject camera features right after patch embedding (VideoX-Fun style).
            if self.use_noise_camera_injection:
                from diffsynth.models.wan_video_camera_controller import initialize_noise_camera_encoder

                initialize_noise_camera_encoder(model)
                if hasattr(model, "noise_cam_encoder") and model.noise_cam_encoder is not None:
                    print(f"🎥 Initialized noise camera encoder on {name}")

        # Load checkpoint AFTER camera control components are initialized
        # (so checkpoint weights can be loaded into control_adapter and camera_projector)
        _load_checkpoint_into_pipe(self.pipe, checkpoint_path=checkpoint_path, camera_injection_mode=camera_injection_mode)

        # Ensure domain_embedding has correct size BEFORE DDP wrapping
        # (needed when switching between RGB-only and multimodal training).
        # TrackJiT is a from-scratch single-stream predictor that does NOT use domain_embedding; creating
        # it would leave an unused trainable param -> DDP "parameter did not receive grad" crash. Skip it.
        if task != "sft:trackjit":
            from diffsynth.pipelines.wan_video_v2v import _ensure_domain_embedding
            num_domains = 3 if (self.multimodality_nvs or self.multimodality_tracking) else 2
            _ensure_domain_embedding(self.pipe.dit, num_domains=num_domains)

        # TrackCraft3r-faithful channel conditioning uses [RGB | Pj | target],
        # i.e. 3 latent-channel groups. Create the 3-modal patch embedding before
        # freeze/trainable selection so it can be trained and saved.
        if (
            str(self.v2v_concat_mode or "").strip().lower() == "channel"
            and str(self.v2v_channel_condition_source or "").strip().lower()
            in {"rgb_xyz_cat", "rgb|xyz", "rgb_xyz_concat"}
            and hasattr(self.pipe.dit, "_ensure_patch_embedding_multimodal")
        ):
            self.pipe.dit._ensure_patch_embedding_multimodal(3)

        # Training mode (after camera components are initialized and checkpoint loaded)
        self.switch_pipe_to_training_mode(
            pipe=self.pipe,
            trainable_models=trainable_models,
            lora_base_model=lora_base_model,
            lora_target_modules=lora_target_modules,
            lora_rank=lora_rank,
            lora_checkpoint=lora_checkpoint,
            lora_alpha=lora_alpha,
            preset_lora_path=preset_lora_path,
            preset_lora_model=preset_lora_model,
            task=task,
        )
        if getattr(self, "_track_jit_diffusion", False):
            # TrackJiT is from-scratch -> ALL its params train full-rank (no LoRA). Force it on regardless
            # of the freeze/LoRA logic above, and assert no LoRA leaked into the predictor.
            n_lora = sum(1 for name, _ in self.pipe.dit.named_parameters() if "lora" in name.lower())
            if n_lora:
                raise RuntimeError(
                    f"TrackJiT must train full-rank but {n_lora} LoRA params were injected into the predictor. "
                    "Disable LoRA for sft:trackjit (no --lora_base_model / lora_rank targeting dit)."
                )
            n_train = 0
            for _, p in self.pipe.dit.named_parameters():
                p.requires_grad_(True); n_train += p.numel()
            print(f"[TrackJiT] full-rank trainable predictor params={n_train/1e6:.1f}M; VDM featurizer frozen.")
        # MMDiT: the suffix LoRA (q,k,v,o,ffn.0,ffn.2) injects on BOTH `blocks` and
        # `track_stream_blocks` (incl. cross_attn). FREEZE the RGB-stream LoRA + track cross-attn LoRA
        # so only the cloned track self-attn/FFN trains. This must run AFTER
        # switch_pipe_to_training_mode(), because that is where PEFT injects LoRA.
        if str(track_dual_stream_mode).lower() == "mmdit":
            for name, p in self.pipe.dit.named_parameters():
                if "lora" not in name.lower() or not p.requires_grad:
                    continue
                is_rgb = "track_stream_blocks" not in name and ".blocks." in ("." + name)
                is_track_xattn = "track_stream_blocks" in name and "cross_attn" in name
                if is_rgb or is_track_xattn:
                    p.requires_grad_(False)
            track_lora = rgb_lora = track_xattn_lora = 0
            for name, p in self.pipe.dit.named_parameters():
                if "lora" not in name.lower() or not p.requires_grad:
                    continue
                if "track_stream_blocks" in name:
                    if "cross_attn" in name:
                        track_xattn_lora += 1
                    else:
                        track_lora += 1
                elif ".blocks." in ("." + name):
                    rgb_lora += 1
            if track_lora <= 0 or rgb_lora != 0 or track_xattn_lora != 0:
                raise RuntimeError(
                    "MMDiT LoRA target contract failed: expected trainable LoRA only under "
                    "track_stream_blocks self-attn/FFN. "
                    f"Got track_lora={track_lora}, rgb_lora={rgb_lora}, "
                    f"track_cross_attn_lora={track_xattn_lora}."
                )
            print(
                "[MMDiT] LoRA target verified: "
                f"track self-attn/FFN LoRA={track_lora}, RGB LoRA={rgb_lora}, "
                f"track cross-attn LoRA={track_xattn_lora}."
            )
        _load_vae_params_from_trainable_checkpoint(self.pipe, lora_checkpoint)

    @torch.no_grad()
    def _setup_prompt_emb_cache(self, prompt_texts: list[str], offload_t5_to_cpu: bool) -> None:
        if self.pipe.tokenizer is None or self.pipe.text_encoder is None:
            raise RuntimeError("--cache_default_prompt_embs requires tokenizer and text_encoder to be loaded")
        unit = next((u for u in self.pipe.units if u.__class__.__name__ == "WanVideoUnit_PromptEmbedder"), None)
        if unit is None:
            raise RuntimeError("WanVideoUnit_PromptEmbedder not found; cannot cache prompt embeddings")

        prompt_texts = list(dict.fromkeys([""] + [str(text) for text in prompt_texts if text is not None]))
        self.pipe.load_models_to_device(["text_encoder"])
        cache = {}
        for prompt in prompt_texts:
            emb = unit.encode_prompt(self.pipe, prompt)
            cache[prompt] = emb.detach().to(dtype=torch.bfloat16, device="cpu")
        self.pipe.precomputed_prompt_embs = cache
        print(f"✓ Cached {len(cache)} T5 prompt embeddings before training")

        if offload_t5_to_cpu:
            self.pipe.text_encoder.to("cpu")
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("✓ Offloaded T5 text_encoder to CPU after prompt cache")

    def parse_extra_inputs(self, data, extra_inputs, inputs_shared):
        for extra_input in extra_inputs:
            # if extra_input == "input_image":
            #     inputs_shared["input_image"] = data["video"][0]
            # elif extra_input == "end_image":
            #     inputs_shared["end_image"] = data["video"][-1]
            # elif extra_input == "reference_image" or extra_input == "vace_reference_image":
            #     inputs_shared[extra_input] = data[extra_input][0]
            if extra_input == "depth_normalized":
                # For v2v training: `disp_video` is the target modality video (e.g. disparity/depth).
                # Keep it as a list of PIL Images (same format as `video`).
                inputs_shared["depth_video"] = data[extra_input]
            elif extra_input == "nvs_video":
                # For NVS training: `nvs_video` is the target RGB video to be synthesized
                # with camera control. Set it as disp_video for the training pipeline.
                inputs_shared["nvs_video"] = data[extra_input]
            elif extra_input == "target_depth_video":
                # For multi-modality NVS training: target depth video
                # Will be encoded separately and concatenated with RGB
                inputs_shared["depth_video"] = data[extra_input]
            elif extra_input == "track":
                # Track is the target modality for VDPM training.
                # Also pass through its validity mask when available so the VAE unit can
                # do sequence-wise normalization using valid pixels only.
                track_tensor = data[extra_input]
                track_mask = data.get("track_valid_mask", None)
                # Optional sparse-supervision calibration: subsample the valid mask to a
                # target density and inpaint the dropped pixels for VAE-friendliness.
                # See docs/2026-05-14_trackcraft3r_sparse_supervision_mechanism.md.
                density = float(getattr(self, "track_supervision_subsample_density", 1.0))
                inpaint_mode = str(getattr(self, "track_supervision_inpaint_mode", "nearest")).strip().lower()
                sampling_mode = str(getattr(self, "track_supervision_sampling_mode", "random"))
                mask_only_modes = {"dynamic_mask", "dynamic_motion"}
                gaussian_fill_modes = {"gaussian", "isotropic_gaussian", "noise", "random"}
                use_mask_only_supervision = sampling_mode in mask_only_modes and data.get("track_supervision_sampling_mask", None) is not None
                # Data-driven: only gaussian-fill when the tracking valid_mask ACTUALLY has invalid
                # pixels (sparse data e.g. synthverse). Dense data (kubric, all-valid) -> nothing to
                # fill -> skip entirely. One config (inpaint=gaussian) then works for all datasets.
                _has_invalid = (track_mask is not None) and bool((~track_mask.bool()).any())
                use_gaussian_invalid_fill = inpaint_mode in gaussian_fill_modes and _has_invalid
                if self.training and (density < 1.0 or use_mask_only_supervision or use_gaussian_invalid_fill):
                    from diffsynth.diffusion.track_subsample import apply_track_subsample_and_inpaint
                    qfi = data.get("track_query_idx", 0)
                    if torch.is_tensor(qfi):
                        qfi = int(qfi.flatten()[0].item())
                    track_tensor, track_mask = apply_track_subsample_and_inpaint(
                        track=track_tensor,
                        track_valid_mask=track_mask,
                        density=density,
                        inpaint_mode=inpaint_mode,
                        gaussian_std=float(getattr(self, "track_supervision_gaussian_std", 1.0)),
                        query_frame_idx=int(qfi),
                        sampling_mask=data.get("track_supervision_sampling_mask", None),
                        sampling_mode=sampling_mode,
                    )
                inputs_shared["track"] = track_tensor
                if track_mask is not None:
                    inputs_shared["track_valid_mask"] = track_mask
                if "common_scale" in data:
                    inputs_shared["common_scale"] = data["common_scale"]
                if "track_motion_score" in data:
                    inputs_shared["track_motion_score"] = data["track_motion_score"]
                if "track_motion_weight_mask" in data:
                    inputs_shared["track_motion_weight_mask"] = data["track_motion_weight_mask"]
                if "loss_weight" in data:
                    inputs_shared["loss_weight"] = data["loss_weight"]
                if "is_dense" in data:
                    inputs_shared["is_dense"] = data["is_dense"]
            elif extra_input == "track_video":
                # Secondary tracking target for joint diffusion:
                # [source_rgb | track_residual | track_video]
                if "track_video_latents" in data:
                    inputs_shared["track_video_latents"] = data["track_video_latents"]
                elif extra_input in data:
                    inputs_shared["track_video"] = data[extra_input]
                else:
                    raise KeyError(
                        "extra_inputs includes track_video but the sample provides "
                        "neither track_video nor track_video_latents"
                    )
                if "track_video_valid_mask" in data:
                    inputs_shared["track_video_valid_mask"] = data["track_video_valid_mask"]
                # Preloaded frame0-colorized track videos may already be normalized to [-1,1].
                # Forward this flag so WanVideoUnit_TrackVideoSecondary can skip normalization.
                if "track_video_prenormalized" in data:
                    tv_prenorm = data["track_video_prenormalized"]
                    if torch.is_tensor(tv_prenorm):
                        tv_prenorm = bool(tv_prenorm.detach().cpu().bool().any().item())
                    else:
                        tv_prenorm = bool(tv_prenorm)
                    inputs_shared["track_video_prenormalized"] = tv_prenorm
                # Depth video raw flag: tells pipeline to apply log+percentile normalization
                if "depth_video_raw" in data:
                    dv_raw = data["depth_video_raw"]
                    inputs_shared["depth_video_raw"] = bool(dv_raw.item() if torch.is_tensor(dv_raw) else dv_raw)
            else:
                inputs_shared[extra_input] = data[extra_input]

        # Sample-level explicit-loss metadata is optional and orthogonal to
        # `extra_inputs`. Keep default behavior when old datasets do not emit it.
        if "loss_weight" in data and "loss_weight" not in inputs_shared:
            inputs_shared["loss_weight"] = data["loss_weight"]
        if "is_dense" in data and "is_dense" not in inputs_shared:
            inputs_shared["is_dense"] = data["is_dense"]

        # Handle camera control for NVS training (paired video mode)
        # If both source and target cameras are present, add them to inputs
        if "source_camera" in data and "target_camera" in data:
            inputs_shared["source_camera"] = data["source_camera"]
            inputs_shared["target_camera"] = data["target_camera"]

        return inputs_shared

    def get_pipeline_inputs(self, data):
        # CFG text dropout: randomly replace prompt with empty string during training
        # This enables classifier-free guidance at inference time (following ControlNet training)
        import random
        prompt = data["prompt"]
        prompt_emb = data["prompt_emb"] if "prompt_emb" in data else None
        if self.training and random.random() < self.drop_text_prob:
            prompt = [""] * len(prompt) if isinstance(prompt, (list, tuple)) else ""
            prompt_emb = None

        # CFG-style camera conditioning dropout: zero out camera scale so features vanish
        camera_scale = self.camera_condition_scale
        if self.training and self.camera_condition_cfg_dropout_prob > 0:
            if random.random() < self.camera_condition_cfg_dropout_prob:
                camera_scale = 0.0

        def _batch_scalar(value, default=None):
            if value is None:
                return default
            if torch.is_tensor(value):
                if value.numel() == 0:
                    return default
                return value.detach().flatten()[0].item()
            if isinstance(value, (list, tuple)):
                return _batch_scalar(value[0], default) if value else default
            return value

        inputs_posi = {"prompt": prompt, "prompt_emb": prompt_emb}
        inputs_nega = {"negative_prompt_emb": None}
        input_latents = data.get("input_latents")
        input_video = data.get("video")
        if input_latents is not None:
            height = int(_batch_scalar(data.get("height"), 0))
            width = int(_batch_scalar(data.get("width"), 0))
            num_frames = int(_batch_scalar(data.get("num_frames"), 0))
            if min(height, width, num_frames) <= 0:
                raise ValueError(
                    "Cached V2V samples require positive height, width, and num_frames"
                )
        else:
            if input_video is None:
                raise KeyError("V2V sample requires either video or input_latents")
            shape_video = input_video[0] if (
                isinstance(input_video, (list, tuple))
                and len(input_video) > 0
                and isinstance(input_video[0], (list, tuple))
            ) else input_video
            height = shape_video[0].size[1]
            width = shape_video[0].size[0]
            num_frames = len(shape_video)
        inputs_shared = {
            # Assume you are using this pipeline for inference,
            # please fill in the input parameters.
            "input_video": input_video,
            "input_latents": input_latents,
            "height": height,
            "width": width,
            "num_frames": num_frames,
            "sample_info": data.get("info-dataset_label_instance", ""),
            "dataset_label": data.get("dataset_label", ""),
            # Dropout augmentation parameters (passed to pipeline units)
            "drop_video_prob": self.drop_video_prob,
            "drop_t2v_prob": self.drop_t2v_prob,
            "drop_i2v_prob": self.drop_i2v_prob,
            "input_video_noise_strength": self.input_video_noise_strength,
            "input_video_noise_random_max": self.input_video_noise_random_max,
            "v2v_target_latent_init_mode": self.v2v_target_latent_init_mode,
            "v2v_target_latent_init_std": self.v2v_target_latent_init_std,
            "v2v_target_latent_noise_std": self.v2v_target_latent_noise_std,
            "v2v_first_frame_noise_offset_steps": self.v2v_first_frame_noise_offset_steps,
            # Please do not modify the following parameters
            # unless you clearly know what this will cause.
            "cfg_scale": 1,
            "tiled": False,
            "rand_device": self.pipe.device,
            "use_gradient_checkpointing": self.use_gradient_checkpointing,
            "use_gradient_checkpointing_offload": self.use_gradient_checkpointing_offload,
            "cfg_merge": False,
            "vace_scale": 1,
            "use_perlayer_camera_control": self.use_perlayer_camera_control,
            "use_pre_dit_camera_injection": self.use_pre_dit_camera_injection,
            "use_noise_camera_injection": self.use_noise_camera_injection,
            "pre_dit_noise_injection_std": self.pre_dit_noise_injection_std,
            "camera_condition_scale": camera_scale,
            "camera_injection_mode": self.camera_injection_mode,  # "projector" or "add" or "direct_raymap_add"
            "camera_pose_mode": self.camera_pose_mode,
            "camera_pose_frame_stride": self.camera_pose_frame_stride,
            "use_domain_embedding": (not getattr(self, "recammaster_compat", False)),
            "camera_plucker_encoder_mode": self.camera_plucker_encoder_mode,  # "patchify" or "control_adapter"
            "camera_targets_only": self.camera_targets_only,
            "max_timestep_boundary": self.max_timestep_boundary,
            "min_timestep_boundary": self.min_timestep_boundary,
            "v2v_concat_mode": self.v2v_concat_mode if self.task == "sft:v2v" else None,
            "v2v_channel_condition_source": self.v2v_channel_condition_source,
            "frame_independent_vae": self.frame_independent_vae,
            "multimodality_nvs": self.multimodality_nvs,
            "multimodality_tracking": self.multimodality_tracking,
            "debug_onehot_camera": self.debug_onehot_camera,
            "trajectory_pair_index": _batch_scalar(data.get("trajectory_pair_index", 0), 0),  # For debug one-hot embeddings
            "track_xyz_normalization": self.track_xyz_normalization,
            "residual_signed_log_ratio": self.residual_signed_log_ratio,
            "track_xyz_quantile_low": self.track_xyz_quantile_low,
            "track_xyz_quantile_high": self.track_xyz_quantile_high,
            "use_xyz_video_condition": self.use_xyz_video_condition,
            "xyz_video_condition_scale": self.xyz_video_condition_scale,
            "xyz_video_condition_mode": self.xyz_video_condition_mode,
            "xyz_video_condition_cfg_dropout_prob": self.xyz_video_condition_cfg_dropout_prob,
            "use_query_frame_impulse_condition": self.use_query_frame_impulse_condition,
            "track_query_idx": _batch_scalar(data.get("track_query_idx", 0), 0),
            "track_query_segm": data["track_query_segm"] if "track_query_segm" in data else None,
            "predict_track_residual": bool(_batch_scalar(data.get("predict_track_residual", self.predict_track_residual), self.predict_track_residual)),
            "residual_zero_center_normalization": self.residual_zero_center_normalization,
            "residual_linear_normalization": self.residual_linear_normalization,
            "residual_asinh_normalization": self.residual_asinh_normalization,
            "residual_asinh_tau": self.residual_asinh_tau,
            "residual_asinh_range": self.residual_asinh_range,
            "residual_log_scale_factor": self.residual_log_scale_factor,
            "explicit_motion_loss_weight": self.explicit_motion_loss_weight,
            "explicit_motion_loss_space": self.explicit_motion_loss_space,
            "explicit_motion_loss_latent_source": self.explicit_motion_loss_latent_source,
            "explicit_motion_loss_type": self.explicit_motion_loss_type,
            "explicit_motion_smooth_l1_beta": self.explicit_motion_smooth_l1_beta,
            "explicit_motion_lpips_weight": self.explicit_motion_lpips_weight,
            "explicit_motion_loss_target_gain": self.explicit_motion_loss_target_gain,
            "explicit_motion_loss_target_scale_mode": self.explicit_motion_loss_target_scale_mode,
            "explicit_motion_loss_target_metric_scale_m": self.explicit_motion_loss_target_metric_scale_m,
            "explicit_motion_loss_condition_scale_mode": self.explicit_motion_loss_condition_scale_mode,
            "explicit_motion_loss_condition_scale_quantile": self.explicit_motion_loss_condition_scale_quantile,
            "explicit_motion_loss_condition_scale_multiplier": self.explicit_motion_loss_condition_scale_multiplier,
            "explicit_motion_loss_condition_scale_min": self.explicit_motion_loss_condition_scale_min,
            "explicit_motion_loss_condition_scale_max": self.explicit_motion_loss_condition_scale_max,
            "explicit_motion_loss_normalized_delta_clip_target": self.explicit_motion_loss_normalized_delta_clip_target,
            "explicit_motion_loss_snr_weight": self.explicit_motion_loss_snr_weight,
            "explicit_motion_loss_snr_sigmoid": self.explicit_motion_loss_snr_sigmoid,
            "explicit_motion_loss_snr_sigmoid_a": self.explicit_motion_loss_snr_sigmoid_a,
            "explicit_motion_loss_snr_sigmoid_b": self.explicit_motion_loss_snr_sigmoid_b,
            "explicit_motion_loss_decode_checkpoint": self.explicit_motion_loss_decode_checkpoint,
            "explicit_motion_loss_skip_decode_clamp": self.explicit_motion_loss_skip_decode_clamp,
            "explicit_motion_loss_decode_chunk_size": self.explicit_motion_loss_decode_chunk_size,
            "track_pixel_token_diffusion": self.track_pixel_token_diffusion,
            "track_pixel_token_patch_size": self.track_pixel_token_patch_size,
            "track_pixel_token_temporal_compression": self.track_pixel_token_temporal_compression,
            "track_jit_vdm_layer": self.track_jit_vdm_layer,
            "track_jit_cached_feature_root": self.track_jit_cached_feature_root,
            "track_jit_cached_feature_key": self.track_jit_cached_feature_key,
            "track_jit_schedule": self.track_jit_schedule,
            "track_jit_t_lognorm_mu": self.track_jit_t_lognorm_mu,
            "track_jit_t_lognorm_sigma": self.track_jit_t_lognorm_sigma,
            "track_jit_zero_t_prob": self.track_jit_zero_t_prob,
            "track_jit_target_modality": self.track_jit_target_modality,
            "track_jit_num_queries": self.track_jit_num_queries,
            "track_jit_regression": self.track_jit_regression,
            "track_jit_train_dyn_only": self.track_jit_train_dyn_only,
            "track_jit_fixed_query_points": self.track_jit_fixed_query_points,
            "track_jit_fixed_query_seed": self.track_jit_fixed_query_seed,
            "track_jit_hard_query_ratio": self.track_jit_hard_query_ratio,
            "track_jit_hard_query_percentile": self.track_jit_hard_query_percentile,
            "track_jit_motion_loss_weight": self.track_jit_motion_loss_weight,
            "track_jit_temporal_loss_weight": self.track_jit_temporal_loss_weight,
            "track_jit_cfg_dropout_prob": self.track_jit_cfg_dropout_prob,
            "track_jit_eval_query_chunk": self.track_jit_eval_query_chunk,
            "track_jit_modality_forcing": self.track_jit_modality_forcing,
            "track_jit_supervise_all_pixels": self.track_jit_supervise_all_pixels,
            "track_jit_use_local_rgb_vdm_condition": self.track_jit_use_local_rgb_vdm_condition,
            "track_jit_query_local_rgb_patch": self.track_jit_query_local_rgb_patch,
            "track_decoder_num_layers": self.track_decoder_num_layers,
            "track_timestep_shift": self.track_timestep_shift,
            "track_noise_scale": self.track_noise_scale,
            "explicit_motion_loss_decoder_type": self.explicit_motion_loss_decoder_type,
            "track_pixel_detokenizer_patch_size": self.track_pixel_detokenizer_patch_size,
            "track_pixel_detokenizer_hidden_dim": self.track_pixel_detokenizer_hidden_dim,
            "track_pixel_detokenizer_num_heads": self.track_pixel_detokenizer_num_heads,
            "track_pixel_detokenizer_dropout": self.track_pixel_detokenizer_dropout,
            "explicit_motion_loss_motion_weight_mode": self.explicit_motion_loss_motion_weight_mode,
            "explicit_motion_loss_motion_weight_scale": self.explicit_motion_loss_motion_weight_scale,
            "explicit_motion_loss_motion_weight_max": self.explicit_motion_loss_motion_weight_max,
            "explicit_motion_loss_motion_weight_power": self.explicit_motion_loss_motion_weight_power,
            "explicit_motion_loss_motion_weight_norm_stat": self.explicit_motion_loss_motion_weight_norm_stat,
            "explicit_motion_loss_confidence_mode": self.explicit_motion_loss_confidence_mode,
            "explicit_motion_loss_confidence_alpha": self.explicit_motion_loss_confidence_alpha,
            "explicit_motion_loss_confidence_valid_range": self.explicit_motion_loss_confidence_valid_range,
            "explicit_motion_loss_confidence_hard_max": self.explicit_motion_loss_confidence_hard_max,
            "latent_diffusion_loss_weight": self.latent_diffusion_loss_weight,
            "explicit_motion_loss_timestep_weight_mode": self.explicit_motion_loss_timestep_weight_mode,
            "explicit_motion_loss_velocity_equiv_eps": self.explicit_motion_loss_velocity_equiv_eps,
            "normalize_track_with_xyz_cond_stats": self.normalize_track_with_xyz_cond_stats,
            "track_video_prenormalized_signed_log": self.prenormalized_track_video_signed_log,
        }
        if "__track4d_validation_timestep_id" in data:
            inputs_shared["timestep_id_override"] = int(data["__track4d_validation_timestep_id"])
        if data.get("__track4d_is_validation") and self.validation_in_explicit_3d_space:
            inputs_shared["explicit_motion_loss_weight"] = 1.0
            inputs_shared["latent_diffusion_loss_weight"] = 0.0
            # Neutralize spatial motion reweighting during validation so every run
            # (track_motion / none) reports the SAME plain unweighted 3D decode MSE.
            # Otherwise track_motion runs inflate their loss by the mean pixel weight
            # and are not comparable to none runs.
            inputs_shared["explicit_motion_loss_motion_weight_mode"] = "none"
            # Validation must be comparable across training spaces:
            # - normalized_delta trains in residual/condition_scale space
            # - direct trains in residual/common_scale space
            # - scaled trains after inverse residual normalization
            # Force the reported validation/loss to be the final residual-space
            # MSE (/common_scale), matching the residual-motion eval metrics.
            inputs_shared["explicit_motion_loss_force_scaled_metric"] = True
        if "track_video_loss_mask" in data:
            inputs_shared["track_video_loss_mask"] = data["track_video_loss_mask"]
        if "track_loss_mask" in data:
            inputs_shared["track_loss_mask"] = data["track_loss_mask"]
        if self.use_xyz_video_condition:
            if "xyz_video_cond" not in data:
                raise KeyError("use_xyz_video_condition=True but dataset sample is missing key 'xyz_video_cond'")
            inputs_shared["xyz_video_cond"] = data["xyz_video_cond"]
            if "xyz_video_valid_mask" in data:
                inputs_shared["xyz_video_valid_mask"] = data["xyz_video_valid_mask"]
        inputs_shared = self.parse_extra_inputs(data, self.extra_inputs, inputs_shared)
        return inputs_shared, inputs_posi, inputs_nega

    def forward(self, data, inputs=None):
        # Handle both list and dict inputs (collate function may return either)
        if isinstance(data, list):
            if len(data) != 1:
                raise ValueError(
                    "WanTrainingModule received an uncollated multi-sample list. "
                    "Use wan_collate_fn so no V2V samples are silently dropped."
                )
            data = data[0]
        # st()
        if inputs is None: inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        # Cached TrackJiT: bypass the pipeline units. They build prompt context (needs the tokenizer/T5
        # we intentionally don't load) and the RGB VAE latent — FlowMatchTrackJiTLoss needs NEITHER (it
        # uses precomputed VDM features + the pixel-space track/xyz target, all already in inputs_shared).
        # Without this bypass the prompt-embedder unit calls pipe.tokenizer(None) -> NoneType not callable.
        _cached_trackjit = self.task == "sft:trackjit" and bool(str(getattr(self, "track_jit_cached_feature_root", "")).strip())
        profile_units = bool(normalize_optional_profiler_dir())
        if not _cached_trackjit:
            for unit in self.pipe.units:
                if profile_units:
                    with torch.profiler.record_function(f"pipeline_unit::{unit.__class__.__name__}"):
                        inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
                else:
                    inputs = self.pipe.unit_runner(unit, self.pipe, *inputs)
        if profile_units:
            with torch.profiler.record_function(f"training_loss::{self.task}"):
                loss_or_tuple = self.task_to_loss[self.task](self.pipe, *inputs)
        else:
            loss_or_tuple = self.task_to_loss[self.task](self.pipe, *inputs)
        if isinstance(loss_or_tuple, tuple):
            loss, metrics = loss_or_tuple
            self._latest_log_metrics = metrics if isinstance(metrics, dict) else {}
        else:
            loss = loss_or_tuple
            self._latest_log_metrics = {}
        return loss

    @torch.no_grad()
    def sample_track(self, data, num_steps: int = 50, cfg_scale: float = 1.0, dyn_only: bool = False,
                     dyn_all_fg: bool = False, sparse_valid: bool = False, progress: bool = False,
                     teacher_ts: str = "", sample_method: str = "euler", clamp_query_frame: bool = False,
                     bg_square: bool = False, bg_square_size: int = 64, bg_square_count: int = 1):
        """Reverse-diffusion sample + decode a 3D track (TrackJiT/TrackMMJiT). Reuses the SAME input prep
        as forward(), then runs the JiT sampler instead of the one-step loss. Returns the sampler dict
        (pred_abs/gt_abs/pred_ratio/gt_ratio/valid/epe). cfg_scale>1 enables classifier-free guidance
        (only meaningful if trained with track_jit_cfg_dropout_prob>0)."""
        from diffsynth.diffusion.track_jit_loss import FlowMatchTrackJiTSample
        if isinstance(data, list):
            data = data[0]
        inputs = self.get_pipeline_inputs(data)
        inputs = self.transfer_data_to_device(inputs, self.pipe.device, self.pipe.torch_dtype)
        inputs_shared, inputs_posi = inputs[0], inputs[1]
        inputs_shared["track_jit_sample_cfg_scale"] = float(cfg_scale)
        inputs_shared["track_jit_sample_dyn_only"] = bool(dyn_only)   # fast: query only moving-object pixels
        inputs_shared["track_jit_sample_dyn_all_fg"] = bool(dyn_all_fg)   # dense scatter of all selected FG pixels
        inputs_shared["track_jit_sample_bg_square"] = bool(bg_square)
        inputs_shared["track_jit_sample_bg_square_size"] = int(bg_square_size)
        inputs_shared["track_jit_sample_bg_square_count"] = int(bg_square_count)
        inputs_shared["track_jit_sample_sparse_valid"] = bool(sparse_valid)   # d4rt-style: query only valid GT pts
        inputs_shared["track_jit_sample_progress"] = bool(progress)
        inputs_shared["track_jit_sample_teacher_ts"] = str(teacher_ts or "")
        inputs_shared["track_jit_sample_method"] = str(sample_method or "euler")
        inputs_shared["track_jit_sample_clamp_query_frame"] = bool(clamp_query_frame)
        # Always make raw RGB available for the strip viz. Prefer the dataset's `video` over `input_video`,
        # because the latter may be preprocessed/packed in configs where the mature strip writer expects TCHW.
        _vid = data.get("video") if isinstance(data, dict) else None
        if _vid is not None:
            inputs_shared["video"] = _vid
        if str(getattr(self, "track_jit_arch", "")).lower() == "jointjit":
            # joint depth+track: modality-forcing sampler (mode joint / d2t / t2d -> one model, three tasks)
            from diffsynth.modality_forcing.sample import FlowMatchJointSample
            _mode = str(getattr(self, "track_jit_sample_mode", "joint") or "joint")
            return FlowMatchJointSample(self.pipe, num_steps=int(num_steps), mode=_mode, **inputs_shared, **inputs_posi)
        return FlowMatchTrackJiTSample(self.pipe, num_steps=int(num_steps), **inputs_shared, **inputs_posi)

    def consume_latest_log_metrics(self):
        metrics = self._latest_log_metrics
        self._latest_log_metrics = {}
        return metrics


def worker_init_fn(worker_id):
    """
    Worker initialization function for DataLoader multiprocessing.
    Seeds each worker with a unique random seed to ensure different data sampling.
    Must be defined at module level for pickling with spawn context.
    """
    import random
    import numpy as np
    # Use worker_id + global seed to create unique seed per worker
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed + worker_id)
    random.seed(worker_seed + worker_id)


def wan_parser():
    parser = argparse.ArgumentParser(description="Simple example of a training script.")
    parser = add_general_config(parser)
    parser = add_video_size_config(parser)
    parser.add_argument("--tokenizer_path", type=str, default=None, help="Path to tokenizer.")
    parser.add_argument("--audio_processor_path", type=str, default=None, help="Path to the audio processor. If provided, the processor will be used for Wan2.2-S2V model.")
    parser.add_argument("--max_timestep_boundary", type=float, default=1.0, help="Max timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).")
    parser.add_argument("--min_timestep_boundary", type=float, default=0.0, help="Min timestep boundary (for mixed models, e.g., Wan-AI/Wan2.2-I2V-A14B).")
    parser.add_argument("--initialize_model_on_cpu", default=False, action="store_true", help="Whether to initialize models on CPU.")

    # Stream3R dataset options
    parser.add_argument("--use_stream3r_data", default=False, action="store_true", help="Use Stream3R multi-view dataset instead of UnifiedDataset.")
    parser.add_argument("--stream3r_data_config", type=str, default=None, help="Path to Stream3R dataset YAML config file.")
    parser.add_argument(
        "--precomputed_v2v_latent_root",
        type=str,
        default=None,
        help="Strict paired source-RGB/corrected-NCMV safetensors root; bypasses video decode and VAE encode.",
    )
    parser.add_argument("--precomputed_v2v_batch_size", type=int, default=1)
    parser.add_argument("--precomputed_v2v_expected_samples", type=int, default=0)
    parser.add_argument("--precomputed_v2v_limit", type=int, default=0)
    parser.add_argument(
        "--precomputed_v2v_ncmv_format_version",
        type=str,
        default="track4d_ncmv_video_cache_v3",
    )
    parser.add_argument(
        "--precomputed_v2v_ncmv_normalization",
        type=str,
        default="query_frame_bbox_minmax",
    )
    parser.add_argument(
        "--precomputed_v2v_ncmv_cdf_lut_sha256",
        type=str,
        default="",
    )
    parser.add_argument(
        "--precomputed_v2v_cache_num_frames",
        type=int,
        default=0,
        help="On-disk cache frame count; defaults to --num_frames for the fixed-window contract.",
    )
    parser.add_argument(
        "--precomputed_v2v_random_temporal_window",
        default=False,
        action="store_true",
        help="Randomly slice a matched 4k+1 temporal window from each longer cached pair per access.",
    )
    parser.add_argument(
        "--precomputed_v2v_condition_dropout_prob",
        type=float,
        default=0.0,
        help="Probability of zeroing only the source RGB latent for source-only CFG training; target NCMV and text stay fixed.",
    )
    parser.add_argument(
        "--stream3r_fixed_length",
        default=False,
        action="store_true",
        help="Force Stream3R sampler to always return dataset.num_views (no random variable nview).",
    )
    parser.add_argument("--stream3r_default_prompt", type=str, default="Output a video that assigns each 3D location in the world a consistent color.", help="Default prompt for Stream3R data.")
    parser.add_argument("--nvs_default_prompt", type=str, default="Output a video that follows the content of the input video but pose of the condition pose.", help="Default prompt for Stream3R data.")
    parser.add_argument(
        "--cache_default_prompt_embs",
        default=False,
        action="store_true",
        help="Precompute the empty/default prompt T5 embeddings once at training init and reuse them.",
    )
    parser.add_argument(
        "--offload_t5_after_prompt_cache",
        default=False,
        action="store_true",
        help="Move the T5 text encoder to CPU after --cache_default_prompt_embs precomputes fixed prompts.",
    )

    parser.add_argument(
        "--precomputed_prompt_context",
        type=str,
        default="",
        help="Strict BF16 shared prompt context safetensor; when set, skip loading T5/tokenizer.",
    )
    # Depth processing mode
    parser.add_argument(
        "--stream3r_depth_mode",
        type=str,
        choices=["disparity", "depth", "log_depth"],
        default=None,
        help="Depth processing mode: 'disparity' (1/depth), 'depth' (direct), or 'log_depth' (log-space for Depth Anything 3). "
             "If not specified, uses --stream3r_depth_to_disparity for backward compatibility."
    )
    parser.add_argument(
        "--logdepth_stats_path",
        type=str,
        default=None,
        help="Path to JSON file with global log-depth statistics (required when --stream3r_depth_mode=log_depth). "
             "Generated by compute_logdepth_stats.py."
    )
    parser.add_argument(
        "--prediction_type",
        type=str,
        default=None,
        choices=["depth", "pointmap"],
        help="Prediction type: 'depth' for depth/disparity prediction, 'pointmap' for 3D point map prediction. "
             "If not specified, inferred from --extra_inputs ('pointmap' or 'track' in extra_inputs -> pointmap, otherwise depth)."
    )

    # Legacy flags (deprecated in favor of --stream3r_depth_mode)
    depth_group = parser.add_mutually_exclusive_group()
    depth_group.add_argument("--stream3r_depth_to_disparity", dest="stream3r_depth_to_disparity", action="store_true", help="[DEPRECATED] Convert depth to disparity (inverse depth, 1/depth). Use --stream3r_depth_mode=disparity instead.")
    depth_group.add_argument("--no_stream3r_depth_to_disparity", dest="stream3r_depth_to_disparity", action="store_false", help="[DEPRECATED] Use depth directly. Use --stream3r_depth_mode=depth instead.")
    parser.set_defaults(stream3r_depth_to_disparity=True)

    norm_group = parser.add_mutually_exclusive_group()
    norm_group.add_argument("--stream3r_normalize_depth", dest="stream3r_normalize_depth", action="store_true", help="Per-sequence normalize disp/depth to [-1, 1] (default).")
    norm_group.add_argument("--no_stream3r_normalize_depth", dest="stream3r_normalize_depth", action="store_false", help="Skip per-sequence normalization; still maps disp [0,1] -> [-1,1].")
    parser.set_defaults(stream3r_normalize_depth=True)

    # Paired video NVS training options
    parser.add_argument("--use_paired_video_nvs", default=False, action="store_true",
                        help="Use paired video dataloader for novel view synthesis training with camera control.")
    parser.add_argument("--use_recammaster_data", default=False, action="store_true",
                        help="Use ReCamMaster/SynCamVideo dataset instead of Objaverse paired videos.")
    add_camera_control_config(
        parser,
        default_camera_injection_mode="projector",
        default_plucker_encoder_mode="patchify",
        allow_auto_plucker_encoder_mode=False,
        include_camera_condition_scale=True,
        include_debug_camera_control=False,
        include_use_perlayer_camera_projector=True,
    )
    # Note: use_perlayer_camera_projector is now added by add_camera_control_config
    parser.add_argument("--paired_video_data_root", type=str, default=None,
                        help="Root directory containing rendered video data for paired video training.")
    parser.add_argument("--paired_video_mode", type=str, default="train", choices=["train", "test"],
                        help="Dataset mode for paired video training (affects which target views are loaded).")
    parser.add_argument("--paired_video_load_source_depth", default=False, action="store_true",
                        help="Load depth/normal maps for source video in paired video training.")
    parser.add_argument("--paired_video_load_target_depth", default=False, action="store_true",
                        help="Load depth/normal maps for target video in paired video training.")
    parser.add_argument("--multimodality_nvs", default=False, action="store_true",
                        help="Enable multi-modality NVS training (RGB + Depth). Generates both RGB and depth novel views. "
                             "Requires --paired_video_load_target_depth to be enabled. Uses 3-way width concat: [source_rgb | target_rgb | target_depth].")
    parser.add_argument(
        "--multimodality_tracking",
        default=False,
        action="store_true",
        help="Enable joint tracking diffusion with width-wise 3-way V2V concat: [source_rgb | target_track | target_track_video]. "
             "Requires --extra_inputs to include both 'track' and 'track_video'.",
    )
    parser.add_argument(
        "--depth_video_target",
        default=False,
        action="store_true",
        help="Use per-frame pointmap (xyz in cam1/common_scale) as the track_video target instead of TrackvId. "
             "Provides dense 3D supervision for ALL datasets. Mutually exclusive with TrackvId-based track_video. "
             "Implies --multimodality_tracking behavior (3-domain width concat).",
    )
    parser.add_argument(
        "--track_loss_mask_datasets",
        type=str,
        default="",
        help=(
            "Comma-separated dataset labels whose track residual (domain-1) loss should be masked. "
            "Use when a dataset provides depth supervision but no meaningful tracking GT (e.g. TartanAir)."
        ),
    )
    parser.add_argument(
        "--track_video_loss_mask_datasets",
        type=str,
        default="",
        help=(
            "Comma-separated dataset labels whose TrackVid target loss should be masked during "
            "multimodality tracking training. This only disables the track_video branch loss; "
            "the residual track target remains active."
        ),
    )
    parser.add_argument(
        "--use_camera_motion_condition",
        default=False,
        action="store_true",
        help="Enable camera-motion conditioning for tracking V2V training (uses source_camera/target_camera from dataset). "
             "Disabled by default to keep legacy behavior unchanged.",
    )
    parser.add_argument("--paired_video_steps_per_epoch", type=int, default=10000,
                        help="Number of paired video samples per epoch.")
    parser.add_argument("--paired_video_train_list", type=str, default=None,
                        help="Path to training list file (one object ID per line). If None, uses default.")
    parser.add_argument("--paired_video_debug_first_n", type=int, default=None,
                        help="Only load first N objects for quick testing (None = all objects).")
    parser.add_argument("--paired_video_use_cache", default=True, action="store_true",
                        help="Use cached target views from disk (speeds up initialization).")
    parser.add_argument("--paired_video_no_cache", dest="paired_video_use_cache", action="store_false",
                        help="Disable cache and rebuild target views from scratch.")
    # ReCamMaster-specific options
    parser.add_argument("--recammaster_focal_lengths", type=str, default=None,
                        help="Comma-separated list of focal length folders to use (e.g., 'f24_aperture5,f35_aperture2.4'). "
                             "If None, uses all available.")
    parser.add_argument("--recammaster_frame_subsample", type=int, default=4,
                        help="ReCamMaster frame subsampling rate (default: 4, 81 frames -> 21 frames).")
    parser.add_argument(
        "--recammaster_pre_crop_height",
        type=int,
        default=None,
        help="Optional ReCamMaster preprocessing: resize-to-cover + center-crop to this height, then resize to --height. "
             "If not set, crops directly to --height/--width after resize-to-cover (official ReCamMaster behavior).",
    )
    parser.add_argument(
        "--recammaster_pre_crop_width",
        type=int,
        default=None,
        help="Optional ReCamMaster preprocessing: resize-to-cover + center-crop to this width, then resize to --width. "
             "If not set, crops directly to --height/--width after resize-to-cover (official ReCamMaster behavior).",
    )
    parser.add_argument(
        "--recammaster_sensor_width_mm",
        type=float,
        default=23.76,
        help="ReCamMaster camera sensor width in mm (official README: 23.76). Used to compute intrinsics for Plücker rays.",
    )
    parser.add_argument(
        "--recammaster_sensor_height_mm",
        type=float,
        default=23.76,
        help="ReCamMaster camera sensor height in mm (official README: 23.76). Used to compute intrinsics for Plücker rays.",
    )

    # if finetune from pretrained model
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Path to finetuned checkpoint (.safetensors/.pth). If not provided, uses pretrained model.",
    )
    parser.add_argument(
        "--parse_args_only",
        default=False,
        action="store_true",
        help="Parse and validate CLI arguments, then exit before initializing accelerator/data/model. Used by launcher smoke tests.",
    )

    return parser


def _explicit_motion_loss_kwargs_from_args(args: argparse.Namespace) -> dict:
    missing = [name for name in EXPLICIT_MOTION_LOSS_ARG_NAMES if not hasattr(args, name)]
    if missing:
        raise AttributeError(
            "Parser is missing explicit motion loss args: " + ", ".join(missing)
        )
    return {name: getattr(args, name) for name in EXPLICIT_MOTION_LOSS_ARG_NAMES}


def _validate_explicit_motion_loss_signature() -> None:
    params = inspect.signature(WanTrainingModule.__init__).parameters
    missing = [name for name in EXPLICIT_MOTION_LOSS_ARG_NAMES if name not in params]
    extra = [name for name in params if name.startswith("explicit_motion_loss_") and name not in EXPLICIT_MOTION_LOSS_ARG_NAMES]
    if missing or extra:
        raise RuntimeError(
            "Explicit motion loss arg contract drifted: "
            f"missing_from_module={missing}, extra_in_module={extra}"
        )


def _assert_explicit_motion_loss_module_values(model: WanTrainingModule, kwargs: dict) -> None:
    mismatches = []
    for name, expected in kwargs.items():
        actual = getattr(model, name, None)
        if isinstance(expected, bool):
            ok = bool(actual) == bool(expected)
        elif isinstance(expected, int) and not isinstance(expected, bool):
            ok = int(actual) == int(expected)
        elif isinstance(expected, float):
            ok = abs(float(actual) - float(expected)) <= 1e-12
        else:
            ok = str(actual) == str(expected)
        if not ok:
            mismatches.append(f"{name}: args={expected!r}, module={actual!r}")
    if mismatches:
        raise RuntimeError(
            "Explicit motion loss args were not stored correctly in WanTrainingModule: "
            + "; ".join(mismatches)
        )


if __name__ == "__main__":
    parser = wan_parser()
    args = parser.parse_args()
    _validate_explicit_motion_loss_signature()
    explicit_motion_loss_kwargs = _explicit_motion_loss_kwargs_from_args(args)

    # Validate the mutually exclusive dataset sources.
    explicit_sources = [
        bool(args.use_stream3r_data),
        bool(args.use_paired_video_nvs),
        bool(args.precomputed_v2v_latent_root),
    ]
    if sum(explicit_sources) > 1:
        raise ValueError(
            "--use_stream3r_data, --use_paired_video_nvs, and "
            "--precomputed_v2v_latent_root are mutually exclusive"
        )
    if not any(explicit_sources):
        if args.dataset_base_path is None or args.dataset_metadata_path is None:
            raise ValueError(
                "--dataset_base_path and --dataset_metadata_path are required "
                "when no explicit Stream3R, paired-video, or cached-latent source is enabled"
            )
    if args.use_paired_video_nvs and args.paired_video_data_root is None:
        raise ValueError(
            "--paired_video_data_root is required when --use_paired_video_nvs is enabled"
        )
    if args.precomputed_v2v_latent_root:
        if args.task != "sft:v2v":
            raise ValueError("--precomputed_v2v_latent_root requires --task sft:v2v")
        cached_extra_inputs = {
            value.strip() for value in (args.extra_inputs or "").split(",") if value.strip()
        }
        if cached_extra_inputs != {"track_video"}:
            raise ValueError(
                "corrected cached NCMV training requires --extra_inputs track_video only"
            )

    if args.task == "sft:v2v":
        if args.model_variant != "vt2v":
            raise ValueError("`--task sft:v2v` requires `--model_variant vt2v` (otherwise you silently train on half-width RGB latents).")

    # Validate multi-modality NVS requirements
    if args.multimodality_nvs and args.multimodality_tracking:
        raise ValueError("--multimodality_nvs and --multimodality_tracking are mutually exclusive")
    # --depth_video_target implies multimodality_tracking (3-domain width concat)
    if getattr(args, "depth_video_target", False):
        args.multimodality_tracking = True

    if args.multimodality_nvs:
        # if not getattr(args, "paired_video_load_target_depth", False):
        #     raise ValueError("--multimodality_nvs requires --paired_video_load_target_depth to be enabled")
        if args.v2v_concat_mode not in ("width", "frame"):
            raise ValueError("--multimodality_nvs requires --v2v_concat_mode in {'width','frame'}")
        if args.task != "sft:v2v":
            raise ValueError("--multimodality_nvs requires --task=sft:v2v")
    if args.multimodality_tracking:
        if args.v2v_concat_mode == "frame":
            raise NotImplementedError("--multimodality_tracking with frame-wise concat is not implemented; use --v2v_concat_mode width")
        if args.v2v_concat_mode != "width":
            raise ValueError("--multimodality_tracking requires --v2v_concat_mode=width")
        if args.task != "sft:v2v":
            raise ValueError("--multimodality_tracking requires --task=sft:v2v")
        extra_inputs_set = {x.strip() for x in (args.extra_inputs or "").split(",") if x.strip()}
        if not {"track", "track_video"}.issubset(extra_inputs_set):
            raise ValueError("--multimodality_tracking requires --extra_inputs to include both 'track' and 'track_video'")
    if args.v2v_concat_mode == "none":
        if float(args.latent_diffusion_loss_weight) != 0.0:
            raise ValueError("--v2v_concat_mode none requires --latent_diffusion_loss_weight 0")
        if float(args.explicit_motion_loss_weight) <= 0.0:
            raise ValueError("--v2v_concat_mode none requires --explicit_motion_loss_weight > 0")
        if str(args.explicit_motion_loss_latent_source) != "model_output":
            raise ValueError("--v2v_concat_mode none requires --explicit_motion_loss_latent_source model_output")

    # Camera-conditioning-specific trainables are independent from LoRA and must be explicitly trainable.
    # Auto-append here so checkpoint save/load stays consistent when camera trajectory conditioning is enabled.
    _augment_camera_trainable_models(args)
    _augment_vae_trainable_models(args)
    _augment_v2v_target_latent_trainable_models(args)
    _augment_v2v_multimodal_patch_trainable_models(args)
    _augment_track_pixel_detokenizer_trainable_models(args)
    _augment_track_pixel_token_diffusion_trainable_models(args)

    if args.parse_args_only:
        import sys
        print("[parse_args_only] arguments parsed and validated")
        print(f"[parse_args_only] explicit_motion_loss_arg_contract={len(EXPLICIT_MOTION_LOSS_ARG_NAMES)}/{len(EXPLICIT_MOTION_LOSS_ARG_NAMES)}")
        print(f"[parse_args_only] task={args.task}  model_variant={args.model_variant}")
        print(
            f"[parse_args_only] v2v_concat_mode={args.v2v_concat_mode}  "
            f"v2v_channel_condition_source={args.v2v_channel_condition_source}  "
            f"v2v_channel_patch_embed_mode={args.v2v_channel_patch_embed_mode}  "
            f"v2v_target_latent_init={args.v2v_target_latent_init_mode}"
        )
        print(f"[parse_args_only] frame_independent_vae={args.frame_independent_vae}  "
              f"rope_temporal_scale={getattr(args, 'frame_independent_rope_temporal_scale', 1.0)}  "
              f"residual_signed_log_ratio={getattr(args, 'residual_signed_log_ratio', False)}")
        print(
            f"[parse_args_only] cache_default_prompt_embs={args.cache_default_prompt_embs}  "
            f"offload_t5_after_prompt_cache={args.offload_t5_after_prompt_cache}"
        )
        print(f"[parse_args_only] train_vae_decoder_final_layer={args.train_vae_decoder_final_layer}")
        print(
            f"[parse_args_only] track_pixel_token_diffusion={args.track_pixel_token_diffusion}  "
            f"track_pixel_patch={args.track_pixel_token_patch_size}  "
            f"track_pixel_temporal_compression={args.track_pixel_token_temporal_compression}"
        )
        print(
            f"[parse_args_only] track_jit_diffusion={args.track_jit_diffusion}  "
            f"vdm_model={args.track_jit_vdm_model_id}  "
            f"vdm_dim={args.track_jit_vdm_feature_dim}  "
            f"vdm_layer={args.track_jit_vdm_layer}  "
            f"vdm_t={args.track_jit_vdm_timestep}  "
            f"cached_root={args.track_jit_cached_feature_root or '<online>'}  "
            f"cached_key={args.track_jit_cached_feature_key or '<layer-default>'}  "
            f"local_rgb_vdm={args.track_jit_use_local_rgb_vdm_condition}  "
            f"local_rgb_patch={args.track_jit_query_local_rgb_patch}  "
            f"patch={args.track_jit_patch_size}"
        )
        print(
            f"[parse_args_only] use_wan_track_decoder_head={args.use_wan_track_decoder_head}  "
            f"type={args.wan_track_decoder_head_type}  "
            f"hidden={args.wan_track_decoder_head_hidden_dim}  "
            f"out_dim={getattr(args, 'wan_track_decoder_head_out_dim', 3)}  "
            f"kernel={args.wan_track_decoder_head_kernel_size}  "
            f"init={args.wan_track_decoder_head_init}"
        )
        print(f"[parse_args_only] lora_base_model={args.lora_base_model}  lora_rank={args.lora_rank}  lora_target_modules={args.lora_target_modules}")
        print(f"[parse_args_only] trainable_models={args.trainable_models}  (post-augmentation)")
        print(
            f"[parse_args_only] validation_steps={args.validation_steps}  "
            f"validation_batches={args.validation_batches}  "
            f"validation_num_workers={args.validation_num_workers}  "
            f"validation_timestep_id={args.validation_timestep_id}"
        )
        print(
            f"[parse_args_only] gradient_accumulation_steps={args.gradient_accumulation_steps}  "
            f"max_grad_norm={args.max_grad_norm}  "
            f"lr_scheduler_type={args.lr_scheduler_type}  "
            f"lr_warmup_steps={args.lr_warmup_steps}  "
            f"lr_warmup_start_lr={args.lr_warmup_start_lr}"
        )
        print(
            f"[parse_args_only] predict_track_residual={args.predict_track_residual}  "
            f"residual_linear={args.residual_linear_normalization}  "
            f"residual_asinh={args.residual_asinh_normalization}  "
            f"residual_log_scale_factor={args.residual_log_scale_factor}  "
            f"asinh_tau={args.residual_asinh_tau}  asinh_range={args.residual_asinh_range}"
        )
        if args.explicit_motion_loss_space == "normalized_delta":
            explicit_condition_scale_label = (
                f"{args.explicit_motion_loss_condition_scale_mode}"
                f"*{args.explicit_motion_loss_condition_scale_multiplier}"
            )
        else:
            explicit_condition_scale_label = f"not_used_for_{args.explicit_motion_loss_space}"
        print(
            f"[parse_args_only] explicit_motion_loss_weight={args.explicit_motion_loss_weight}  "
            f"latent_diffusion_loss_weight={args.latent_diffusion_loss_weight}  "
            f"explicit_motion_loss_space={args.explicit_motion_loss_space}  "
            f"decoder={args.explicit_motion_loss_decoder_type}  "
            f"latent_source={args.explicit_motion_loss_latent_source}  "
            f"loss_type={args.explicit_motion_loss_type}  "
            f"target_gain={args.explicit_motion_loss_target_gain}  "
            f"target_scale={args.explicit_motion_loss_target_scale_mode}  "
            f"target_metric_m={args.explicit_motion_loss_target_metric_scale_m}  "
            f"condition_scale={explicit_condition_scale_label}  "
            f"explicit_motion_loss_timestep_weight_mode={args.explicit_motion_loss_timestep_weight_mode}  "
            f"snr_sigmoid={args.explicit_motion_loss_snr_sigmoid}  "
            f"motion_weight={args.explicit_motion_loss_motion_weight_mode}  "
            f"motion_weight_norm={args.explicit_motion_loss_motion_weight_norm_stat}  "
            f"confidence={args.explicit_motion_loss_confidence_mode}"
        )
        if str(args.explicit_motion_loss_decoder_type) == "track_pixel_attention":
            print(
                f"[parse_args_only] track_pixel_detokenizer patch={args.track_pixel_detokenizer_patch_size}  "
                f"hidden={args.track_pixel_detokenizer_hidden_dim}  "
                f"heads={args.track_pixel_detokenizer_num_heads}  "
                f"dropout={args.track_pixel_detokenizer_dropout}"
            )
        print(
            f"[parse_args_only] track_supervision_subsample_density={args.track_supervision_subsample_density}  "
            f"track_supervision_inpaint_mode={args.track_supervision_inpaint_mode}  "
            f"track_supervision_gaussian_std={args.track_supervision_gaussian_std}  "
            f"track_supervision_sampling_mode={args.track_supervision_sampling_mode}  "
            f"track_motion_mask_percentile={args.track_motion_mask_percentile}  "
            f"track_motion_mask_threshold={args.track_motion_mask_threshold}"
        )
        print(f"[parse_args_only] timestep_boundary=[{args.min_timestep_boundary}, {args.max_timestep_boundary})")
        sys.exit(0)

    # Set CUDA device explicitly to avoid NCCL warning
    if torch.cuda.is_available():
        torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", 0)))

    accelerator = accelerate.Accelerator(
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        kwargs_handlers=[accelerate.DistributedDataParallelKwargs(find_unused_parameters=args.find_unused_parameters)],
    )
    print('gradient accumulation: ', args.gradient_accumulation_steps)

    # Pin training RNG so two from-scratch runs of the same config converge.
    # Sets: python random, numpy, torch CPU, torch CUDA (all ranks), accelerate's
    # per-rank offset. Worker seeds derive from this via torch.initial_seed() in
    # _worker_init_fn (line ~711).
    # Without this, the parent-process seed is environment-dependent and two runs
    # under the same config drift by ~1-5% on eval (see docs/exp_track_for_syn4d.md
    # §"Migration verification"). Override with --seed N.
    accelerate.utils.set_seed(args.seed, device_specific=True)
    if accelerator.is_main_process:
        print(f"[seed] accelerate set_seed({args.seed}, device_specific=True)")

    # Optional cuDNN determinism. Trades ~1.2x throughput for bit-identical runs
    # across restarts on the same hardware. Enable via DETERMINISTIC_CUDNN=1.
    if os.environ.get("DETERMINISTIC_CUDNN", "0") == "1":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True, warn_only=True)
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        if accelerator.is_main_process:
            print("[seed] DETERMINISTIC_CUDNN=1 -> cudnn.deterministic + use_deterministic_algorithms")

    # Fix for DeepSpeed batch_size issue when using batch_sampler
    # When DataLoader uses batch_sampler, it doesn't expose batch_size attribute
    # DeepSpeed requires this to be set explicitly in the config
    if hasattr(accelerator.state, 'deepspeed_plugin') and accelerator.state.deepspeed_plugin is not None:
        ds_config = accelerator.state.deepspeed_plugin.deepspeed_config
        current_batch_size = ds_config.get('train_micro_batch_size_per_gpu', None)
        if current_batch_size is None:
            print("[DeepSpeed] train_micro_batch_size_per_gpu not found in config, setting to 1")
            ds_config['train_micro_batch_size_per_gpu'] = 1
        else:
            print(f"[DeepSpeed] train_micro_batch_size_per_gpu={current_batch_size} (from config)")

    # Build special operator map
    special_operators = { # ! the below stuffs are not used in this project
        # "animate_face_video": ToAbsolutePath(args.dataset_base_path) >> LoadVideo(args.num_frames, 4, 1, frame_processor=ImageCropAndResize(512, 512, None, 16, 16)),
        # "input_audio": ToAbsolutePath(args.dataset_base_path) >> LoadAudio(sr=16000),
    }

    # Prepare data_file_keys
    data_file_keys = args.data_file_keys.split(",")

    # Create dataset based on args
    train_dataloader = None
    val_dataloader = None
    if args.precomputed_v2v_latent_root:
        if args.use_stream3r_data:
            raise ValueError(
                "--precomputed_v2v_latent_root and --use_stream3r_data are mutually exclusive"
            )
        if args.task != "sft:v2v":
            raise ValueError("Precomputed V2V latents require --task sft:v2v")
        if "track_video" not in {
            value.strip() for value in (args.extra_inputs or "").split(",") if value.strip()
        }:
            raise ValueError(
                "Precomputed corrected NCMV latents require --extra_inputs track_video"
            )
        from torch.utils.data import DataLoader
        from diffsynth.core.data.precomputed_v2v_latents import PrecomputedV2VLatentDataset
        from diffsynth.core.data.stream3r_adapter import wan_collate_fn

        latent_batch_size = int(args.precomputed_v2v_batch_size)
        if latent_batch_size <= 0:
            raise ValueError(
                f"--precomputed_v2v_batch_size must be positive, got {latent_batch_size}"
            )
        cache_num_frames = int(args.precomputed_v2v_cache_num_frames)
        if cache_num_frames <= 0:
            cache_num_frames = int(args.num_frames)
        dataset = PrecomputedV2VLatentDataset(
            args.precomputed_v2v_latent_root,
            resolution=int(args.height),
            num_frames=int(args.num_frames),
            prompt=args.stream3r_default_prompt,
            expected_samples=int(args.precomputed_v2v_expected_samples),
            limit=int(args.precomputed_v2v_limit),
            cache_num_frames=cache_num_frames,
            random_temporal_window=bool(args.precomputed_v2v_random_temporal_window),
            condition_dropout_prob=float(args.precomputed_v2v_condition_dropout_prob),
            ncmv_format_version=args.precomputed_v2v_ncmv_format_version,
            ncmv_normalization=args.precomputed_v2v_ncmv_normalization,
            ncmv_cdf_lut_sha256=args.precomputed_v2v_ncmv_cdf_lut_sha256,
        )
        num_workers = (
            int(args.dataset_num_workers) if args.dataset_num_workers is not None else 4
        )
        prefetch_factor = args.dataloader_prefetch_factor if num_workers > 0 else None
        train_dataloader = DataLoader(
            dataset,
            batch_size=latent_batch_size,
            shuffle=True,
            drop_last=True,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
            prefetch_factor=prefetch_factor,
            collate_fn=wan_collate_fn,
            worker_init_fn=worker_init_fn,
        )
        if accelerator.is_main_process:
            print(
                "[PrecomputedV2V] "
                f"pairs={len(dataset)} latent_shape={dataset.latent_shape} "
                f"cache_latent_shape={dataset.cache_latent_shape} "
                f"random_temporal_window={dataset.random_temporal_window} max_window_start={dataset.max_window_start} "
                f"condition_dropout_prob={dataset.condition_dropout_prob} "
                f"batch_size_per_device={latent_batch_size} workers={num_workers} "
                f"root={dataset.root}"
            )

    elif args.use_stream3r_data:
        # Use Stream3R multi-view dataset (local copy).
        # For DDP correctness, we keep the Stream3R sampler/batch_sampler and let the accelerate runner
        # call `set_epoch(epoch)` each epoch (mirrors Lightning's `on_train_epoch_start`).
        from pathlib import Path
        from omegaconf import OmegaConf

        # Load Stream3R config
        if args.stream3r_data_config is None:
            raise ValueError("--stream3r_data_config must be provided when --use_stream3r_data is enabled")

        config_path = Path(args.stream3r_data_config).expanduser()
        if not config_path.exists():
            raise FileNotFoundError(f"Stream3R config not found: {config_path}")

        # Load config with OmegaConf and resolve interpolations
        stream3r_cfg = OmegaConf.load(str(config_path))
        stream3r_cfg = OmegaConf.to_container(stream3r_cfg, resolve=True)

        # Assert Stream3R YAML and CLI agree on sizes/views (avoids silent mismatches with bash defaults).
        # ! Commented out for now to allow more flexible testing
        # from diffsynth.data.stream3r.config_validation import assert_stream3r_cfg_matches_cli
        # assert_stream3r_cfg_matches_cli(
        #     stream3r_cfg,
        #     num_frames=getattr(args, "num_frames", None),
        #     width=getattr(args, "width", None),
        #     height=getattr(args, "height", None),
        # )

        dm_cfg = stream3r_cfg.get("data_module") or {}
        train_datasets = dm_cfg.get("train_datasets") or stream3r_cfg.get("train_datasets")
        if not train_datasets:
            raise ValueError("Stream3R config must provide `train_datasets` (either at top-level or in `data_module`).")

        # Build Stream3R DataLoader (keeps their sampler/batch_sampler, including tuple indices).
        from diffsynth.data.stream3r.dust3r.datasets_cut3r import get_data_loader
        train_datasets_concat = " + ".join(train_datasets)

        # CLI argument takes priority over config value
        num_workers = args.dataset_num_workers if args.dataset_num_workers is not None else int(dm_cfg.get("num_workers", 2))
        pin_memory = bool(dm_cfg.get("pin_memory", True))
        persistent_workers = num_workers > 0
        # Stream3R can produce large samples; keep prefetch configurable for RAM safety.
        prefetch_factor = args.dataloader_prefetch_factor if num_workers > 0 else None
        multiprocessing_context = None
        if getattr(getattr(accelerator, "state", None), "deepspeed_plugin", None) is not None:
            multiprocessing_context = "spawn"

        stream3r_train_batch_size = 1
        if str(getattr(args, "task", "")) == "sft:trackjit":
            stream3r_train_batch_size = int(dm_cfg.get("batch_size_per_device", 1) or 1)
            if stream3r_train_batch_size <= 0:
                raise ValueError(f"Stream3R batch_size_per_device must be positive, got {stream3r_train_batch_size}")

        if accelerator.is_main_process:
            print(
                f"[DataLoader] num_workers={num_workers}, prefetch_factor={prefetch_factor}, "
                f"persistent_workers={persistent_workers}, multiprocessing_context={multiprocessing_context}, "
                f"train_batch_size_per_device={stream3r_train_batch_size}"
            )

        base_loader = get_data_loader(
            train_datasets_concat,
            batch_size=stream3r_train_batch_size,  # TrackJiT trains real batches; legacy Wan paths stay at 1.
            num_workers=num_workers,
            pin_mem=pin_memory,
            shuffle=True,
            drop_last=True,
            multiprocessing_context=multiprocessing_context,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
            fixed_length=bool(getattr(args, "stream3r_fixed_length", False)),
        )

        # Wrap the dataset with our adapter.
        from diffsynth.core.data.stream3r_adapter import Stream3RDatasetAdapter
        from diffsynth.core.data.stream3r_adapter import wan_collate_fn
        from torch.utils.data import BatchSampler, DataLoader

        base_dataset = base_loader.dataset

        # Determine prediction type from explicit argument or infer from extra_inputs
        # - If "pointmap" is in extra_inputs, we're predicting 3D point maps
        # - Otherwise, we're predicting depth/disparity maps (default)
        if args.prediction_type is not None:
            # Use explicit prediction_type argument
            prediction_type = args.prediction_type
            if accelerator.is_main_process:
                print(f"[Stream3R] Prediction type (explicit): {prediction_type}")
        else:
            # Infer from extra_inputs for backward compatibility
            prediction_type = "depth"  # Default: predict depth/disparity
            if args.extra_inputs and ("pointmap" in args.extra_inputs or "track" in args.extra_inputs):
                prediction_type = "pointmap"
            if accelerator.is_main_process:
                print(f"[Stream3R] Prediction type (inferred from extra_inputs): {prediction_type}")

        if accelerator.is_main_process:
            if prediction_type == "pointmap":
                print(f"[Stream3R] → 3D point map prediction")
                print(f"[Stream3R] → Depth maps will use simple normalization (not log_depth)")
            else:  # depth
                print(f"[Stream3R] → Depth/disparity map prediction")
                print(f"[Stream3R] → Depth mode: {args.stream3r_depth_mode}")

        adapted_dataset = Stream3RDatasetAdapter(
            base_dataset,
            default_prompt=args.stream3r_default_prompt,
            depth_to_disparity=args.stream3r_depth_to_disparity,
            normalize_depth=args.stream3r_normalize_depth,
            depth_mode=args.stream3r_depth_mode,  # "disparity", "depth", or "log_depth"
            logdepth_stats_path=args.logdepth_stats_path,  # Path to global log-depth statistics JSON
            pointmap_stats_path=args.pointmap_stats_path,  # Path to pointmap statistics
            repeat=1,  # Stream3R already supports resizing via "N @ dataset" in the dataset string.
            prediction_type=prediction_type,  # "depth" or "pointmap"
            prefer_track=bool(
                {"track", "track_video"}
                & {x.strip() for x in (args.extra_inputs or "").split(",") if x.strip()}
            ),
            return_xyz_video_condition=bool(args.use_xyz_video_condition),
            xyz_video_condition_aug_prob=float(args.xyz_video_condition_aug_prob),
            xyz_video_condition_noise_std=float(args.xyz_video_condition_noise_std),
            xyz_video_condition_z_noise_std=float(args.xyz_video_condition_z_noise_std),
            xyz_video_condition_frame_scale_std=float(args.xyz_video_condition_frame_scale_std),
            xyz_video_condition_dropout_prob=float(args.xyz_video_condition_dropout_prob),
            rgb_noise_prob=float(args.stream3r_rgb_noise_prob),
            rgb_noise_sigma_min=float(args.stream3r_rgb_noise_sigma_min),
            rgb_noise_sigma_max=float(args.stream3r_rgb_noise_sigma_max),
            predict_track_residual=bool(args.predict_track_residual),
            residual_target_xyz_source=str(args.residual_target_xyz_source),
            return_camera_motion_condition=bool(getattr(args, "use_camera_motion_condition", False)),
            return_track_video_target=(
                "track_video"
                in {x.strip() for x in (args.extra_inputs or "").split(",") if x.strip()}
            )
            and not bool(getattr(args, "depth_video_target", False)),
            return_depth_video_target=bool(getattr(args, "depth_video_target", False)),
            track_video_loss_mask_datasets=str(getattr(args, "track_video_loss_mask_datasets", "")),
            track_loss_mask_datasets=str(getattr(args, "track_loss_mask_datasets", "")),
            common_scale_stat=str(getattr(args, "stream3r_common_scale_stat", "mean")),
            track_supervision_sampling_mask_source=(
                "motion" if str(getattr(args, "track_supervision_sampling_mode", "random")) == "dynamic_motion" else "segm"
            ),
            return_track_motion_weight_mask=(
                str(getattr(args, "explicit_motion_loss_motion_weight_mode", "none")) == "track_motion"
            ),
            track_motion_mask_percentile=float(getattr(args, "track_motion_mask_percentile", 65.0)),
            track_motion_mask_threshold=float(getattr(args, "track_motion_mask_threshold", 0.0)),
        )

        # Rebuild a DataLoader that keeps Stream3R sampling (sampler/batch_sampler) but yields Wan-formatted dicts.
        batch_sampler = getattr(base_loader, "batch_sampler", None)
        sampler = getattr(base_loader, "sampler", None)
        # IMPORTANT:
        # If base_loader was created with batch_sampler=..., DataLoader.sampler is typically a SequentialSampler.
        # In that case we must recover the true random sampler from batch_sampler.sampler;
        # otherwise mixed datasets can be consumed in contiguous blocks.
        if isinstance(batch_sampler, BatchSampler) and hasattr(batch_sampler, "sampler"):
            inner_sampler = getattr(batch_sampler, "sampler", None)
            if inner_sampler is not None:
                sampler = inner_sampler

        if accelerator.is_main_process:
            print(
                f"[Stream3R] sampler={type(sampler).__name__ if sampler is not None else None}, "
                f"batch_sampler={type(batch_sampler).__name__ if batch_sampler is not None else None}"
            )

        # Clean up base_loader to prevent resource leak
        # The base_loader's workers are not needed since we're creating a new dataloader
        try:
            if hasattr(base_loader, '_iterator') and base_loader._iterator is not None:
                base_loader._iterator._shutdown_workers()
        except:
            pass
        del base_loader

        # IMPORTANT: Use explicit batch_size for DeepSpeed compatibility
        # batch_sampler doesn't expose batch_size attribute which DeepSpeed requires
        # Use sampler instead (extracted from batch_sampler if needed)
        use_batch_sampler = False  # Force explicit batch_size path

        if use_batch_sampler and batch_sampler is not None and hasattr(batch_sampler, "set_epoch"):
            train_dataloader = DataLoader(
                adapted_dataset,
                batch_sampler=batch_sampler,
                num_workers=num_workers,
                pin_memory=pin_memory,
                persistent_workers=persistent_workers,
                prefetch_factor=prefetch_factor,
                multiprocessing_context=multiprocessing_context,
                collate_fn=wan_collate_fn,
            )
        else:
            train_dataloader = DataLoader(
                adapted_dataset,
                sampler=sampler,
                batch_size=stream3r_train_batch_size,  # TrackJiT trains real batches; legacy Wan paths stay at 1.
                drop_last=True,
                num_workers=num_workers,
                pin_memory=pin_memory,
                persistent_workers=persistent_workers,
                prefetch_factor=prefetch_factor,
                multiprocessing_context=multiprocessing_context,
                collate_fn=wan_collate_fn,
            )

        # Ensure epoch is initialized (some Stream3R samplers require this before iteration).
        if hasattr(adapted_dataset, "set_epoch"):
            adapted_dataset.set_epoch(0)
        if batch_sampler is not None and hasattr(batch_sampler, "set_epoch"):
            batch_sampler.set_epoch(0)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(0)

        dataset = adapted_dataset

        print(f"Stream3R dataset loaded: {len(base_dataset)} samples (effective len={len(adapted_dataset)})")

        val_datasets = (
            dm_cfg.get("validation_datasets")
            or dm_cfg.get("val_datasets")
            or stream3r_cfg.get("validation_datasets")
            or stream3r_cfg.get("val_datasets")
        )
        if args.validation_steps > 0 and val_datasets:
            val_num_workers = (
                args.validation_num_workers
                if args.validation_num_workers is not None
                else int(dm_cfg.get("num_workers_val", min(num_workers, 2)))
            )
            val_prefetch_factor = args.dataloader_prefetch_factor if val_num_workers > 0 else None
            val_persistent_workers = val_num_workers > 0

            if accelerator.is_main_process:
                print(
                    f"[Validation DataLoader] steps={args.validation_steps}, batches={args.validation_batches}, "
                    f"num_workers={val_num_workers}, prefetch_factor={val_prefetch_factor}, "
                    f"persistent_workers={val_persistent_workers}"
                )

            def _build_stream3r_validation_loader(dataset_string: str):
                val_base_loader = get_data_loader(
                    dataset_string,
                    batch_size=1,
                    num_workers=val_num_workers,
                    pin_mem=pin_memory,
                    shuffle=False,
                    drop_last=False,
                    multiprocessing_context=multiprocessing_context,
                    persistent_workers=val_persistent_workers,
                    prefetch_factor=val_prefetch_factor,
                    fixed_length=bool(args.stream3r_fixed_length),
                )
                val_base_dataset = val_base_loader.dataset
                val_adapted_dataset = Stream3RDatasetAdapter(
                    val_base_dataset,
                    default_prompt=args.stream3r_default_prompt,
                    depth_to_disparity=args.stream3r_depth_to_disparity,
                    normalize_depth=args.stream3r_normalize_depth,
                    depth_mode=args.stream3r_depth_mode,
                    logdepth_stats_path=args.logdepth_stats_path,
                    pointmap_stats_path=args.pointmap_stats_path,
                    repeat=1,
                    prediction_type=prediction_type,
                    prefer_track=bool(
                        {"track", "track_video"}
                        & {x.strip() for x in (args.extra_inputs or "").split(",") if x.strip()}
                    ),
                    return_xyz_video_condition=bool(args.use_xyz_video_condition),
                    xyz_video_condition_aug_prob=float(args.xyz_video_condition_aug_prob),
                    xyz_video_condition_noise_std=float(args.xyz_video_condition_noise_std),
                    xyz_video_condition_z_noise_std=float(args.xyz_video_condition_z_noise_std),
                    xyz_video_condition_frame_scale_std=float(args.xyz_video_condition_frame_scale_std),
                    xyz_video_condition_dropout_prob=float(args.xyz_video_condition_dropout_prob),
                    rgb_noise_prob=0.0,
                    rgb_noise_sigma_min=float(args.stream3r_rgb_noise_sigma_min),
                    rgb_noise_sigma_max=float(args.stream3r_rgb_noise_sigma_max),
                    predict_track_residual=bool(args.predict_track_residual),
                    residual_target_xyz_source=str(args.residual_target_xyz_source),
                    return_camera_motion_condition=bool(args.use_camera_motion_condition),
                    return_track_video_target=(
                        "track_video"
                        in {x.strip() for x in (args.extra_inputs or "").split(",") if x.strip()}
                    )
                    and not bool(args.depth_video_target),
                    return_depth_video_target=bool(args.depth_video_target),
                    track_video_loss_mask_datasets=str(args.track_video_loss_mask_datasets),
                    track_loss_mask_datasets=str(args.track_loss_mask_datasets),
                    common_scale_stat=str(args.stream3r_common_scale_stat),
                    track_supervision_sampling_mask_source=(
                        "motion" if str(getattr(args, "track_supervision_sampling_mode", "random")) == "dynamic_motion" else "segm"
                    ),
                    return_track_motion_weight_mask=(
                        str(getattr(args, "explicit_motion_loss_motion_weight_mode", "none")) == "track_motion"
                    ),
                    track_motion_mask_percentile=float(getattr(args, "track_motion_mask_percentile", 65.0)),
                    track_motion_mask_threshold=float(getattr(args, "track_motion_mask_threshold", 0.0)),
                )

                val_batch_sampler = getattr(val_base_loader, "batch_sampler", None)
                val_sampler = getattr(val_base_loader, "sampler", None)
                if isinstance(val_batch_sampler, BatchSampler) and hasattr(val_batch_sampler, "sampler"):
                    inner_sampler = getattr(val_batch_sampler, "sampler", None)
                    if inner_sampler is not None:
                        val_sampler = inner_sampler

                try:
                    if hasattr(val_base_loader, "_iterator") and val_base_loader._iterator is not None:
                        val_base_loader._iterator._shutdown_workers()
                except Exception:
                    pass
                del val_base_loader

                loader = DataLoader(
                    val_adapted_dataset,
                    sampler=val_sampler,
                    batch_size=1,
                    drop_last=False,
                    num_workers=val_num_workers,
                    pin_memory=pin_memory,
                    persistent_workers=val_persistent_workers,
                    prefetch_factor=val_prefetch_factor,
                    multiprocessing_context=multiprocessing_context,
                    collate_fn=wan_collate_fn,
                )

                if hasattr(val_adapted_dataset, "set_epoch"):
                    val_adapted_dataset.set_epoch(0)
                if val_batch_sampler is not None and hasattr(val_batch_sampler, "set_epoch"):
                    val_batch_sampler.set_epoch(0)
                if val_sampler is not None and hasattr(val_sampler, "set_epoch"):
                    val_sampler.set_epoch(0)
                return loader, len(val_base_dataset), len(val_adapted_dataset)

            if bool(getattr(args, "validation_split_by_dataset", False)):
                requested_names = _split_csv_items(getattr(args, "validation_dataset_names", ""))
                named_loaders = []
                for val_idx, dataset_entry in enumerate(val_datasets):
                    name = requested_names[val_idx] if val_idx < len(requested_names) else _infer_validation_dataset_name(dataset_entry, val_idx)
                    loader, base_len, adapted_len = _build_stream3r_validation_loader(dataset_entry)
                    named_loaders.append((name, loader))
                    if accelerator.is_main_process:
                        print(
                            f"Stream3R validation dataset[{name}] loaded: {base_len} samples "
                            f"(effective len={adapted_len})"
                        )
                val_dataloader = named_loaders
            else:
                val_datasets_concat = " + ".join(val_datasets)
                loader, base_len, adapted_len = _build_stream3r_validation_loader(val_datasets_concat)
                val_dataloader = loader
                if accelerator.is_main_process:
                    print(
                        f"Stream3R validation dataset loaded: {base_len} samples "
                        f"(effective len={adapted_len})"
                    )

    elif args.use_paired_video_nvs:
        # Use paired video dataloader for NVS training
        from torch.utils.data import DataLoader

        if args.use_recammaster_data:
            # Use ReCamMaster/SynCamVideo dataset
            from diffsynth.data.recammaster_dataset import ReCamMasterDataset, ReCamMasterCollateFn

            if accelerator.is_main_process:
                print(f"[ReCamMaster] Creating ReCamMaster dataloader...")
                print(f"  Data root: {args.paired_video_data_root}")
                print(f"  Mode: {args.paired_video_mode}")
                print(f"  Frame subsample: {args.recammaster_frame_subsample}")
                print(f"  Steps per epoch: {args.paired_video_steps_per_epoch}")
                if args.recammaster_focal_lengths:
                    print(f"  Focal lengths: {args.recammaster_focal_lengths}")

            # Parse focal lengths if provided
            focal_lengths = None
            if args.recammaster_focal_lengths:
                focal_lengths = [f.strip() for f in args.recammaster_focal_lengths.split(',')]

            # Create ReCamMaster dataset
            dataset = ReCamMasterDataset(
                data_root=args.paired_video_data_root,
                num_frames=args.num_frames,
                frame_subsample=args.recammaster_frame_subsample,
                height=args.height,
                width=args.width,
                pre_crop_height=args.recammaster_pre_crop_height,
                pre_crop_width=args.recammaster_pre_crop_width,
                sensor_width_mm=args.recammaster_sensor_width_mm,
                sensor_height_mm=args.recammaster_sensor_height_mm,
                mode=args.paired_video_mode,
                steps_per_epoch=args.paired_video_steps_per_epoch,
                return_pil=True,  # Load PIL frames directly (no tensor conversion)
                focal_lengths=focal_lengths,
                debug_first_n=args.paired_video_debug_first_n,
            )

            # Create collate function for ReCamMaster
            paired_video_collate_fn = ReCamMasterCollateFn(
                nvs_default_prompt=args.nvs_default_prompt,
                extra_inputs=args.extra_inputs,
                task=args.task,
            )

        else:
            # Use Objaverse paired video dataset (original)
            from diffsynth.data.paired_video_nvs_dataset import BaseVideoDataset, PairedVideoDataset, PairedVideoCollateFn

            if accelerator.is_main_process:
                print(f"[PairedVideoNVS] Creating paired video dataloader...")
                print(f"  Data root: {args.paired_video_data_root}")
                print(f"  Mode: {args.paired_video_mode}")
                print(f"  Load source depth: {args.paired_video_load_source_depth}")
                print(f"  Load target depth: {args.paired_video_load_target_depth}")
                print(f"  Steps per epoch: {args.paired_video_steps_per_epoch}")

            # Create base dataset (enable depth loading if either source or target depth is requested)
            load_any_depth = args.paired_video_load_source_depth or args.paired_video_load_target_depth
            base_dataset = BaseVideoDataset(
                data_root=args.paired_video_data_root,
                num_frames=args.num_frames,
                height=args.height,
                width=args.width,
                mode=args.paired_video_mode,
                load_depth=load_any_depth,
                load_depth_normal=load_any_depth,
                train_list=args.paired_video_train_list,
                debug_first_n=args.paired_video_debug_first_n,
                use_cache=args.paired_video_use_cache,
            )

            # Wrap with paired video dataset (return_pil=True for direct PIL loading)
            dataset = PairedVideoDataset(
                base_dataset=base_dataset,
                steps_per_epoch=args.paired_video_steps_per_epoch,
                return_pil=True,  # Load PIL frames directly (no tensor conversion)
                load_source_depth=args.paired_video_load_source_depth,
                load_target_depth=args.paired_video_load_target_depth,
            )

            # Create picklable collate function (class-based for spawn multiprocessing compatibility)
            paired_video_collate_fn = PairedVideoCollateFn(
                nvs_default_prompt=args.nvs_default_prompt,
                extra_inputs=args.extra_inputs,
                task=args.task,
            )

        # DataLoader configuration (aligned with Stream3R loader for consistency)
        num_workers = args.dataset_num_workers if args.dataset_num_workers is not None else 4
        persistent_workers = num_workers > 0

        # Higher prefetch_factor to keep GPU busy while workers load data
        # Default is 2 which is often too low for video loading from shared filesystems
        prefetch_factor = args.dataloader_prefetch_factor if num_workers > 0 else None

        # DeepSpeed requires spawn context for multiprocessing
        multiprocessing_context = None
        if getattr(getattr(accelerator, "state", None), "deepspeed_plugin", None) is not None:
            multiprocessing_context = "spawn"

        if accelerator.is_main_process:
            print(f"[PairedVideo DataLoader] num_workers={num_workers}, prefetch_factor={prefetch_factor}, "
                  f"persistent_workers={persistent_workers}, multiprocessing_context={multiprocessing_context}")

        # Create dataloader with proper prefetching for GPU utilization
        train_dataloader = DataLoader(
            dataset,
            batch_size=1,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=persistent_workers,
            prefetch_factor=prefetch_factor,
            multiprocessing_context=multiprocessing_context,
            collate_fn=paired_video_collate_fn,
            worker_init_fn=worker_init_fn,
        )

        if accelerator.is_main_process:
            print(f"✓ Paired video dataloader created: {len(dataset)} pairs per epoch")

    else:
        # Use UnifiedDataset (original behavior)
        # Add disp_video for v2v training
        if args.task == "sft:v2v" or (args.extra_inputs and "disp_video" in args.extra_inputs):
            assert "disp_video" in data_file_keys, f"disp_video not in data_file_keys: {data_file_keys}"
            special_operators["disp_video"] = ToAbsolutePath(args.dataset_base_path) >> LoadVideo(
                args.num_frames, 4, 1,
                frame_processor=ImageCropAndResize(args.height, args.width, args.max_pixels, 16, 16)
            )

        dataset = UnifiedDataset(
            base_path=args.dataset_base_path,
            metadata_path=args.dataset_metadata_path,
            repeat=args.dataset_repeat,
            data_file_keys=data_file_keys,
            main_data_operator=UnifiedDataset.default_video_operator(
                base_path=args.dataset_base_path,
                max_pixels=args.max_pixels,
                height=args.height,
                width=args.width,
                height_division_factor=16,
                width_division_factor=16,
                num_frames=args.num_frames,
                time_division_factor=4,
                time_division_remainder=1,
            ),
            special_operator_map=special_operators
        )
    model = WanTrainingModule(
        model_paths=args.model_paths,
        model_id_with_origin_paths=args.model_id_with_origin_paths,
        tokenizer_path=args.tokenizer_path,
        audio_processor_path=args.audio_processor_path,
        trainable_models=args.trainable_models,
        lora_base_model=args.lora_base_model,
        lora_target_modules=args.lora_target_modules,
        lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha,
        lora_checkpoint=args.lora_checkpoint,
        preset_lora_path=args.preset_lora_path,
        preset_lora_model=args.preset_lora_model,
        use_gradient_checkpointing=args.use_gradient_checkpointing,
        use_gradient_checkpointing_offload=args.use_gradient_checkpointing_offload,
        disable_gradient_checkpointing=args.disable_gradient_checkpointing,
        extra_inputs=args.extra_inputs,
        fp8_models=args.fp8_models,
        offload_models=args.offload_models,
        task=args.task,
        device="cpu" if args.initialize_model_on_cpu else accelerator.device,
        max_timestep_boundary=args.max_timestep_boundary,
        min_timestep_boundary=args.min_timestep_boundary,
        v2v_concat_mode=args.v2v_concat_mode,
        v2v_channel_patch_embed_mode=args.v2v_channel_patch_embed_mode,
        v2v_channel_condition_source=args.v2v_channel_condition_source,
        frame_independent_vae=args.frame_independent_vae,
        frame_independent_rope_temporal_scale=getattr(args, "frame_independent_rope_temporal_scale", 1.0),
        train_vae_decoder_final_layer=args.train_vae_decoder_final_layer,
        use_wan_track_decoder_head=args.use_wan_track_decoder_head,
        wan_track_decoder_head_type=args.wan_track_decoder_head_type,
        wan_track_decoder_head_hidden_dim=args.wan_track_decoder_head_hidden_dim,
        wan_track_decoder_head_out_dim=getattr(args, "wan_track_decoder_head_out_dim", 3),
        wan_track_decoder_head_kernel_size=args.wan_track_decoder_head_kernel_size,
        wan_track_decoder_head_init=args.wan_track_decoder_head_init,
        wan_track_decoder_head_output_activation=getattr(args, "wan_track_decoder_head_output_activation", "none"),
        model_variant=args.model_variant,
        checkpoint_path=args.checkpoint_path,
        use_perlayer_camera_control=args.use_perlayer_camera_control,
        use_pre_dit_camera_injection=args.use_pre_dit_camera_injection,
        use_noise_camera_injection=args.use_noise_camera_injection,
        pre_dit_noise_injection_std=args.pre_dit_noise_injection_std,
        camera_condition_scale=args.camera_condition_scale,
        camera_injection_mode=args.camera_injection_mode,
        camera_pose_mode=args.camera_pose_mode,
        camera_pose_dim=args.camera_pose_dim,
        camera_pose_frame_stride=args.camera_pose_frame_stride,
        recammaster_compat=args.recammaster_compat,
        use_perlayer_camera_projector=args.use_perlayer_camera_projector,
        camera_targets_only=args.camera_targets_only,
        camera_plucker_encoder_mode=args.camera_plucker_encoder_mode,
        multimodality_nvs=args.multimodality_nvs,
        multimodality_tracking=getattr(args, "multimodality_tracking", False),
        use_camera_motion_condition=getattr(args, "use_camera_motion_condition", False),
        debug_onehot_camera=args.debug_onehot_camera,
        track_xyz_normalization=args.track_xyz_normalization,
        residual_signed_log_ratio=getattr(args, "residual_signed_log_ratio", False),
        track_xyz_quantile_low=args.track_xyz_quantile_low,
        track_xyz_quantile_high=args.track_xyz_quantile_high,
        use_xyz_video_condition=args.use_xyz_video_condition,
        xyz_video_condition_scale=args.xyz_video_condition_scale,
        xyz_video_condition_mode=getattr(args, "xyz_video_condition_mode", "xyz"),
        xyz_video_condition_cfg_dropout_prob=getattr(args, "xyz_video_condition_cfg_dropout_prob", 0.0),
        camera_condition_cfg_dropout_prob=getattr(args, "camera_condition_cfg_dropout_prob", 0.0),
        use_query_frame_impulse_condition=getattr(args, "use_query_frame_impulse_condition", False),
        predict_track_residual=args.predict_track_residual,
        residual_zero_center_normalization=args.residual_zero_center_normalization,
        residual_linear_normalization=args.residual_linear_normalization,
        residual_asinh_normalization=args.residual_asinh_normalization,
        residual_asinh_tau=args.residual_asinh_tau,
        residual_asinh_range=args.residual_asinh_range,
        residual_log_scale_factor=args.residual_log_scale_factor,
        track_supervision_subsample_density=getattr(args, "track_supervision_subsample_density", 1.0),
        track_supervision_inpaint_mode=getattr(args, "track_supervision_inpaint_mode", "nearest"),
        track_supervision_gaussian_std=getattr(args, "track_supervision_gaussian_std", 1.0),
        track_supervision_sampling_mode=getattr(args, "track_supervision_sampling_mode", "random"),
        track_motion_mask_percentile=getattr(args, "track_motion_mask_percentile", 65.0),
        track_motion_mask_threshold=getattr(args, "track_motion_mask_threshold", 0.0),
        **explicit_motion_loss_kwargs,
        latent_diffusion_loss_weight=args.latent_diffusion_loss_weight,
        validation_in_explicit_3d_space=getattr(args, "validation_in_explicit_3d_space", True),
        normalize_track_with_xyz_cond_stats=args.normalize_track_with_xyz_cond_stats,
        precomputed_prompt_context=args.precomputed_prompt_context,
        prenormalized_track_video_signed_log=getattr(args, "prenormalized_track_video_signed_log", False),
        track_video_loss_mask_datasets=getattr(args, "track_video_loss_mask_datasets", ""),
        drop_text_prob=args.drop_text_prob,
        cache_default_prompt_embs=args.cache_default_prompt_embs,
        prompt_emb_cache_texts=[args.stream3r_default_prompt, args.nvs_default_prompt],
        offload_t5_after_prompt_cache=args.offload_t5_after_prompt_cache,
        drop_video_prob=args.drop_video_prob,
        drop_t2v_prob=args.drop_t2v_prob,
        drop_i2v_prob=args.drop_i2v_prob,
        input_video_noise_strength=args.input_video_noise_strength,
        input_video_noise_random_max=args.input_video_noise_random_max,
        v2v_first_frame_noise_offset_steps=args.v2v_first_frame_noise_offset_steps,
        v2v_target_latent_init_mode=args.v2v_target_latent_init_mode,
        v2v_target_latent_init_std=args.v2v_target_latent_init_std,
        v2v_target_latent_noise_std=args.v2v_target_latent_noise_std,
    )
    _assert_explicit_motion_loss_module_values(model, explicit_motion_loss_kwargs)
    model_logger = ModelLogger(
        args.output_path,
        remove_prefix_in_ckpt=args.remove_prefix_in_ckpt,
        log_freq=args.wandb_log_freq,
        wandb_log_gradients=args.wandb_log_gradients,
        wandb_log_parameters=args.wandb_log_parameters,
        max_checkpoints_to_keep=args.max_checkpoints_to_keep,
        checkpoint_milestone_steps=getattr(args, "checkpoint_milestone_steps", 0),
        allow_existing_checkpoints=args.allow_existing_checkpoints,
        initial_step=getattr(args, "initial_step", 0),
    )
    launcher_map = {
        "sft:data_process": launch_data_process_task,
        "direct_distill:data_process": launch_data_process_task,
        "sft": launch_training_task,
        "sft:train": launch_training_task,
        "sft:v2v": launch_training_task,
        "sft:trackjit": launch_training_task,
        "direct_distill": launch_training_task,
        "direct_distill:train": launch_training_task,
    }

    try:
        if bool(getattr(args, "track_jit_sample_only", False)):
            import numpy as _np
            from safetensors.torch import load_file as _load_file
            unwrapped = accelerator.unwrap_model(model)
            ckpt = str(args.track_jit_sample_ckpt or "")
            if not ckpt:
                raise ValueError("--track_jit_sample_only requires --track_jit_sample_ckpt")
            _res = unwrapped.pipe.dit.load_state_dict(_load_file(ckpt, device="cpu"), strict=False)
            if _res.missing_keys:
                raise RuntimeError(
                    f"[sample] checkpoint {ckpt} is missing {len(_res.missing_keys)} predictor params "
                    f"(e.g. {list(_res.missing_keys)[:5]}) — wrong arch/checkpoint? Refusing to sample from a "
                    "partially-loaded model (--track_jit_arch must match how the ckpt was trained)."
                )
            if _res.unexpected_keys and accelerator.is_main_process:
                print(f"[sample] WARNING: ignoring {len(_res.unexpected_keys)} unexpected ckpt keys "
                      f"(e.g. {list(_res.unexpected_keys)[:5]}).")
            unwrapped.pipe.dit.eval()
            _loader = val_dataloader if val_dataloader is not None else train_dataloader
            if isinstance(_loader, dict):
                _loader = next(iter(_loader.values()))
            if isinstance(_loader, (list, tuple)):
                _loader = _loader[0]
            _out_dir = str(args.track_jit_sample_out or "") or os.path.join(str(args.output_path), "samples")
            import re as _re
            _m = _re.search(r"step-?(\d+)", os.path.basename(str(ckpt)))   # record the checkpoint step in filenames
            _step = f"_step{int(_m.group(1)):06d}" if _m else ""
            if accelerator.is_main_process:
                os.makedirs(_out_dir, exist_ok=True)
                print(f"[sample] loaded {ckpt} (missing={len(_res.missing_keys)}, unexpected={len(_res.unexpected_keys)}) -> {_out_dir}")
                unwrapped.track_jit_sample_mode = str(getattr(args, "track_jit_sample_mode", "joint") or "joint")
                for _i, _data in enumerate(_loader):
                    if _i >= int(args.track_jit_sample_batches):
                        break
                    _o = unwrapped.sample_track(_data, num_steps=int(args.track_jit_sample_steps),
                                                cfg_scale=float(args.track_jit_sample_cfg_scale),
                                                dyn_only=bool(getattr(args, "track_jit_sample_dyn_only", False)),
                                                dyn_all_fg=bool(getattr(args, "track_jit_sample_dyn_all_fg", False)),
                                                sparse_valid=bool(getattr(args, "track_jit_sample_sparse_valid", False)),
                                                progress=bool(getattr(args, "track_jit_sample_progress", False)),
                                                teacher_ts=str(args.track_jit_sample_teacher_ts or ""),
                                                sample_method=str(args.track_jit_sample_method),
                                                clamp_query_frame=bool(args.track_jit_sample_clamp_query_frame),
                                                bg_square=bool(args.track_jit_sample_bg_square),
                                                bg_square_size=int(args.track_jit_sample_bg_square_size),
                                                bg_square_count=int(args.track_jit_sample_bg_square_count))
                    if _o.get("fixed_query"):
                        import json as _json
                        from diffsynth.modality_forcing.viz import save_sample_mp4 as _save_mp4
                        _mj = os.path.join(_out_dir, "metrics.jsonl")
                        _mp4 = os.path.join(_out_dir, f"sample_{_i:03d}_fixed64_strip{_step}.mp4")
                        _p = os.path.join(_out_dir, f"sample_{_i:03d}_fixed64{_step}.npz")
                        _fixed_keys = (
                            "fixed_all_n_pts", "fixed_all_resid_vs_zero", "fixed_all_cos",
                            "fixed_all_pred_k", "fixed_all_abs_epe", "fixed_all_abs_vs_zero",
                            "fixed_fg_n_pts", "fixed_fg_resid_vs_zero", "fixed_fg_cos",
                            "fixed_fg_pred_k", "fixed_fg_abs_epe", "fixed_fg_abs_vs_zero",
                            "fixed_bg_n_pts", "fixed_bg_resid_vs_zero", "fixed_bg_cos",
                            "fixed_bg_pred_k", "fixed_bg_abs_epe", "fixed_bg_abs_vs_zero",
                        )
                        _extra = {_k: float(_o[_k].item()) for _k in _fixed_keys
                                  if _k in _o and hasattr(_o[_k], "item")}
                        if _o.get("pred_ratio") is not None and _o.get("gt_ratio") is not None:
                            _np.savez(_p,
                                      pred_ratio=_o["pred_ratio"].float().cpu().numpy(),
                                      gt_ratio=_o["gt_ratio"].float().cpu().numpy(),
                                      valid=_o["valid"].float().cpu().numpy(),
                                      **_extra)
                            _fps = int(getattr(args, "debug_latents_fps", 10))
                            _save_mp4(_mp4, _o.get("rgb"), [("track", _o["pred_ratio"], _o["gt_ratio"], _o["valid"])], fps=_fps)
                        with open(_mj, "a") as _f:
                            _f.write(_json.dumps({"batch": _i, "ckpt": ckpt, "modality": "track_fixed64",
                                                  **_extra, "mp4": _mp4, "npz": _p}) + "\n")
                        print(
                            f"[sample] batch {_i} [track FIXED64]: "
                            f"all_abs_epe={_extra.get('fixed_all_abs_epe', float('nan')):.5f} "
                            f"fg_abs_epe={_extra.get('fixed_fg_abs_epe', float('nan')):.5f} "
                            f"fg_resid_vs_zero={_extra.get('fixed_fg_resid_vs_zero', float('nan')):.3f} "
                            f"fg_cos={_extra.get('fixed_fg_cos', float('nan')):.3f} "
                            f"bg_pred_k={_extra.get('fixed_bg_pred_k', float('nan')):.4f} "
                            f"bg_abs_epe={_extra.get('fixed_bg_abs_epe', float('nan')):.5f} "
                            f"-> {_mp4}"
                        )
                        continue
                    if _o.get("dyn_only") and _o.get("pred_ratio") is None:
                        # fast diagnostic: largest-dyn-object only, no dense field
                        print(f"[sample] batch {_i} [track DYN-ONLY]: || HONEST resid_vs_zero={float(_o['resid_vs_zero']):.3f} "
                              f"cos={float(_o['resid_cos_dyn']):.3f} "
                              f"abs_epe={float(_o.get('abs_epe_dyn', float('nan'))):.4f} "
                              f"abs_vs_zero={float(_o.get('abs_vs_zero_dyn', float('nan'))):.3f} "
                              f"(n_pts={int(float(_o['frac_dynamic']))})")
                        continue
                    _p = os.path.join(_out_dir, f"sample_{_i:03d}{_step}.npz")
                    import json as _json
                    from diffsynth.modality_forcing.viz import save_sample_mp4 as _save_mp4
                    _mp4 = os.path.join(_out_dir, f"sample_{_i:03d}_strip{_step}.mp4")
                    _mj = os.path.join(_out_dir, "metrics.jsonl")
                    _fps = int(getattr(args, "debug_latents_fps", 10))
                    if "track_epe" in _o:                            # jointjit (modality-forcing): depth+track
                        _np.savez(_p, mode=_o["mode"], depth_abs_rel=_o["depth_abs_rel"], track_epe=_o["track_epe"],
                                  track_epe_fg=_o.get("track_epe_fg", float("nan")),
                                  pred_depth=_o["pred_depth"].float().cpu().numpy(), gt_depth=_o["gt_depth"].float().cpu().numpy(),
                                  pred_track=_o["pred_track"].float().cpu().numpy(), gt_track=_o["gt_track"].float().cpu().numpy())
                        _save_mp4(_mp4, _o.get("rgb"),
                                  [("depth", _o["pred_depth"], _o["gt_depth"], _o["depth_valid"]),
                                   ("track", _o["pred_track_resid"], _o["gt_track_resid"],
                                    _o.get("track_valid_fg", _o["track_valid"]))], fps=_fps)  # FG mask (not bg-dominated)
                        _met = {"batch": _i, "ckpt": ckpt, "mode": _o["mode"], "depth_abs_rel": float(_o["depth_abs_rel"]),
                                "track_epe_all": float(_o["track_epe"]), "track_epe_fg": float(_o.get("track_epe_fg", float("nan"))),
                                "mp4": _mp4, "npz": _p}
                        with open(_mj, "a") as _f: _f.write(_json.dumps(_met) + "\n")
                        print(f"[sample] batch {_i} [{_o['mode']}]: depth AbsRel={_o['depth_abs_rel']:.5f} "
                              f"track EPE(all)={_o['track_epe']:.5f} EPE(fg)={_o.get('track_epe_fg', float('nan')):.5f} -> {_mp4}")
                        continue
                    _epe = float(_o["epe"].item())
                    _ar = float(_o["abs_rel"].item()) if "abs_rel" in _o else float("nan")   # depth AbsRel (consistent metric)
                    _savez_kw = dict(pred_abs=_o["pred_abs"].float().cpu().numpy(),
                                     gt_abs=_o["gt_abs"].float().cpu().numpy(),
                                     valid=_o["valid"].float().cpu().numpy(), epe=_epe, abs_rel=_ar)
                    if "pred_ratio" in _o:                           # K-space residual -> re-decode with ANOTHER
                        _savez_kw["pred_ratio"] = _o["pred_ratio"].float().cpu().numpy()  # backend's xyz_cond (backend swap)
                        _savez_kw["gt_ratio"] = _o["gt_ratio"].float().cpu().numpy()
                    _np.savez(_p, **_savez_kw)
                    _kind = "depth" if int(_o["pred_abs"].shape[1]) == 1 else "track"
                    if _kind == "track":                              # colorize the K-space residual (residual_diag look)
                        _save_mp4(_mp4, _o.get("rgb"), [("track", _o["pred_ratio"], _o["gt_ratio"], _o["valid"])], fps=_fps)
                    else:
                        _save_mp4(_mp4, _o.get("rgb"), [("depth", _o["pred_abs"], _o["gt_abs"], _o["valid"])], fps=_fps)
                    _extra = {}
                    for _k in (
                        "epe_dyn", "apd", "apd_dyn", "frac_dynamic",
                        "epe_sim3", "apd_sim3", "epe_sim3_dyn", "apd_sim3_dyn",
                        "epe_resid_k_dyn", "resid_vs_zero", "resid_cos_dyn", "resid_bg_noise",
                        "abs_epe_dyn", "abs_vs_zero_dyn", "fg_apd", "fg_abs_epe",
                        "fg_resid_vs_zero", "fg_cos", "fg_query_pool",
                        "bg_pred_k", "bg_abs_epe", "bg_query_pool",
                        "bg_square_pred_k", "bg_square_abs_epe", "bg_square_resid_epe",
                        "bg_square_apd", "bg_square_query_count",
                        "bg_square_pred_k_each", "bg_square_abs_epe_each", "bg_square_resid_epe_each",
                        "bg_square_apd_each", "bg_square_query_count_each",
                        "fg_abs_epe_frames", "fg_resid_epe_frames", "fg_resid_vs_zero_frames",
                        "bg_square_abs_epe_frames", "bg_square_resid_epe_frames",
                    ):
                        if _k not in _o:
                            continue
                        _v = _o[_k]
                        if hasattr(_v, "detach"):
                            _vv = _v.detach().float().cpu()
                            _extra[_k] = float(_vv.item()) if _vv.ndim == 0 else _vv.tolist()
                        elif hasattr(_v, "item"):
                            _extra[_k] = float(_v.item())
                    with open(_mj, "a") as _f:
                        _f.write(_json.dumps({"batch": _i, "ckpt": ckpt, "modality": _kind, "epe": _epe,
                                              "abs_rel": _ar, **_extra, "mp4": _mp4, "npz": _p}) + "\n")
                    _g = lambda k: _extra.get(k, float("nan"))
                    _ds = (f" | RAW EPE_dyn={_g('epe_dyn'):.5f} APD={_g('apd'):.4f}/dyn{_g('apd_dyn'):.4f}"
                           f" | SIM3 EPE={_g('epe_sim3'):.5f}/dyn{_g('epe_sim3_dyn'):.5f}"
                           f" APD={_g('apd_sim3'):.4f}/dyn{_g('apd_sim3_dyn'):.4f} (dyn={_g('frac_dynamic'):.1%})"
                           f" || HONEST resid_vs_zero={_g('resid_vs_zero'):.3f} cos={_g('resid_cos_dyn'):.3f}"
                           f" bg_noise={_g('resid_bg_noise'):.3f}"
                           if "epe_dyn" in _extra else "")
                    print(f"[sample] batch {_i} [{_kind}]: EPE(all)={_epe:.5f} AbsRel={_ar:.5f}{_ds} -> {_mp4}")
            accelerator.wait_for_everyone()
        else:
            launcher = launcher_map[args.task]
            if launcher is launch_training_task:
                launcher(
                    accelerator,
                    dataset,
                    model,
                    model_logger,
                    args=args,
                    train_dataloader=train_dataloader,
                    val_dataloader=val_dataloader,
                )
            else:
                launcher(accelerator, dataset, model, model_logger, args=args)
    finally:
        # Clean up distributed process group to avoid resource leak
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
