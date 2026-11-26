import argparse


def add_xyz_video_condition_config(parser: argparse.ArgumentParser):
    """
    Optional RGB+XYZ conditioning (adds a normalized XYZ "video" to RGB pixel-wise before VAE encoding).
    Disabled by default.
    """
    parser.add_argument(
        "--use_xyz_video_condition",
        default=False,
        action="store_true",
        help="Enable RGB+XYZ conditioning: pixel-wise add normalized XYZ (from depth/camera) to the RGB input video before VAE encoding.",
    )
    parser.add_argument(
        "--xyz_video_condition_scale",
        type=float,
        default=1.0,
        help="Scale for the added XYZ conditioning term (RGB := clamp(RGB + scale * XYZ_norm, -1, 1)).",
    )
    parser.add_argument(
        "--xyz_video_condition_aug_prob",
        type=float,
        default=0.0,
        help=(
            "(Training) Probability to apply xyz_video_cond noise augmentation to a sample (0 disables). "
            "Recommended: 0.5 to augment half of training samples. "
            "This bridges train/inference domain gap (GT xyz vs Stream3R/DA3 predicted xyz)."
        ),
    )
    parser.add_argument(
        "--xyz_video_condition_noise_std",
        type=float,
        default=0.0,
        help=(
            "(Training) Additive Gaussian noise std applied to xyz_video_cond after /common_scale (in normalized XYZ units). "
            "Recommended: 0.15 (based on Stream3R median error ~0.10, mean ~0.15). "
            "Simulates monocular 3D prediction errors from Stream3R/DA3 at inference time."
        ),
    )
    parser.add_argument(
        "--xyz_video_condition_z_noise_std",
        type=float,
        default=0.0,
        help=(
            "(Training) Extra Gaussian noise std applied only to the Z channel (depth axis) of xyz_video_cond. "
            "Recommended: 0.0-0.1 (depth is often less accurate than XY in monocular models)."
        ),
    )
    parser.add_argument(
        "--xyz_video_condition_frame_scale_std",
        type=float,
        default=0.0,
        help=(
            "(Training) Per-frame multiplicative scale jitter (log-normal std) to simulate depth scale flicker. "
            "Recommended: 0.05-0.1 (simulates per-frame scale drift in relative depth models like DA3Mono)."
        ),
    )
    parser.add_argument(
        "--xyz_video_condition_dropout_prob",
        type=float,
        default=0.0,
        help=(
            "(Training) Randomly drop valid xyz pixels with this probability (mask them invalid and zero values). "
            "Recommended: 0.05-0.1 (simulates confidence-based masking and missing data at inference time)."
        ),
    )
    parser.add_argument(
        "--stream3r_rgb_noise_prob",
        type=float,
        default=0.0,
        help=(
            "(Training) Pixel-space RGB Gaussian-noise augmentation probability per frame "
            "for Stream3R samples. Default 0 keeps existing runs unchanged. "
            "TrackCraft3r-style photometric noise uses 0.15 with sigma in [5,20] uint8 levels."
        ),
    )
    parser.add_argument(
        "--stream3r_rgb_noise_sigma_min",
        type=float,
        default=5.0,
        help="Minimum uint8-space sigma for --stream3r_rgb_noise_prob.",
    )
    parser.add_argument(
        "--stream3r_rgb_noise_sigma_max",
        type=float,
        default=20.0,
        help="Maximum uint8-space sigma for --stream3r_rgb_noise_prob.",
    )
    parser.add_argument(
        "--xyz_video_condition_mode",
        type=str,
        default="xyz",
        choices=["xyz", "depth", "none"],
        help=(
            "Conditioning mode for xyz_video_cond: "
            "'xyz' (default) uses full 3D pointmap (X,Y,Z); "
            "'depth' uses only Z-channel with log normalization (better dynamic range); "
            "'none' disables geometric conditioning (adapter still computes xyz for residual target)."
        ),
    )
    parser.add_argument(
        "--xyz_video_condition_cfg_dropout_prob",
        type=float,
        default=0.0,
        help=(
            "(Training) CFG-style full-signal dropout: probability to zero out the ENTIRE xyz/depth "
            "conditioning signal per sample. Enables classifier-free guidance at inference time. "
            "Recommended: 0.10-0.15."
        ),
    )
    parser.add_argument(
        "--camera_condition_cfg_dropout_prob",
        type=float,
        default=0.0,
        help=(
            "(Training) CFG-style full-signal dropout: probability to zero out the ENTIRE camera pose "
            "conditioning signal per sample. Enables classifier-free guidance at inference time. "
            "Recommended: 0.10-0.15."
        ),
    )
    return parser


def add_query_frame_impulse_condition_config(parser: argparse.ArgumentParser):
    """
    Optional query-frame impulse conditioning for VDM 3D tracking.

    When enabled, the pipeline encodes a binary impulse video (1 at the query frame, else 0) with the Wan VAE
    and concatenates it to the existing xyz control latents along channels. Disabled by default.
    """
    parser.add_argument(
        "--use_query_frame_impulse_condition",
        default=False,
        action="store_true",
        help="Enable query-frame impulse conditioning (binary impulse video encoded by VAE and concatenated to control latents).",
    )
    return parser


def add_inference_config(parser: argparse.ArgumentParser):
    """
    Add common inference CLI args shared by WanVideo inference scripts.

    DEPRECATED: Use add_essential_inference_config for new scripts.
    This function is kept for backward compatibility only.
    """
    parser.add_argument(
        "--num_inference_steps",
        type=int,
        default=50,
        help="Number of diffusion denoising steps.",
    )
    parser.add_argument(
        "--cfg_scale",
        type=float,
        default=5.0,
        help="Classifier-free guidance scale.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run inference on (cuda/cpu).",
    )
    return parser


def add_essential_inference_config(parser: argparse.ArgumentParser):
    """
    Add only essential user-facing inference arguments.

    Technical diffusion parameters (cfg_scale, num_inference_steps, sigma_shift,
    tiled, tile_size, tile_stride) should be hardcoded in the script as reasonable
    defaults, following the official inference example pattern.
    """
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run inference on (cuda/cpu).",
    )
    return parser


def add_video_output_config(parser: argparse.ArgumentParser):
    """
    Add video output quality args shared by inference scripts.
    """
    parser.add_argument(
        "--video_quality",
        type=int,
        default=6,
        help="Video quality (1-10): 1=smallest file, 10=largest.",
    )
    parser.add_argument(
        "--video_fps",
        type=int,
        default=16,
        help="Video FPS (frames per second).",
    )
    return parser


def add_camera_control_config(
    parser: argparse.ArgumentParser,
    *,
    default_camera_injection_mode: str = "projector",
    default_plucker_encoder_mode: str = "patchify",
    allow_auto_plucker_encoder_mode: bool = False,
    include_camera_condition_scale: bool = False,
    include_debug_camera_control: bool = False,
    include_use_perlayer_camera_projector: bool = False,
):
    """
    Add common camera-control CLI args shared by training/inference.

    Args:
        parser: ArgumentParser instance to add arguments to
        default_camera_injection_mode: Default camera injection mode
        default_plucker_encoder_mode: Default Plücker encoder mode ("patchify" or "control_adapter")
        allow_auto_plucker_encoder_mode: Allow "auto" mode for inference (infer from checkpoint)
        include_camera_condition_scale: Include --camera_condition_scale arg (for inference)
        include_debug_camera_control: Include --debug_camera_control arg (for verbose debugging)
        include_use_perlayer_camera_projector: Include --use_perlayer_camera_projector arg

    Notes:
    - `camera_plucker_encoder_mode` determines how Plücker rays are encoded:
      * "patchify": PixelUnshuffle+Conv2d (24D → 6D) + per-layer Conv3d (6D → dim)
      * "control_adapter": SimpleAdapter (24D → dim) + per-layer Conv3d (dim → dim)
    - For `direct_raymap_add` mode, plucker_encoder_mode chooses between patchify or control_adapter
    - `camera_condition_scale` is an inference-facing knob; keep it optional here.
    """
    parser.add_argument(
        "--use_perlayer_camera_control",
        default=False,
        action="store_true",
        help="Use per-layer camera control: adds camera features to each DiT block.",
    )
    parser.add_argument(
        "--camera_injection_mode",
        type=str,
        default=default_camera_injection_mode,
        choices=["projector", "add", "direct_raymap_add", "rt_projector"],
        help="Camera injection mode for per-layer control: "
        "'projector' (ReCamMaster-style: camera features added to normalized input, attention output projected), "
        "'add' (video4spatial_ttt-style: camera features directly added to x before attention), "
        "'direct_raymap_add' (paper-style: per-layer encoding of raw 6D Plücker raymaps, no global SimpleAdapter), or "
        "'rt_projector' (ReCamMaster-style: per-layer projector + per-layer Linear RT encoder; no Plücker rays).",
    )
    parser.add_argument(
        "--recammaster_compat",
        default=False,
        action="store_true",
        help="Enable ReCamMaster compatibility mode (e.g., disable domain tokens and suppress domain_embedding warnings).",
    )
    parser.add_argument(
        "--camera_pose_mode",
        type=str,
        default="packed",
        choices=["packed", "raw"],
        help="RT pose feature mode for rt_projector: "
        "'packed' (default, 12*4=48 features per latent frame), "
        "or 'raw' (12D RT per latent frame, ReCamMaster official style).",
    )
    parser.add_argument(
        "--camera_pose_dim",
        type=int,
        default=None,
        help="Override RT pose feature dimension for rt_projector. "
        "Defaults to 48 for packed mode or 12 for raw mode when unset.",
    )
    parser.add_argument(
        "--camera_pose_frame_stride",
        type=int,
        default=4,
        help="Frame stride when camera_pose_mode=raw (default: 4, matches Wan VAE temporal compression).",
    )
    if include_camera_condition_scale:
        parser.add_argument(
            "--camera_condition_scale",
            type=float,
            default=1.0,
            help="Scale factor for camera conditioning features (1.0 = default).",
        )
    parser.add_argument(
        "--camera_targets_only",
        default=False,
        action="store_true",
        help="Apply camera conditioning only on target domains (keeps source domain camera-free; can help color consistency).",
    )

    plucker_choices = ["control_adapter", "patchify"]
    if allow_auto_plucker_encoder_mode:
        plucker_choices = ["auto"] + plucker_choices
    if default_plucker_encoder_mode not in plucker_choices:
        raise ValueError(
            f"Invalid default_plucker_encoder_mode={default_plucker_encoder_mode!r}; "
            f"expected one of {plucker_choices}."
        )
    parser.add_argument(
        "--camera_plucker_encoder_mode",
        type=str,
        default=default_plucker_encoder_mode,
        choices=plucker_choices,
        help="Plücker encoder for projector/add modes: "
        + ("'auto' (infer from checkpoint), " if allow_auto_plucker_encoder_mode else "")
        + "'control_adapter' (SimpleAdapter), or "
        "'patchify' (PixelUnshuffle+Conv2d 24->6, then Conv3d 6->dim).",
    )
    if include_debug_camera_control:
        parser.add_argument(
            "--debug_camera_control",
            default=False,
            action="store_true",
            help="Enable verbose debugging for camera control (prints shapes and values).",
        )
    parser.add_argument(
        "--debug_onehot_camera",
        default=False,
        action="store_true",
        help="DEBUG MODE: Use one-hot embeddings based on trajectory pair index instead of processing Plücker rays. "
        "Helps diagnose if camera control issue is with encoding or injection mechanism.",
    )
    if include_use_perlayer_camera_projector:
        parser.add_argument(
            "--use_perlayer_camera_projector",
            default=True,
            action="store_true",
            help="For direct_raymap_add mode: add ReCamMaster-style identity-initialized projector on attention output (DEFAULT=True, REQUIRED). "
            "Enables: x = x + gate_msa * projector(self_attn(input_x + cam_emb))",
        )
    parser.add_argument(
        "--use_pre_dit_camera_injection",
        default=False,
        action="store_true",
        help="Use VideoX-Fun style camera injection: add camera features to x after patch embedding "
        "but BEFORE DiT blocks. This is ADDITIVE with per-layer injection (both can be enabled). "
        "Requires --use_perlayer_camera_control. Uses control_adapter + pre_dit_cam_encoder. "
        "When enabled, camera features are injected TWICE: once before DiT blocks (pre-DiT) "
        "and again in each DiT block (per-layer). "
        "NOTE: pre_dit_cam_encoder is always initialized for checkpoint compatibility, but only "
        "trained if included in --trainable_models.",
    )
    parser.add_argument(
        "--use_noise_camera_injection",
        default=False,
        action="store_true",
        help="Inject camera features into the token feature map immediately after patch embedding "
        "(i.e., into the 'noisy' features) before domain tokens / DiT blocks. "
        "Requires `dit.control_adapter` and initializes `dit.noise_cam_encoder` (Conv3d(dim→dim), zero-init). "
        "Can be combined with per-layer and/or pre-DiT camera injections.",
    )
    parser.add_argument(
        "--pre_dit_noise_injection_std",
        type=float,
        default=0.0,
        help="Additive Gaussian noise (std) injected into the token feature map right before DiT blocks "
        "(after patchify/conditioning, before flattening). Intended as extra robustness regularization; "
        "0 disables.",
    )
    return parser


def add_dataset_base_config(parser: argparse.ArgumentParser):
    parser.add_argument("--dataset_base_path",
                        type=str,
                        default=None,
                        required=False,
                        help="Base path of the dataset (required unless --use_stream3r_data is enabled).")
    parser.add_argument("--dataset_metadata_path",
                        type=str,
                        default=None,
                        help="Path to the metadata file of the dataset.")
    parser.add_argument(
        "--dataset_repeat",
        type=int,
        default=1,
        help="Number of times to repeat the dataset per epoch.")
    parser.add_argument("--dataset_num_workers",
                        type=int,
                        default=4,
                        help="Number of workers for data loading.")
    parser.add_argument("--dataloader_prefetch_factor",
                        type=int,
                        default=2,
                        help="Number of batches to prefetch per worker. Higher values reduce GPU idle time but use more memory.")
    parser.add_argument(
        "--validation_steps",
        type=int,
        default=0,
        help="Run validation loss every N optimizer steps. 0 disables validation loss logging.")
    parser.add_argument(
        "--validation_batches",
        type=int,
        default=4,
        help="Number of validation batches to average whenever --validation_steps triggers.")
    parser.add_argument(
        "--validation_num_workers",
        type=int,
        default=None,
        help="Number of workers for validation dataloader. Defaults to data_module.num_workers_val when available.")
    parser.add_argument(
        "--validation_timestep_id",
        type=int,
        default=None,
        help=(
            "Optional fixed scheduler timestep index for validation loss. "
            "Use 0 for pure-noise one-step validation; None keeps normal random timestep sampling."
        ))
    parser.add_argument(
        "--validation_split_by_dataset",
        action="store_true",
        help=(
            "Build one validation dataloader per validation_datasets entry and log "
            "validation/loss/<name> separately, in addition to the mean validation/loss."
        ))
    parser.add_argument(
        "--validation_dataset_names",
        type=str,
        default="",
        help=(
            "Optional comma-separated names for --validation_split_by_dataset. "
            "Defaults to names inferred from validation dataset constructors."
        ))
    parser.add_argument(
        "--validation_in_explicit_3d_space",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Always compute validation loss by VAE-decoding to explicit 3D space, "
            "regardless of training loss mode. Ensures fair comparison between latent-space "
            "and explicit-space training runs. Disable with --no_validation_in_explicit_3d_space."
        ))
    parser.add_argument(
        "--data_file_keys",
        type=str,
        default="image,video",
        help="Data file keys in the metadata. Comma-separated.")
    return parser


def add_pointmap_stats_config(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--pointmap_stats_path",
        type=str,
        default=None,
        help="Path to JSON file with global pointmap statistics (used when predicting pointmaps or tracks).",
    )
    return parser


def add_image_size_config(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help=
        "Height of images. Leave `height` and `width` empty to enable dynamic resolution."
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help=
        "Width of images. Leave `height` and `width` empty to enable dynamic resolution."
    )
    parser.add_argument(
        "--max_pixels",
        type=int,
        default=1024 * 1024,
        help="Maximum number of pixels per frame, used for dynamic resolution."
    )
    return parser


def add_video_size_config(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--height",
        type=int,
        default=None,
        help=
        "Height of images. Leave `height` and `width` empty to enable dynamic resolution."
    )
    parser.add_argument(
        "--width",
        type=int,
        default=None,
        help=
        "Width of images. Leave `height` and `width` empty to enable dynamic resolution."
    )
    parser.add_argument(
        "--max_pixels",
        type=int,
        default=1024 * 1024,
        help="Maximum number of pixels per frame, used for dynamic resolution."
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=81,
        help=
        "Number of frames per video. Frames are sampled from the video prefix."
    )
    return parser


def add_model_config(parser: argparse.ArgumentParser):
    parser.add_argument("--model_paths",
                        type=str,
                        default=None,
                        help="Paths to load models. In JSON format.")
    parser.add_argument(
        "--model_id_with_origin_paths",
        type=str,
        default=None,
        help=
        "Model ID with origin paths, e.g., Wan-AI/Wan2.1-T2V-1.3B:diffusion_pytorch_model*.safetensors. Comma-separated."
    )
    parser.add_argument(
        "--model_variant",
        type=str,
        default="it2v",
        choices=["it2v", "vt2v"],
        help=
        "Model variant: 'it2v' (default Wan, for T2V/I2V) or 'vt2v' (Video-to-Video with domain tokens and V2V-specific RoPE)."
    )
    parser.add_argument("--extra_inputs",
                        default=None,
                        help="Additional model inputs, comma-separated. "
                             "Examples: 'disp_video' (for depth prediction), 'pointmap' (for 3D point prediction). "
                             "This determines the prediction target and affects data preprocessing.")
    parser.add_argument(
        "--track_xyz_normalization",
        type=str,
        default="minmax",
        choices=[
            "minmax",
            "signed_log_p2_p98",
            "signed_log_p0_p100",
            "signed_log_ratio",
            "trackcraft3r_seq_zinlier_max",
            "seq_zinlier_max",
        ],
        help=(
            "Normalization applied to `track` XYZ (after cam1 alignment / common_scale) before VAE encoding. "
            "'minmax': per-sequence per-channel min/max -> [-1, 1] (valid pixels only). "
            "'signed_log_p2_p98': PPD-style signed-log1p -> quantile-range normalize (2%%-98%%) -> clamp to [-1.0, 0.5]. "
            "'signed_log_p0_p100': same as signed_log_p2_p98 but uses 0%%-100%% (min/max) instead of 2%%-98%% (no truncation). "
            "'trackcraft3r_seq_zinlier_max': TrackCraft3r-style z-inlier center/max pointmap normalization."
        ),
    )
    parser.add_argument(
        "--track_xyz_quantile_low",
        type=float,
        default=0.0,
        help="Lower quantile for signed_log_p2_p98 normalization (default: 0.02 = 2%%). Set to 0.0 to use actual min (no clipping)."
    )
    parser.add_argument(
        "--track_xyz_quantile_high",
        type=float,
        default=0.98,
        help="Upper quantile for signed_log_p2_p98 normalization (default: 0.98 = 98%%). Set to 1.0 to use actual max (no clipping)."
    )
    parser.add_argument(
        "--predict_track_residual",
        default=False,
        action="store_true",
        help="Predict track residual (track - xyz_video_cond) instead of absolute track. "
        "Requires --use_xyz_video_condition. Background pixels (no motion) will have near-zero residuals, "
        "making the task easier and more focused on moving objects. At inference, predicted residual is added back to xyz_video_cond."
    )
    parser.add_argument(
        "--residual_signed_log_ratio",
        default=False,
        action="store_true",
        help="Build the track diffusion target as difference-of-logs (signed_log_ratio): "
        "(L(P_t/s) - L(P_q/s))*K, K=--residual_log_scale_factor. DECOUPLED from track_xyz_normalization "
        "(which still normalizes the xyz cond) and from the run type (latent/pixel-token). The standard "
        "latent/VAE-space target (K=6). Requires --predict_track_residual + --use_xyz_video_condition. "
        "Inference inverts it via --residual_decode_space signed_log_ratio."
    )
    parser.add_argument(
        "--residual_target_xyz_source",
        type=str,
        default="clean",
        choices=["augmented", "clean"],
        help=(
            "(Training, Stream3R adapter) When --predict_track_residual is enabled, "
            "choose whether the residual target is computed against the augmented xyz_video_cond "
            "(after xyz noise/dropout) or the clean xyz_video_cond (before augmentation). "
            "Default: clean. Inference behavior is unchanged."
        ),
    )
    parser.add_argument(
        "--residual_zero_center_normalization",
        default=False,
        action="store_true",
        help=(
            "When --predict_track_residual is enabled, normalize residuals such that residual=0 "
            "(static background) always maps to 0 in normalized space. "
            "This ensures consistent background color across all sequences, making it easier for the model "
            "to learn that static regions should be zero. If disabled (default), residual=0 maps to different "
            "values per sequence depending on the min/max/quantile range. "
            "IMPORTANT: if you compare GT vs pred in normalized space, normalize GT using the SAME stats source as inference."
        ),
    )
    parser.add_argument(
        "--residual_linear_normalization",
        default=False,
        action="store_true",
        help=(
            "When --predict_track_residual is enabled, use fixed zero-preserving linear normalization "
            "(clamp(residual * K, [-1,1])) instead of signed-log residual normalization. "
            "Reuses --residual_log_scale_factor as the linear K for backward compatibility."
        ),
    )
    parser.add_argument(
        "--residual_asinh_normalization",
        default=False,
        action="store_true",
        help=(
            "When --predict_track_residual is enabled, use fixed zero-preserving asinh normalization "
            "instead of signed-log residual normalization: "
            "asinh(residual / tau) / asinh(range / tau)."
        ),
    )
    parser.add_argument(
        "--residual_asinh_tau",
        type=float,
        default=0.05,
        help="Tau parameter for --residual_asinh_normalization.",
    )
    parser.add_argument(
        "--residual_asinh_range",
        type=float,
        default=4.0,
        help="Residual range parameter mapped to normalized magnitude 1.0 for --residual_asinh_normalization.",
    )
    parser.add_argument(
        "--residual_log_scale_factor",
        type=float,
        default=3.0,
        help=(
            "Extra linear scale applied to residuals AFTER signed-log normalization in zero-center mode. "
            "Effective only when --predict_track_residual and --residual_zero_center_normalization are enabled. "
            "Larger values make residuals occupy more of [-1,1] without changing xyz quantile stats."
        ),
    )
    parser.add_argument(
        "--track_supervision_subsample_density",
        type=float,
        default=1.0,
        help=(
            "Sparse-supervision calibration knob. Fraction in [0, 1] of query-frame-valid pixels to keep "
            "as supervised positions. 1.0 (default) = full dense supervision (no change to current behavior). "
            "Values <1.0 randomly drop pixels from --extra_inputs=track's validity mask at training time, "
            "expand the kept set amodally across all T frames, and (if enabled) inpaint the dropped pixels in "
            "the dense track tensor for VAE-friendliness. The masked auxiliary explicit-3D loss only "
            "supervises the kept positions. Use to validate sparse-supervision plumbing on dense Kubric data "
            "before deploying on natively-sparse PointOdyssey / Dynamic Replica / TAP-Vid. "
            "See docs/2026-05-14_trackcraft3r_sparse_supervision_mechanism.md."
        ),
    )
    parser.add_argument(
        "--track_supervision_inpaint_mode",
        type=str,
        default="nearest",
        choices=["nearest", "linear", "gaussian", "isotropic_gaussian", "noise", "none"],
        help=(
            "How to fill the dropped pixels in the dense track tensor when "
            "--track_supervision_subsample_density<1.0. 'nearest' (default) uses per-frame "
            "Euclidean distance transform to copy the value of the nearest kept pixel, "
            "avoiding sharp zero-fill boundaries that fight the Wan VAE decoder's smoothness "
            "bias. 'linear' uses per-frame piecewise-linear interpolation over the irregular "
            "kept-pixel set and nearest fallback outside the convex hull. 'gaussian' fills "
            "unsupervised pixels with iid isotropic Gaussian noise while still masking them "
            "out of the explicit loss. 'none' leaves the track tensor unchanged while still "
            "sparsifying the explicit-loss mask."
        ),
    )
    parser.add_argument(
        "--track_supervision_gaussian_std",
        type=float,
        default=1.0,
        help=(
            "Standard deviation for --track_supervision_inpaint_mode=gaussian. "
            "The fill is used only for invalid/unsupervised dense target values; "
            "the explicit loss mask still excludes those pixels."
        ),
    )
    parser.add_argument(
        "--track_supervision_sampling_mode",
        type=str,
        default="random",
        choices=["random", "dynamic_mask", "dynamic_motion"],
        help=(
            "How to choose kept sparse-supervision pixels when "
            "--track_supervision_subsample_density<1.0. 'random' keeps a uniform random "
            "subset of query-frame-valid pixels. 'dynamic_mask' keeps the same target "
            "label density but samples only from a dataset-provided "
            "track_supervision_sampling_mask, currently Kubric query-frame segm>0. "
            "'dynamic_motion' builds that candidate mask from GT track displacement relative "
            "to the query frame."
        ),
    )
    parser.add_argument(
        "--track_motion_mask_percentile",
        type=float,
        default=65.0,
        help=(
            "Percentile threshold for dataset-side motion-derived track supervision masks. "
            "Used by --track_supervision_sampling_mode=dynamic_motion; lower values include more pixels."
        ),
    )
    parser.add_argument(
        "--track_motion_mask_threshold",
        type=float,
        default=0.0,
        help=(
            "Absolute displacement threshold for motion-derived track masks, in /common_scale units. "
            "If >0, this overrides --track_motion_mask_percentile."
        ),
    )
    parser.add_argument(
        "--stream3r_common_scale_stat",
        type=str,
        default="mean",
        choices=[
            "mean", "avg_dis", "avg_dist", "average_distance",
            "median", "q02_q98_mean", "q02_q98_median",
            "query_p60", "dynamic_mean", "dynamic_q60",
        ],
        help=(
            "Statistic used to compute Stream3R common_scale from valid XYZ norms before any downstream "
            "normalization. 'avg_dis'/'avg_dist' are aliases for 'mean' and match 4RC/Track3R avg_dis; "
            "'mean' is kept for backward compatibility. 'median' is a robust ablation. "
            "'q02_q98_*' trims the outer 2%% tails of valid point norms before reducing. "
            "'query_p60' uses p60 of query-frame-only norms (best cross-dataset alignment). "
            "'dynamic_mean' uses mean query-frame norm over GT dynamic points only (oracle analysis mode). "
            "'dynamic_q60' uses p60 query-frame norm over GT dynamic points only (oracle analysis mode)."
        ),
    )
    parser.add_argument(
        "--explicit_motion_loss_weight",
        type=float,
        default=0.0,
        help=(
            "Weight for explicit decoded 3D motion L2 supervision on x0_hat (target motion prediction). "
            "0 disables this term. When enabled, prediction is denormalized (including residual K-scale) "
            "and compared to GT in metric 3D space using common_scale."
        ),
    )
    parser.add_argument(
        "--explicit_motion_loss_space",
        type=str,
        default="scaled",
        choices=[
            "scaled",
            "normalized_delta",
            "direct",
            "relative_full_track",
            "full_track",
            "4rc_relative",
            "signed_log_norm",
            "signed_log_ratio",
            "4rc_ratio",
            "trackcraft3r_ratio",
            "vae_norm",
            "normalized_signed_log",
        ],
        help=(
            "Space for explicit decoded motion loss. 'scaled' is the legacy path: inverse-normalize "
            "the decoded output and compare in /common_scale 3D units. 'normalized_delta' compares "
            "the decoder output directly to residual / condition_scale in [-1,1] target space. "
            "'direct' takes the decoded head output AS the metric residual (/common_scale) directly "
            "(track3r-style exp_norm head; no denorm, no clamp — pair with "
            "--explicit_motion_loss_skip_decode_clamp). 'relative_full_track' keeps residual "
            "prediction but adds it back to the query-frame pointmap before the loss, matching "
            "the 4RC/Track3R relative-track full-geometry objective without confidence. "
            "'signed_log_norm' compares the decoded output directly against the old README "
            "bounded target clamp(signed_log1p(residual/common_scale) * K, -1, 1), without "
            "inverting signed-log inside the training loss. 'signed_log_ratio' is the "
            "TrackCraft3r difference-of-logs residual: "
            "(signed_log(P_t/s) - signed_log(P_q/s)) * K with no centering and median "
            "distance-to-origin scale."
        ),
    )
    parser.add_argument(
        "--explicit_motion_loss_target_gain",
        type=float,
        default=1.0,
        help=(
            "Optional multiplicative gain applied to the explicit motion target and prediction "
            "inside the supervised loss space. This keeps metrics in the original residual scale "
            "but expands small /common_scale residual targets for overfit/generalization tests. "
            "Use the same value at inference so direct residual predictions are divided back."
        ),
    )
    parser.add_argument(
        "--explicit_motion_loss_target_scale_mode",
        type=str,
        default="none",
        choices=[
            "none",
            "query_center_mean",
            "query_center_p60",
            "seq_center_mean",
            "seq_zinlier_mean",
            "seq_zinlier_max",
            "metric_constant",
        ],
        help=(
            "Optional sample-level residual scale for explicit_motion_loss_space=direct. "
            "The GT residual is divided by this scale for loss, and inference multiplies "
            "predictions by the same scale before adding xyz_query. query_center_mean is "
            "a scene-scale diagnostic; metric_constant uses a fixed metric motion unit "
            "converted to /common_scale by each sample's common_scale."
        ),
    )
    parser.add_argument(
        "--explicit_motion_loss_target_metric_scale_m",
        type=float,
        default=0.1,
        help=(
            "Metric residual unit in meters for --explicit_motion_loss_target_scale_mode metric_constant. "
            "The direct loss target becomes residual_metric / this value, while inference multiplies back."
        ),
    )
    parser.add_argument(
        "--explicit_motion_loss_condition_scale_mode",
        type=str,
        default="xyz_query_radius",
        choices=["xyz_query_radius", "trackcrafter_seq_zinlier_max", "seq_zinlier_max", "constant"],
        help=(
            "Scale source for --explicit_motion_loss_space=normalized_delta. 'xyz_query_radius' "
            "uses a robust radius from the query-frame xyz condition; 'trackcrafter_seq_zinlier_max' "
            "uses the sequence pointmap z-inlier max radius; 'constant' uses the multiplier directly."
        ),
    )
    parser.add_argument(
        "--explicit_motion_loss_condition_scale_quantile",
        type=float,
        default=0.95,
        help="Radius quantile for condition-derived normalized-delta scale.",
    )
    parser.add_argument(
        "--explicit_motion_loss_condition_scale_multiplier",
        type=float,
        default=0.01,
        help="Multiplier applied to the condition radius; for constant mode this is the scale value.",
    )
    parser.add_argument(
        "--explicit_motion_loss_condition_scale_min",
        type=float,
        default=1e-4,
        help="Minimum normalized-delta condition scale.",
    )
    parser.add_argument(
        "--explicit_motion_loss_condition_scale_max",
        type=float,
        default=1.0,
        help="Maximum normalized-delta condition scale.",
    )
    parser.add_argument(
        "--explicit_motion_loss_normalized_delta_clip_target",
        dest="explicit_motion_loss_normalized_delta_clip_target",
        default=True,
        action="store_true",
        help="Clip normalized-delta explicit target to [-1,1] before loss (default).",
    )
    parser.add_argument(
        "--no_explicit_motion_loss_normalized_delta_clip_target",
        dest="explicit_motion_loss_normalized_delta_clip_target",
        action="store_false",
        help="Do not clip normalized-delta explicit target before loss.",
    )
    parser.add_argument(
        "--explicit_motion_loss_motion_weight_mode",
        type=str,
        default="none",
        choices=["none", "track_motion"],
        help=(
            "Optional Track3R-style per-point weighting for explicit decoded motion loss. "
            "'none' preserves legacy uniform weighting. 'track_motion' upweights pixels whose GT track "
            "moves farther from the query-frame point."
        ),
    )
    parser.add_argument(
        "--explicit_motion_loss_motion_weight_scale",
        type=float,
        default=20.0,
        help="Scale applied to normalized motion before clamping for --explicit_motion_loss_motion_weight_mode=track_motion.",
    )
    parser.add_argument(
        "--explicit_motion_loss_motion_weight_max",
        type=float,
        default=20.0,
        help="Maximum bonus over 1.0 for Track3R-style explicit motion loss weighting.",
    )
    parser.add_argument(
        "--explicit_motion_loss_motion_weight_power",
        type=float,
        default=2.0,
        help="Power applied to normalized displacement for Track3R-style explicit motion loss weighting.",
    )
    parser.add_argument(
        "--explicit_motion_loss_motion_weight_norm_stat",
        type=str,
        default="max",
        choices=["max", "p95", "p99"],
        help=(
            "Denominator for track_motion weighting. 'max' preserves legacy behavior; "
            "p95/p99 are more robust to heavy-tailed Kubric/Waymo motion outliers."
        ),
    )
    parser.add_argument(
        "--explicit_motion_loss_confidence_mode",
        type=str,
        default="none",
        choices=["none", "track3r"],
        help=(
            "Optional learned-confidence regression loss for decoded explicit 3D supervision. "
            "'track3r' expects a 4-channel decoder output: XYZ/residual in channels 0:3 "
            "and confidence logit in channel 3, with conf=1+exp(logit) and "
            "loss=conf*L21(xyz)-alpha*log(conf)."
        ),
    )
    parser.add_argument(
        "--explicit_motion_loss_confidence_alpha",
        type=float,
        default=1.0,
        help="Alpha for --explicit_motion_loss_confidence_mode=track3r.",
    )
    parser.add_argument(
        "--explicit_motion_loss_confidence_valid_range",
        type=float,
        default=-1.0,
        help=(
            "Optional Track3R-style robust filtering for confidence regression. "
            "If in (0,1), compute conf*L21-alpha*log(conf), clamp it by "
            "--explicit_motion_loss_confidence_hard_max, then keep values below "
            "this quantile before averaging. -1 disables filtering."
        ),
    )
    parser.add_argument(
        "--explicit_motion_loss_confidence_hard_max",
        type=float,
        default=100.0,
        help="Hard maximum used before quantile filtering in Track3R-style confidence loss.",
    )
    parser.add_argument(
        "--latent_diffusion_loss_weight",
        type=float,
        default=1.0,
        help=(
            "Weight for the standard latent-space flow-matching MSE. "
            "Set to 0 with --explicit_motion_loss_weight>0 for explicit decoded tracking-space supervision only."
        ),
    )
    parser.add_argument(
        "--explicit_motion_loss_timestep_weight_mode",
        type=str,
        default="snr",
        choices=["snr", "velocity_equiv", "velocity_pure", "none"],
        help=(
            "Timestep weighting for explicit decoded motion loss. "
            "'snr' preserves the legacy SNR/sigmoid controls; "
            "'velocity_equiv' uses training_weight(t)/(sigma(t)^2+eps), matching velocity-loss scaling for an x0_hat-space loss; "
            "'none' disables explicit-loss timestep weighting."
        ),
    )
    parser.add_argument(
        "--explicit_motion_loss_velocity_equiv_eps",
        type=float,
        default=1e-8,
        help="Epsilon used in velocity-equivalent explicit motion weighting: training_weight/(sigma^2+eps).",
    )
    explicit_snr_group = parser.add_mutually_exclusive_group()
    explicit_snr_group.add_argument(
        "--explicit_motion_loss_snr_weight",
        dest="explicit_motion_loss_snr_weight",
        action="store_true",
        help=(
            "Apply SNR weighting to explicit motion loss (default). "
            "Weight function is controlled by --explicit_motion_loss_snr_sigmoid."
        ),
    )
    explicit_snr_group.add_argument(
        "--no_explicit_motion_loss_snr_weight",
        dest="explicit_motion_loss_snr_weight",
        action="store_false",
        help="Disable SNR weighting for explicit motion loss.",
    )
    parser.set_defaults(explicit_motion_loss_snr_weight=True)
    explicit_snr_mode_group = parser.add_mutually_exclusive_group()
    explicit_snr_mode_group.add_argument(
        "--explicit_motion_loss_snr_sigmoid",
        dest="explicit_motion_loss_snr_sigmoid",
        action="store_true",
        help=(
            "Use sigmoid-compressed log-SNR weighting for explicit motion loss (default). "
            "weight = sigmoid(a * (log_snr - b))."
        ),
    )
    explicit_snr_mode_group.add_argument(
        "--no_explicit_motion_loss_snr_sigmoid",
        dest="explicit_motion_loss_snr_sigmoid",
        action="store_false",
        help="Use legacy explicit-motion SNR weighting snr/(1+snr).",
    )
    parser.set_defaults(explicit_motion_loss_snr_sigmoid=True)
    parser.add_argument(
        "--explicit_motion_loss_snr_sigmoid_a",
        type=float,
        default=1.0,
        help="Steepness 'a' for explicit motion sigmoid-logSNR weighting.",
    )
    parser.add_argument(
        "--explicit_motion_loss_snr_sigmoid_b",
        type=float,
        default=-5.0,
        help="Center 'b' for explicit motion sigmoid-logSNR weighting (default -5.0).",
    )
    explicit_decode_ckpt_group = parser.add_mutually_exclusive_group()
    explicit_decode_ckpt_group.add_argument(
        "--explicit_motion_loss_decode_checkpoint",
        dest="explicit_motion_loss_decode_checkpoint",
        action="store_true",
        help=(
            "Use activation checkpointing in VAE decode for explicit motion loss. "
            "Reduces VRAM at the cost of extra compute."
        ),
    )
    explicit_decode_ckpt_group.add_argument(
        "--no_explicit_motion_loss_decode_checkpoint",
        dest="explicit_motion_loss_decode_checkpoint",
        action="store_false",
        help="Disable activation checkpointing in explicit motion loss VAE decode.",
    )
    parser.set_defaults(explicit_motion_loss_decode_checkpoint=False)
    parser.add_argument(
        "--explicit_motion_loss_skip_decode_clamp",
        action="store_true",
        default=False,
        help=(
            "Skip the [-1,1] clamp on the decoded track output in the explicit motion "
            "loss (Track3R/VGGT-style unbounded output). Use with the scaled/signed_log "
            "loss space so large offsets are expm1-expanded instead of truncated."
        ),
    )
    parser.add_argument(
        "--explicit_motion_loss_decode_chunk_size",
        type=int,
        default=0,
        help=(
            "Micro-batch size for explicit motion loss VAE decode. "
            "Set >0 to enable chunked decode; 0 keeps default full decode path."
        ),
    )
    parser.add_argument(
        "--explicit_motion_loss_decoder_type",
        type=str,
        default="vae",
        choices=["vae", "track_pixel_attention"],
        help=(
            "Decoder used before explicit 3D loss. 'vae' preserves the legacy Wan VAE decode path. "
            "'track_pixel_attention' installs an opt-in modality-forcing-style attention detokenizer "
            "that predicts clean pixel-space tracking maps from the target latent grid; RGB/video "
            "conditioning stays clean in the existing V2V branch."
        ),
    )
    parser.add_argument(
        "--track_pixel_detokenizer_patch_size",
        type=int,
        default=16,
        help="Spatial upsampling factor for --explicit_motion_loss_decoder_type track_pixel_attention.",
    )
    parser.add_argument(
        "--track_pixel_detokenizer_hidden_dim",
        type=int,
        default=256,
        help="Hidden dimension for the attention-based tracking pixel detokenizer.",
    )
    parser.add_argument(
        "--track_pixel_detokenizer_num_heads",
        type=int,
        default=8,
        help="Attention heads for the tracking pixel detokenizer; must divide hidden_dim.",
    )
    parser.add_argument(
        "--track_pixel_detokenizer_dropout",
        type=float,
        default=0.0,
        help="Dropout in the tracking pixel detokenizer attention layer.",
    )
    parser.add_argument(
        "--track_pixel_token_diffusion",
        default=False,
        action="store_true",
        help=(
            "Opt-in 'A' path: faithful modality-forcing pixel-token dual-stream. The track is "
            "diffused as pixel tokens (patchify, NO VAE) jointly with the clean RGB latent through "
            "dit.forward_dual_stream; loss is track-only pixel-space x-prediction. Leaves the default "
            "VAE-latent V2V path untouched when off."
        ),
    )
    parser.add_argument(
        "--track_pixel_token_patch_size",
        type=int,
        default=16,
        help="Pixel patch size for --track_pixel_token_diffusion (token channels = patch^2 * 3).",
    )
    parser.add_argument(
        "--track_pixel_token_temporal_compression",
        type=int,
        default=1,
        help=(
            "Temporal patch size for --track_pixel_token_diffusion. 1 = legacy per-frame pixel tokens. "
            "4 = Wan-compatible temporal-compressed geometry tokens with channels = 4 * patch^2 * 3 "
            "and T' = 1 + (T-1)//4; requires temporal VAE RGB latents (FRAME_INDEPENDENT_VAE=0)."
        ),
    )
    # --- TrackJiT: from-scratch JiT diffusing 3D-track tokens, conditioned on FROZEN Wan-VDM features.
    # (NEW path, default off -> existing runs unchanged. See docs/2026-06-22_..._trackjit_vdm_feature_feature.md)
    parser.add_argument("--track_jit_diffusion", action="store_true",
                        help="Use the from-scratch TrackJiT predictor + frozen VDM feature injection (sft:trackjit).")
    parser.add_argument("--track_jit_vdm_layer", type=int, default=20,
                        help="Which frozen Wan-VDM transformer block to read features from (DIFT).")
    parser.add_argument("--track_jit_vdm_timestep", type=int, default=750,
                        help="Frozen-VDM feature-extraction timestep in [0,1000] (~750 = VidFM3D's 749).")
    parser.add_argument("--track_jit_vdm_model_id", type=str, default="diffsynth:current_pipe",
                        help="Label for the frozen DiffSynth Wan feature source. No diffusers checkpoint is loaded.")
    parser.add_argument("--track_jit_vdm_feature_dim", type=int, default=0,
                        help="Frozen Wan feature channel dimension. 0 = infer from the already-loaded DiffSynth Wan DiT.")
    parser.add_argument("--track_jit_cached_feature_root", type=str, default="",
                        help="Optional root containing scene_XXXXX_camY/features.safetensors for cached Wan VDM features.")
    parser.add_argument("--track_jit_cached_feature_key", type=str, default="",
                        help="Safetensors key for cached TrackJiT features. Empty defaults to layer_{track_jit_vdm_layer:02d}.")
    parser.add_argument("--track_jit_schedule", type=str, default="wan", choices=["wan", "jit"],
                        help="TrackJiT flow-matching schedule: 'wan' (Wan scheduler grid + velocity_equiv weight) "
                             "or 'jit' (MiniT2I/JiT logit-normal sigmoid-t, per-sample, unweighted x-pred MSE).")
    parser.add_argument("--track_jit_t_lognorm_mu", type=float, default=-0.8,
                        help="JiT schedule only: logit-normal t mean (t=sigmoid(z*sigma+mu)). PhysiFormer=-0.8 "
                             "(median t 0.31, noisy-skewed). Raise toward 0.0 (median 0.5) to sample the "
                             "near-data/high-SNR end more (easier overfit); don't push near 1 (starves sampler).")
    parser.add_argument("--track_jit_t_lognorm_sigma", type=float, default=0.8,
                        help="JiT schedule only: logit-normal t std (PhysiFormer=0.8). Keep >=0.8 so low-t "
                             "(high-noise) steps still get coverage for the sampler.")
    parser.add_argument("--track_jit_zero_t_prob", type=float, default=0.0,
                        help="JiT schedule only: probability of replacing the sampled logit-normal timestep "
                             "with exact t=0 pure-noise training state. PointDiT uses 0.1 to close the "
                             "train/inference gap because sampling starts from t=0.")
    parser.add_argument("--track_jit_joint_split_at", type=int, default=0,
                        help="jointjit only: share the first N cross-blocks then split into separate depth/track "
                             "stream blocks (modality-forcing arch). 0=fully shared backbone + two heads.")
    parser.add_argument("--track_jit_joint_early_separate", type=int, default=0,
                        help="jointjit: first N blocks process depth/track as SEPARATE streams (own params, per-modality t) then FUSE -> shared trunk (modality-forcing early-separate stage).")
    parser.add_argument("--track_jit_modality_forcing", action="store_true",
                        help="jointjit+joint only: noise depth & track at INDEPENDENT timesteps during training "
                             "(Modality Forcing) -> one model does joint / depth->track / track->depth at inference.")
    parser.add_argument("--track_jit_supervise_all_pixels", action="store_true",
                        help="track modality: supervise ALL pixels (xyz-valid) incl. static background (residual 0), "
                             "not just the foreground track-visibility mask.")
    parser.add_argument("--track_jit_arch", type=str, default="mmjit", choices=["mmjit", "jit", "xjit", "addjit", "jointjit", "qjit"],
                        help="Predictor architecture: 'mmjit' (TrackMMJiT dual-stream: track=img/VDM=txt, "
                             "separate weights + joint attention), 'xjit' (TrackCrossJiT single-stream track + "
                             "per-block CROSS-attention into the aligned VDM), 'addjit' (TrackAddJiT pure "
                             "self-attn; the aligned VDM is ADDED at input, no attention to it), 'jit' "
                             "(single-stream TrackJiT), or 'qjit' (TrackQueryJiT: SPARSE query-based points, "
                             "per-query linear head -> NO checkerboard; factorized self-attn + global VDM "
                             "cross-attn + grid_sampled local VDM cue).")
    parser.add_argument("--track_jit_num_layers", type=int, default=0,
                        help="Override the predictor's transformer depth (#blocks). 0 = use the arch's "
                             "_B_CONFIG default (12). Use a small value (e.g. 4) for fast few-sample overfit / "
                             "size-matched A/B with the regression probe.")
    parser.add_argument("--track_jit_noise_refiner_depth", type=int, default=0,
                        help="TrackMMJiT noise_refiner depth (Z-Image/L2P): N adaLN self-attn blocks that "
                             "refine the track (noise) tokens before the joint stream. 0 = off.")
    parser.add_argument("--track_jit_use_local_rgb_vdm_condition", action="store_true",
                        help="TrackMMJiT only: add dense D4RT-style local conditioning to the noised track "
                             "stream: same-location raw-RGB patch projection + same-location VDM projection, "
                             "while still keeping VDM as the global MM-JiT condition stream.")
    parser.add_argument("--track_jit_decode_head", type=str, default="linear", choices=["linear", "upsample", "dpt"],
                        help="TrackMMJiT decode head: 'linear' (per-patch channel-block + unpatchify), "
                             "'upsample' (per-pixel conv-upsample), or 'dpt' (hybrid DPT ported from "
                             "vggt-omega: taps 4 intermediate double-blocks + fusion ladder; best, no "
                             "checkerboard). 'upsample'/'dpt' need in_dim=3, patch=(1,p,p) (p%4==0 for dpt).")
    parser.add_argument("--track_jit_attn_factorized", action="store_true",
                        help="xjit/qjit: alternate cheap spatial (within-frame) and temporal (across-frame) "
                             "attention blocks (vggt-omega-style alternating attention, spatial+temporal RoPE) "
                             "instead of full joint attention per block. Big FLOP saving at long clips. Off = "
                             "full attention (default, backward-compatible).")
    parser.add_argument("--track_jit_num_queries", type=int, default=1024,
                        help="qjit only: number of SPARSE query points (random valid pixels on the query "
                             "frame) supervised per sample. Each predicts its full (T,3) K-space track. "
                             "Inference renders a dense map by setting queries = all H*W pixels.")
    parser.add_argument("--track_jit_query_local_vdm", action="store_true", default=True,
                        help="qjit only: add a per-query bilinear grid_sample of the VDM grid at the query "
                             "(u,v) as a local cue (VDM > raw RGB in our probes). On by default.")
    parser.add_argument("--track_jit_no_query_local_vdm", dest="track_jit_query_local_vdm", action="store_false",
                        help="qjit only: disable the grid_sampled local-VDM cue (cross-attn condition only).")
    parser.add_argument("--track_jit_query_value_embed", type=str, default="fourier", choices=["fourier", "linear"],
                        help="qjit only: embed the noised 3D offset via Fourier features ('fourier', d4rt-"
                             "style) or a plain Linear ('linear').")
    parser.add_argument("--track_jit_query_local_rgb_patch", type=int, default=0,
                        help="qjit only: optional Open-D4RT-style raw-RGB patch cue (patch size, e.g. 9). 0 "
                             "disables it. The patch is sampled from input_video at the query frame and added "
                             "to the static query token (cached in precompute_cond; no per-step cost).")
    parser.add_argument("--track_jit_query_corr_vdm", action="store_true",
                        help="qjit only: add a full-frame cosine-correlation cue. The query-frame VDM vector "
                             "at each query is correlated against every VDM cell in every frame, so moving "
                             "objects can be followed instead of sampling the fixed query uv.")
    parser.add_argument("--track_jit_query_corr_replace_local", action="store_true", default=True,
                        help="qjit only: when --track_jit_query_corr_vdm is set, replace the fixed-uv local "
                             "VDM cue with the correlation cue. On by default.")
    parser.add_argument("--track_jit_query_corr_keep_local", dest="track_jit_query_corr_replace_local",
                        action="store_false",
                        help="qjit only: keep the old fixed-uv local VDM cue in addition to correlation.")
    parser.add_argument("--track_jit_query_corr_tokens", type=int, default=256,
                        help="qjit only: fullframe mode = number of cells in the per-frame VDM correlation map "
                             "(Wan 512->16x16 uses 256). windowed mode = low-dim VDM channel count after "
                             "preprojection, before sampling correlation windows.")
    parser.add_argument("--track_jit_query_corr_mode", type=str, default="fullframe",
                        choices=["fullframe", "windowed"],
                        help="qjit only: correlation form. 'fullframe' = single-point template vs the whole 16x16 "
                             "frame (cosine map). 'windowed' = d4rt-style (2r+1)^2 template-window vs a (2r+1)^2 "
                             "search-window per frame, 4D cosine volume (anchored at the query uv; Phase-2 re-centers).")
    parser.add_argument("--track_jit_corr_template_radius", type=int, default=3,
                        help="qjit windowed corr: query-frame template window radius (d4rt corr_radius=3 -> 7x7).")
    parser.add_argument("--track_jit_corr_search_radius", type=int, default=3,
                        help="qjit windowed corr: per-frame search window radius around the query uv.")
    parser.add_argument("--track_jit_query_corr_inject", type=str, default="add",
                        choices=["add", "concat"],
                        help="qjit: how the correlated cue enters the token. 'add' = sum into the per-(m,t) token "
                             "(DiT-standard). 'concat' = DiffusionSfM-style channel-concat of the corr cue with "
                             "the per-step value (noised target) then project (fuses evidence + current estimate).")
    parser.add_argument("--track_jit_query_corr_chunk_size", type=int, default=128,
                        help="qjit windowed corr: number of sparse queries per correlation chunk. Keeps the "
                             "window sampler from materializing B*M*T*K*C for all M at once. <=0 disables chunking.")
    parser.add_argument("--track_jit_query_global_cross_attn", action="store_true", default=True,
                        help="qjit only: keep the global cross-attention from query tokens into all VDM tokens. "
                             "On by default for backward compatibility.")
    parser.add_argument("--track_jit_no_query_global_cross_attn", dest="track_jit_query_global_cross_attn",
                        action="store_false",
                        help="qjit only: disable global VDM cross-attention. Use with correlation to make VDM "
                             "conditioning per-query only and reduce memory/FLOPs.")
    parser.add_argument("--track_jit_num_virtual_tracks", type=int, default=64,
                        help="qjit only: number of CoTracker proxy/virtual tracks (learnable global tokens that "
                             "join the M queries in the factorized space+time attention -> global track<->track "
                             "communication bottleneck). 0 = off. Default 64. NOTE: changes the param set, so "
                             "resuming an older qjit ckpt inits these fresh (strict=False).")
    parser.add_argument("--track_jit_query_decoder_mode", type=str, default="factorized",
                        choices=["factorized", "temporal_only", "d4rt_cross", "cross_only"],
                        help="qjit only: query decoder topology. 'factorized' is the current qjit with query "
                             "self-attention/optional virtual tracks + VDM cross-attn. 'temporal_only' keeps "
                             "only within-track temporal self-attn + VDM cross-attn (no spatial query mixing, "
                             "no virtual tracks). 'd4rt_cross' removes direct query self-attn but keeps the "
                             "virtual-token bottleneck (requires num_virtual_tracks>0). 'cross_only' is the "
                             "exact Open-D4RT decoder semantics: cross-attn to VDM memory + FFN only, fully "
                             "independent query tokens (requires num_virtual_tracks=0).")
    parser.add_argument("--track_jit_regression", action="store_true",
                        help="qjit probe mode: train direct x0 regression from zero input and VDM condition "
                             "(no diffusion noise/timestep weighting). Used to test whether the condition "
                             "features contain enough correspondence before blaming diffusion.")
    parser.add_argument("--track_jit_train_dyn_only", action="store_true",
                        help="qjit ISOLATION test: sample ALL M training queries from ONE moving object's dynamic "
                             "pixels (largest connected dynamic component at the query frame) -- no static bg, no "
                             "other objects. Tests whether the diffusion can converge on a single object's dynamic "
                             "points once the static-majority dilution is removed.")
    parser.add_argument("--track_jit_fixed_query_points", action="store_true",
                        help="qjit overfit diagnostic: cache the sampled query pixels per scene after the first "
                             "step and reuse exactly the same query set every iteration. With "
                             "--track_jit_train_dyn_only --track_jit_num_queries 64 --track_jit_hard_query_ratio "
                             "0.5 this trains fixed 32 moving-object + 32 static-background points.")
    parser.add_argument("--track_jit_fixed_query_seed", type=int, default=0,
                        help="Seed mixed with scene key for --track_jit_fixed_query_points.")
    parser.add_argument("--track_jit_hard_query_ratio", type=float, default=0.5,
                        help="qjit only: fraction of the M queries drawn from HARD (high-motion) pixels, the "
                             "rest uniform-valid (d4rt hard_query_ratio; d4rt's 'hard'=depth boundaries, ours="
                             "high K-space motion = moving points, the ones that matter for tracking). 0 = "
                             "pure uniform-valid.")
    parser.add_argument("--track_jit_hard_query_percentile", type=float, default=0.9,
                        help="qjit only: a pixel is HARD if its peak-over-time K-space motion is >= this "
                             "per-sample quantile of valid-pixel motion (0.9 = top 10%, d4rt depth_boundary q=0.9).")
    parser.add_argument("--track_jit_cfg_dropout_prob", type=float, default=0.0,
                        help="qjit/JiT CFG: per-sample prob of zeroing the VDM condition during training so the model learns p(x|0) (classifier-free guidance). 0.1 typical.")
    parser.add_argument("--track_jit_motion_loss_weight", type=float, default=0.0,
                        help="track modality DYNAMIC-point loss weight = 1 + clamp((disp/max_disp)^2 * 20, max=W). "
                             "NOTE W is the CAP, not a slope: the slope is FIXED at 20 (track3r moving_weight_mask), "
                             "so only near-max-motion points approach ~W and slower points get quadratically less. "
                             "W=20 = track3r-exact; W=5 = 'cap at 6x' (slope still 20). 0 = off.")
    parser.add_argument("--track_jit_temporal_loss_weight", type=float, default=0.0,
                        help="track modality: weight on the temporal-consistency loss L2(pred_delta, gt_delta) "
                             "over consecutive frames (track3r temporal_matching) -> supervises VELOCITY, sharpens "
                             "moving points. 0 = off.")
    parser.add_argument("--track_jit_eval_query_chunk", type=int, default=1024,
                        help="qjit only: at DENSE eval (queries = all H*W pixels) process queries in chunks of "
                             "this many to bound the spatial-attn memory (262k @512 would OOM). Per-chunk "
                             "spatial attn only (queries are near-independent: d4rt has none); temporal + VDM "
                             "cross-attn + local cue are intra-query / global so unaffected.")
    parser.add_argument("--track_jit_target_modality", type=str, default="track", choices=["track", "depth", "joint"],
                        help="Diffusion TARGET modality (modality-forcing): 'track' (K signed_log_ratio 3D "
                             "track, 3ch) or 'depth' (cam1-Z depth, unit-mean + spatial contraction -> [0,2], "
                             "1ch) or 'joint' (depth+track, 4ch, jointjit arch; track supervised on ALL pixels "
                             "since bg is static=0). SAME JiT x-pred + v-loss. 'depth' needs track_jit_in_dim=1, "
                             "'joint' needs in_dim=4 + arch=jointjit.")
    # --- TrackJiT inference (sampling) ---
    parser.add_argument("--track_jit_sample_only", action="store_true",
                        help="Inference mode: load --track_jit_sample_ckpt, reverse-diffusion sample + decode "
                             "a track on val batches, save npz, then exit (no training).")
    parser.add_argument("--track_jit_sample_ckpt", type=str, default="",
                        help="Checkpoint (.safetensors, pipe.dit prefix stripped) to sample from.")
    parser.add_argument("--track_jit_sample_steps", type=int, default=4,
                        help="Number of reverse-diffusion / rectified-flow sampling steps. Default 4 follows "
                             "PointDiT's geometry sampling setting; pass an explicit value for step sweeps.")
    parser.add_argument("--track_jit_sample_method", type=str, default="heun", choices=["euler", "heun"],
                        help="qjit/TrackJiT sampler integrator. 'heun' mirrors the PhysiFormer/JiT-style "
                             "predictor-corrector sampler; final step to t=1 remains Euler.")
    parser.add_argument("--track_jit_sample_clamp_query_frame", action="store_true", default=True,
                        help="qjit track sampler: enforce the known query-frame K-space residual during "
                             "sampling. Since signed-log-ratio residual at the query frame is exactly zero, "
                             "the sampler clamps that frame to t*0+(1-t)*initial_noise each step, matching "
                             "PhysiFormer's known first-frame clamp.")
    parser.add_argument("--track_jit_sample_no_clamp_query_frame",
                        dest="track_jit_sample_clamp_query_frame", action="store_false",
                        help="Disable the qjit query-frame clamp ablation/debug path.")
    parser.add_argument("--track_jit_sample_sparse_valid", action="store_true", help="qjit worldtrack eval: query ONLY the valid (GT) query points, scatter to dense (d4rt-style sparse).")
    parser.add_argument("--track_jit_sample_dyn_only", action="store_true", help="qjit eval: query ONLY the largest dynamic foreground object (fast diagnostic; reports resid_vs_zero/cos).")
    parser.add_argument("--track_jit_sample_dyn_all_fg", action="store_true",
                        help="qjit eval: with --track_jit_sample_dyn_only, query ALL pixels of the selected "
                             "moving foreground object, scatter to dense, and save normal strip MP4.")
    parser.add_argument("--track_jit_sample_bg_square", action="store_true",
                        help="qjit eval: with --track_jit_sample_dyn_all_fg, also query/scatter a static "
                             "background square so the strip MP4 shows background quality.")
    parser.add_argument("--track_jit_sample_bg_square_size", type=int, default=64,
                        help="Side length, in query-frame pixels, for --track_jit_sample_bg_square.")
    parser.add_argument("--track_jit_sample_bg_square_count", type=int, default=1,
                        help="Number of non-overlapping static background squares to query/scatter for "
                             "--track_jit_sample_bg_square.")
    parser.add_argument("--track_jit_sample_progress", action="store_true",
                        help="Print per-step qjit sampler progress for fast sparse/dyn diagnostics.")
    parser.add_argument("--track_jit_sample_teacher_ts", type=str, default="",
                        help="qjit dyn-only diagnostic: comma/space-separated JiT t values. For each t, "
                             "teacher-force x_t=t*x0+(1-t)*noise at the selected dynamic queries and report "
                             "one-step x0 prediction error before running the free sampler.")
    parser.add_argument("--track_jit_sample_cfg_scale", type=float, default=1.0,
                        help="Classifier-free guidance scale at qjit sampling (1.0=off). Needs track_jit_cfg_dropout_prob>0 at train.")
    parser.add_argument("--track_jit_sample_batches", type=int, default=1,
                        help="How many val batches to sample.")
    parser.add_argument("--track_jit_sample_out", type=str, default="",
                        help="Output dir for sampled npz (default: <output_path>/samples).")
    parser.add_argument("--track_jit_sample_mode", type=str, default="joint", choices=["joint", "d2t", "t2d"],
                        help="jointjit modality-forcing sample mode: joint | d2t (depth->track, depth clean) | "
                             "t2d (track->depth). One trained model, three tasks.")
    parser.add_argument("--track_jit_in_dim", type=int, default=3,
                        help="TrackJiT input channels (3 = per-frame xyz residual; tc*patch^2*3 for temporal-compressed).")
    parser.add_argument("--track_jit_patch_size", type=int, nargs=3, default=[1, 16, 16],
                        help="TrackJiT Conv3d patchify (t h w). Pixel-res 256 -> (1 16 16) = 16x16 grid.")
    parser.add_argument(
        "--track_decoder_num_layers",
        type=int,
        default=0,
        help=(
            "Stage-A: number of track-only transformer decoder blocks after the shared "
            "joint stack, before the head (modality-forcing depth_decoder_blocks analog). "
            "0 = bare head; 4 = follow modality-forcing v1. Only used with "
            "--track_pixel_token_diffusion."
        ),
    )
    parser.add_argument(
        "--track_decoder_type",
        type=str,
        default="linear",
        choices=["linear", "dpt"],
        help=(
            "Stage-A track decode head: 'linear' = Wan Head + reshape unpatchify (per-token, "
            "16px seam); 'dpt' = DPT-lite (vggt-omega DenseHead port) fusing the 4 decoder "
            "layer features into a DENSE residual (conv fusion + bilinear -> no seam). "
            "'dpt' requires --track_decoder_num_layers 4. Only with --track_pixel_token_diffusion."
        ),
    )
    parser.add_argument(
        "--track_dual_stream_mode",
        type=str,
        default="shared",
        choices=["shared", "mmdit"],
        help=(
            "Stage-A dual-stream coupling: 'shared' = RGB+track through the SAME Wan blocks "
            "(single stack, joint attention; current default); 'mmdit' = MMDiT/MMJiT two-stream "
            "where the track gets its OWN cloned-from-pretrained Wan blocks (separate q/k/v/o/FFN/"
            "modulation), with joint self-attention over [rgb; track]. Only with "
            "--track_pixel_token_diffusion."
        ),
    )
    parser.add_argument(
        "--track_latent_diffusion",
        action="store_true",
        help=(
            "LATENT-space track diffusion (vs raw pixel-token): VAE-encode the K-space residual "
            "field and diffuse it as a second Wan latent stream, REUSING the pretrained "
            "patch_embedding + head (frozen). The VAE decoder provides cross-patch continuity for "
            "free (no per-patch seam). Only with --track_pixel_token_diffusion (routes through the "
            "dual-stream loss/forward) + --track_dual_stream_mode mmdit."
        ),
    )
    parser.add_argument(
        "--track_timestep_shift",
        type=float,
        default=0.0,
        help=(
            "Stage-A: pixel-space Wan sigma-shift for the TRACK timestep density, "
            "independent of the RGB/latent schedule. 0 = scheduler default (shift=5); "
            ">0 builds a track sigma grid sigma'=s*sigma/(1+(s-1)sigma) and samples it. "
            "Only used with --track_pixel_token_diffusion."
        ),
    )
    parser.add_argument(
        "--track_noise_scale",
        type=float,
        default=1.0,
        help=(
            "Stage-A: JiT/MiniT2I pixel-space noise std for the TRACK stream (train + sample). "
            "1.0 = standard; >1 (e.g. 2.0) pushes more noise-dominance, can help bounded [-1,1] "
            "pixel-space denoising. Must match between training and inference. "
            "Only used with --track_pixel_token_diffusion."
        ),
    )
    parser.add_argument(
        "--normalize_track_with_xyz_cond_stats",
        default=False,
        action="store_true",
        help=(
            "Compute normalization stats from xyz_video_cond and apply the same stats to both xyz_video_cond "
            "and track target. This ensures both tensors are in the same normalized space and enables "
            "inference without GT track (since stats come from xyz_video_cond which is always available). "
            "IMPORTANT: Use this flag for models that need to work with Stream3R/DA3 xyz at inference time. "
            "Without this flag, xyz_video_cond is normalized using GT track stats (legacy behavior), which "
            "causes scale mismatch when GT track is not available at inference."
        ),
    )
    parser.add_argument(
        "--prenormalized_track_video_signed_log",
        default=False,
        action="store_true",
        help=(
            "When a dataset provides `track_video_prenormalized` in [-1,1], apply zero-preserving "
            "signed-log1p compression to track_video before VAE encoding (no extra K scaling)."
        ),
    )
    parser = add_xyz_video_condition_config(parser)
    parser.add_argument("--fp8_models",
                        default=None,
                        help="Models with FP8 precision, comma-separated.")
    parser.add_argument(
        "--offload_models",
        default=None,
        help=
        "Models with offload, comma-separated. Only used in splited training.")
    parser.add_argument(
        "--v2v_concat_mode",
        type=str,
        default="channel",
        choices=["frame", "width", "channel", "none"],
        help=
        "V2V concatenation mode: 'channel' (concatenate RGB condition with target along channels; cheapest), "
        "'frame' (along temporal dim), 'width' (along spatial dim for shorter interaction distance), "
        "or 'none' (RGB-only feed-forward ablation; no target branch)."
    )
    parser.add_argument(
        "--v2v_channel_patch_embed_mode",
        type=str,
        default="add",
        choices=["add", "cat"],
        help=(
            "Only used when `--v2v_concat_mode channel`. "
            "'add' uses the original patch embedding on each half and sums the embeddings (no new weights). "
            "'cat' uses a dedicated V2V patch embedding with 2× input channels (new weights)."
        ),
    )
    parser.add_argument(
        "--v2v_channel_condition_source",
        type=str,
        default="rgb",
        choices=["rgb", "xyz", "rgb_xyz_add", "rgb_xyz_cat"],
        help=(
            "Only used when `--v2v_concat_mode channel`. "
            "'rgb' keeps the legacy [RGB latents | noisy target latents] input. "
            "'xyz' uses the VAE-encoded normalized pointmap as the clean condition, "
            "giving [pointmap latents | noisy target latents] with exactly 2× latent channels. "
            "'rgb_xyz_add' keeps the same 2× channel interface but uses "
            "RGB latents plus normalized pointmap latents as the clean condition. "
            "'rgb_xyz_cat' follows TrackCraft3r more closely by using "
            "[RGB latents | pointmap latents | noisy target latents] with 3× latent channels."
        ),
    )
    parser.add_argument(
        "--v2v_target_latent_init_mode",
        type=str,
        default="gaussian",
        choices=["gaussian", "learned"],
        help=(
            "Initial latent stream for the V2V target half. 'gaussian' preserves "
            "the old denoising setup. 'learned' replaces random Gaussian input "
            "with a single trainable latent token broadcast over the target stream; "
            "positional/domain embeddings are still applied by the DiT."
        ),
    )
    parser.add_argument(
        "--v2v_target_latent_init_std",
        type=float,
        default=0.02,
        help="Initialization std for --v2v_target_latent_init_mode learned.",
    )
    parser.add_argument(
        "--v2v_target_latent_noise_std",
        type=float,
        default=0.0,
        help="Optional small noise added on top of the learned target latent. Default 0.0 for deterministic mapping.",
    )
    parser.add_argument(
        "--frame_independent_vae",
        default=False,
        action="store_true",
        help=(
            "Encode every video frame independently with the Wan VAE before DiT training. "
            "This disables Wan's temporal VAE compression (49 frames stay 49 latent frames) "
            "and follows TrackCraft3R/DiTracker-style dense feature extraction."
        ),
    )
    parser.add_argument(
        "--frame_independent_rope_temporal_scale",
        type=float,
        default=1.0,
        help=(
            "Temporal RoPE position scaling for frame-independent VAE (default 1.0 = unchanged, "
            "byte-identical). With frame-independent VAE the latent-frame count is NOT temporally "
            "compressed, so the pretrained Wan's per-RoPE-step motion no longer matches (clip looks "
            "~ratio x slowed). Set to 1/vae_temporal_ratio (e.g. 0.25 for the 4x Wan VAE) to place "
            "latent-frame i at position i*scale and re-align with the pretrained prior. HYPOTHESIS "
            "(dev1.7 doc §AB.8) — validate empirically. Only meaningful with --frame_independent_vae."
        ),
    )
    return parser


def add_training_config(parser: argparse.ArgumentParser):
    parser.add_argument("--learning_rate",
                        type=float,
                        default=1e-4,
                        help="Learning rate.")
    parser.add_argument("--num_epochs",
                        type=int,
                        default=1,
                        help="Number of epochs.")
    parser.add_argument("--trainable_models",
                        type=str,
                        default=None,
                        help="Models to train, e.g., dit, vae, text_encoder.")
    parser.add_argument(
        "--train_vae_decoder_final_layer",
        default=False,
        action="store_true",
        help=(
            "Also train the Wan VAE decoder final output conv "
            "(vae.model.decoder.head.2). This keeps the VAE mostly frozen while "
            "allowing the last projection layer to adapt to continuous XYZ/residual values."
        ),
    )
    parser.add_argument(
        "--use_wan_track_decoder_head",
        default=False,
        action="store_true",
        help=(
            "Replace the Wan VAE decoder output head after the upsampling trunk "
            "with a track-specific projection head, then train the whole new head."
        ),
    )
    parser.add_argument(
        "--wan_track_decoder_head_hidden_dim",
        type=int,
        default=0,
        help="Optional hidden channel count for the track decoder head. 0 means a direct linear projection.",
    )
    parser.add_argument(
        "--wan_track_decoder_head_out_dim",
        type=int,
        default=3,
        choices=[3, 4],
        help=(
            "Output channels for the track decoder head. Use 4 for Track3R-style "
            "XYZ/residual + confidence."
        ),
    )
    parser.add_argument(
        "--wan_track_decoder_head_type",
        type=str,
        default="auto",
        choices=["auto", "linear", "mlp", "dpt_lite"],
        help=(
            "Track decoder head family. auto preserves the old behavior "
            "(hidden_dim=0 -> linear, hidden_dim>0 -> mlp); dpt_lite fuses "
            "Wan decoder upsampling pyramid features before the final projection."
        ),
    )
    parser.add_argument(
        "--wan_track_decoder_head_kernel_size",
        type=int,
        default=1,
        help="Odd Conv3d kernel size for the track decoder head projection. 1 gives a linear per-voxel head.",
    )
    parser.add_argument(
        "--wan_track_decoder_head_init",
        type=str,
        default="zero",
        choices=["zero", "small", "kaiming", "default"],
        help="Initialization for the final track decoder projection.",
    )
    parser.add_argument(
        "--wan_track_decoder_head_output_activation",
        type=str,
        default="none",
        choices=["none", "exp_norm", "signed_expm1"],
        help=(
            "Final output mapping for the track decoder head. 'exp_norm' = Track3R "
            "(xyz/||xyz||)*expm1(||xyz||) (unbounded, direction-preserving); "
            "'signed_expm1' = per-channel sign(x)*expm1(|x|). Use with "
            "explicit_motion_loss_space=direct and --explicit_motion_loss_skip_decode_clamp. "
            "Both unbounded modes require non-zero final-head init on fresh runs."
        ),
    )
    parser.add_argument(
        "--explicit_motion_loss_latent_source",
        type=str,
        default="x0_hat",
        choices=["x0_hat", "model_output"],
        help=(
            "Latent tensor decoded for explicit 3D supervision. 'x0_hat' is the "
            "standard diffusion/V2V target-branch path. 'model_output' decodes the "
            "raw model output, for RGB-only TrackCraft3r-style feed-forward ablations "
            "with --v2v_concat_mode none."
        ),
    )
    parser.add_argument(
        "--explicit_motion_loss_type",
        type=str,
        default="mse",
        choices=["mse", "l21", "smooth_l1"],
        help=(
            "Pointwise regression loss for explicit decoded 3D supervision. "
            "'mse' preserves the legacy coordinate-wise squared L2/MSE objective. "
            "'l21' averages per-point Euclidean 3D distance, closer to EPE and "
            "to Track3R/DPM-next geometric losses, without adding confidence. "
            "'smooth_l1' is coordinate-wise Huber (beta=--explicit_motion_smooth_l1_beta): "
            "its gradient does NOT vanish near 0, so static-BG residual is driven to EXACT "
            "zero while FG stays sharp (matches the TrackCraft3r normalized-space recipe). "
            "Only honored by explicit_motion_loss_space=signed_log_norm."
        ),
    )
    parser.add_argument(
        "--explicit_motion_smooth_l1_beta",
        type=float,
        default=0.1,
        help=(
            "Huber transition point for --explicit_motion_loss_type=smooth_l1 (in the "
            "K-normalized signed-log target space). Smaller -> more L1-like (stronger "
            "near-zero gradient -> cleaner BG). Default 0.1 matches TrackCraft3r."
        ),
    )
    parser.add_argument(
        "--explicit_motion_lpips_weight",
        type=float,
        default=0.0,
        help=(
            "Weight for an LPIPS-VGG perceptual term on the bounded signed-log residual "
            "treated as a 3ch [-1,1] image (explicit_motion_loss_space=signed_log_norm "
            "only). Feature-space gradient that does not vanish at 0: suppresses BG "
            "texture toward the flat-zero target and sharpens FG structure. 0 disables. "
            "TrackCraft3r-proven weight: 0.5 (0.1 was negligible next to smooth_l1)."
        ),
    )
    parser.add_argument("--find_unused_parameters",
                        default=False,
                        action="store_true",
                        help="Whether to find unused parameters in DDP.")
    parser.add_argument("--weight_decay",
                        type=float,
                        default=0.01,
                        help="Weight decay.")
    parser.add_argument("--adam_beta1", type=float, default=0.9, help="AdamW beta1.")
    parser.add_argument("--adam_beta2", type=float, default=0.999,
                        help="AdamW beta2. Default 0.999; JiT/MiniT2I use 0.95.")
    parser.add_argument("--use_ema", action="store_true",
                        help="Track an EMA of the trainable weights and evaluate+checkpoint from it (MiniT2I/JiT).")
    parser.add_argument("--ema_decay", type=float, default=0.9999,
                        help="EMA decay (MiniT2I uses 0.99995). Only used when --use_ema.")
    parser.add_argument("--overfit_cache_batch", action="store_true",
                        help="Cache the first loaded batch(es) and cycle them every step (dataloader runs once). "
                             "ONLY valid for a fixed-sample overfit (deterministic data); makes training GPU-bound.")
    parser.add_argument("--overfit_cache_uniform", action="store_true",
                        help="With --overfit_cache_batch: dedupe the cached batches to ONE bs=1 sub-batch per "
                             "distinct sample and cycle them EQUALLY, so every overfit sample is trained the "
                             "same amount (the random first-N-batches draw is otherwise skewed, e.g. 4:12).")
    parser.add_argument("--overfit_cache_n_batches", type=int, default=1,
                        help="How many leading batches to cache+cycle under --overfit_cache_batch. Must be >= "
                             "(#overfit samples / batch_size) or some samples are NEVER trained (bs=1 + n=1 -> 1 sample only).")
    parser.add_argument("--overfit_cache_uniform_batch_size", type=int, default=0,
                        help="With --overfit_cache_uniform: rebuild the deduped unique samples into a balanced "
                             "cached batch of this size. 0 keeps the dataloader batch size. Useful for 2-sample "
                             "overfits: load each scene once, then repeat in memory to bs32/bs64.")
    parser.add_argument("--overfit_cache_uniform_min_distinct", type=int, default=0,
                        help="With --overfit_cache_uniform: require at least this many distinct sample IDs in "
                             "the cached set, else raise instead of silently training one scene.")
    parser.add_argument("--task",
                        type=str,
                        default="sft",
                        required=False,
                        help="Task type.")
    parser.add_argument("--drop_text_prob",
                        type=float,
                        default=0.0,
                        help="Probability of dropping text prompts during training for classifier-free guidance (0.0=no dropout, 0.5=50%% dropout). "
                             "Following ControlNet training, empty prompts enable CFG at inference time.")
    parser.add_argument("--drop_video_prob",
                        type=float,
                        default=0.0,
                        help="Probability of T2V/I2V mode switching during training. "
                             "Following ReCamMaster paper Section 4.2, this enables camera-controlled T2V and I2V generation. "
                             "Split equally: drop_video_prob*0.5 → T2V (text+camera, no video), drop_video_prob*0.5 → I2V (image+text+camera). "
                             "Default: 0.0 (no dropout, V2V only). ReCamMaster official: 0.4 (20%% T2V + 20%% I2V + 60%% V2V).")
    parser.add_argument("--drop_t2v_prob",
                        type=float,
                        default=None,
                        help="Explicit probability for T2V mode (text+camera only). "
                             "If set (or if --drop_i2v_prob is set), overrides the legacy --drop_video_prob equal-split behavior. "
                             "Use 0.0 to disable T2V while keeping I2V/V2V.")
    parser.add_argument("--drop_i2v_prob",
                        type=float,
                        default=None,
                        help="Explicit probability for I2V mode (first frame + text + camera). "
                             "If set (or if --drop_t2v_prob is set), overrides the legacy --drop_video_prob equal-split behavior. "
                             "Example: I2V-only 20%% -> --drop_t2v_prob 0 --drop_i2v_prob 0.2.")
    parser.add_argument("--input_video_noise_strength",
                        type=float,
                        default=0.0,
                        help="Noise strength for V2V conditional video latent augmentation (timestep in noise schedule). "
                             "Following ReCamMaster paper, adds robustness on synthetic data by injecting noise to conditional video latent. "
                             "Default: 0.0 (no noise). "
                             "Use negative value (e.g., -1) for random timestep in [0, --input_video_noise_random_max].")
    parser.add_argument("--input_video_noise_random_max",
                        type=int,
                        default=500,
                        help="Upper bound for random latent-noise timestep when --input_video_noise_strength < 0. "
                             "Default: 500 (legacy behavior).")
    parser.add_argument("--v2v_first_frame_noise_offset_steps",
                        type=int,
                        default=0,
                        help="Optional reduced flow-matching timestep for target latent frame 0; 0 disables the ProxyPose-style offset. ")
    parser.add_argument("--seed",
                        type=int,
                        default=0,
                        help="RNG seed passed to accelerate.utils.set_seed() at training init. "
                             "Pins dataloader worker seeds, dropout masks, and noise sampling order. "
                             "Two from-scratch runs with the same seed on the same hardware should "
                             "converge bit-identically (cudnn nondeterminism aside — enable "
                             "DETERMINISTIC_CUDNN=1 to eliminate that too). Default: 0.")
    return parser


def add_output_config(parser: argparse.ArgumentParser):
    parser.add_argument("--output_path",
                        type=str,
                        default="./models",
                        help="Output save path.")
    parser.add_argument("--remove_prefix_in_ckpt",
                        type=str,
                        default="pipe.dit.",
                        help="Remove prefix in ckpt.")
    parser.add_argument(
        "--save_steps",
        type=int,
        default=2500,
        help=
        "Number of checkpoint saving invervals (optimizer steps). If None and save_every_n_epochs > 0, will auto-calculate. Otherwise saves every epoch."
    )
    parser.add_argument(
        "--save_every_n_epochs",
        type=int,
        default=2,
        help=
        "Auto-calculate save_steps to save every N epochs (default: 2). Only used if --save_steps is None. Set to 0 to disable auto-calculation."
    )
    parser.add_argument(
        "--max_checkpoints_to_keep",
        type=int,
        default=5,
        help=
        "Maximum number of checkpoints to keep. Older checkpoints will be automatically deleted. Set to -1 to keep all checkpoints."
    )
    parser.add_argument(
        "--checkpoint_milestone_steps",
        type=int,
        default=0,
        help=
        "If >0, step checkpoints whose step is divisible by this value are retained and do not count toward max_checkpoints_to_keep."
    )
    parser.add_argument(
        "--allow_existing_checkpoints",
        action="store_true",
        help=
        "Allow training in a directory that already contains checkpoint files. By default, training will abort if checkpoints are found to prevent mixing old and new runs."
    )
    parser.add_argument(
        "--initial_step",
        type=int,
        default=0,
        help="Initial optimizer step count. Use when resuming from a LoRA checkpoint so step numbering continues (e.g., --initial_step 1000)."
    )
    parser.add_argument(
        "--max_train_steps",
        type=int,
        default=None,
        help="Optional hard cap on optimizer steps. Training stops once this step count is reached, independent of num_epochs."
    )
    return parser


def add_lora_config(parser: argparse.ArgumentParser):
    parser.add_argument("--lora_base_model",
                        type=str,
                        default=None,
                        help="Which model LoRA is added to.")
    parser.add_argument("--lora_target_modules",
                        type=str,
                        default="q,k,v,o,ffn.0,ffn.2",
                        help="Which layers LoRA is added to.")
    parser.add_argument("--lora_rank",
                        type=int,
                        default=32,
                        help="Rank of LoRA.")
    parser.add_argument(
        "--lora_alpha",
        type=float,
        default=None,
        help="LoRA alpha (scaling). Defaults to `lora_rank` when unset.",
    )
    parser.add_argument(
        "--lora_checkpoint",
        type=str,
        default=None,
        help=
        "Path to the LoRA checkpoint. If provided, LoRA will be loaded from this checkpoint."
    )
    parser.add_argument(
        "--preset_lora_path",
        type=str,
        default=None,
        help=
        "Path to the preset LoRA checkpoint. If provided, this LoRA will be fused to the base model."
    )
    parser.add_argument("--preset_lora_model",
                        type=str,
                        default=None,
                        help="Which model the preset LoRA is fused to.")
    return parser


def add_gradient_config(parser: argparse.ArgumentParser):
    parser.add_argument("--use_gradient_checkpointing",
                        default=False,
                        action="store_true",
                        help="Whether to use gradient checkpointing.")
    parser.add_argument(
        "--use_gradient_checkpointing_offload",
        default=False,
        action="store_true",
        help="Whether to offload gradient checkpointing to CPU memory.")
    parser.add_argument(
        "--disable_gradient_checkpointing",
        default=False,
        action="store_true",
        help="Explicitly disable gradient checkpointing and DON'T let the OOM auto-enable override it "
             "(e.g. small TrackMMJiT, where flash-attn recompute breaks torch.utils.checkpoint).")
    parser.add_argument("--gradient_accumulation_steps",
                        type=int,
                        default=1,
                        help="Gradient accumulation steps.")
    parser.add_argument(
        "--max_grad_norm",
        type=float,
        default=1.0,
        help="Clip gradient norm before optimizer.step(); set -1 to disable.",
    )
    parser.add_argument(
        "--lr_scheduler_type",
        type=str,
        default="constant",
        choices=("constant", "constant_with_warmup"),
        help="Optimizer LR scheduler. Use constant_with_warmup for smoother sparse/dense residual training starts.",
    )
    parser.add_argument(
        "--lr_warmup_steps",
        type=int,
        default=0,
        help="Number of optimizer steps for LR warmup. Ignored by constant scheduler.",
    )
    parser.add_argument(
        "--lr_warmup_start_lr",
        type=float,
        default=1e-6,
        help="Absolute LR used at the first warmup step for warmup schedulers.",
    )
    return parser


def add_wandb_config(parser: argparse.ArgumentParser):
    parser.add_argument("--use_wandb",
                        default=False,
                        action="store_true",
                        help="Enable Weights & Biases logging")
    parser.add_argument("--wandb_project",
                        type=str,
                        default="wanvideo-training",
                        help="WandB project name")
    parser.add_argument("--wandb_name",
                        type=str,
                        default=None,
                        help="WandB run name (auto-generated if None)")
    # Backwards/alternative flag name used by some scripts.
    parser.add_argument("--wandb_run_name",
                        dest="wandb_name",
                        type=str,
                        default=None,
                        help="Alias for --wandb_name")
    parser.add_argument("--wandb_entity",
                        type=str,
                        default=None,
                        help="WandB entity (username or team)")
    parser.add_argument('--wandb_tags',
                        type=str,
                        nargs='*',
                        default=[],
                        help='Wandb tags')
    parser.add_argument("--wandb_notes",
                        type=str,
                        default=None,
                        help="WandB run notes")
    parser.add_argument("--wandb_log_gradients",
                        default=False,
                        action="store_true",
                        help="Log model gradients to WandB")
    parser.add_argument("--wandb_log_parameters",
                        default=False,
                        action="store_true",
                        help="Log model parameters to WandB")
    parser.add_argument(
        "--wandb_log_freq",
        type=int,
        default=100,
        help="Frequency of detailed logging (gradients, parameters)")
    parser.add_argument("--wandb_watch_model",
                        default=False,
                        action="store_true",
                        help="Use wandb.watch() to track model")
    return parser


def add_debug_config(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--debug_latents",
        default=False,
        action="store_true",
        help="Enable latent debugging: decode and save cond/xt/x0_hat videos every N optimizer steps.",
    )
    parser.add_argument(
        "--debug_latents_every",
        type=int,
        default=100,
        help="Log decoded latents every N optimizer steps (only when --debug_latents is enabled).",
    )
    parser.add_argument(
        "--debug_latents_fps",
        type=int,
        default=16,
        help="FPS for saved latent debug mp4s.",
    )
    parser.add_argument(
        "--debug_latents_quality",
        type=int,
        default=5,
        help="imageio/ffmpeg quality for saved latent debug mp4s (lower is better quality; typical 0-10).",
    )
    parser.add_argument(
        "--debug_latents_max_frames",
        type=int,
        default=None,
        help="Optional cap on number of frames written per debug mp4 (helps keep files small).",
    )
    parser.add_argument(
        "--debug_latents_outdir",
        type=str,
        default="debug_latents",
        help="Subdirectory (under --output_path) to store latent debug outputs.",
    )
    tiled_group = parser.add_mutually_exclusive_group()
    tiled_group.add_argument(
        "--debug_latents_vae_tiled",
        dest="debug_latents_vae_tiled",
        action="store_true",
        help="Use tiled VAE decode for latent debug outputs (default).",
    )
    tiled_group.add_argument(
        "--no_debug_latents_vae_tiled",
        dest="debug_latents_vae_tiled",
        action="store_false",
        help="Disable tiled VAE decode for latent debug outputs.",
    )
    parser.set_defaults(debug_latents_vae_tiled=True)
    parser.add_argument(
        "--debug_latents_vae_tile_size",
        type=int,
        nargs=2,
        default=(30, 52),
        help="Tile size for tiled VAE decode (H W tiles in latent-debug decoding).",
    )
    parser.add_argument(
        "--debug_latents_vae_tile_stride",
        type=int,
        nargs=2,
        default=(15, 26),
        help="Tile stride for tiled VAE decode (H W stride in latent-debug decoding).",
    )
    return parser


def add_general_config(parser: argparse.ArgumentParser):
    parser = add_dataset_base_config(parser)
    parser = add_pointmap_stats_config(parser)
    parser = add_model_config(parser)
    parser = add_training_config(parser)
    parser = add_output_config(parser)
    parser = add_lora_config(parser)
    parser = add_gradient_config(parser)
    parser = add_wandb_config(parser)
    parser = add_debug_config(parser)
    parser = add_query_frame_impulse_condition_config(parser)
    return parser


def add_vdpm_kubric_dataset_config(parser: argparse.ArgumentParser):
    """
    VDPM (video -> track) dataset args (KubricWithTracks via Stream3R adapter).
    """
    parser.add_argument("--data_root", type=str, required=True, help="KubricWithTracks ROOT directory")
    parser.add_argument("--split", type=str, default="train", choices=["train", "validation", "test"])
    parser.add_argument("--num_views", type=int, default=17, help="Number of frames (should be 4k+1 for VAE)")
    parser.add_argument("--resolution", type=int, nargs=2, default=[512, 512], help="width height")
    parser.add_argument("--select_idx", type=int, default=None, help="Fixed dataset index (default: random sampling)")
    parser.add_argument("--overfitting", action="store_true", help="Use dataset overfitting mode")
    parser.add_argument("--num_samples", type=int, default=8, help="Number of samples to run")
    return parser


def add_vdpm_track_inference_config(parser: argparse.ArgumentParser):
    """
    VDPM (video -> track) inference args shared by scripts.

    Note: V2V architecture parameters (v2v_concat_mode, v2v_channel_patch_embed_mode),
    diffusion parameters (denoising_strength, sigma_shift), and tiling parameters
    should be hardcoded in scripts as constants from inference_defaults.py.
    """
    parser.add_argument("--checkpoint_path", type=str, default=None, help="Path to finetuned checkpoint (optional if using LoRA)")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save outputs")

    parser.add_argument("--prompt", type=str, default="Generate dense 3D point tracking for this video.")
    parser.add_argument("--negative_prompt", type=str, default="", help="Negative prompt")

    parser.add_argument(
        "--track_xyz_normalization",
        type=str,
        default="minmax",
        choices=[
            "minmax",
            "signed_log_p2_p98",
            "signed_log_p0_p100",
            "signed_log_ratio",
            "trackcraft3r_seq_zinlier_max",
            "seq_zinlier_max",
        ],
        help="Must match training `--track_xyz_normalization`.",
    )
    parser.add_argument(
        "--track_xyz_quantile_low",
        type=float,
        default=0.02,
        help="Lower quantile for signed_log_p2_p98 normalization. Must match training value."
    )
    parser.add_argument(
        "--track_xyz_quantile_high",
        type=float,
        default=0.98,
        help="Upper quantile for signed_log_p2_p98 normalization. Must match training value."
    )
    # Residual prediction (track - xyz_query) training/inference mode.
    # Used by Stream3RDatasetAdapter and visualization/denormalization utilities.
    parser.add_argument(
        "--predict_track_residual",
        default=False,
        action="store_true",
        help="Predict residual tracks (track - xyz_query). Requires xyz_video_cond in the dataset.",
    )
    parser.add_argument(
        "--residual_zero_center_normalization",
        default=False,
        action="store_true",
        help="When predicting residual tracks, normalize with zero-center mode so residual=0 maps to norm=0.",
    )
    parser.add_argument(
        "--residual_linear_normalization",
        default=False,
        action="store_true",
        help=(
            "Use fixed zero-preserving linear residual normalization (clamp(residual * K, [-1,1])) "
            "instead of signed-log residual normalization. Reuses --residual_log_scale_factor as linear K."
        ),
    )
    parser.add_argument(
        "--residual_asinh_normalization",
        default=False,
        action="store_true",
        help=(
            "Use fixed zero-preserving asinh residual normalization. Must match training."
        ),
    )
    parser.add_argument(
        "--residual_asinh_tau",
        type=float,
        default=0.05,
        help="Tau parameter for --residual_asinh_normalization. Must match training.",
    )
    parser.add_argument(
        "--residual_asinh_range",
        type=float,
        default=4.0,
        help="Residual range parameter for --residual_asinh_normalization. Must match training.",
    )
    parser.add_argument(
        "--residual_log_scale_factor",
        type=float,
        default=3.0,
        help=(
            "Extra linear scale applied to residuals AFTER signed-log normalization in zero-center mode. "
            "Effective only when --predict_track_residual and --residual_zero_center_normalization are enabled."
        ),
    )
    parser.add_argument(
        "--stream3r_common_scale_stat",
        type=str,
        default="mean",
        choices=[
            "mean", "avg_dis", "avg_dist", "average_distance",
            "median", "q02_q98_mean", "q02_q98_median",
            "query_p60", "dynamic_mean", "dynamic_q60",
        ],
        help=(
            "Must match training common_scale statistic for Stream3R preprocessing. "
            "'avg_dis'/'avg_dist' are aliases for 'mean' and match 4RC/Track3R avg_dis."
        ),
    )
    parser.add_argument(
        "--normalize_track_with_xyz_cond_stats",
        default=False,
        action="store_true",
        help="Use xyz_video_cond stats for normalization (matches training when enabled).",
    )
    parser.add_argument(
        "--prenormalized_track_video_signed_log",
        default=False,
        action="store_true",
        help=(
            "Training/inference compatibility flag for preloaded multimodality track_video targets: "
            "apply zero-preserving signed-log1p before VAE encoding when track_video is already in [-1,1]."
        ),
    )

    parser = add_xyz_video_condition_config(parser)
    parser = add_query_frame_impulse_condition_config(parser)

    # Tile parameters - kept for VDPM since they need to match data resolution
    parser.add_argument("--tile_size", type=int, nargs=2, default=[30, 52])
    parser.add_argument("--tile_stride", type=int, nargs=2, default=[15, 26])
    return parser
