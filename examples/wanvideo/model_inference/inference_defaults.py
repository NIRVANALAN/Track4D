"""
Default inference parameters for WanVideo inference scripts.

This module centralizes:
- Default prompts (negative prompts)
- Technical diffusion parameters (following official inference example defaults)
- Model architecture defaults (V2V concat modes, etc.)
"""

# Default negative prompt for video generation
DEFAULT_NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
    "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)

# ============================================================================
# Diffusion Inference Parameters
# Following official inference example (Wan2.2-TI2V-5B.py)
# These are technical parameters that should NOT be exposed in bash scripts
# ============================================================================

CFG_SCALE = 1.0                # Classifier-free guidance scale for tracking eval
NUM_INFERENCE_STEPS = 5        # Number of diffusion denoising steps for tracking eval
SIGMA_SHIFT = 5.0              # Noise schedule shift parameter
DENOISING_STRENGTH = 1.0       # Full denoising (1.0 = T2V, <1.0 = I2V-style)

# VAE Tiling Configuration
# Enable tiling for memory efficiency on high-resolution videos
TILED = True                   # Enable VAE tiling
TILE_SIZE = (30, 52)          # Latent tile size (H, W) in latent tiles
TILE_STRIDE = (15, 26)        # Latent tile stride (H, W) in latent tiles

# ============================================================================
# V2V (Video-to-Video) Architecture Defaults
# These must match training configuration and should NOT be changed at inference
# ============================================================================

# NVS (Novel View Synthesis) defaults
V2V_CONCAT_MODE_NVS = "width"              # Width concatenation for NVS tasks
V2V_CHANNEL_PATCH_EMBED_MODE_NVS = "add"   # Add mode for channel patch embedding

# VDPM (Video Dense Point Motion) defaults
V2V_CONCAT_MODE_VDPM = "width"             # Width concatenation for VDPM tasks
V2V_CHANNEL_PATCH_EMBED_MODE_VDPM = "add"  # Add mode for channel patch embedding

# ============================================================================
# Video Output Defaults
# ============================================================================

VIDEO_FPS = 16        # Default video frame rate for saved videos
VIDEO_QUALITY = 6     # Default video quality (1-10): 1=smallest file, 10=largest
