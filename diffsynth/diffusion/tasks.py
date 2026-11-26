"""
Task-based configuration system for WanVideo models and pipelines.

This allows switching between different tasks (t2v, i2v, v2v, s2v) without code duplication.
"""

from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field


@dataclass
class TaskConfig:
    """Configuration for a specific task mode."""

    # Model configurations
    enable_domain_tokens: bool = False
    enable_v2v_concat: bool = False
    v2v_default_concat_mode: Optional[str] = None

    # Pipeline units to enable
    enable_vace: bool = False
    enable_fun_control: bool = False
    enable_fun_reference: bool = False
    enable_camera_control: bool = False
    enable_speed_control: bool = False
    enable_animate: bool = False
    enable_vap: bool = False
    enable_3d_modality: bool = False
    enable_v2v_concatenate: bool = False
    enable_longcat: bool = False

    # Training configurations
    default_cfg_scale: float = 7.5
    default_num_frames: int = 81

    # Additional metadata
    description: str = ""
    example_command: str = ""


# Task configurations
TASK_CONFIGS: Dict[str, TaskConfig] = {
    't2v': TaskConfig(
        enable_vace=True,
        enable_fun_control=True,
        enable_fun_reference=True,
        enable_camera_control=True,
        enable_speed_control=True,
        enable_animate=True,
        enable_vap=True,
        enable_longcat=True,
        default_cfg_scale=7.5,
        default_num_frames=81,
        description="Text-to-Video generation (default mode)",
        example_command="--task_mode t2v --prompt 'A cat walking'"
    ),

    'i2v': TaskConfig(
        enable_vace=True,
        enable_fun_control=True,
        enable_camera_control=True,
        enable_animate=True,
        default_cfg_scale=7.5,
        default_num_frames=81,
        description="Image-to-Video generation",
        example_command="--task_mode i2v --input_image image.jpg --prompt 'Moving forward'"
    ),

    'v2v': TaskConfig(
        enable_domain_tokens=True,
        enable_v2v_concat=True,
        v2v_default_concat_mode='channel',
        enable_3d_modality=True,
        enable_v2v_concatenate=True,
        default_cfg_scale=1.0,  # Often use cfg_scale=1 for v2v
        default_num_frames=17,
        description="Video-to-Video translation (e.g., RGB to Depth)",
        example_command="--task_mode v2v --extra_inputs disp_video --v2v_concat_mode channel"
    ),

    's2v': TaskConfig(
        enable_vace=True,
        enable_fun_control=True,
        default_cfg_scale=7.5,
        default_num_frames=81,
        description="Speech-to-Video generation",
        example_command="--task_mode s2v --audio audio.wav"
    ),
}


# Backward compatibility: Map old task strings to new task modes
TASK_STRING_TO_MODE = {
    'sft': 't2v',
    'sft:train': 't2v',
    'sft:v2v': 'v2v',
    'sft:i2v': 'i2v',
    'sft:s2v': 's2v',
    'direct_distill': 't2v',
    'direct_distill:train': 't2v',
    'direct_distill:v2v': 'v2v',
}


def get_task_config(task_mode: str) -> TaskConfig:
    """
    Get task configuration for a given task mode.

    Args:
        task_mode: Task mode string (t2v, i2v, v2v, s2v) or legacy task string (sft:v2v, etc.)

    Returns:
        TaskConfig object

    Raises:
        ValueError: If task_mode is not recognized
    """
    # Try direct lookup first
    if task_mode in TASK_CONFIGS:
        return TASK_CONFIGS[task_mode]

    # Try backward compatibility mapping
    if task_mode in TASK_STRING_TO_MODE:
        mapped_mode = TASK_STRING_TO_MODE[task_mode]
        return TASK_CONFIGS[mapped_mode]

    raise ValueError(
        f"Unknown task_mode: {task_mode}. "
        f"Valid modes: {list(TASK_CONFIGS.keys())}. "
        f"Legacy task strings: {list(TASK_STRING_TO_MODE.keys())}"
    )


def get_task_mode_from_string(task_string: str) -> str:
    """
    Convert legacy task string to task mode.

    Args:
        task_string: Legacy task string (e.g., 'sft:v2v')

    Returns:
        Task mode string (e.g., 'v2v')
    """
    if task_string in TASK_STRING_TO_MODE:
        return TASK_STRING_TO_MODE[task_string]
    elif task_string in TASK_CONFIGS:
        return task_string
    else:
        # Default to t2v for unknown strings
        return 't2v'


def list_available_tasks() -> None:
    """Print all available task modes and their descriptions."""
    print("\n" + "="*60)
    print("Available Task Modes:")
    print("="*60)

    for mode, config in TASK_CONFIGS.items():
        print(f"\n[{mode.upper()}] {config.description}")
        print(f"  Example: {config.example_command}")

        # Print enabled features
        enabled_features = []
        if config.enable_domain_tokens:
            enabled_features.append("domain_tokens")
        if config.enable_v2v_concat:
            enabled_features.append("v2v_concat")
        if config.enable_vace:
            enabled_features.append("vace")
        if config.enable_fun_control:
            enabled_features.append("fun_control")
        if config.enable_3d_modality:
            enabled_features.append("3d_modality")

        if enabled_features:
            print(f"  Features: {', '.join(enabled_features)}")

    print("\n" + "="*60)
    print("Legacy Task Strings (for backward compatibility):")
    print("="*60)
    for legacy, mode in TASK_STRING_TO_MODE.items():
        print(f"  {legacy} -> {mode}")
    print()


if __name__ == "__main__":
    # Test the task configuration system
    list_available_tasks()

    # Test get_task_config
    print("\nTesting task config retrieval:")
    for task in ['t2v', 'v2v', 'sft:v2v']:
        try:
            config = get_task_config(task)
            print(f"✓ {task}: {config.description}")
        except ValueError as e:
            print(f"✗ {task}: {e}")
