"""
Visualization utilities for depth/disparity maps and video.

Includes colormapping functions adapted from DepthCrafter:
https://github.com/Tencent/DepthCrafter/blob/e5186120a71ecb56b69f9e89654198b4eadfaf60/depthcrafter/utils.py#L113
"""

import os
import numpy as np
import torch
from PIL import Image
from typing import Optional, Union, List
import matplotlib
import matplotlib.pyplot as plt


class ColorMapper:
    """
    A color mapper to map depth/disparity values to a colormap.

    Adapted from DepthCrafter for better depth visualization.
    """

    def __init__(self, colormap: str = "inferno"):
        """
        Initialize the ColorMapper.

        Args:
            colormap (str): Name of the matplotlib colormap to use.
                Common options: 'inferno', 'viridis', 'plasma', 'magma', 'turbo'
        """
        self.colormap = torch.tensor(matplotlib.colormaps[colormap].colors)

    def apply(
        self,
        image: torch.Tensor,
        v_min: Optional[float] = None,
        v_max: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Apply the colormap to an image.

        Args:
            image (torch.Tensor): Input image tensor of shape (H, W) or (B, H, W)
            v_min (Optional[float]): Minimum value for normalization. If None, uses image min.
            v_max (Optional[float]): Maximum value for normalization. If None, uses image max.

        Returns:
            torch.Tensor: Color-mapped image of shape (..., H, W, 3)
        """
        if v_min is None:
            v_min = image.min()
        if v_max is None:
            v_max = image.max()

        # Normalize to [0, 1]
        if v_max > v_min:
            image = (image - v_min) / (v_max - v_min)
        else:
            image = torch.zeros_like(image)

        # Map to colormap indices [0, 255]
        image = (image * 255).long()
        # Clamp values to be within valid range for indexing
        image = torch.clamp(image, 0, 255)
        # Apply colormap
        image = self.colormap[image]
        return image


def apply_colormap_to_depth(
    depth: Union[np.ndarray, torch.Tensor, Image.Image],
    colormap: str = "inferno",
    v_min: Optional[float] = None,
    v_max: Optional[float] = None,
    return_type: str = "pil",
) -> Union[Image.Image, np.ndarray, torch.Tensor]:
    """
    Apply colormap to depth/disparity map.

    Args:
        depth: Input depth map (H, W) as numpy array, torch tensor, or PIL Image
        colormap: Colormap name (default: 'inferno')
        v_min: Minimum value for normalization (optional)
        v_max: Maximum value for normalization (optional)
        return_type: Output type - 'pil', 'numpy', or 'torch'

    Returns:
        Colormapped depth as PIL Image, numpy array (H, W, 3), or torch tensor
    """
    # Convert input to torch tensor
    if isinstance(depth, Image.Image):
        depth_array = np.array(depth)
        if len(depth_array.shape) == 3:
            depth_array = depth_array.mean(axis=2)
        depth_tensor = torch.from_numpy(depth_array).float()
    elif isinstance(depth, np.ndarray):
        if len(depth.shape) == 3:
            depth = depth.mean(axis=2)
        depth_tensor = torch.from_numpy(depth).float()
    else:
        depth_tensor = depth.float()

    # Apply colormap
    mapper = ColorMapper(colormap=colormap)
    colored = mapper.apply(depth_tensor, v_min=v_min, v_max=v_max)

    # Convert to requested output type
    if return_type == "torch":
        return colored

    # Convert to numpy
    colored_np = (colored.numpy() * 255).clip(0, 255).astype(np.uint8)

    if return_type == "numpy":
        return colored_np
    elif return_type == "pil":
        return Image.fromarray(colored_np, mode='RGB')
    else:
        raise ValueError(f"Unknown return_type: {return_type}")


def apply_colormap_to_depth_sequence(
    depth_frames: list,
    colormap: str = "inferno",
    v_min: Optional[float] = None,
    v_max: Optional[float] = None,
    use_sequence_range: bool = True,
) -> list:
    """
    Apply colormap to a sequence of depth/disparity frames.

    Args:
        depth_frames: List of depth frames (PIL Images, numpy arrays, or torch tensors)
        colormap: Colormap name (default: 'inferno')
        v_min: Minimum value for normalization (optional, overrides auto-detection)
        v_max: Maximum value for normalization (optional, overrides auto-detection)
        use_sequence_range: If True, use min/max from entire sequence for consistent coloring

    Returns:
        List of colormapped frames as PIL Images
    """
    # Auto-detect range from sequence if needed
    if use_sequence_range and (v_min is None or v_max is None):
        all_values = []
        for frame in depth_frames:
            if isinstance(frame, Image.Image):
                arr = np.array(frame)
            elif isinstance(frame, torch.Tensor):
                arr = frame.numpy()
            else:
                arr = frame

            if len(arr.shape) == 3:
                arr = arr.mean(axis=2)
            all_values.append(arr.flatten())

        all_values = np.concatenate(all_values)
        if v_min is None:
            v_min = all_values.min()
        if v_max is None:
            v_max = all_values.max()

    # Apply colormap to each frame
    colored_frames = []
    for frame in depth_frames:
        colored = apply_colormap_to_depth(
            frame,
            colormap=colormap,
            v_min=v_min,
            v_max=v_max,
            return_type="pil"
        )
        colored_frames.append(colored)

    return colored_frames


def decode_disparity_from_uint8(disp_frame: Union[Image.Image, np.ndarray]) -> np.ndarray:
    """
    Decode disparity from uint8 [0, 255] back to [-1, 1] range.

    The adapter stores disparity as: uint8 = (disp + 1) / 2 * 255
    So we reverse: disp = uint8 / 255 * 2 - 1

    Args:
        disp_frame: Disparity frame as PIL Image or numpy array

    Returns:
        Decoded disparity in [-1, 1] range as numpy array
    """
    if isinstance(disp_frame, Image.Image):
        arr = np.array(disp_frame)
    else:
        arr = disp_frame

    if len(arr.shape) == 3:
        arr = arr.mean(axis=2)

    # Decode from [0, 255] to [-1, 1]
    disp = arr / 255.0 * 2.0 - 1.0
    return disp


def apply_colormap_to_disparity(disp_frames: list, colormap: str = "inferno") -> list:
    """
    Apply colormap to disparity for better visualization.

    Decodes from uint8 to [-1, 1], then applies DepthCrafter-style colormap.
    Background (disp=-1) → dark, Max disparity (disp→1) → bright

    Args:
        disp_frames: List of disparity frames (PIL Images in uint8 format)
        colormap: Colormap name (default: 'inferno' from DepthCrafter)

    Returns:
        List of colormapped frames as PIL Images
    """
    # Decode all frames to [-1, 1]
    decoded_frames = [decode_disparity_from_uint8(frame) for frame in disp_frames]

    # Apply colormap using DepthCrafter-style mapper
    colored_frames = apply_colormap_to_depth_sequence(
        decoded_frames,
        colormap=colormap,
        v_min=-1.0,
        v_max=1.0,
        use_sequence_range=False,  # Already normalized to [-1, 1]
    )

    return colored_frames


def decode_logdepth_to_depth(
    logdepth_frames: list,
    return_scale_shift_invariant: bool = True,
    eps: float = 1e-8,
) -> tuple[list[np.ndarray], dict]:
    """
    Decode log-depth from uint8 storage to actual depth values.

    This reverses the log-depth encoding process:
    1. Decode uint8 [0, 255] → normalized log-depth [-1, 1]
    2. Denormalize using percentile bounds (affine transform)
    3. Apply exp() to recover depth

    Note: Since we don't store the original normalization bounds (percentiles) and
    common_scale factor, we cannot recover the exact original depth scale. Instead,
    we return scale-shift-invariant depth by normalizing the recovered depth to [0, 1].

    Complete encoding (in stream3r_adapter.py):
        depth_prenorm = depth / common_scale  # VGGT/DA3 common scale normalization
        log_depth = log(depth_prenorm + eps)
        log_depth_norm = percentile_normalize(log_depth) → [-1, 1]
        uint8 = (log_depth_norm + 1) * 127.5

    Complete decoding (with common_scale):
        log_depth_norm = uint8 / 127.5 - 1
        log_depth = denormalize_percentile(log_depth_norm)
        depth_prenorm = exp(log_depth)
        depth = depth_prenorm * common_scale  # Recover original scale

    This matches Depth Anything 3's philosophy: "we predict exponential depth
    instead of linear depth, enhancing discrimination at small distances."

    Args:
        logdepth_frames: List of log-depth frames (PIL Images in uint8 format)
        return_scale_shift_invariant: If True, normalize output to [0, 1] range
        eps: Small epsilon for numerical stability

    Returns:
        tuple of:
            - List of depth maps as numpy arrays (H, W) in scale-shift-invariant [0, 1] range
            - Dict with denormalization metadata
    """
    # Decode all frames from uint8 to [-1, 1]
    normalized_logdepth = []
    for frame in logdepth_frames:
        if isinstance(frame, Image.Image):
            arr = np.array(frame)
        else:
            arr = frame

        if len(arr.shape) == 3:
            arr = arr.mean(axis=2)  # Average RGB channels

        # Decode from [0, 255] to [-1, 1]
        logdepth = arr / 255.0 * 2.0 - 1.0
        normalized_logdepth.append(logdepth)

    # Stack for sequence-wise processing
    logdepth_stack = np.stack(normalized_logdepth, axis=0)  # (T, H, W)

    # Identify valid pixels (not background = -1)
    valid_mask = logdepth_stack > (-1.0 + eps)

    if not valid_mask.any():
        # All background - return zeros
        depth_stack = np.zeros_like(logdepth_stack)
        metadata = {
            "all_background": True,
            "scale": 1.0,
            "shift": 0.0,
        }
        return [depth_stack[i] for i in range(len(logdepth_frames))], metadata

    # Denormalize: Since we don't have the original percentile bounds,
    # we treat the [-1, 1] range as the normalized log-depth space.
    # For visualization, we denormalize assuming the range maps to
    # a reasonable log-depth span.

    # Simple denormalization: map [-1, 1] to a log-depth range
    # Assume the percentile normalization used lower=-1, upper=1 mapping
    # So we just use the values directly as log-depth
    logdepth_denorm = logdepth_stack.copy()

    # Apply exp() to recover depth (scale-shift invariant)
    depth_stack = np.zeros_like(logdepth_stack)
    depth_stack[valid_mask] = np.exp(logdepth_denorm[valid_mask])

    # Normalize to [0, 1] for scale-shift invariance (following Depth Anything 3 philosophy)
    if return_scale_shift_invariant:
        valid_depths = depth_stack[valid_mask]
        if valid_depths.size > 0:
            d_min = valid_depths.min()
            d_max = valid_depths.max()
            if d_max > d_min:
                depth_stack[valid_mask] = (depth_stack[valid_mask] - d_min) / (d_max - d_min)
            else:
                depth_stack[valid_mask] = 0.5  # All same depth
            depth_stack[~valid_mask] = 0.0  # Background

            metadata = {
                "all_background": False,
                "scale": float(d_max - d_min),
                "shift": float(d_min),
                "scale_shift_invariant": True,
                "depth_range": [float(d_min), float(d_max)],
            }
        else:
            metadata = {"all_background": True}
    else:
        metadata = {
            "all_background": False,
            "scale_shift_invariant": False,
        }

    return [depth_stack[i] for i in range(len(logdepth_frames))], metadata


def apply_colormap_to_logdepth(
    logdepth_frames: list,
    colormap: str = "inferno",
    return_depth_maps: bool = False,
) -> Union[list, tuple[list, list, dict]]:
    """
    Apply colormap to log-depth for visualization.

    Decodes log-depth from uint8, applies exp() to recover depth,
    then applies colormap. The recovered depth is scale-shift invariant
    (following Depth Anything 3 philosophy).

    Args:
        logdepth_frames: List of log-depth frames (PIL Images in uint8 format)
        colormap: Colormap name (default: 'inferno')
        return_depth_maps: If True, also return decoded depth maps and metadata

    Returns:
        If return_depth_maps=False:
            List of colormapped frames as PIL Images
        If return_depth_maps=True:
            Tuple of (colored_frames, depth_maps, metadata)
    """
    # Decode log-depth to scale-shift invariant depth
    depth_maps, metadata = decode_logdepth_to_depth(
        logdepth_frames,
        return_scale_shift_invariant=True
    )

    # Apply colormap to depth maps (now in [0, 1] range)
    colored_frames = apply_colormap_to_depth_sequence(
        depth_maps,
        colormap=colormap,
        v_min=0.0,
        v_max=1.0,
        use_sequence_range=False,  # Already normalized to [0, 1]
    )

    if return_depth_maps:
        return colored_frames, depth_maps, metadata
    else:
        return colored_frames


# ============================================================================
# Video Saving and Visualization Functions
# ============================================================================

def save_video_as_frames(video_tensor: torch.Tensor, output_dir: str, prefix: str):
    """
    Save video tensor as individual frame images.

    Args:
        video_tensor: (C, T, H, W) tensor in [-1, 1] range (after normalization)
        output_dir: Directory to save frames
        prefix: Filename prefix (e.g., 'source', 'target')
    """
    os.makedirs(output_dir, exist_ok=True)

    # Convert to (T, H, W, C) and denormalize from [-1, 1] to [0, 255]
    frames = video_tensor.permute(1, 2, 3, 0).cpu().numpy()
    frames = ((frames + 1.0) * 127.5).astype(np.uint8)  # [-1, 1] -> [0, 255]

    for t, frame in enumerate(frames):
        frame_path = os.path.join(output_dir, f"{prefix}_frame_{t:04d}.png")
        Image.fromarray(frame).save(frame_path)

    return frames


def save_video_as_mp4(video_tensor: torch.Tensor, output_path: str, fps: int = 16):
    """
    Save video tensor as MP4 file.

    Args:
        video_tensor: (C, T, H, W) tensor in [-1, 1] range (after normalization)
        output_path: Path to save MP4 file
        fps: Frames per second
    """
    from diffsynth.utils.data import save_video

    # Convert to list of PIL Images
    frames = []
    video_np = video_tensor.permute(1, 2, 3, 0).cpu().numpy()
    video_np = ((video_np + 1.0) * 127.5).astype(np.uint8)  # [-1, 1] -> [0, 255]

    for t in range(video_np.shape[0]):
        frame = Image.fromarray(video_np[t])
        frames.append(frame)

    save_video(frames, output_path, fps=fps, quality=5)


def save_depth_visualization(depth_tensor: torch.Tensor, output_path: str, colormap: str = "inferno"):
    """
    Save depth tensor as colored visualization video.

    Args:
        depth_tensor: (3, T, H, W) or (1, T, H, W) depth tensor
        output_path: Path to save visualization
        colormap: Matplotlib colormap name
    """
    from diffsynth.utils.data import save_video

    # Take first channel if multi-channel
    if depth_tensor.shape[0] == 3:
        depth = depth_tensor[0]  # (T, H, W)
    else:
        depth = depth_tensor.squeeze(0)  # (T, H, W)

    depth_np = depth.cpu().numpy()

    # Normalize to [0, 1] for colormap
    valid_mask = depth_np != 0
    if valid_mask.any():
        vmin, vmax = depth_np[valid_mask].min(), depth_np[valid_mask].max()
    else:
        vmin, vmax = 0, 1

    # Convert to list of frames
    depth_frames = []
    for t in range(depth_np.shape[0]):
        depth_frames.append(depth_np[t])

    # Apply colormap using existing utility
    colored_frames = apply_colormap_to_depth_sequence(
        depth_frames,
        colormap=colormap,
        v_min=vmin,
        v_max=vmax,
        use_sequence_range=False,
    )

    # Save as video
    save_video(colored_frames, output_path, fps=16, quality=5)


if __name__ == "__main__":
    # Example usage
    print("Testing ColorMapper...")

    # Create a sample depth map
    depth = np.random.rand(256, 256).astype(np.float32)

    # Apply colormap
    colored = apply_colormap_to_depth(depth, colormap="inferno", return_type="pil")
    print(f"Colored depth shape: {np.array(colored).shape}")

    # Test with sequence
    depth_seq = [depth * i for i in range(1, 6)]
    colored_seq = apply_colormap_to_depth_sequence(depth_seq, colormap="inferno")
    print(f"Colored sequence length: {len(colored_seq)}")

    print("✓ ColorMapper test passed!")
