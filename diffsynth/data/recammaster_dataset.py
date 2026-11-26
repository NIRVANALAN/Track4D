"""
ReCamMaster/SynCamVideo dataset adapter for NVS training.

This module adapts the ReCamMaster/SynCamVideo dataset (MultiCamVideo-Dataset)
to work with the existing paired_video_nvs_dataset framework.

Dataset Structure:
    SynCamVideo-Dataset/
    └── train/
        ├── f18_aperture10/
        ├── f24_aperture5/
        ├── f35_aperture2.4/
        └── f50_aperture2.4/
            └── sceneXXX/
                ├── videos/
                │   ├── cam01.mp4
                │   ├── cam02.mp4
                │   └── ... (10 cameras total)
                └── cameras/
                    └── camera_extrinsics.json  # Contains 81 frames × 10 cameras
"""

import json
import os
import random
import re
from pathlib import Path
from typing import Dict, List, Optional

import imageio
import numpy as np
import torch
import torchvision.transforms.functional as TF
import torchvision.transforms.v2 as v2
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm
from torchvision.transforms import InterpolationMode


# ============================================================================
# Helper Functions
# ============================================================================

def parse_camera_matrix(matrix_str: str) -> np.ndarray:
    """Parse camera matrix string from ReCamMaster JSON format.

    Input format: "[r00 r01 r02 0] [r10 r11 r12 0] [r20 r21 r22 0] [tx ty tz 1]"
    Output: (4, 4) numpy array
    """
    rows = matrix_str.strip().split('] [')
    matrix = []
    for row in rows:
        row = row.replace('[', '').replace(']', '')
        matrix.append(list(map(float, row.split())))
    return np.array(matrix, dtype=np.float32)


def convert_recammaster_to_opencv_camera(c2w_recammaster: np.ndarray) -> np.ndarray:
    """Convert ReCamMaster camera format to OpenCV format.

    ReCamMaster uses: [Y, Z, X, t] coordinate system (Unreal Engine 5)
    OpenCV uses: [X, Y, Z, t] coordinate system

    Args:
        c2w_recammaster: (4, 4) or (T, 4, 4) camera-to-world matrix in ReCamMaster format

    Returns:
        c2w_opencv: (4, 4) or (T, 4, 4) camera-to-world matrix in OpenCV format
    """
    is_batched = c2w_recammaster.ndim == 3

    if not is_batched:
        c2w = c2w_recammaster.copy()
    else:
        c2w = c2w_recammaster.copy()

    # Coordinate system conversion: [Y, Z, X] -> [X, Y, Z]
    # Original columns: [col0, col1, col2, col3] = [Y-axis, Z-axis, X-axis, translation]
    # Target columns:   [col0, col1, col2, col3] = [X-axis, Y-axis, Z-axis, translation]

    if not is_batched:
        # Single matrix (4, 4)
        c2w_opencv = c2w[:, [2, 0, 1, 3]]  # Reorder columns: X, Y, Z, t
        c2w_opencv[:3, 1] *= -1.0  # Flip Y-axis
        c2w_opencv[:3, 3] /= 100.0  # Scale translation (cm to meters)
    else:
        # Batched matrices (T, 4, 4)
        c2w_opencv = c2w[:, :, [2, 0, 1, 3]]  # Reorder columns: X, Y, Z, t
        c2w_opencv[:, :3, 1] *= -1.0  # Flip Y-axis
        c2w_opencv[:, :3, 3] /= 100.0  # Scale translation (cm to meters)

    return c2w_opencv


def load_recammaster_cameras(
    camera_json_path: str,
    cam_idx: int,
    num_frames: int = 81,
    frame_subsample: int = 4
) -> Dict:
    """Load camera extrinsics from ReCamMaster JSON file.

    Args:
        camera_json_path: Path to camera_extrinsics.json
        cam_idx: Camera index (1-10)
        num_frames: Total number of frames (default: 81)
        frame_subsample: Frame subsampling rate (default: 4, gives 21 frames)

    Returns:
        Dict with:
            - c2w_opencv: (T_sub, 4, 4) camera-to-world matrices in OpenCV format
            - matrix_world_flat: (T_sub, 12) flattened 3x4 matrices
            - is_per_frame: True (ReCamMaster has per-frame cameras)
    """
    with open(camera_json_path, 'r') as f:
        cam_data = json.load(f)

    # Subsample frames (default: every 4th frame from 81 frames -> 21 frames)
    frame_indices = list(range(num_frames))[::frame_subsample]

    # Load camera matrices for selected frames
    c2w_matrices = []
    for frame_idx in frame_indices:
        matrix_str = cam_data[f"frame{frame_idx}"][f"cam{cam_idx:02d}"]
        c2w_recammaster = parse_camera_matrix(matrix_str)  # (4, 4)
        c2w_matrices.append(c2w_recammaster)

    c2w_matrices = np.stack(c2w_matrices, axis=0)  # (T_sub, 4, 4)

    # Convert to OpenCV format (batch operation)
    c2w_opencv = convert_recammaster_to_opencv_camera(c2w_matrices)  # (T_sub, 4, 4)

    # Flatten to (T_sub, 12) for compatibility
    matrix_world_flat = c2w_opencv[:, :3, :].reshape(len(frame_indices), -1)

    return {
        'c2w_opencv': c2w_opencv,
        'matrix_world_flat': matrix_world_flat,
        'is_per_frame': True,
        'num_frames_subsampled': len(frame_indices),
    }


def _parse_focal_length_mm(focal_length_folder: str) -> Optional[float]:
    """
    Parse focal length (in mm) from folder names like 'f24_aperture5'.
    Returns None if parsing fails.
    """
    if not focal_length_folder:
        return None
    match = re.search(r"f(?P<focal>[0-9]+(?:\\.[0-9]+)?)", focal_length_folder)
    if not match:
        return None
    try:
        return float(match.group("focal"))
    except ValueError:
        return None


def compute_recammaster_intrinsics(
    focal_length_folder: str,
    width: int,
    height: int,
    sensor_width_mm: float = 23.76,
    sensor_height_mm: float = 23.76,
) -> np.ndarray:
    """
    Compute a reasonable pinhole intrinsics matrix for SynCamVideo.

    The dataset folder encodes focal length (e.g., f24_aperture5). We convert that
    to pixel focal lengths using the camera sensor configuration in the official
    README (square sensor: 23.76mm x 23.76mm) and the current output aspect ratio.
    For non-square output, we assume a center-crop from the square render, which
    effectively reduces the sensor size along the cropped dimension.

    Returns:
        (3, 3) float32 intrinsics matrix [[fx,0,cx],[0,fy,cy],[0,0,1]]
    """
    focal_mm = _parse_focal_length_mm(focal_length_folder)
    if focal_mm is None:
        # Fallback to a common default if folder parsing fails.
        focal_mm = 24.0

    # Effective sensor size after center-crop to match the target aspect ratio.
    # If output is wider than tall, we keep full sensor width and crop height.
    # If output is taller than wide, we keep full sensor height and crop width.
    w = float(width)
    h = float(height)
    if w >= h:
        eff_sensor_width = float(sensor_width_mm)
        eff_sensor_height = float(sensor_width_mm) * (h / w)
    else:
        eff_sensor_height = float(sensor_height_mm)
        eff_sensor_width = float(sensor_height_mm) * (w / h)

    fx = (float(focal_mm) / eff_sensor_width) * w
    fy = (float(focal_mm) / eff_sensor_height) * h
    cx = float(width) / 2.0
    cy = float(height) / 2.0

    intrinsics = np.array(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float32,
    )
    return intrinsics


def _resize_to_cover(image: Image.Image, min_height: int, min_width: int) -> Image.Image:
    """Resize while preserving aspect ratio so that both dimensions >= (min_height, min_width)."""
    orig_width, orig_height = image.size
    scale = max(float(min_width) / float(orig_width), float(min_height) / float(orig_height))
    if scale == 1.0:
        return image
    resized_h = int(round(orig_height * scale))
    resized_w = int(round(orig_width * scale))
    return TF.resize(image, [resized_h, resized_w], interpolation=InterpolationMode.BILINEAR)


def load_video_frames_recammaster(
    video_path: str,
    num_frames: int = 81,
    frame_subsample: int = 4,
    height: int = 256,
    width: int = 256,
    pre_crop_height: int | None = None,
    pre_crop_width: int | None = None,
    return_pil: bool = False
):
    """Load and preprocess video frames from ReCamMaster dataset.

    Args:
        video_path: Path to video file (e.g., cam01.mp4)
        num_frames: Total frames in video (default: 81)
        frame_subsample: Subsample every Nth frame (default: 4 -> 21 frames)
        height: Target height
        width: Target width
        return_pil: If True, return list of PIL Images; if False, return tensor

    Returns:
        If return_pil=True: List of PIL Images (T_sub,)
        If return_pil=False: (C, T_sub, H, W) tensor in [-1, 1]
    """
    reader = imageio.get_reader(video_path)

    crop_height = int(pre_crop_height) if pre_crop_height is not None else int(height)
    crop_width = int(pre_crop_width) if pre_crop_width is not None else int(width)

    # Subsample frames
    frame_indices = list(range(num_frames))[::frame_subsample]

    frames = []

    if return_pil:
        # Return PIL Images for training (no normalization yet)
        for idx in frame_indices:
            frame = reader.get_data(idx)
            frame = Image.fromarray(frame)
            # Match ReCamMaster official preprocessing: resize-to-cover, then center-crop.
            frame = _resize_to_cover(frame, min_height=crop_height, min_width=crop_width)
            frame = TF.center_crop(frame, [crop_height, crop_width])
            if crop_height != int(height) or crop_width != int(width):
                frame = TF.resize(frame, [int(height), int(width)], interpolation=InterpolationMode.BILINEAR)
            frames.append(frame)

        reader.close()
        return frames  # List of PIL Images

    else:
        # Return tensor for visualization/testing
        for idx in frame_indices:
            frame = reader.get_data(idx)
            frame = Image.fromarray(frame)
            frame = _resize_to_cover(frame, min_height=crop_height, min_width=crop_width)
            frame = TF.center_crop(frame, [crop_height, crop_width])
            if crop_height != int(height) or crop_width != int(width):
                frame = TF.resize(frame, [int(height), int(width)], interpolation=InterpolationMode.BILINEAR)
            frame = v2.Compose(
                [
                    v2.ToImage(),
                    v2.ToDtype(torch.float32, scale=True),
                    v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
                ]
            )(frame)
            frames.append(frame)

        reader.close()
        frames = torch.stack(frames, dim=1)  # (C, T_sub, H, W)
        return frames


# ============================================================================
# ReCamMaster Dataset
# ============================================================================

class ReCamMasterDataset(Dataset):
    """
    ReCamMaster/SynCamVideo dataset for paired video NVS training.

    This dataset randomly samples pairs of videos from the same scene
    (10 synchronized camera views per scene).
    """

    DEFAULT_OBJECT_CAPTION = "A dynamic scene captured from multiple synchronized cameras."

    def __init__(
        self,
        data_root: str,
        num_frames: int = 49,  # After subsampling: 81 frames / 4 = ~21 frames
        frame_subsample: int = 4,  # Subsample rate to get num_frames
        height: int = 256,
        width: int = 256,
        pre_crop_height: Optional[int] = None,
        pre_crop_width: Optional[int] = None,
        sensor_width_mm: float = 23.76,
        sensor_height_mm: float = 23.76,
        mode: str = 'train',
        steps_per_epoch: int = 10000,
        return_pil: bool = False,
        focal_lengths: Optional[List[str]] = None,
        debug_first_n: Optional[int] = None,
        **kwargs
    ):
        """
        Initialize ReCamMaster dataset.

        Args:
            data_root: Root path to SynCamVideo-Dataset
            num_frames: Number of frames after subsampling (default: 49)
                        Note: Original videos have 81 frames, subsample by 4 -> 21 frames
                              But we set default to 49 to match your training config
            frame_subsample: Frame subsampling rate (default: 4)
            height: Target frame height
            width: Target frame width
            mode: 'train' or 'val'
            steps_per_epoch: Number of random pairs per epoch
            return_pil: Return PIL Images (True) or tensors (False)
            focal_lengths: List of focal length folders to use (e.g., ['f24_aperture5'])
                          If None, uses all available focal lengths
            debug_first_n: Only use first N scenes for debugging
        """
        self.data_root = Path(data_root)
        self.mode = mode
        self.num_frames_original = 81  # Original ReCamMaster videos have 81 frames
        self.frame_subsample = frame_subsample
        self.num_frames = num_frames
        self.height = height
        self.width = width
        self.pre_crop_height = pre_crop_height
        self.pre_crop_width = pre_crop_width
        self.sensor_width_mm = float(sensor_width_mm)
        self.sensor_height_mm = float(sensor_height_mm)
        self.steps_per_epoch = steps_per_epoch
        self.return_pil = return_pil
        self.debug_first_n = debug_first_n

        # Focal length folders to use
        if focal_lengths is None:
            self.focal_lengths = ['f18_aperture10', 'f24_aperture5', 'f35_aperture2.4', 'f50_aperture2.4']
        else:
            self.focal_lengths = focal_lengths

        # Camera indices (1-10)
        self.num_cameras = 10

        # Debug: print first loaded caption once
        self._caption_printed = False

        # Build scene index
        self._build_scene_index()

        print(f"🎬 ReCamMaster Dataset ({self.mode} mode):")
        print(f"   Total scenes: {len(self.scene_index)}")
        print(f"   Focal lengths: {self.focal_lengths}")
        print(f"   Cameras per scene: {self.num_cameras}")
        subsampled = len(list(range(self.num_frames_original))[:: self.frame_subsample])
        print(f"   Original frames: {self.num_frames_original}, Subsampled: {subsampled}")
        if self.pre_crop_height is not None and self.pre_crop_width is not None:
            print(f"   Pre-crop: {self.pre_crop_height}x{self.pre_crop_width} -> resize to {self.height}x{self.width}")
        print(f"   Steps per epoch: {self.steps_per_epoch}")

    def _build_scene_index(self):
        """Build index of all available scenes."""
        self.scene_index = []

        # Check for special "basic" folder structure (used in val set)
        basic_path = self.data_root / self.mode / 'basic'
        if basic_path.exists():
            # Val set has a single "basic" scene with videos and cameras directly
            videos_path = basic_path / 'videos'
            cameras_path = basic_path / 'cameras' / 'camera_extrinsics.json'

            if videos_path.exists() and cameras_path.exists():
                available_cameras = [
                    i + 1 for i in range(self.num_cameras)
                    if (videos_path / f'cam{i+1:02d}.mp4').exists()
                ]

                if len(available_cameras) >= 2:
                    self.scene_index.append({
                        'focal_length': 'basic',  # No focal length for val set
                        'scene_name': 'basic',
                        'scene_path': basic_path,
                        'videos_path': videos_path,
                        'cameras_path': cameras_path,
                        'available_cameras': available_cameras,
                    })
                    print(f"✓ Found val 'basic' scene with {len(available_cameras)} cameras")
        else:
            # Check for flat val structure (e.g., val/10basic_trajectories)
            mode_root = self.data_root / self.mode
            if mode_root.exists():
                flat_scene_dirs = sorted([
                    d for d in os.listdir(mode_root)
                    if os.path.isdir(mode_root / d)
                ])

                for scene_name in flat_scene_dirs:
                    scene_path = mode_root / scene_name
                    videos_path = scene_path / 'videos'
                    cameras_path = scene_path / 'cameras' / 'camera_extrinsics.json'

                    if videos_path.exists() and cameras_path.exists():
                        available_cameras = [
                            i + 1 for i in range(self.num_cameras)
                            if (videos_path / f'cam{i+1:02d}.mp4').exists()
                        ]

                        if len(available_cameras) >= 2:
                            self.scene_index.append({
                                'focal_length': 'basic',
                                'scene_name': scene_name,
                                'scene_path': scene_path,
                                'videos_path': videos_path,
                                'cameras_path': cameras_path,
                                'available_cameras': available_cameras,
                            })

                if len(self.scene_index) > 0:
                    print(f"✓ Found {len(self.scene_index)} val scenes with flat structure")

            # Standard hierarchical structure (train set)
            # Scan all focal length folders only if no flat scenes were found
            if len(self.scene_index) == 0:
                for focal_length in self.focal_lengths:
                    focal_path = self.data_root / self.mode / focal_length

                    if not focal_path.exists():
                        print(f"⚠️  Focal length folder not found: {focal_path}")
                        continue

                    # Get all scene folders
                    scene_folders = sorted([
                        f for f in os.listdir(focal_path)
                        if os.path.isdir(focal_path / f) and f.startswith('scene')
                    ])

                    # Apply debug limit if specified
                    if self.debug_first_n is not None:
                        scene_folders = scene_folders[:self.debug_first_n]

                    for scene_name in scene_folders:
                        scene_path = focal_path / scene_name
                        videos_path = scene_path / 'videos'
                        cameras_path = scene_path / 'cameras' / 'camera_extrinsics.json'

                        # Verify scene has required files
                        if videos_path.exists() and cameras_path.exists():
                            # Count available cameras
                            available_cameras = [
                                i + 1 for i in range(self.num_cameras)
                                if (videos_path / f'cam{i+1:02d}.mp4').exists()
                            ]

                            if len(available_cameras) >= 2:
                                self.scene_index.append({
                                    'focal_length': focal_length,
                                    'scene_name': scene_name,
                                    'scene_path': scene_path,
                                    'videos_path': videos_path,
                                    'cameras_path': cameras_path,
                                    'available_cameras': available_cameras,
                                })

        if len(self.scene_index) == 0:
            raise ValueError(f"No valid scenes found in {self.data_root / self.mode}")

    def _load_video_caption(self, video_path: Path) -> Optional[str]:
        """Load generated caption for a single ReCamMaster video."""
        caption_path = video_path.with_name(f"{video_path.stem}_caption.txt")
        if not caption_path.exists():
            return None
        try:
            content = caption_path.read_text(encoding="utf-8")
        except Exception as e:  # pragma: no cover - best effort, not critical
            print(f"⚠️  Failed to read caption {caption_path}: {e}")
            return None

        text = content.strip()

        if "Prediction:" in text:
            text = text.split("Prediction:", 1)[1].strip()
        elif text.startswith("Prompt:"):
            # Remove the prompt header block if no prediction tag is present
            lines = text.splitlines()
            if lines and lines[0].strip().startswith("Prompt:"):
                lines = lines[1:]
            # Drop prompt lines until the first blank line
            while lines and lines[0].strip() != "":
                lines = lines[1:]
            # Drop blank separator lines
            while lines and lines[0].strip() == "":
                lines = lines[1:]
            text = "\n".join(lines).strip()

        if text.startswith("Prediction:"):
            text = text.split("Prediction:", 1)[1].strip()

        return text or None

    def __len__(self):
        """Return number of samples per epoch."""
        return self.steps_per_epoch

    def __getitem__(self, idx: int) -> Dict:
        """Load a random pair of videos from the same scene.

        Returns:
            Dict containing source/target videos and cameras
        """
        # Randomly select a scene
        scene_info = random.choice(self.scene_index)

        # Randomly select 2 different cameras from this scene
        available_cameras = scene_info['available_cameras']

        if len(available_cameras) < 2:
            raise ValueError(f"Scene {scene_info['scene_name']} has < 2 cameras")

        source_cam_idx, target_cam_idx = random.sample(available_cameras, 2)

        # Load videos
        source_video_path = scene_info['videos_path'] / f'cam{source_cam_idx:02d}.mp4'
        target_video_path = scene_info['videos_path'] / f'cam{target_cam_idx:02d}.mp4'

        source_video = load_video_frames_recammaster(
            str(source_video_path),
            num_frames=self.num_frames_original,
            frame_subsample=self.frame_subsample,
            height=self.height,
            width=self.width,
            pre_crop_height=self.pre_crop_height,
            pre_crop_width=self.pre_crop_width,
            return_pil=self.return_pil
        )

        target_video = load_video_frames_recammaster(
            str(target_video_path),
            num_frames=self.num_frames_original,
            frame_subsample=self.frame_subsample,
            height=self.height,
            width=self.width,
            pre_crop_height=self.pre_crop_height,
            pre_crop_width=self.pre_crop_width,
            return_pil=self.return_pil
        )

        # Load cameras
        source_camera = load_recammaster_cameras(
            str(scene_info['cameras_path']),
            cam_idx=source_cam_idx,
            num_frames=self.num_frames_original,
            frame_subsample=self.frame_subsample
        )

        target_camera = load_recammaster_cameras(
            str(scene_info['cameras_path']),
            cam_idx=target_cam_idx,
            num_frames=self.num_frames_original,
            frame_subsample=self.frame_subsample
        )

        # Add intrinsics (required by Plücker ray conditioning code-path).
        # Use the focal-length folder name to derive fx/fy in pixel units at the
        # *pre-crop* resolution, then scale if we do an extra resize step.
        crop_h = self.pre_crop_height if self.pre_crop_height is not None else self.height
        crop_w = self.pre_crop_width if self.pre_crop_width is not None else self.width
        intrinsics = compute_recammaster_intrinsics(
            scene_info.get("focal_length", ""),
            width=int(crop_w),
            height=int(crop_h),
            sensor_width_mm=self.sensor_width_mm,
            sensor_height_mm=self.sensor_height_mm,
        )
        if int(crop_h) != int(self.height) or int(crop_w) != int(self.width):
            sx = float(self.width) / float(crop_w)
            sy = float(self.height) / float(crop_h)
            intrinsics = intrinsics.copy()
            intrinsics[0, 0] *= sx
            intrinsics[1, 1] *= sy
            intrinsics[0, 2] *= sx
            intrinsics[1, 2] *= sy
        source_camera["intrinsics"] = intrinsics
        target_camera["intrinsics"] = intrinsics

        object_caption = (
            self._load_video_caption(source_video_path)
            or self._load_video_caption(target_video_path)
            or self.DEFAULT_OBJECT_CAPTION
        )

        if not self._caption_printed:
            print(f"📝 First caption: {object_caption}")
            self._caption_printed = True

        return {
            'source_video': source_video,
            'target_video': target_video,
            'source_camera': source_camera,
            'target_camera': target_camera,
            'obj_id': f"{scene_info['focal_length']}/{scene_info['scene_name']}",
            'source_info': {
                'type': 'recammaster',
                'camera_idx': source_cam_idx,
                'obj_id': scene_info['scene_name'],
            },
            'target_info': {
                'type': 'recammaster',
                'camera_idx': target_cam_idx,
                'obj_id': scene_info['scene_name'],
            },
            'object_caption': object_caption,
            'trajectory_pair_index': 0,  # Not applicable for ReCamMaster
        }


# ============================================================================
# Collate Function for ReCamMaster
# ============================================================================

class ReCamMasterCollateFn:
    """
    Collate function for ReCamMaster dataset.
    Compatible with existing PairedVideoCollateFn interface.
    """

    def __init__(self, nvs_default_prompt: str, extra_inputs: str, task: str):
        self.nvs_default_prompt = nvs_default_prompt
        self.extra_inputs = extra_inputs.split(",") if isinstance(extra_inputs, str) else (extra_inputs or [])
        self.task = task

    def __call__(self, batch):
        """Collate function that converts ReCamMaster batch to Wan training format."""
        item = batch[0]

        # Videos are PIL Images (List[PIL.Image])
        source_video = item['source_video']
        target_video = item['target_video']

        # Use caption (generic for ReCamMaster)
        object_caption = item.get('object_caption', '')
        prompt = f"{object_caption}"

        # Build data dict in Wan format
        data = {
            'video': source_video,
            'prompt': prompt,
            'source_camera': item['source_camera'],
            'target_camera': item['target_camera'],
            'trajectory_pair_index': item.get('trajectory_pair_index', 0),
        }

        # Add target video based on task
        if self.extra_inputs and 'nvs_video' in self.extra_inputs:
            data['nvs_video'] = target_video
        elif 'disp_video' in (self.extra_inputs or []) or self.task == "sft:v2v":
            data['disp_video'] = target_video

        return [data]


__all__ = ['ReCamMasterDataset', 'ReCamMasterCollateFn']
