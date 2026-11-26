"""
Self-contained paired video dataset for Novel View Synthesis (NVS) training.

This module provides a complete implementation for loading paired videos from the same 3D scene,
without external dependencies on ReCamMaster codebase.
"""

import json
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import imageio
import numpy as np
import torch
import torchvision.transforms.v2 as v2
from PIL import Image
from torch.utils.data import Dataset
from tqdm import tqdm

from pdb import set_trace as st

try:
    import OpenEXR
    import Imath
    HAS_OPENEXR = True
except ImportError:
    HAS_OPENEXR = False
    print("Warning: OpenEXR not available. Depth/normal loading will be disabled.")


# ============================================================================
# Helper Functions
# ============================================================================

def read_exr_channel(filename, channel='R'):
    """Read specific channel(s) from an EXR file."""
    if not HAS_OPENEXR:
        raise ImportError("OpenEXR is required for reading depth/normal maps")

    exr_file = OpenEXR.InputFile(filename)
    dw = exr_file.header()['dataWindow']
    size = (dw.max.x - dw.min.x + 1, dw.max.y - dw.min.y + 1)
    pt = Imath.PixelType(Imath.PixelType.FLOAT)

    if channel == 'RGB':
        # Load all RGB channels
        r = np.frombuffer(exr_file.channel('R', pt), dtype=np.float32).reshape(size[1], size[0])
        g = np.frombuffer(exr_file.channel('G', pt), dtype=np.float32).reshape(size[1], size[0])
        b = np.frombuffer(exr_file.channel('B', pt), dtype=np.float32).reshape(size[1], size[0])
        arr = np.stack([r, g, b], axis=0)  # Stack into (3, H, W)
    else:
        # Single channel mode
        channel_data = exr_file.channel(channel, pt)
        arr = np.frombuffer(channel_data, dtype=np.float32)
        arr = arr.reshape(size[1], size[0])
    return arr


def frame_process(frame, height, width):
    """Process RGB frame: resize and normalize to [-1, 1]."""
    transform = v2.Compose([
        v2.Resize(size=(height, width), antialias=True),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
    ])
    return transform(frame)


def frame_process_normal(frame, height, width):
    """Process normal map: resize without normalization."""
    transform = v2.Compose([
        v2.Resize(size=(height, width), antialias=True),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
    ])
    return transform(frame)


def frame_process_depth(frame, height, width, depth_min=0.5, depth_max=5.0, depth_mode="fixed_min_max"):
    """Process depth map: resize and normalize to [-1, 1].

    Args:
        frame: Input depth map (PIL Image or tensor)
        height: Target height
        width: Target width
        depth_min: Minimum depth value in dataset (default: 0.5 for Objaverse)
        depth_max: Maximum depth value in dataset (default: 5.0 for Objaverse)
        depth_mode: Normalization mode - "fixed_min_max" uses affine [depth_min, depth_max] -> [-1, 1]
                    (For other modes like "log_depth" or "disparity", use geometry.py functions)

    Returns:
        Normalized depth tensor in [-1, 1] range

    Note:
        This function implements fixed_min_max normalization for compatibility.
        For advanced normalization (log_depth, disparity), use functions from
        diffsynth.utils.geometry (normalize_depth_logspace_global, normalize_depth_disparity_percentile)
    """
    transform = v2.Compose([
        v2.Resize(size=(height, width), interpolation=v2.InterpolationMode.NEAREST),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        # Fixed min-max normalization from [depth_min, depth_max] to [-1, 1]
        # Formula: (depth - depth_min) / (depth_max - depth_min) * 2 - 1
        # This is a simple affine transform used for Objaverse paired video NVS
        v2.Lambda(lambda x: torch.clamp((x - depth_min) / (depth_max - depth_min) * 2.0 - 1.0, -1.0, 1.0))
    ])
    return transform(frame)


def load_caption(camera_dir):
    """Load object caption from view_caption.txt file.

    The caption file format:
        Prompt:
        <prompt text>

        Prediction:
        <actual object description>

    Args:
        camera_dir: Path to view directory (e.g., .../view_3/)

    Returns:
        Object description text (extracted from "Prediction:" section), or None if not found
    """
    caption_path = Path(camera_dir) / "view_caption.txt"

    if not caption_path.exists():
        return None

    try:
        with open(caption_path, 'r', encoding='utf-8') as f:
            content = f.read()

        # Extract text after "Prediction:"
        if "Prediction:" in content:
            # Split by "Prediction:" and take everything after it
            parts = content.split("Prediction:", 1)
            if len(parts) == 2:
                # Strip whitespace and return the object description
                object_description = parts[1].strip()
                return object_description

        return None
    except Exception as e:
        print(f"Warning: Could not load caption from {caption_path}: {e}")
        return None


def load_video_frames(video_path, num_frames=None, height=480, width=832, return_pil=False):
    """Load video frames and preprocess them.

    Args:
        video_path: Path to video file
        num_frames: Number of frames to load (None = all)
        height: Target height
        width: Target width
        return_pil: If True, return list of PIL Images; if False, return tensor

    Returns:
        If return_pil=True: List of PIL Images (T,) in [0, 255] uint8
        If return_pil=False: (C, T, H, W) tensor in [-1, 1] range
    """
    reader = imageio.get_reader(video_path)
    frames = []

    if return_pil:
        # Load as PIL Images directly (for training)
        transform = v2.Compose([
            v2.Resize(size=(height, width), antialias=True),
        ])
        for i, frame in enumerate(reader):
            if num_frames is not None and i >= num_frames:
                break
            frame = Image.fromarray(frame)
            frame = transform(frame)
            frames.append(frame)
        reader.close()
        return frames  # List of PIL Images
    else:
        # Load as tensor (for visualization/testing)
        for i, frame in enumerate(reader):
            if num_frames is not None and i >= num_frames:
                break
            frame = Image.fromarray(frame)
            frame = frame_process(frame, height, width)
            frames.append(frame)
        reader.close()
        frames = torch.stack(frames, dim=1)  # C, T, H, W
        return frames


def load_exr_depth_normal_frames(folder_path, num_frames, height, width,
                                   load_depth=True, load_normal=True):
    """Load EXR depth and/or normal maps for a sequence of frames.

    Args:
        folder_path: Path to folder containing EXR files (str or Path)
        num_frames: Number of frames to load
        height: Target height
        width: Target width
        load_depth: Whether to load depth maps
        load_normal: Whether to load normal maps

    Returns:
        Dictionary with:
            - "depth": (3, T, H, W) float32 if load_depth
            - "normal": (3, T, H, W) float32 if load_normal
    """
    if not HAS_OPENEXR and (load_depth or load_normal):
        raise ImportError("OpenEXR is required for loading depth/normal maps")

    # Convert to string for path checks
    folder_path_str = str(folder_path)

    depth_list = [] if load_depth else None
    normal_list = [] if load_normal else None

    for i in range(num_frames):
        if load_depth:
            # Handle static vs dynamic naming conventions
            if 'rendered_output_change_radius_and_elevation/' in folder_path_str or \
               'rendered_output_change_radius_and_elevation_traj/' in folder_path_str:
                depth_path = os.path.join(folder_path, f"frame{i}_depth0000.exr")
            else:
                depth_path = os.path.join(folder_path, f"frame{i}_depth{i:04d}.exr")

            depth = read_exr_channel(depth_path, channel='R')
            assert depth is not None, f"Depth file not found: {depth_path}"
            if len(depth.shape) == 3:
                depth = depth[..., 0]

            depth_img = Image.fromarray(depth)
            depth_tensor = frame_process_depth(depth_img, height, width)  # (1, H, W)
            if depth_tensor.ndim == 2:
                depth_tensor = depth_tensor.unsqueeze(0)
            # Repeat to 3 channels
            depth_tensor = depth_tensor.repeat(3, 1, 1)  # (3, H, W)
            depth_list.append(depth_tensor.float())

        if load_normal:
            # Handle static vs dynamic naming conventions
            if 'rendered_output_change_radius_and_elevation/' in folder_path_str or \
               'rendered_output_change_radius_and_elevation_traj/' in folder_path_str:
                normal_path = os.path.join(folder_path, f"frame{i}_normal0000.exr")
            else:
                normal_path = os.path.join(folder_path, f"frame{i}_normal{i:04d}.exr")

            normal = read_exr_channel(normal_path, channel='RGB')
            if normal is None:
                raise FileNotFoundError(f"Normal file not found: {normal_path}")
            # normal is already in (3, H, W) format
            normal_tensor = torch.from_numpy(normal).float()
            normal_tensor = frame_process_normal(normal_tensor, height, width)
            normal_list.append(normal_tensor)

    results = {}
    if load_depth:
        depth_tensor = torch.stack(depth_list, dim=1)   # (3, T, H, W)
        results["depth"] = depth_tensor
    if load_normal:
        normal_tensor = torch.stack(normal_list, dim=1)  # (3, T, H, W)
        results["normal"] = normal_tensor

    return results


def camera_data_to_ray_map(camera_data, height, width):
    """Convert camera metadata to Plücker ray map (simplified version).

    Args:
        camera_data: Camera metadata dict from JSON
        height: Target height
        width: Target width

    Returns:
        (H, W, 6) ray map with [origin_x, origin_y, origin_z, dir_x, dir_y, dir_z]
    """
    c2w = np.array(camera_data['matrix_world'], dtype=np.float32)  # (4, 4)
    x_fov = camera_data['x_fov']
    y_fov = camera_data['y_fov']

    # Generate intrinsics from FOV
    focal_x = width / (2 * np.tan(x_fov / 2))
    focal_y = height / (2 * np.tan(y_fov / 2))

    # Create pixel grid
    i, j = np.meshgrid(np.arange(width), np.arange(height), indexing='xy')

    # Camera ray directions (in camera space)
    dirs_cam = np.stack([
        (i - width / 2) / focal_x,
        -(j - height / 2) / focal_y,  # Negative for OpenGL convention
        -np.ones_like(i)
    ], axis=-1)  # (H, W, 3)

    # Normalize directions
    dirs_cam = dirs_cam / np.linalg.norm(dirs_cam, axis=-1, keepdims=True)

    # Transform to world space
    dirs_world = dirs_cam @ c2w[:3, :3].T  # (H, W, 3)

    # Camera origin in world space
    origin = c2w[:3, 3]  # (3,)
    origins_world = np.broadcast_to(origin, (height, width, 3))  # (H, W, 3)

    # Concatenate [origin, direction]
    ray_map = np.concatenate([origins_world, dirs_world], axis=-1)  # (H, W, 6)

    return ray_map.astype(np.float32)


# ============================================================================
# Base Dataset Class
# ============================================================================

class BaseVideoDataset(Dataset):
    """
    Base dataset for loading multi-view videos from 3D scenes.

    This is a simplified version that includes only the functionality needed
    for paired video NVS training.
    """

    def __init__(
        self,
        data_root: str,
        num_frames: int = 33,
        height: int = 128,
        width: int = 128,
        num_views: int = 6,
        mode: str = 'train',
        load_depth: bool = False,
        load_normal: bool = False,
        load_depth_normal: bool = False,
        train_list: Optional[str] = None,
        debug_first_n: Optional[int] = None,
        use_cache: bool = True,
        **kwargs
    ):
        """
        Initialize base video dataset.

        Args:
            data_root: Root directory containing rendered video data
            num_frames: Number of frames per video
            height/width: Video frame dimensions
            num_views: Number of source views (default 6 orthogonal views)
            mode: 'train' or 'test'
            load_depth: Load depth maps
            load_normal: Load normal maps
            load_depth_normal: Load both depth and normal
            train_list: Path to text file with object IDs (one per line)
            debug_first_n: Only load first N objects for quick testing (None = all)
            use_cache: Load/save target_view_cache from/to disk (speeds up initialization)
        """
        self.data_root = Path(data_root)
        self.mode = mode
        self.num_frames = num_frames
        self.height = height
        self.width = width
        self.num_views = num_views
        self.load_depth = load_depth or load_depth_normal
        self.load_normal = load_normal or load_depth_normal
        self.load_depth_normal = load_depth_normal or (load_depth and load_normal)
        self.debug_first_n = debug_first_n
        self.use_cache = use_cache

        # Default train list
        if train_list is None:
            train_list = "data/nvs/tgt_available_list.txt"
        self.train_list = train_list

        # Source and target folder names
        self.train_folder = 'rendered_output'
        self.views_to_choose_from = list(range(self.num_views))

        # Initialize target folder configurations
        self._initialize_tgt_folders()

        # Initialize object directories
        self._initialize_object_dirs()

        # Cache target views
        self.target_view_cache = self._cache_target_views()

        # Coordinate system conversion
        self.blender_to_opencv = np.array([
            [1,  0,  0, 0],
            [0, -1,  0, 0],
            [0,  0, -1, 0],
            [0,  0,  0, 1]
        ], dtype=np.float32)

    def _initialize_tgt_folders(self):
        """Initialize target folder configurations."""
        # Target folders with motion (dynamic objects)
        self.target_motion_folders = {
            'rendered_output_change_radius_and_azim_dynamic': '',
            'rendered_output_change_radius_and_elevation_dynamic': '',
            #
            'rendered_output_target_randtraj': '_randtraj', # ! good quality. the _81 is  incomplete - no need to use.
            'rendered_output_fixed_elevation': '', # not bad.
            'rendered_output_random_fixed_randomradius': '_randfixed', # good
            # ! static!!!
            # 'rendered_output_spherical_trajectory': '',
            # 'rendered_output_random_fixed_randomradius_randtimestep': '_randfixed',
        }

        # Target folders without motion (static objects)
        # self.target_static_folders = {
        #     'rendered_output_change_radius_and_elevation': '',
        #     'rendered_output_change_radius_and_elevation_traj': '',
        # }

        # Target folders for evaluation
        # self.target_eval_folders = {
        #     'rendered_output_fixed_elevation_frame0': '',
        # }

    def _initialize_object_dirs(self):
        """Initialize object directories from train list."""
        with open(self.train_list, 'r') as f:
            all_object_dirs = [line.strip() for line in f.readlines()]

        # Store all object dirs for cache building (needed for use_cache=True)
        self.all_object_dirs_full = all_object_dirs

        # Split: use last 1 for eval, rest for training
        num_eval_instances = 1
        if self.mode == 'train':
            self.object_dirs = all_object_dirs[:-num_eval_instances]
        elif self.mode == 'test':
            self.object_dirs = all_object_dirs[-num_eval_instances:]  #
        else:
            raise ValueError(f"Invalid mode: {self.mode}. Must be 'train' or 'test'")

        # Apply debug_first_n limit if specified
        if self.debug_first_n is not None:
            original_count = len(self.object_dirs)
            self.object_dirs = self.object_dirs[:self.debug_first_n]
            print(f"🐛 DEBUG MODE: Using only first {len(self.object_dirs)}/{original_count} objects")

        print(f"🔢 BaseVideoDataset ({self.mode} mode):")
        print(f"   Total instances: {len(all_object_dirs)}")
        print(f"   Instances for {self.mode}: {len(self.object_dirs)}")

    def _cache_target_views(self):
        """Build target view directories for each object.

        If video_index cache exists, skip scanning (it will be loaded from cache).
        Otherwise, scan folders to build target_view_cache.
        """
        # Check if video_index cache exists - if so, skip expensive folder scanning
        if self.use_cache:
            cache_dir = Path(self.train_list).parent / 'target_view_cache'
            video_index_cache_path = cache_dir / "PairedVideoNVS_video_index.json"
            if video_index_cache_path.exists():
                # Video index cache exists, so we'll load everything from there
                # Just return empty dict - it won't be used since video_index will be loaded
                print(f"⚡ Skipping target folder scan (will load from video_index cache)")
                return {}

        target_cache = {}

        def load_tgt_videos(target_folders: Dict[str, str], obj_type: str):
            for obj_id in tqdm(self.object_dirs, desc=f"Scanning {obj_type} target folders", leave=False):
                target_videos = []

                for tgt_fld_key, tgt_postfix in target_folders.items():
                    target_folder_path = self.data_root / tgt_fld_key / f'{obj_id}{tgt_postfix}'

                    if not target_folder_path.exists():
                        continue

                    # Get all view folders
                    target_folders_in_path = [
                        path for path in os.listdir(target_folder_path)
                        if os.path.isdir(os.path.join(target_folder_path, path))
                    ]

                    for view_folder in target_folders_in_path:
                        target_videos.append({
                            'folder_type': tgt_fld_key,
                            'postfix': tgt_postfix,
                            'view_folder': view_folder,
                            'obj_type': obj_type
                        })

                # Initialize cache
                if obj_id not in target_cache:
                    target_cache[obj_id] = {'train': [], 'test': []}

                # Add to cache
                if self.mode == 'train':
                    target_cache[obj_id]['train'].extend(target_videos)
                else:
                    target_cache[obj_id]['test'].extend(target_videos)

        # Load target views
        load_tgt_videos(self.target_motion_folders, 'dynamic')

        return target_cache

    def load_camera_metadata(self, view_dir: Path, num_frames: int = None) -> Dict:
        """Load camera metadata from view.json or per-frame frame{i}.json files.

        Args:
            view_dir: Path to view directory
            num_frames: Number of frames (required for per-frame loading)

        Returns:
            Dict with camera metadata. For per-frame cameras, c2w_matrix will be (T, 4, 4)
        """
        view_dir = Path(view_dir)
        camera_file = view_dir / "view.json"

        # Try single view.json first (static camera)
        if camera_file.exists():
            if num_frames is None:
                num_frames = self.num_frames

            with open(camera_file, 'r') as f:
                camera_data = json.load(f)

            # Generate ray map
            ray_map = camera_data_to_ray_map(camera_data, self.height, self.width)

            # Extract camera parameters
            c2w_matrix = np.array(camera_data['matrix_world'])  # (4, 4)
            fov = np.array([camera_data['x_fov'], camera_data['y_fov']])  # (2,)

            # Repeat static camera for all frames to make it (T, 4, 4) - unified format
            c2w_matrices = np.tile(c2w_matrix[None, :, :], (num_frames, 1, 1))  # (T, 4, 4)
            fovs = np.tile(fov[None, :], (num_frames, 1))  # (T, 2)

            return {
                'ray_map': ray_map,  # (H, W, 6)
                'c2w_matrix': c2w_matrices,  # (T, 4, 4) - Blender format, unified with per-frame
                'matrix_world_flat': c2w_matrices[:, :3, :].reshape(num_frames, -1),  # (T, 12)
                'fov': fovs,  # (T, 2)
                'x_fov': fovs[:, 0],  # (T,)
                'y_fov': fovs[:, 1],  # (T,)
                'is_per_frame': False,  # Still mark as static for reference
            }

        # Try per-frame JSON files (dynamic camera)
        if num_frames is None:
            num_frames = self.num_frames

        c2w_matrices = []
        fovs = []

        for i in range(num_frames):
            frame_file = view_dir / f"frame{i}.json"
            if not frame_file.exists():
                raise FileNotFoundError(
                    f"Camera metadata not found: neither {camera_file} nor {frame_file} exists"
                )

            with open(frame_file, 'r') as f:
                camera_data = json.load(f)

            c2w_matrix = np.array(camera_data['matrix_world'])  # (4, 4)
            fov = np.array([camera_data['x_fov'], camera_data['y_fov']])  # (2,)

            c2w_matrices.append(c2w_matrix)
            fovs.append(fov)

        # Stack into arrays
        c2w_matrices = np.stack(c2w_matrices, axis=0)  # (T, 4, 4)
        fovs = np.stack(fovs, axis=0)  # (T, 2)

        # Use first frame's camera for ray map (representative)
        ray_map = camera_data_to_ray_map(
            {'matrix_world': c2w_matrices[0].tolist(),
             'x_fov': fovs[0, 0],
             'y_fov': fovs[0, 1]},
            self.height,
            self.width
        )

        return {
            'ray_map': ray_map,  # (H, W, 6) - from first frame
            'c2w_matrix': c2w_matrices,  # (T, 4, 4) - Blender format, all frames
            'matrix_world_flat': c2w_matrices[:, :3, :].reshape(num_frames, -1),  # (T, 12)
            'fov': fovs,  # (T, 2)
            'x_fov': fovs[:, 0],  # (T,)
            'y_fov': fovs[:, 1],  # (T,)
            'is_per_frame': True,
        }


# ============================================================================
# Paired Video Dataset
# ============================================================================

class PairedVideoDataset:
    """
    Wrapper around BaseVideoDataset for paired video training.

    Given a 3D scene, this dataset:
    1. Collects all available videos (source views + target trajectories)
    2. Randomly samples two different videos from the same scene
    3. Returns them as source and target with camera poses
    """

    def __init__(
        self,
        base_dataset: BaseVideoDataset,
        steps_per_epoch: int = 10000,
        return_pil: bool = False,
        load_source_depth: bool = False,
        load_target_depth: bool = False,
    ):
        """
        Initialize paired video dataset wrapper.

        Args:
            base_dataset: BaseVideoDataset instance
            steps_per_epoch: Number of random pairs to generate per epoch
            return_pil: If True, return videos as PIL frames (for training);
                       if False, return as tensors (for visualization)
            load_source_depth: Load depth/normal for source video
            load_target_depth: Load depth/normal for target video
        """
        self.base_dataset = base_dataset
        self.steps_per_epoch = steps_per_epoch
        self.return_pil = return_pil
        self.load_source_depth = load_source_depth
        self.load_target_depth = load_target_depth

        # Access base dataset properties
        self.data_root = base_dataset.data_root
        self.num_frames = base_dataset.num_frames
        self.height = base_dataset.height
        self.width = base_dataset.width
        self.load_depth = base_dataset.load_depth
        self.load_depth_normal = base_dataset.load_depth_normal
        self.load_normal = base_dataset.load_normal
        self.train_folder = base_dataset.train_folder

        # Coordinate system conversion
        self.blender_to_opencv = base_dataset.blender_to_opencv

        # Build or load cached video index
        self._build_or_load_video_index()

    def _build_or_load_video_index(self):
        """Build or load cached video index of all available videos per scene."""
        use_cache = self.base_dataset.use_cache

        # Determine cache path (allow override via environment variable)
        cache_dir_override = os.environ.get('PAIRED_VIDEO_CACHE_DIR', None)
        if cache_dir_override:
            cache_dir = Path(cache_dir_override)
            print(f"🔧 Using custom cache directory from PAIRED_VIDEO_CACHE_DIR: {cache_dir}")
        else:
            cache_dir = Path(self.base_dataset.train_list).parent / 'target_view_cache'
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_filename = "PairedVideoNVS_video_index.json"
        cache_path = cache_dir / cache_filename

        # Try to load from cache if enabled
        if use_cache and cache_path.exists():
            print(f"📦 Loading video_index cache from {cache_path}")
            with open(cache_path, 'r') as f:
                full_video_index = json.load(f)

            # Filter to only objects in base_dataset.object_dirs and convert paths to absolute
            self.video_index = {}
            for obj_id in self.base_dataset.object_dirs:
                if obj_id in full_video_index:
                    videos = full_video_index[obj_id]
                    # Convert relative paths to absolute
                    for video_info in videos:
                        video_info['video_path'] = str(self.data_root / video_info['video_path'])
                        video_info['camera_dir'] = str(self.data_root / video_info['camera_dir'])

                    if len(videos) >= 2:
                        self.video_index[obj_id] = videos
                    else:
                        print(f"⚠️  Skipping {obj_id}: only {len(videos)} cached video(s)")

            total_videos = sum(len(v) for v in self.video_index.values())
            print(f"📦 Loaded video index: {len(self.video_index)} scenes, {total_videos} total videos")
            return

        # Build from scratch
        print(f"💾 Building video index from scratch...")
        if use_cache:
            print(f"   Will save to {cache_path} after building")
            # Build for ALL objects for caching
            objects_to_index = self.base_dataset.all_object_dirs_full
        else:
            # Only build for current objects
            objects_to_index = self.base_dataset.object_dirs

        # BUGFIX: If target_view_cache is empty (because cache existed), rebuild it for cache building
        # This happens when video_index cache doesn't exist but we're trying to build it
        if len(self.base_dataset.target_view_cache) == 0:
            print(f"🔨 Rebuilding target_view_cache for cache generation...")
            self.base_dataset.target_view_cache = self._rebuild_target_view_cache_for_objects(objects_to_index)

        full_video_index = self._build_video_index_for_objects(objects_to_index)

        # Save cache if enabled
        if use_cache:
            print(f"💾 Saving video index cache with {len(full_video_index)} objects to {cache_path}")
            with open(cache_path, 'w') as f:
                json.dump(full_video_index, f, indent=2)

        # Filter to current object_dirs and convert relative paths to absolute
        self.video_index = {}
        for obj_id in self.base_dataset.object_dirs:
            if obj_id in full_video_index:
                videos = full_video_index[obj_id]
                # Convert relative paths to absolute
                for video_info in videos:
                    video_info['video_path'] = str(self.data_root / video_info['video_path'])
                    video_info['camera_dir'] = str(self.data_root / video_info['camera_dir'])

                if len(videos) >= 2:
                    self.video_index[obj_id] = videos
                else:
                    print(f"⚠️  Skipping {obj_id}: only {len(videos)} video(s)")

        total_videos = sum(len(v) for v in self.video_index.values())
        print(f"✓ Video index built: {len(self.video_index)} scenes, {total_videos} total videos")

    def _build_video_index_for_objects(self, object_list):
        """Build video index for a specific list of objects.

        Args:
            object_list: List of object IDs to index

        Returns:
            Dict mapping obj_id to list of video info dicts
        """
        video_index = {}

        print(f"🔍 Indexing videos for {len(object_list)} objects...")
        print(f"   Data root: {self.data_root}")

        for obj_id in tqdm(object_list, desc="Building video index"):
            videos = []

            # 1. Add source views (orthogonal views)
            source_folder = self.data_root / self.train_folder / obj_id
            if source_folder.exists():
                for view_idx in self.base_dataset.views_to_choose_from:
                    view_dir = source_folder / f'view_{view_idx}'
                    video_path = view_dir / "view.mp4"
                    if video_path.exists():
                        # Store relative paths (without data_root)
                        rel_video_path = Path(self.train_folder) / obj_id / f'view_{view_idx}' / "view.mp4"
                        rel_camera_dir = Path(self.train_folder) / obj_id / f'view_{view_idx}'

                        videos.append({
                            'type': 'source',
                            'view_idx': int(view_idx),
                            'video_path': str(rel_video_path),
                            'camera_dir': str(rel_camera_dir),
                            'obj_id': obj_id,
                        })

            # 2. Add target views (novel trajectories)
            if obj_id in self.base_dataset.target_view_cache:
                mode = self.base_dataset.mode
                if mode in self.base_dataset.target_view_cache[obj_id]:
                    available_targets = self.base_dataset.target_view_cache[obj_id][mode]

                    for target_info in available_targets:
                        folder_type = target_info['folder_type']
                        postfix = target_info['postfix']
                        view_folder_name = target_info['view_folder']

                        # Construct target view directory
                        view_dir = self.data_root / folder_type / f'{obj_id}{postfix}' / view_folder_name

                        # Determine video filename
                        if 'random_fixed_view' in view_folder_name:
                            video_filename = "random_fixed_view.mp4"
                        else:
                            video_filename = f"{view_folder_name}.mp4"

                        video_path = view_dir / video_filename

                        if video_path.exists():
                            # Store relative paths (without data_root)
                            rel_camera_dir = Path(folder_type) / f'{obj_id}{postfix}' / view_folder_name
                            rel_video_path = rel_camera_dir / video_filename

                            videos.append({
                                'type': 'target',
                                'target_info': target_info,
                                'video_path': str(rel_video_path),
                                'camera_dir': str(rel_camera_dir),
                                'obj_id': obj_id,
                            })

            # Store all videos (even if < 2) for caching, filtering happens later
            if len(videos) > 0:
                video_index[obj_id] = videos

        return video_index

    def _rebuild_target_view_cache_for_objects(self, object_list):
        """Rebuild target_view_cache for cache generation.

        This is needed when the video_index cache doesn't exist but target_view_cache was
        skipped because _cache_target_views() returned {} (thinking cache would be loaded).

        Args:
            object_list: List of object IDs to scan

        Returns:
            Dict mapping obj_id to {'train': [...], 'test': [...]} target view info
        """
        target_cache = {}

        def load_tgt_videos(target_folders: Dict[str, str], obj_type: str):
            for obj_id in tqdm(object_list, desc=f"Scanning {obj_type} target folders", leave=False):
                target_videos = []

                for tgt_fld_key, tgt_postfix in target_folders.items():
                    target_folder_path = self.data_root / tgt_fld_key / f'{obj_id}{tgt_postfix}'

                    if not target_folder_path.exists():
                        continue

                    # Get all view folders
                    target_folders_in_path = [
                        path for path in os.listdir(target_folder_path)
                        if os.path.isdir(os.path.join(target_folder_path, path))
                    ]

                    for view_folder in target_folders_in_path:
                        target_videos.append({
                            'folder_type': tgt_fld_key,
                            'postfix': tgt_postfix,
                            'view_folder': view_folder,
                            'obj_type': obj_type
                        })

                # Initialize cache
                if obj_id not in target_cache:
                    target_cache[obj_id] = {'train': [], 'test': []}

                # Add to both train and test since we're building for all objects
                target_cache[obj_id]['train'].extend(target_videos)
                target_cache[obj_id]['test'].extend(target_videos)

        # Load target views (same as BaseVideoDataset._cache_target_views)
        load_tgt_videos(self.base_dataset.target_motion_folders, 'dynamic')

        return target_cache

    def __len__(self):
        """Return number of samples per epoch."""
        return self.steps_per_epoch

    def __getitem__(self, idx: int) -> Dict:
        """Load a pair of videos from the same scene.

        Returns:
            Dict containing source/target videos and cameras
        """
        # Randomly select a scene
        obj_id = random.choice(list(self.video_index.keys()))
        available_videos = self.video_index[obj_id]

        if len(available_videos) < 2:
            raise ValueError(f"Scene {obj_id} has < 2 videos")

        target_idx = -1

        # Select source and target videos: Randomly select ANY 2 different videos
        # This enables training with diverse source/target combinations (random → random)
        # which makes the model more robust to different viewpoints as source
        # ! h100 trained setting
        # source_info, target_info = random.sample(available_videos, 2)

        # ! easier setting
        # source_info = available_videos[0]
        # target_candidates = available_videos[3]
        # target_candidates = available_videos[6:]
        # target_idx = random.randint(0, len(target_candidates) - 1)
        # target_info = target_candidates[target_idx]

        # ! somewhat harder
        # src_idx = random.randint(0, 6)
        # source_info = available_videos[src_idx]

        # Randomly choose target from first 6 views, and track the index for debug purposes
        # ! fully random

        source_info, target_info = random.sample(available_videos[:], 2) # ! to make things easy
        # source_info, target_info = random.sample(available_videos[:6], 2) # ! to make things easy

        # target_info = available_videos[1]

        # Load videos (as PIL or tensor based on mode)
        source_video = load_video_frames(
            source_info['video_path'],
            self.num_frames,
            self.height,
            self.width,
            return_pil=self.return_pil
        )
        target_video = load_video_frames(
            target_info['video_path'],
            self.num_frames,
            self.height,
            self.width,
            return_pil=self.return_pil
        )

        # Load cameras
        source_camera = self._load_camera(source_info)
        target_camera = self._load_camera(target_info)

        # Load object caption from view_3 in train_folder (rendered_output)
        # Caption file only exists in: {data_root}/rendered_output/{obj_id}/view_3/view_caption.txt
        # This describes the object/scene and will be combined with task instruction
        view_3_caption_dir = self.data_root / self.train_folder / obj_id / 'view_3'
        object_caption = load_caption(view_3_caption_dir)

        # Build result
        result = {
            'source_video': source_video,
            'target_video': target_video,
            'source_camera': source_camera,
            'target_camera': target_camera,
            'obj_id': obj_id,
            'source_info': source_info,
            'target_info': target_info,
            'object_caption': object_caption,  # Object description from view_caption.txt
            'trajectory_pair_index': target_idx,  # Index of target view (0-5) for debug one-hot embeddings
        }
        # st()

        # Load source depth/normal if requested
        if self.load_source_depth:
            try:
                source_depth = load_exr_depth_normal_frames(
                    source_info['camera_dir'],
                    self.num_frames,
                    self.height,
                    self.width,
                    load_depth=self.load_depth,
                    load_normal=self.load_normal,
                )
                result['source_depth'] = source_depth
            except Exception as e:
                print(f"Warning: Could not load source depth/normal: {e}")

        # Load target depth/normal if requested
        if self.load_target_depth:
            try:
                target_depth_dict = load_exr_depth_normal_frames(
                    target_info['camera_dir'],
                    self.num_frames,
                    self.height,
                    self.width,
                    load_depth=self.load_depth,
                    load_normal=self.load_normal,
                )

                # For multi-modality training, expose depth_normalized directly
                # This avoids nested dict extraction in collation
                if 'depth' in target_depth_dict:
                    depth_tensor = target_depth_dict['depth']  # (3, T, H, W) in [-1, 1]
                    # All 3 channels are identical for depth, extract first channel
                    result['depth_normalized'] = depth_tensor[0:1]  # (1, T, H, W)

                # Also keep original dict for compatibility if needed
                if self.load_normal and 'normal' in target_depth_dict:
                    result['target_normal'] = target_depth_dict['normal']  # (3, T, H, W)

            except Exception as e:
                print(f"Warning: Could not load target depth/normal: {e}")

        return result

    def _load_camera(self, video_info: Dict) -> Dict:
        """Load camera metadata and convert to OpenCV format."""
        camera_dir = video_info['camera_dir']

        # Load camera metadata (handles both static and per-frame cameras)
        camera_metadata = self.base_dataset.load_camera_metadata(camera_dir, self.num_frames)

        # Convert to OpenCV format
        c2w_blender = camera_metadata['c2w_matrix']  # Always (T, 4, 4) now - unified format
        is_per_frame = camera_metadata.get('is_per_frame', False)

        # Convert Blender to OpenCV coordinate system (batch operation)
        blender_to_opencv_inv = np.linalg.inv(self.blender_to_opencv)
        c2w_opencv = np.matmul(c2w_blender, blender_to_opencv_inv[None, :, :])  # (T, 4, 4)

        camera_metadata['c2w_opencv'] = c2w_opencv

        # Compute intrinsics from FOV
        # FOVs are now always (T,) arrays, use first frame (they're the same for static cameras)
        x_fov = camera_metadata['x_fov']
        y_fov = camera_metadata['y_fov']

        focal_x = self.width / (2 * np.tan(x_fov[0] / 2))
        focal_y = self.height / (2 * np.tan(y_fov[0] / 2))

        cx = self.width / 2
        cy = self.height / 2

        intrinsics = np.array([
            [focal_x, 0, cx],
            [0, focal_y, cy],
            [0, 0, 1]
        ], dtype=np.float32)

        camera_metadata['intrinsics'] = intrinsics

        return camera_metadata


# ============================================================================
# Picklable Collate Function (for spawn multiprocessing with DeepSpeed)
# ============================================================================

class PairedVideoCollateFn:
    """
    Picklable collate function for paired video data.

    This is a class-based collate function that can be pickled for use with
    multiprocessing_context="spawn" (required by DeepSpeed).
    """

    def __init__(self, nvs_default_prompt: str, extra_inputs: str, task: str):
        self.nvs_default_prompt = nvs_default_prompt
        self.extra_inputs = extra_inputs.split(",") if isinstance(extra_inputs, str) else (extra_inputs or [])
        self.task = task

    def __call__(self, batch):
        """Collate function that converts paired video batch to Wan training format."""
        # batch is a list with one element (batch_size=1)
        item = batch[0]

        # Videos are already PIL Images (List[PIL.Image])
        source_video = item['source_video']
        target_video = item['target_video']

        # Combine object caption with task instruction
        # Format: "{object_description} {task_instruction}"
        # Example: "A red chair on a white platform. Output a video of the 3D scene from a novel viewpoint."
        # st()
        object_caption = item.get('object_caption', None)
        assert object_caption is not None, "Object caption is required"
        # if object_caption is not None and len(object_caption) > 0:
            # Combine object description with task instruction
        # prompt = f"{object_caption} {self.nvs_default_prompt}"
        prompt = f"{object_caption}" # recammaster does not have task instruction

        # else:
        #     # Fall back to task instruction only
        #     prompt = self.nvs_default_prompt

        # Build data dict in Wan format
        data = {
            'video': source_video,  # Source RGB video as condition
            'prompt': prompt,
            'source_camera': item['source_camera'],
            'target_camera': item['target_camera'],
            'trajectory_pair_index': item.get('trajectory_pair_index', 0),  # For debug one-hot embeddings
        }

        # Add target video based on what's being predicted
        # For NVS training: use 'nvs_video' in extra_inputs to enable camera-controlled NVS
        if self.extra_inputs and 'nvs_video' in self.extra_inputs:
            # NVS mode: predict target RGB video with camera control
            data['nvs_video'] = target_video
        elif 'disp_video' in (self.extra_inputs or []) or self.task == "sft:v2v":
            # Legacy V2V mode: predict target video
            data['disp_video'] = target_video

        # Add depth/normal if loaded
        # Dataset now returns depth_normalized directly (no nested dict extraction needed)
        if 'source_depth' in item:
            data['source_depth'] = item['source_depth']

        if 'depth_normalized' in item:
            # depth_normalized is already (1, T, H, W) in [-1, 1] from dataset
            # Ready for WanVideoUnit_3DModalityVideo to encode
            data['depth_normalized'] = item['depth_normalized']

        if 'target_normal' in item:
            data['target_normal'] = item['target_normal']

        return [data]  # Return as list for compatibility with training framework


__all__ = ['BaseVideoDataset', 'PairedVideoDataset', 'PairedVideoCollateFn']
