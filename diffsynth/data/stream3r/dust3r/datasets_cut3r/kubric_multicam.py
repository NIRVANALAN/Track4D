"""
Kubric Multi-Camera dataset for multi-view video with dynamic objects.
Based on KubricWithTracks but loads data from raw multi-camera renders.

Data structure:
ROOT/
    00001/
        camera_0/
            rgba_00000.png ... rgba_00048.png
            depth_00000.tiff ... depth_00048.tiff
            metadata.json
        camera_1/
        camera_2/
        camera_3/
    00002/
        ...
"""
import os
import os.path as osp
import json
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation
import imageio

# Use BaseStereoViewDataset like KubricWithTracks for consistency
from diffsynth.data.stream3r.dust3r.datasets_cut3r.base.base_stereo_view_dataset import BaseStereoViewDataset
from diffsynth.data.stream3r.dust3r.utils.image import imread_cv2


class KubricMultiCamera(BaseStereoViewDataset):
    """
    Kubric Multi-Camera dataset with dynamic objects and multiple camera trajectories.

    Based on KubricWithTracks but loads from raw multi-camera Kubric renders.

    Supports:
    - 4 camera trajectories per scene
    - 49 frames per trajectory
    - Direct loading from raw Kubric outputs (rgba PNG, depth TIFF, metadata.json)
    """

    def __init__(
        self,
        ROOT,
        camera_id=0,
        num_cameras=4,
        max_interval=1,
        query_frame=0,
        prefer_object_coordinates=True,
        *args,
        **kwargs,
    ):
        """
        Args:
            ROOT: Root directory containing scene folders
            camera_id: Which camera trajectory to use (0-3)
            num_cameras: Total number of cameras per scene
            *args, **kwargs: Arguments passed to BaseStereoViewDataset
        """
        super().__init__(*args, **kwargs)
        self.ROOT = ROOT
        self.camera_id = camera_id
        self.num_cameras = num_cameras
        self.video = True
        self.is_metric = True
        self.max_interval = int(max_interval)
        self.query_frame = int(query_frame)
        self.prefer_object_coordinates = bool(prefer_object_coordinates)

        # Note: unlike KubricWithTracks, we don't require split since data is directly in ROOT
        # The split parameter is ignored for this dataset

        # Blender to OpenCV coordinate conversion (same as KubricWithTracks)
        self.M_Blender2Opencv = np.array(
            [[1,  0,  0,  0],
             [0, -1,  0,  0],
             [0,  0, -1,  0],
             [0,  0,  0,  1]]
        )

        self._load_data()

    def set_camera_id(self, camera_id):
        """Change the camera trajectory to use."""
        assert 0 <= camera_id < self.num_cameras, f"camera_id must be in [0, {self.num_cameras})"
        self.camera_id = camera_id
        # Reload data for new camera
        self._load_data()

    def set_query_frame(self, query_frame):
        """Change the query frame index (within the loaded view list)."""
        self.query_frame = int(query_frame)

    def _load_data(self):
        """Load dataset metadata by scanning scene directories."""
        data_dir = self.ROOT

        # Find all scene directories (numeric folder names)
        scene_dirs = sorted([
            d for d in os.listdir(data_dir)
            if osp.isdir(osp.join(data_dir, d)) and d.isdigit()
        ])

        if not scene_dirs:
            raise FileNotFoundError(f"No scene directories found in {data_dir}")

        # Filter scenes that have the selected camera
        valid_scenes = []
        for scene_key in scene_dirs:
            camera_dir = osp.join(data_dir, scene_key, f"camera_{self.camera_id}")
            metadata_path = osp.join(camera_dir, "metadata.json")
            if osp.isdir(camera_dir) and osp.exists(metadata_path):
                valid_scenes.append(scene_key)

        if not valid_scenes:
            raise FileNotFoundError(f"No valid scenes with camera_{self.camera_id} found in {data_dir}")

        self.sceneids = valid_scenes

        # Load metadata from first scene to get frame count
        first_camera_dir = osp.join(data_dir, valid_scenes[0], f"camera_{self.camera_id}")
        with open(osp.join(first_camera_dir, "metadata.json"), 'r') as f:
            first_metadata = json.load(f)

        self._n_frames = len(first_metadata['camera']['positions'])

        print(f"[KubricMultiCamera] Loaded {len(self.sceneids)} scenes with {self._n_frames} frames each, camera {self.camera_id}")

    @staticmethod
    def _segmentation_rgb_to_key(seg_rgb: np.ndarray) -> np.ndarray:
        """
        Convert an RGB segmentation image into a single integer key per pixel.

        Kubric renders often encode instance IDs via unique RGB colors.
        We avoid making assumptions about the palette by hashing RGB -> uint32.
        """
        if seg_rgb.ndim != 3 or seg_rgb.shape[2] < 3:
            raise ValueError(f"Expected HxWx3 segmentation RGB image, got {seg_rgb.shape}")
        seg = seg_rgb[..., :3].astype(np.uint32)
        return seg[..., 0] + (seg[..., 1] << 8) + (seg[..., 2] << 16)

    @staticmethod
    def _find_frame_row(frame_ids: np.ndarray, frame_idx: int) -> int | None:
        """Return the row index in a per-frame array for a given frame id."""
        frame_idx = int(frame_idx)
        if frame_ids.ndim != 1:
            return None
        pos = np.where(frame_ids == frame_idx)[0]
        if len(pos) == 0:
            return None
        return int(pos[0])

    def _instance_bbox2d(self, inst: dict, frame_idx: int) -> np.ndarray | None:
        frames = np.asarray(inst.get("bbox_frames", []), dtype=np.int64)
        bboxes = np.asarray(inst.get("bboxes", []), dtype=np.float32)
        row = self._find_frame_row(frames, frame_idx)
        if row is None or row < 0 or row >= len(bboxes):
            return None
        bbox = bboxes[row]
        if bbox.shape != (4,):
            return None
        return bbox

    def _instance_bbox3d(self, inst: dict, frame_idx: int) -> np.ndarray | None:
        frames = np.asarray(inst.get("bbox_frames", []), dtype=np.int64)
        bboxes = np.asarray(inst.get("bboxes_3d", []), dtype=np.float32)
        row = self._find_frame_row(frames, frame_idx)
        if row is None or row < 0 or row >= len(bboxes):
            return None
        bbox = bboxes[row]
        if bbox.shape != (8, 3):
            return None
        return bbox

    @staticmethod
    def _bbox_norm_to_pixel(
        bbox_norm: np.ndarray,
        h: int,
        w: int,
        *,
        order: str = "xyxy",
    ) -> tuple[int, int, int, int]:
        """
        Convert a normalized bbox into integer pixel bounds.

        Args:
          bbox_norm: shape [4], normalized to [0,1]
          order:
            - "xyxy": [xmin, ymin, xmax, ymax]
            - "yxyx": [ymin, xmin, ymax, xmax] (common in Kubric metadata)
        """
        if order == "xyxy":
            x0n, y0n, x1n, y1n = [float(x) for x in bbox_norm.tolist()]
        elif order == "yxyx":
            y0n, x0n, y1n, x1n = [float(x) for x in bbox_norm.tolist()]
        else:
            raise ValueError(f"Unknown bbox order: {order}")
        x0 = int(np.floor(x0n * w))
        x1 = int(np.ceil(x1n * w))
        y0 = int(np.floor(y0n * h))
        y1 = int(np.ceil(y1n * h))
        x0 = max(0, min(x0, w))
        x1 = max(0, min(x1, w))
        y0 = max(0, min(y0, h))
        y1 = max(0, min(y1, h))
        return x0, y0, x1, y1

    def _build_segkey_to_instance_map(self, instances: list[dict], seg_key: np.ndarray, frame_idx: int) -> dict[int, int]:
        """
        Heuristically map segmentation RGB keys to instance indices using 2D bboxes.

        We pick the most frequent non-zero segmentation key inside each instance bbox.
        If multiple instances map to the same key, keep the one with the most support.
        """
        h, w = seg_key.shape[:2]
        # Decide bbox coordinate order by checking which interpretation overlaps segmentation better.
        support = {"xyxy": 0, "yxyx": 0}
        for inst in instances[: min(len(instances), 32)]:
            bbox2d = self._instance_bbox2d(inst, frame_idx)
            if bbox2d is None:
                continue
            for order in ("xyxy", "yxyx"):
                x0, y0, x1, y1 = self._bbox_norm_to_pixel(bbox2d, h=h, w=w, order=order)
                if x1 <= x0 or y1 <= y0:
                    continue
                region = seg_key[y0:y1, x0:x1]
                support[order] += int(np.count_nonzero(region))
        bbox_order = "yxyx" if support["yxyx"] > support["xyxy"] else "xyxy"

        candidates: dict[int, tuple[int, int]] = {}  # seg_key -> (inst_idx, support_count)

        for inst_idx, inst in enumerate(instances):
            bbox2d = self._instance_bbox2d(inst, frame_idx)
            if bbox2d is None:
                continue
            x0, y0, x1, y1 = self._bbox_norm_to_pixel(bbox2d, h=h, w=w, order=bbox_order)
            if x1 <= x0 or y1 <= y0:
                continue
            region = seg_key[y0:y1, x0:x1].reshape(-1)
            region = region[region != 0]
            if region.size == 0:
                continue
            keys, counts = np.unique(region, return_counts=True)
            best_i = int(np.argmax(counts))
            best_key = int(keys[best_i])
            best_count = int(counts[best_i])
            if best_key == 0 or best_count <= 0:
                continue
            prev = candidates.get(best_key)
            if prev is None or best_count > prev[1]:
                candidates[best_key] = (inst_idx, best_count)

        return {k: v[0] for k, v in candidates.items()}


    def __len__(self):
        return len(self.sceneids)

    def get_image_num(self):
        """Return total number of images."""
        return len(self.sceneids) * self._n_frames

    def _get_views(self, idx, resolution, rng):
        """
        Load views for a given scene index.

        Args:
            idx: Scene index
            resolution: Tuple of ((width, height), num_views)
            rng: Random number generator

        Returns:
            List of view dictionaries
        """
        resolution, num_views = resolution
        scene_id = self.sceneids[idx]
        camera_dir = osp.join(self.ROOT, scene_id, f"camera_{self.camera_id}")

        # Load metadata for this camera
        with open(osp.join(camera_dir, "metadata.json"), 'r') as f:
            metadata = json.load(f)

        cam_data = metadata['camera']
        positions = cam_data['positions']
        quaternions = cam_data['quaternions']
        K_matrix = cam_data['K']  # Normalized intrinsics

        views = []

        total_frames = len(positions)
        num_views = min(num_views, total_frames)
        if num_views <= 0:
            return []

        # Sequential sampling by default (best for interactive temporal browsing).
        # If max_interval>1, keep the existing random-vs-sequential behavior.
        if self.max_interval <= 1:
            idxs = list(range(num_views))
        else:
            all_ids = list(range(total_frames))
            first = all_ids[0]
            rest = all_ids[1:]
            if rng.random() < 0.8 and len(rest) >= num_views - 1:
                sampled = rng.choice(rest, size=num_views - 1, replace=False)
                sampled_sorted = sorted(sampled)
            else:
                sampled_sorted = rest[: num_views - 1]
            idxs = [first] + list(sampled_sorted)

        query_view_idx = max(0, min(int(self.query_frame), len(idxs) - 1))
        query_frame_id = int(idxs[query_view_idx])

        # Load all frames first (no crop/resize yet). Track computation needs the original pixel grid.
        for vi, frame_i in enumerate(idxs):
            # Load RGB image (rgba PNG format)
            rgb_path = osp.join(camera_dir, f"rgba_{frame_i:05d}.png")
            rgb_image = imread_cv2(rgb_path)
            if rgb_image is None:
                raise FileNotFoundError(f"Could not load image: {rgb_path}")

            # Handle RGBA (4 channels) - keep only RGB
            if rgb_image.shape[-1] == 4:
                rgb_image = rgb_image[:, :, :3]

            # Load depth map (TIFF format - metric depth)
            depth_path = osp.join(camera_dir, f"depth_{frame_i:05d}.tiff")
            depth = imageio.imread(depth_path).astype(np.float32)
            # Squeeze extra dimension if present (depth files are sometimes (H, W, 1))
            if depth.ndim == 3:
                depth = depth.squeeze(-1)

            h, w = rgb_image.shape[:2]

            # Convert intrinsics (same approach as KubricWithTracks)
            # K_matrix is normalized, convert to pixel coordinates
            intrinsics = np.array([
                [K_matrix[0][0] * w,  0.0,                   w / 2],
                [0.0,                 -K_matrix[1][1] * h,   h / 2],
                [0.0,                  0.0,                  1.0]
            ], dtype=np.float32)

            # Convert Kubric depth (distance from optical center) to z-depth
            # Same as KubricWithTracks line 217-222
            fx = intrinsics[0, 0]
            fy = intrinsics[1, 1]
            cx = intrinsics[0, 2]
            cy = intrinsics[1, 2]
            u, v = np.meshgrid(np.arange(w), np.arange(h))
            depthmap = depth / np.sqrt(1 + ((u - cx) / fx) ** 2 + ((v - cy) / fy) ** 2)

            # Get camera pose from position and quaternion
            t = np.array(positions[frame_i], dtype=np.float32)
            quat = np.array(quaternions[frame_i], dtype=np.float32)

            # Kubric quaternions are in wxyz format, scipy expects xyzw
            quat_xyzw = np.array([quat[1], quat[2], quat[3], quat[0]])
            rot = Rotation.from_quat(quat_xyzw).as_matrix().astype(np.float32)

            # Build 4x4 pose matrix
            matrix_world = np.eye(4, dtype=np.float32)
            matrix_world[:3, :3] = rot
            matrix_world[:3, 3] = t

            # Convert from Blender to OpenCV (same as KubricWithTracks)
            camera_pose = matrix_world @ self.M_Blender2Opencv

            view = dict(
                depthmap=depthmap.astype(np.float32),
                img=Image.fromarray(rgb_image),
                camera_pose=camera_pose.astype(np.float32),
                camera_intrinsics=intrinsics.astype(np.float32),
                dataset='KubricMultiCamera',
                label=f'{scene_id}_cam{self.camera_id}',
                instance=f'{scene_id}_cam{self.camera_id}_{frame_i:05d}',
                is_metric=self.is_metric,
                is_video=self.video,
                # Used by BaseStereoViewDataset to mask tracks against the chosen query view.
                track_query_idx=query_view_idx,
            )
            views.append(view)

        # Second pass: compute dense tracks (query pixels -> each timestep).
        # Prefer Kubric's object_coordinates + segmentation + per-instance 3D bboxes from metadata.
        # If these passes are missing, we keep a static (query-depth) track.
        h, w = views[0]["depthmap"].shape

        # --- Query-frame backprojection for static/background track ---
        K_q = np.asarray(views[query_view_idx]["camera_intrinsics"], dtype=np.float32)
        depth_q = np.asarray(views[query_view_idx]["depthmap"], dtype=np.float32)
        pose_q = np.asarray(views[query_view_idx]["camera_pose"], dtype=np.float32)  # cam->world

        fx_q = float(K_q[0, 0])
        fy_q = float(K_q[1, 1])
        cx_q = float(K_q[0, 2])
        cy_q = float(K_q[1, 2])
        uu, vv = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))

        valid_q = np.isfinite(depth_q) & (depth_q > 0)
        valid_q_flat = valid_q.reshape(-1)

        Xq = (uu - cx_q) / fx_q * depth_q
        Yq = (vv - cy_q) / fy_q * depth_q
        Zq = depth_q
        pts_cam_q = np.stack([Xq, Yq, Zq], axis=-1).reshape(-1, 3).astype(np.float32)

        R_q = pose_q[:3, :3].astype(np.float32)
        t_q = pose_q[:3, 3].astype(np.float32)

        pts_world_static = np.zeros_like(pts_cam_q, dtype=np.float32)
        if np.any(valid_q_flat):
            pts_world_static[valid_q_flat] = pts_cam_q[valid_q_flat] @ R_q.T + t_q[None, :]

        # --- Optional: object-coordinate track for dynamic objects ---
        seg_key = None
        obj_coords = None
        segkey_to_inst: dict[int, int] = {}
        if self.prefer_object_coordinates:
            coords_path = osp.join(camera_dir, f"object_coordinates_{query_frame_id:05d}.png")
            segm_path = osp.join(camera_dir, f"segmentation_{query_frame_id:05d}.png")
            if osp.exists(coords_path) and osp.exists(segm_path):
                obj_coords = imageio.imread(coords_path)
                seg_rgb = imageio.imread(segm_path)
                seg_key = self._segmentation_rgb_to_key(seg_rgb)
                segkey_to_inst = self._build_segkey_to_instance_map(metadata.get("instances", []), seg_key, query_frame_id)

        # Precompute per-frame (R,t) for world->camera conversion in OpenCV camera coords.
        Rt_by_frame: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        for vi, frame_i in enumerate(idxs):
            pose_i = np.asarray(views[vi]["camera_pose"], dtype=np.float32)
            R_i = pose_i[:3, :3].astype(np.float32)  # cam->world
            t_i = pose_i[:3, 3].astype(np.float32)
            Rt_by_frame[int(frame_i)] = (R_i, t_i)

        # Initialize track with the static assumption (use query depth; works well for background).
        for vi, frame_i in enumerate(idxs):
            R_i, t_i = Rt_by_frame[int(frame_i)]
            track_flat = np.zeros_like(pts_cam_q, dtype=np.float32)
            if np.any(valid_q_flat):
                track_flat[valid_q_flat] = (pts_world_static[valid_q_flat] - t_i[None, :]) @ R_i
            views[vi]["track"] = track_flat.reshape(h, w, 3)
            views[vi]["track_valid_mask"] = valid_q

        # Overlay dynamic objects using object coordinates + per-instance 3D bboxes.
        if seg_key is not None and obj_coords is not None and segkey_to_inst:
            seg_key_flat = seg_key.reshape(-1)
            obj_coords_flat = obj_coords[..., :3].reshape(-1, 3).astype(np.float32)
            obj_coords_flat = obj_coords_flat / float(np.iinfo(obj_coords.dtype).max)

            unique_keys = np.unique(seg_key_flat)
            unique_keys = unique_keys[unique_keys != 0]

            instances = metadata.get("instances", [])
            for key in unique_keys.tolist():
                key_int = int(key)
                inst_idx = segkey_to_inst.get(key_int)
                if inst_idx is None or inst_idx < 0 or inst_idx >= len(instances):
                    continue

                pix_idx = np.flatnonzero(seg_key_flat == key_int)
                if pix_idx.size == 0:
                    continue
                pix_idx = pix_idx[valid_q_flat[pix_idx]]
                if pix_idx.size == 0:
                    continue

                inst = instances[inst_idx]
                obj_local = obj_coords_flat[pix_idx]  # [N,3] in [0,1]

                for vi, frame_i in enumerate(idxs):
                    bbox3d = self._instance_bbox3d(inst, int(frame_i))
                    if bbox3d is None:
                        continue
                    # Same corner convention as dpm-next's Kubric loader:
                    # axis vectors from corner 0 to corners 4 (x), 2 (y), 1 (z).
                    p0 = bbox3d[0].astype(np.float32)
                    ax = (bbox3d[4] - bbox3d[0]).astype(np.float32)
                    ay = (bbox3d[2] - bbox3d[0]).astype(np.float32)
                    az = (bbox3d[1] - bbox3d[0]).astype(np.float32)

                    pts_world = (
                        p0[None, :]
                        + obj_local[:, 0:1] * ax[None, :]
                        + obj_local[:, 1:2] * ay[None, :]
                        + obj_local[:, 2:3] * az[None, :]
                    ).astype(np.float32)

                    R_i, t_i = Rt_by_frame[int(frame_i)]
                    pts_cam = (pts_world - t_i[None, :]) @ R_i

                    track_flat = views[vi]["track"].reshape(-1, 3)
                    track_flat[pix_idx] = pts_cam
                    views[vi]["track"] = track_flat.reshape(h, w, 3)
                    # Validity remains driven by query depth mask; keep it unchanged.

        # Apply the same crop/resize to (img, depthmap, intrinsics, track) consistently.
        for vi, view in enumerate(views):
            rgb_image, depthmap, intrinsics, track, track_valid_mask = self._crop_resize_if_necessary(
                view["img"], view["depthmap"], view["camera_intrinsics"], resolution,
                rng=rng, info=idx,
                track=view["track"], track_valid_mask=view["track_valid_mask"],
                allow_random_transpose=False
            )
            view["img"] = rgb_image
            view["depthmap"] = depthmap
            view["camera_intrinsics"] = intrinsics
            view["track"] = track.astype(np.float32)
            view["track_valid_mask"] = track_valid_mask

        return views
