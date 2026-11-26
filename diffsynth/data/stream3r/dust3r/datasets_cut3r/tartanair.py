import os.path as osp
import pickle
import numpy as np
import cv2
import numpy as np
import itertools
import os
import sys
from pdb import set_trace as st

sys.path.append(osp.join(osp.dirname(__file__), "..", ".."))

from diffsynth.data.stream3r.dust3r.datasets_cut3r.base.base_multiview_dataset import BaseMultiViewDataset, non_overlapping_window_starts
from diffsynth.data.stream3r.dust3r.utils.image import imread_cv2

from safetensors.numpy import save_file, load_file


class TartanAir_Multi(BaseMultiViewDataset):

    def __init__(self, ROOT, *args, depth_far_clip_percentile=None, long_video_stride=1, **kwargs):
        self.ROOT = ROOT
        self.video = True
        self.is_metric = True
        self.long_video_stride = int(long_video_stride)
        if self.long_video_stride < 1:
            raise ValueError(f"long_video_stride must be >= 1, got {long_video_stride}")
        if self.long_video_stride > 1 and kwargs.get("allow_repeat", False):
            raise ValueError("long_video_stride requires allow_repeat=False")
        if self.long_video_stride > 1 and (int(kwargs.get("num_views", 0)) - 1) % 4:
            raise ValueError(
                "long_video_stride requires num_views=1+4*k for Wan temporal latents"
            )
        self.non_overlapping_windows = bool(kwargs.pop("non_overlapping_windows", False))
        self.max_interval = 20
        # Keep far depth by default (matches Kubric-style loading: no hard p98 truncation).
        # Set e.g. 98.0 to restore previous behavior.
        self.depth_far_clip_percentile = depth_far_clip_percentile
        super().__init__(*args, **kwargs)
        # loading all
        assert self.split is None
        self._load_data()
        self._apply_long_video_stride()

    def _apply_long_video_stride(self):
        if self.long_video_stride <= 1:
            return
        token_count = 1 + (self.num_views - 1) // 4
        allowed = set()
        for sequence in self.scene_img_list:
            latent_num_frames = 1 + ((len(sequence) - 1 + 3) // 4)
            max_latent_start = latent_num_frames - token_count
            max_raw_start = min(len(sequence) - 1, 4 * max_latent_start)
            allowed.update(
                int(sequence[offset])
                for offset in range(0, max_raw_start + 1, self.long_video_stride)
            )
        self.start_img_ids = sorted(allowed)

    def _load_data(self):

        if os.path.exists(osp.join(self.ROOT, f'pre-calculated-loaddata-{self.num_views}.pkl')):
            with open(osp.join(self.ROOT, f'pre-calculated-loaddata-{self.num_views}.pkl'), 'rb') as f:
                pre_calculated_data = pickle.load(f)

                self.scenes = pre_calculated_data['scenes']
                self.sceneids = pre_calculated_data['sceneids']
                self.images = pre_calculated_data['images']
                self.start_img_ids = pre_calculated_data['start_img_ids']
                self.scene_img_list = pre_calculated_data['scene_img_list']
                if self.non_overlapping_windows:
                    self.start_img_ids = non_overlapping_window_starts(self.scene_img_list, self.num_views)

        else:

            scene_dirs = sorted(
                [
                    d
                    for d in os.listdir(self.ROOT)
                    if os.path.isdir(os.path.join(self.ROOT, d))
                ]
            )

            offset = 0
            scenes = []
            sceneids = []
            images = []
            scene_img_list = []
            start_img_ids = []
            j = 0

            for scene in scene_dirs:
                for mode in ["Easy", "Hard"]:
                    seq_dirs = sorted(
                        [
                            os.path.join(self.ROOT, scene, mode, d)
                            for d in os.listdir(os.path.join(self.ROOT, scene, mode))
                            if os.path.isdir(os.path.join(self.ROOT, scene, mode, d))
                        ]
                    )
                    for seq_dir in seq_dirs:
                        basenames = sorted(
                            [f[:-8] for f in os.listdir(seq_dir) if f.endswith(".png")]
                        )
                        num_imgs = len(basenames)
                        cut_off = (
                            self.num_views
                            if not self.allow_repeat
                            else max(self.num_views // 3, 3)
                        )

                        if num_imgs < cut_off:
                            print(f"Skipping {scene}")
                            continue
                        img_ids = list(np.arange(num_imgs) + offset)
                        start_img_ids_ = img_ids[: num_imgs - cut_off + 1]

                        scenes.append(seq_dir)
                        scene_img_list.append(img_ids)
                        sceneids.extend([j] * num_imgs)
                        images.extend(basenames)
                        start_img_ids.extend(start_img_ids_)
                        offset += num_imgs
                        j += 1

            self.scenes = scenes
            self.sceneids = sceneids
            self.images = images
            self.start_img_ids = start_img_ids
            self.scene_img_list = scene_img_list
            if self.non_overlapping_windows:
                self.start_img_ids = non_overlapping_window_starts(self.scene_img_list, self.num_views)

            with open(osp.join(self.ROOT, f'pre-calculated-loaddata-{self.num_views}.pkl'), 'wb') as f:
                pickle.dump(
                    dict(scenes=self.scenes,
                        sceneids=self.sceneids,
                        images=images,
                        start_img_ids=start_img_ids,
                        scene_img_list=scene_img_list,),
                    f,
                )

    def __len__(self):
        return len(self.start_img_ids)

    def get_image_num(self):
        return len(self.images)

    def get_stats(self):
        return f"{len(self)} groups of views"

    def _get_views(self, idx, resolution, rng, num_views):
        start_id = self.start_img_ids[idx]
        scene_id = self.sceneids[start_id]
        all_image_ids = self.scene_img_list[scene_id]
        if self.long_video_stride > 1:
            # ``start_id`` is a global dataset id; ``pos_ref`` is its position
            # in this source video.  The cache is encoded in source-list order,
            # so alignment is by position (0, 4, 8, ...), not by the numeric
            # spelling of a frame stem.  In 1-based notation these are
            # 1, 5, 9, ... (4n+1).  The final window is tail-padded only.
            pos_ref = all_image_ids.index(start_id)
            pos = list(range(pos_ref, min(pos_ref + num_views, len(all_image_ids))))
            pos.extend([len(all_image_ids) - 1] * (num_views - len(pos)))
            ordered_video = True
        else:
            pos, ordered_video = self.get_seq_from_start_id(
                num_views,
                start_id,
                all_image_ids,
                rng,
                min_interval=1,
                max_interval=1,      # Force contiguous real-video sampling (no frame skipping)
                video_prob=1.0,      # Always sample in video mode
                fix_interval_prob=1.0,
                block_shuffle=None,
            )
        image_idxs = np.array(all_image_ids)[pos]

        views = []

        for v, view_idx in enumerate(image_idxs):
            scene_id = self.sceneids[view_idx]
            scene_dir = self.scenes[scene_id]
            basename = self.images[view_idx]

            img = basename + "_rgb.png"
            image = imread_cv2(osp.join(scene_dir, img))
            depthmap = np.load(osp.join(scene_dir, basename + "_depth.npy"))
            camera_params = load_file(osp.join(scene_dir, basename + "_cam.safetensor"))

            intrinsics = camera_params["camera_intrinsics"]
            camera_pose = camera_params["camera_pose"]

            sky_mask = depthmap >= 1000
            depthmap[sky_mask] = -1.0  # sky
            depthmap = np.nan_to_num(depthmap, nan=0, posinf=0, neginf=0)
            if self.depth_far_clip_percentile is not None:
                valid = depthmap > 0
                threshold = (
                    np.percentile(depthmap[valid], float(self.depth_far_clip_percentile))
                    if valid.any()
                    else 0
                )
                depthmap[depthmap > threshold] = 0.0

            image, depthmap, intrinsics = self._crop_resize_if_necessary(
                image, depthmap, intrinsics, resolution, rng, info=(scene_dir, img)
            )

            # generate img mask and raymap mask
            img_mask, ray_mask = self.get_img_and_ray_masks(
                self.is_metric, v, rng, p=[0.75, 0.2, 0.05]
            )

            views.append(
                dict(
                    img=image,
                    depthmap=depthmap,
                    camera_pose=camera_pose,  # cam2world
                    camera_intrinsics=intrinsics,
                    dataset="TartanAir",
                    label=scene_dir,
                    # Long-latent cache IDs are ROOT-relative (for example
                    # abandonedfactory/Easy/P000), not absolute filesystem paths.
                    cache_source_video_id=osp.relpath(scene_dir, self.ROOT),
                    cache_source_frame_stem=basename,
                    is_metric=self.is_metric,
                    instance=scene_dir + "_" + img,
                    is_video=ordered_video,
                    quantile=np.array(1.0, dtype=np.float32),
                    img_mask=img_mask,
                    ray_mask=ray_mask,
                    camera_only=False,
                    depth_only=False,
                    single_view=False,
                    reset=False,
                )
            )
        assert len(views) == num_views
        return views
