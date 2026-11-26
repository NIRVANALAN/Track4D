"""
KubricMultiCameraProcessed wrapper that replaces the training target with the
"XYZ video (frame0-colorized)" used by:

  scripts/misc/visualize_script/visualize_kubric_xyzVid-frame0_vae_roundtrip_newdata.sh

Target definition (per-frame, per-pixel):
  - Each frame shows the current visible surface (so it changes over time),
  - But each visible object point is colored by its frame-0 XYZ value (in frame-0 camera coords),
    using canonical object coordinates (`obj_coords`), instance segmentation (`segm`), and the
    frame-0 object bounding box for an analytic correspondence.

The analytic mapping is important for disocclusions. The historical implementation
built a nearest-neighbour table only from surfaces visible in frame 0. A surface that
was occluded in frame 0 therefore had no correct entry and inherited the colour of an
unrelated visible surface. Bounding-box coordinates define the query-frame position
for every canonical object coordinate, including points first visible later.

Implementation notes:
  - This class does NOT modify KubricMultiCameraProcessed; it subclasses and post-processes its outputs.
  - We write the target into `view["track"]` / `view["track_valid_mask"]` so the existing V2V training
    pipeline can keep using `--extra_inputs track` as the diffusion target.
"""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import torch
from scipy.spatial import cKDTree

from diffsynth.data.stream3r.dust3r.datasets_cut3r.kubric_multicam_processed import KubricMultiCameraProcessed
from diffsynth.data.stream3r.dust3r.utils.geometry import geotrf as dust3r_geotrf
from diffsynth.data.stream3r.dust3r.utils.geometry import inv as dust3r_inv


def _to_torch(x, *, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(x, torch.Tensor):
        return x.to(dtype=dtype)
    return torch.as_tensor(np.asarray(x), dtype=dtype)


class KubricMultiCameraProcessed_XYZVidFrame0GT(KubricMultiCameraProcessed):
    """
    Produces standard Stream3R views, but replaces `track` with the frame0-colorized XYZ video GT.
    """

    def __init__(
        self,
        *args,
        preserve_original_track: bool = False,
        track_color_norm_mode: str = "quantile",
        track_color_quantile_low: float = 0.02,
        track_color_quantile_high: float = 0.98,
        track_color_correspondence_mode: str = "analytic_bbox",
        track_color_knn_backend: str = "ckdtree",
        cupy_query_block: int = 4096,
        cupy_ref_block: int = 4096,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.preserve_original_track = bool(preserve_original_track)
        self.track_color_norm_mode = str(track_color_norm_mode)
        self.track_color_quantile_low = float(track_color_quantile_low)
        self.track_color_quantile_high = float(track_color_quantile_high)
        self.track_color_correspondence_mode = str(
            track_color_correspondence_mode or "analytic_bbox"
        ).lower()
        if self.track_color_correspondence_mode not in {"analytic_bbox", "legacy_knn"}:
            raise ValueError(
                "track_color_correspondence_mode must be one of "
                "{'analytic_bbox', 'legacy_knn'}, got "
                f"{self.track_color_correspondence_mode!r}"
            )
        self.track_color_knn_backend = str(track_color_knn_backend or "ckdtree").lower()
        self.cupy_query_block = int(cupy_query_block)
        self.cupy_ref_block = int(cupy_ref_block)
        self._cupy_backend_warns = 0
        print(
            "[KubricMultiCameraProcessed_XYZVidFrame0GT] Using XYZVid(frame0-colorized) as `track` target. "
            f"track_color_norm_mode={self.track_color_norm_mode!r}, "
            f"q=({self.track_color_quantile_low:g},{self.track_color_quantile_high:g}), "
            f"correspondence={self.track_color_correspondence_mode!r}, "
            f"knn_backend={self.track_color_knn_backend!r}"
        )

    @staticmethod
    def _import_cupy():
        try:
            import cupy as cp
            # Some environments have a namespace-stub `cupy` package without CUDA bindings.
            if getattr(cp, "__file__", None) is None or not hasattr(cp, "ndarray") or not hasattr(cp, "asarray"):
                return None
            return cp
        except Exception:
            return None

    @staticmethod
    def _import_cupy_kdtree():
        # Note: As of cupy-cuda12x 13.6.0 in our environment, cupyx.scipy.spatial does not
        # expose KDTree/cKDTree. Keep this helper for forward-compatibility, but it will
        # currently return (None, None) and we will fall back to cupy_bf/ckdtree.
        cp = KubricMultiCameraProcessed_XYZVidFrame0GT._import_cupy()
        if cp is None:
            return None, None
        try:
            from cupyx.scipy.spatial import KDTree as CuPyKDTree  # type: ignore
            return cp, CuPyKDTree
        except Exception:
            return None, None

    @staticmethod
    def _normalize_color0_cam0(
        color0_cam0: torch.Tensor,  # (H,W,3)
        *,
        valid0: torch.Tensor,  # (H,W) bool
        segm0: torch.Tensor,  # (H,W) int64
        mode: str,
        q_low: float,
        q_high: float,
    ) -> torch.Tensor:
        """
        Normalize the per-pixel frame-0 XYZ "color" used for colorization.

        This is *not* the VDPM track normalization; it only affects the target values we
        store into `track` for training (and visualization).

        Normalization uses foreground-valid pixels only: (valid0 & segm0>0).
        """
        mode = str(mode or "none").lower()
        if mode in {"off", "none", "raw"}:
            return color0_cam0
        if mode not in {"minmax", "quantile"}:
            raise ValueError(f"Unknown track_color_norm_mode={mode!r}. Expected one of: none|minmax|quantile.")

        mask = valid0.bool() & (segm0 > 0) & torch.isfinite(color0_cam0).all(dim=-1)
        out = color0_cam0.float().clone()
        for c in range(3):
            vals = out[..., c][mask]
            if vals.numel() == 0:
                mn, mx = 0.0, 1.0
            else:
                if mode == "minmax":
                    mn = float(vals.min().item())
                    mx = float(vals.max().item())
                else:
                    ql = float(q_low)
                    qh = float(q_high)
                    if not (0.0 <= ql < qh <= 1.0):
                        raise ValueError(
                            f"Invalid quantiles for track_color_norm_mode='quantile': "
                            f"q_low={q_low}, q_high={q_high} (expected 0<=low<high<=1)."
                        )
                    mn = float(torch.quantile(vals, ql).item())
                    mx = float(torch.quantile(vals, qh).item())
            if mx - mn < 1e-6:
                mx = mn + 1e-6
            out[..., c] = (out[..., c] - mn) / (mx - mn) * 2.0 - 1.0
        out[~mask] = 0.0
        return out.clamp(-1.0, 1.0)

    @staticmethod
    def _normalization_bounds(
        color0_cam0: torch.Tensor,
        *,
        valid0: torch.Tensor,
        segm0: torch.Tensor,
        mode: str,
        q_low: float,
        q_high: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return the single query-frame normalization used by every video frame."""
        mode = str(mode or "none").lower()
        if mode not in {"off", "none", "raw", "minmax", "quantile"}:
            raise ValueError(
                f"Unknown track_color_norm_mode={mode!r}. "
                "Expected one of: none|minmax|quantile."
            )
        mask = valid0.bool() & (segm0 > 0) & torch.isfinite(color0_cam0).all(dim=-1)
        bounds_min = torch.zeros(3, dtype=torch.float32)
        bounds_max = torch.ones(3, dtype=torch.float32)
        if mode in {"off", "none", "raw"}:
            return bounds_min, bounds_max
        if mode == "quantile" and not (0.0 <= float(q_low) < float(q_high) <= 1.0):
            raise ValueError(
                "Invalid quantiles for track_color_norm_mode='quantile': "
                f"q_low={q_low}, q_high={q_high} (expected 0<=low<high<=1)."
            )
        for channel in range(3):
            values = color0_cam0[..., channel][mask].float()
            if values.numel() == 0:
                lo = torch.tensor(0.0)
                hi = torch.tensor(1.0)
            elif mode == "minmax":
                lo = values.min()
                hi = values.max()
            else:
                lo = torch.quantile(values, float(q_low))
                hi = torch.quantile(values, float(q_high))
            if float(hi - lo) < 1e-6:
                hi = lo + 1e-6
            bounds_min[channel] = lo
            bounds_max[channel] = hi
        return bounds_min, bounds_max

    @staticmethod
    def _apply_normalization(
        xyz_cam0: torch.Tensor,
        *,
        mode: str,
        bounds_min: torch.Tensor,
        bounds_max: torch.Tensor,
    ) -> torch.Tensor:
        mode = str(mode or "none").lower()
        xyz_cam0 = xyz_cam0.float()
        if mode in {"off", "none", "raw"}:
            return xyz_cam0.clamp(-1.0, 1.0)
        bounds_min = bounds_min.to(device=xyz_cam0.device, dtype=xyz_cam0.dtype)
        bounds_max = bounds_max.to(device=xyz_cam0.device, dtype=xyz_cam0.dtype)
        return (
            (xyz_cam0 - bounds_min) / (bounds_max - bounds_min) * 2.0 - 1.0
        ).clamp(-1.0, 1.0)

    @staticmethod
    def _canonical_to_query_camera(
        obj_coords: torch.Tensor,
        *,
        query_bbox_world: torch.Tensor,
        inv_query_pose: torch.Tensor,
    ) -> torch.Tensor:
        """Map canonical [0,1]^3 coordinates to their query-frame camera XYZ."""
        bbox = query_bbox_world.to(dtype=torch.float32)
        if bbox.shape != (8, 3):
            raise ValueError(f"Expected bbox shape (8,3), got {tuple(bbox.shape)}")
        p0 = bbox[0]
        axis_x = bbox[4] - bbox[0]
        axis_y = bbox[2] - bbox[0]
        axis_z = bbox[1] - bbox[0]
        obj = obj_coords.to(dtype=torch.float32)
        points_world = (
            p0
            + obj[..., 0:1] * axis_x
            + obj[..., 1:2] * axis_y
            + obj[..., 2:3] * axis_z
        )
        return dust3r_geotrf(inv_query_pose, points_world)

    @staticmethod
    def _query_bbox_bounds(
        query_bboxes_world: torch.Tensor, inv_query_pose: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if query_bboxes_world.ndim != 3 or tuple(query_bboxes_world.shape[1:]) != (8, 3):
            raise ValueError(
                "Expected query bboxes with shape (N,8,3), got "
                f"{tuple(query_bboxes_world.shape)}"
            )
        all_bbox_query = dust3r_geotrf(
            inv_query_pose, query_bboxes_world.reshape(-1, 3)
        ).float()
        bounds_min = all_bbox_query.amin(dim=0)
        bounds_max = all_bbox_query.amax(dim=0)
        return bounds_min, torch.maximum(bounds_max, bounds_min + 1e-6)

    def _colorize_frame_analytic(
        self,
        *,
        segm_t: torch.Tensor,
        obj_t: torch.Tensor,
        valid_t: torch.Tensor,
        query_bboxes_world: torch.Tensor,
        inv_query_pose: torch.Tensor,
        bounds_min: torch.Tensor,
        bounds_max: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Color every visible object surface without relying on frame-0 visibility."""
        height, width = valid_t.shape
        output = torch.zeros((height, width, 3), dtype=torch.float32)
        output_valid = torch.zeros((height, width), dtype=torch.bool)
        base = valid_t.bool() & (segm_t > 0) & torch.isfinite(obj_t).all(dim=-1)
        if not base.any():
            return output, output_valid

        num_instances = int(query_bboxes_world.shape[0])
        for raw_seg_id in torch.unique(segm_t[base]).tolist():
            seg_id = int(raw_seg_id)
            if seg_id <= 0 or seg_id > num_instances:
                continue
            mask = base & (segm_t == seg_id)
            query_xyz = self._canonical_to_query_camera(
                obj_t[mask],
                query_bbox_world=query_bboxes_world[seg_id - 1],
                inv_query_pose=inv_query_pose,
            )
            output[mask] = self._apply_normalization(
                query_xyz,
                mode=self.track_color_norm_mode,
                bounds_min=bounds_min,
                bounds_max=bounds_max,
            )
            output_valid[mask] = True
        return output, output_valid

    def _build_kdtrees(
        self,
        *,
        segm0: torch.Tensor,  # (H,W) int64
        obj0: torch.Tensor,  # (H,W,3) float32
        color0_cam0: torch.Tensor,  # (H,W,3) float32 (frame0 XYZ in cam0 coords)
        valid0: torch.Tensor,  # (H,W) bool
    ) -> Dict[int, Any]:
        backend = str(self.track_color_knn_backend or "ckdtree").lower()
        if backend == "auto":
            cp = self._import_cupy()
            backend = "cupy_bf" if (cp is not None) else "ckdtree"
        if backend == "cupy_kdtree":
            cp, kdt = self._import_cupy_kdtree()
            if cp is None or kdt is None:
                # In current env, this is expected; treat cupy_kdtree as an alias for cupy_bf.
                cp2 = self._import_cupy()
                if cp2 is not None:
                    if self._cupy_backend_warns < 5:
                        print("[KubricMultiCameraProcessed_XYZVidFrame0GT] cupy_kdtree unavailable; using cupy_bf instead.")
                        self._cupy_backend_warns += 1
                    backend = "cupy_bf"
                else:
                    if self._cupy_backend_warns < 5:
                        print("[KubricMultiCameraProcessed_XYZVidFrame0GT] cupy_kdtree unavailable; falling back to ckdtree.")
                        self._cupy_backend_warns += 1
                    backend = "ckdtree"
        if backend == "cupy_bf":
            cp = self._import_cupy()
            if cp is None:
                if self._cupy_backend_warns < 5:
                    print("[KubricMultiCameraProcessed_XYZVidFrame0GT] cupy_bf unavailable; falling back to ckdtree.")
                    self._cupy_backend_warns += 1
                backend = "ckdtree"

        trees: Dict[int, Any] = {}
        mask0 = valid0 & (segm0 > 0) & torch.isfinite(obj0).all(dim=-1) & torch.isfinite(color0_cam0).all(dim=-1)
        if not mask0.any():
            return trees
        seg_ids = torch.unique(segm0[mask0]).tolist()
        for seg_id in seg_ids:
            seg_id = int(seg_id)
            m = mask0 & (segm0 == seg_id)
            if not m.any():
                continue
            coords_np = obj0[m].to(torch.float32).cpu().numpy()
            if coords_np.shape[0] < 4:
                continue
            colors_np = color0_cam0[m].to(torch.float32).cpu().numpy()
            if backend == "cupy_kdtree":
                cp, CuPyKDTree = self._import_cupy_kdtree()
                if cp is None or CuPyKDTree is None:
                    continue

                coords_cp = cp.asarray(coords_np, dtype=cp.float32)
                colors_cp = cp.asarray(colors_np, dtype=cp.float32)
                tree = CuPyKDTree(coords_cp)
                trees[seg_id] = ("cupy_kdtree", tree, colors_cp)
            elif backend == "cupy_bf":
                cp = self._import_cupy()
                if cp is None:
                    continue

                coords_cp = cp.asarray(coords_np, dtype=cp.float32)
                colors_cp = cp.asarray(colors_np, dtype=cp.float32)
                coords_norm = (coords_cp * coords_cp).sum(axis=1)
                trees[seg_id] = ("cupy_bf", coords_cp, colors_cp, coords_norm)
            else:
                trees[seg_id] = ("ckdtree", cKDTree(coords_np), colors_np)
        return trees

    def _colorize_frame(
        self,
        *,
        segm_t: torch.Tensor,  # (H,W) int64
        obj_t: torch.Tensor,  # (H,W,3) float32
        valid_t: torch.Tensor,  # (H,W) bool
        trees: Dict[int, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h, w = valid_t.shape
        out_cam0 = torch.zeros((h, w, 3), dtype=torch.float32)
        out_valid = torch.zeros((h, w), dtype=torch.bool)
        base = valid_t & (segm_t > 0) & torch.isfinite(obj_t).all(dim=-1)
        if not base.any() or not trees:
            return out_cam0, out_valid
        seg_ids = torch.unique(segm_t[base]).tolist()
        for seg_id in seg_ids:
            seg_id = int(seg_id)
            if seg_id not in trees:
                continue
            m = base & (segm_t == seg_id)
            if not m.any():
                continue
            rec = trees[seg_id]
            kind = rec[0]
            if kind == "ckdtree":
                _k, tree, colors_np = rec
                q_np = obj_t[m].to(torch.float32).cpu().numpy()
                _, nn_idx = tree.query(q_np, k=1)
                out_cam0[m] = torch.from_numpy(colors_np[nn_idx]).to(torch.float32)
                out_valid[m] = True
            elif kind == "cupy_kdtree":
                import cupy as cp

                _k, tree, colors_cp = rec
                q_np = obj_t[m].to(torch.float32).cpu().numpy()
                q_cp = cp.asarray(q_np, dtype=cp.float32)
                _dist, nn_idx = tree.query(q_cp, k=1)
                colored = colors_cp[nn_idx.astype(cp.int64)]
                out_cam0[m] = torch.from_numpy(cp.asnumpy(colored)).to(torch.float32)
                out_valid[m] = True
            elif kind == "cupy_bf":
                import cupy as cp

                _k, coords_cp, colors_cp, coords_norm = rec
                q_np = obj_t[m].to(torch.float32).cpu().numpy()
                q_cp = cp.asarray(q_np, dtype=cp.float32)
                q_norm = (q_cp * q_cp).sum(axis=1)

                qn = int(q_cp.shape[0])
                rn = int(coords_cp.shape[0])
                q_block = max(256, int(self.cupy_query_block))
                r_block = max(256, int(self.cupy_ref_block))

                best_d = cp.full((qn,), cp.inf, dtype=cp.float32)
                best_i = cp.zeros((qn,), dtype=cp.int64)

                # Blockwise reduction to avoid materializing huge (Q,R) matrices.
                for r0 in range(0, rn, r_block):
                    r1 = min(rn, r0 + r_block)
                    r = coords_cp[r0:r1]
                    rnrm = coords_norm[r0:r1]
                    rt = r.T
                    for q0 in range(0, qn, q_block):
                        q1 = min(qn, q0 + q_block)
                        qq = q_cp[q0:q1]
                        qnrm = q_norm[q0:q1]
                        # dist^2 = ||q||^2 + ||r||^2 - 2 q·r
                        d = qnrm[:, None] + rnrm[None, :] - 2.0 * (qq @ rt)
                        idx_local = d.argmin(axis=1).astype(cp.int64)
                        dmin = d[cp.arange(d.shape[0]), idx_local]
                        cur = best_d[q0:q1]
                        upd = dmin < cur
                        best_d[q0:q1] = cp.where(upd, dmin, cur)
                        best_i[q0:q1] = cp.where(upd, idx_local + r0, best_i[q0:q1])

                colored = colors_cp[best_i]
                out_cam0[m] = torch.from_numpy(cp.asnumpy(colored)).to(torch.float32)
                out_valid[m] = True
            else:
                raise ValueError(f"Unknown KNN backend record kind={kind!r}")
        return out_cam0, out_valid

    def __getitem__(self, idx):
        views: List[dict] = super().__getitem__(idx)
        if not views:
            return views

        query_view_idx = int(views[0].get("track_query_idx", 0))
        if not (0 <= query_view_idx < len(views)):
            raise ValueError(
                f"Invalid track_query_idx={query_view_idx} for {len(views)} views"
            )
        ref = views[query_view_idx]
        if "obj_coords" not in ref or "segm" not in ref:
            raise KeyError("XYZVidFrame0GT requires 'obj_coords' and 'segm' in dataset views.")

        query_pose = _to_torch(ref["camera_pose"], dtype=torch.float32)
        inv_query_pose = dust3r_inv(query_pose)

        pts0_world = _to_torch(ref["pts3d"], dtype=torch.float32)  # (H,W,3) world coords
        valid0 = _to_torch(ref["valid_mask"], dtype=torch.bool)  # (H,W)
        segm0 = _to_torch(ref["segm"], dtype=torch.int64)  # (H,W)
        obj0 = _to_torch(ref["obj_coords"], dtype=torch.float32)  # (H,W,3) in [0,1]

        view_index = ref.get("idx", idx)
        sample_idx = (
            int(view_index[0])
            if isinstance(view_index, (tuple, list, np.ndarray))
            else int(view_index)
        )
        meta_idx = int(self.valid_indices[sample_idx])
        bboxes = torch.as_tensor(self._get_bboxes(meta_idx), dtype=torch.float32)
        try:
            query_frame_id = int(str(ref["instance"]).rsplit("_", 1)[-1])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "XYZVidFrame0GT requires view['instance'] to end in the source frame index"
            ) from exc
        if not (0 <= query_frame_id < int(bboxes.shape[1])):
            raise ValueError(
                f"Query frame {query_frame_id} outside bbox timeline "
                f"[0,{int(bboxes.shape[1])})"
            )
        query_bboxes = bboxes[:, query_frame_id]

        if self.track_color_correspondence_mode == "analytic_bbox":
            color0_cam0 = torch.zeros_like(obj0, dtype=torch.float32)
            foreground0 = valid0 & (segm0 > 0) & torch.isfinite(obj0).all(dim=-1)
            for raw_seg_id in torch.unique(segm0[foreground0]).tolist():
                seg_id = int(raw_seg_id)
                if seg_id <= 0 or seg_id > int(query_bboxes.shape[0]):
                    continue
                mask = foreground0 & (segm0 == seg_id)
                color0_cam0[mask] = self._canonical_to_query_camera(
                    obj0[mask],
                    query_bbox_world=query_bboxes[seg_id - 1],
                    inv_query_pose=inv_query_pose,
                )
        else:
            # Historical reproduction only. This query-visible pointmap is the
            # source of the disocclusion coverage bug in the KNN path.
            color0_cam0 = dust3r_geotrf(inv_query_pose, pts0_world)

        if (
            self.track_color_correspondence_mode == "analytic_bbox"
            and str(self.track_color_norm_mode).lower() == "minmax"
            and query_bboxes.numel() > 0
        ):
            # Full query-frame object bounds include surfaces hidden at query time.
            # This prevents disoccluded points from clipping/colliding merely because
            # their side of the object was absent from the visible query pointmap.
            bounds_min, bounds_max = self._query_bbox_bounds(
                query_bboxes, inv_query_pose
            )
        else:
            bounds_min, bounds_max = self._normalization_bounds(
                color0_cam0,
                valid0=valid0,
                segm0=segm0,
                mode=self.track_color_norm_mode,
                q_low=self.track_color_quantile_low,
                q_high=self.track_color_quantile_high,
            )

        trees = None
        if self.track_color_correspondence_mode == "legacy_knn":
            color0_cam0 = self._apply_normalization(
                color0_cam0,
                mode=self.track_color_norm_mode,
                bounds_min=bounds_min,
                bounds_max=bounds_max,
            )
            trees = self._build_kdtrees(
                segm0=segm0,
                obj0=obj0,
                color0_cam0=color0_cam0,
                valid0=valid0,
            )

        for view in views:
            segm_t = _to_torch(view["segm"], dtype=torch.int64)
            obj_t = _to_torch(view["obj_coords"], dtype=torch.float32)
            valid_t = _to_torch(view["valid_mask"], dtype=torch.bool)

            if self.track_color_correspondence_mode == "analytic_bbox":
                colored_cam0, colored_valid = self._colorize_frame_analytic(
                    segm_t=segm_t,
                    obj_t=obj_t,
                    valid_t=valid_t,
                    query_bboxes_world=query_bboxes,
                    inv_query_pose=inv_query_pose,
                    bounds_min=bounds_min,
                    bounds_max=bounds_max,
                )
            else:
                assert trees is not None
                colored_cam0, colored_valid = self._colorize_frame(
                    segm_t=segm_t, obj_t=obj_t, valid_t=valid_t, trees=trees
                )

            # Store target in WORLD coordinates so downstream logic (which converts track->cam1) remains consistent.
            colored_world = dust3r_geotrf(query_pose, colored_cam0)

            if self.preserve_original_track and "track" in view:
                # Preserve dynamic track as primary target for residual mode.
                view["track_dynamic_world"] = view["track"]
                if "track_valid_mask" in view:
                    view["track_dynamic_valid_mask"] = view["track_valid_mask"]
                # Expose frame0-colorized target in cam0 coords as pre-normalized track_video
                # (same semantic contract as preloaded mp4 path: already in [-1,1]).
                # Invalid pixels are set to -1.0 to match the MP4 convention (0 uint8 = -1.0 float).
                _tv_prenorm = colored_cam0.cpu().numpy().astype(np.float32)
                _tv_valid_np = colored_valid.cpu().numpy().astype(bool)
                _tv_prenorm[~_tv_valid_np] = -1.0
                view["track_video_prenormalized"] = _tv_prenorm
                view["track_video_valid_mask"] = _tv_valid_np

            view["track"] = colored_world.cpu().numpy().astype(np.float32)
            view["track_valid_mask"] = colored_valid.cpu().numpy().astype(bool)
            view["track_query_idx"] = query_view_idx
            view["dataset"] = "KubricMultiCameraProcessed_XYZVidFrame0GT"

        return views


__all__ = ["KubricMultiCameraProcessed_XYZVidFrame0GT"]
