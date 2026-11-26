"""Export small real Kubric TRAIN windows for portable MoT debugging.

Uses GT geometry as the conditioning scaffold. This is explicitly a loader /
optimizer diagnostic, not the historical mixed-source training recipe.
"""

import os

os.environ.setdefault("TRACK4D_FLASH_ATTN_PROVIDER", "fa2")
os.environ.setdefault("DISABLE_FLASH_ATTN_3", "1")
from scripts.train.attention_provider import configure_attention_provider

configure_attention_provider()

import argparse
import json
from pathlib import Path
import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--samples", type=int, default=2)
    p.add_argument("--height", type=int, default=288)
    p.add_argument("--width", type=int, default=512)
    args = p.parse_args()
    if not os.environ.get("SLURM_JOB_ID") or "login" in os.uname().nodename:
        raise RuntimeError("Run dataset export on a Slurm compute node")
    from diffsynth.data.stream3r.dust3r.datasets_cut3r.kubric_multicam_processed import (
        KubricMultiCameraProcessed,
    )

    dataset = KubricMultiCameraProcessed(
        ROOT=args.root,
        split="train",
        camera_id=0,
        num_views=11,
        resolution=[[args.width, args.height]],
        max_interval=1,
        query_frame=0,
        reverse_prob=0,
        seed=42,
        max_scenes=args.samples,
    )
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=False)
    samples = []
    provenance = []
    for i in range(args.samples):
        views = dataset[i]
        if len(views) != 11:
            raise ValueError(f"Expected 11 frames, got {len(views)}")
        c0 = np.asarray(views[0]["camera_pose"])
        r0, t0 = c0[:3, :3], c0[:3, 3]
        geometry = np.stack([(v["pts3d"] - t0) @ r0 for v in views]).transpose(
            3, 0, 1, 2
        )
        target = np.stack([(v["track"] - t0) @ r0 for v in views]).transpose(3, 0, 1, 2)
        rgb = np.stack([(v["img"].numpy() + 1) / 2 for v in views])
        valid = np.stack([v["track_valid_mask"] for v in views]).astype(bool)
        valid &= valid[:1]
        visible = []
        for j, v in enumerate(views):
            pose = np.asarray(v["camera_pose"])
            k = np.asarray(v["camera_intrinsics"])
            camera = (v["track"] - pose[:3, 3]) @ pose[:3, :3]
            zz = camera[..., 2]
            safe = np.maximum(zz, 1e-6)
            u = np.rint(k[0, 0] * camera[..., 0] / safe + k[0, 2]).astype(int)
            y = np.rint(k[1, 1] * camera[..., 1] / safe + k[1, 2]).astype(int)
            h, w = zz.shape
            inside = (u >= 0) & (u < w) & (y >= 0) & (y < h) & (zz > 0)
            d = v["depthmap"][np.clip(y, 0, h - 1), np.clip(u, 0, w - 1)]
            visible.append(
                valid[j]
                & inside
                & (d > 0)
                & (np.abs(zz - d) <= 0.03 * np.maximum(d, 1e-6))
            )
        name = f"kubric_train_{i:04d}.npz"
        # Window-local IDs preserve the selected order; full source identities
        # remain separately recorded instead of inventing original frame IDs.
        np.savez_compressed(
            out / name,
            rgb=rgb.astype(np.float32),
            geometry=geometry.astype(np.float32),
            target=target.astype(np.float32),
            valid=valid,
            visible=np.stack(visible),
            visibility_known=valid,
            frame_ids=np.arange(11, dtype=np.int64),
        )
        samples.append(name)
        provenance.append(
            dict(
                sample=name,
                labels=[str(v["label"]) for v in views],
                instances=(
                    [str(v["instance"]) for v in views]
                    if "instance" in views[0]
                    else []
                ),
                note="11 loader-selected frames; frame_ids in NPZ are window-local order",
            )
        )
    spec = dict(
        schema="track4d-mot-window-v1",
        split="train",
        coordinate_system="camera_first",
        samples=samples,
        source_root=args.root,
        source="Kubric TRAIN, GT geometry conditioning",
        visibility="GT track projection versus GT current-frame depth, relative tolerance 3%",
        use="diagnostic only; not benchmark data or historical curriculum",
        provenance=provenance,
    )
    (out / "manifest.json").write_text(json.dumps(spec, indent=2) + "\n")
    print("[prepared] " + str(out / "manifest.json"), flush=True)


if __name__ == "__main__":
    main()
