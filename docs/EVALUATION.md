# Evaluation and visualization

## Fast CPU replay from real saved predictions

Start with [the example guide](../examples/README.md). Two commands download
and re-score all 199 supported WorldTrack sequences for MoT recovery1000 +
STream3R (200 fixed members, one known ADT no-query skip). Both all-point and
dynamic-only EPE/APD use the documented 49-frame closed-form Sim(3) protocol.
The roughly 107-MiB bundle contains all evaluated query trajectories and GT,
without RGB or unscored pixels. It requires NumPy and the Hub downloader,
not Torch, GPU memory or Wan weights. This path recomputes scores from tensors.

## Full inference assets

All released metric inputs, saved predictions, and qualitative artifacts are
stored beside the checkpoints in
[yslan/Track4D-2026](https://huggingface.co/yslan/Track4D-2026). The downloader
uses allow-patterns, so each group can be fetched independently.

```bash
# Core RTV regeneration requires these two groups.
python scripts/download_eval_assets.py worldtrack stream3r
```

The resulting layout is:

```text
data/evaluation/
├── worldtrack_release/                  # 208 GT/input NPZ files
└── stream3r_short256_49f/               # 200 aligned RGB/geometry NPZ files
```

Some historical NPZ metadata contains the absolute path used when the cache was
created. Those string fields are provenance only. Evaluation reads array keys
such as `images`, `tracks_XYZ`, `visibility`, and `pred_track`; it never tries
to open the recorded source path.

## Core RTV evaluation

The inference YAMLs resolve their Track4D adapter directly from Hugging Face.
Only the Wan2.1 base model must be installed separately.

```bash
export WAN21_I2V_ROOT=/path/to/Wan2.1-I2V-14B-480P
python scripts/train/launch_v2v.py \
  configs/experiments/infer_rtv_joint_wan21_i2v14b_short256x49.yaml

ST4RTRACK_DATA_ROOT=data/evaluation/worldtrack_release \
DATASETS='adt_mini po_mini pstudio_mini ds_mini' \
NUM_FRAMES_TRACK=49 \
bash scripts/eval/run_worldtrack_metrics.sh outputs/rtv_joint/preds
```

Use `infer_rtv_only_wan21_i2v14b_short256x49.yaml` for the 50-step RTV-only
checkpoint. The joint model uses one denoising step by design. `ds_mini` is the
saved artifact name used for the project DR/DS benchmark.
