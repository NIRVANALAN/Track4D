# NCMV runnable examples

## Canonical Casual demo

These two files form the default runnable NCMV example:

| File | Contents |
|---|---|
| [`casual_figure2_window03_rgb_512x512x49.mp4`](casual_figure2_window03_rgb_512x512x49.mp4) | Exact 512 x 512 x 49 model input for `figure_2__window03__start00058` |
| [`casual_figure2_window03_rgb_vs_ncmv_step004000_512x512x49.mp4`](casual_figure2_window03_rgb_vs_ncmv_step004000_512x512x49.mp4) | Expected step-4000 comparison: input RGB on the left and generated NCMV on the right |

The input was produced from source frames 58--106 with the inference loader's
aspect-preserving resize-to-cover and center crop. Both files have 49 frames at
16 fps and use H.264/yuv420p; the input is 512 x 512 and the strip is
1024 x 512.

After downloading the released NCMV checkpoint and setting `WAN21_T2V_ROOT`
as described in the top-level README, run:

```bash
python scripts/train/launch_v2v.py \
  configs/experiments/infer_ncmv_wan21_t2v14b_512x512x49.yaml
```

The default config reads the bundled Casual input and writes:

```text
outputs/ncmv/casual_figure2_window03_trackvid.mp4
outputs/ncmv/casual_figure2_window03_strip_rgb_pred_trackvid.mp4
```

Compare the second file with the bundled expected strip above. The prediction
uses 50 denoising steps, seed 42, sigma shift 5, text CFG 1, source-video CFG
3, LoRA rank 64, and the fixed geometric coordinate-map prompt in the config.

## Additional DROID example

This directory contains one end-to-end qualitative example from the frozen
DROID-60 robotics evaluation set. The RGB and NCMV videos are separate so the
model input and generated output can be inspected directly; the strip is
included as a convenience.

| File | Contents |
|---|---|
| [`droid_autolab_rgb_512x512x49.mp4`](droid_autolab_rgb_512x512x49.mp4) | Exact model input after aspect-preserving resize-to-cover and center crop: 512 x 512, 49 frames |
| [`droid_autolab_ncmv_step004000_512x512x49.mp4`](droid_autolab_ncmv_step004000_512x512x49.mp4) | Standalone NCMV prediction from the released Wan2.1-T2V-14B step-4000 LoRA |
| [`droid_autolab_rgb_vs_ncmv_step004000_512x512x49.mp4`](droid_autolab_rgb_vs_ncmv_step004000_512x512x49.mp4) | Width-concatenated inspection video: preprocessed RGB on the left and NCMV prediction on the right |

All three videos have 49 frames at 16 fps and use H.264/yuv420p. The input and
standalone output are 512 x 512; the comparison is 1024 x 512.

The sample identifier is:

```text
AUTOLab__failure__2023-07-07__Fri_Jul__7_10-15-57_2023__recordings__MP4__18026681
```

The DROID prediction uses the same released NCMV inference contract.

After downloading the released NCMV checkpoint and setting the base-model
path as described in the top-level README, reproduce the sample with:

```bash
python scripts/train/launch_v2v.py \
  configs/experiments/infer_ncmv_wan21_t2v14b_512x512x49.yaml \
  train.source_specs='[droid_autolab::video::assets/ncmv/droid_autolab_rgb_512x512x49.mp4]' \
  train.output_dir=outputs/ncmv_droid_autolab
```

The regenerated standalone prediction is
`outputs/ncmv_droid_autolab/droid_autolab_trackvid.mp4`; the corresponding
inspection strip is
`outputs/ncmv_droid_autolab/droid_autolab_strip_rgb_pred_trackvid.mp4`.
