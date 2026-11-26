# Try Track4D

**Start with saved results, then run a model.** The examples use real archived
predictions with exact inputs, checkpoint hashes and sampling metadata. Large
NPZ/MP4 files live on Hugging Face, not in Git. Downloads are pinned to the
immutable revision in [release.json](release.json) and verified with SHA256.

## Recompute metrics in two commands — CPU only

From the cloned repository root, with `numpy` and `huggingface_hub` installed:

```bash
python -m pip install numpy huggingface_hub
```

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
python scripts/download_examples.py metrics
python scripts/eval/replay_scoring_bundle.py --root data/examples/scoring --check
```

No Torch, GPU, Wan weights or video decoding is needed for this scoring path.
It downloads about 107 MiB of exact evaluated prediction/GT trajectories and
recomputes the metrics, including per-sequence and macro checks. It does
**not** just print saved scores and does **not** execute the model.

| MoT recovery1000 + STream3R | Sequences scored | All EPE ↓ / APD ↑ | Dynamic EPE ↓ / APD ↑ |
| --- | ---: | --- | --- |
| PStudio | 50/50 | 0.131079 / 0.857174 | 0.131079 / 0.857174 |
| PointOdyssey | 50/50 | 0.207819 / 0.804978 | 0.269120 / 0.715492 |
| DR/DS (`ds_mini`) | 50/50 | 0.228386 / 0.787086 | 0.167424 / 0.814129 |
| ADT | 49/50 | 0.116799 / 0.885367 | 0.067475 / 0.942978 |

Protocol: **49 frames, closed-form Sim(3)** fitted separately per sequence.
The scorer selects GT query-0-visible, in-bounds trajectories, samples dense
predictions at ratio-scaled rounded nearest pixels, and retains **all 49
timestamps**, including later occluded observations. There is no subsequent
visibility filtering. APD averages thresholds 0.1/0.3/0.5/1 m and is a fraction,
not percent. Dataset scores are sequence-macro means. Dynamic membership is
GT path length >0.01 m; its score fits its own Sim(3). ADT's sole accepted skip
is the known `Apartment_release_decoration_skeleton_seq139_8` with no query
support. The bundle includes every evaluated query, without further thinning
or quantization; it omits unscored dense pixels and RGB to keep replay small.

The archived historical scores and fresh CPU scores differ slightly in some
sequences. The manifest preserves those deltas explicitly. The table above
uses the fresh replay. VGGT/DA3 numbers elsewhere remain research references:
their old dense exports were cleaned up and are not included in this bundle.

The default `--check` tolerance remains **1e-6** for both metrics. The reference
bundle passes this check on the original AMD EPYC compute runtime. Different
CPU/BLAS kernels can change float32 Sim(3) alignment and APD threshold crossings.
On the Intel login runtime audited on 2026-11-26, the largest per-sequence
differences were 1.21e-5 EPE and 1.68e-4 APD; dataset-macro differences stayed
below 4.9e-6. For this explicitly bounded cross-CPU comparison, use:

```bash
python scripts/eval/replay_scoring_bundle.py --root data/examples/scoring --check \
  --epe-atol 2e-5 --apd-atol 2e-4
```

These options only control reference assertions. Payload SHA256 checks,
predictions, membership, alignment, thresholds and reported metrics stay
unchanged. APD tolerance is a fraction (2e-4 = 0.02 percentage points).

## Watch the examples

| Mode | Example | Input / expected output | Model and contract |
| --- | --- | --- | --- |
| **NCMV** | [Bear][ncmv-bear] | [Input][bear-input] → coordinate-color video | **Independent** T2V-14B step4000, 512×512, 50 steps, seed 42; full-frame stretch, no center crop |
| **NCMV** | [Cows][ncmv-cows] | Full input JPEGs, decoded tensor and MP4 in download | Same independent model; display restored to original aspect |
| **NCMV** | [Casual robot][ncmv-casual] | RGB on left, NCMV on right | Independent model; exact preprocessed square input |
| **NCMV** | [DROID robot][ncmv-droid] | RGB on left, NCMV on right | Independent model; exact preprocessed square input |
| **RTV** | [Boat][rtv-boat] | RGB / colorized assembled 3D tracks | Joint I2V-14B step5000, RTV readout; 256×448, 50 steps, seed 42, VGGT-Ω; no input-latent noise |
| **Reg** | [Bear][reg-bear] | RGB / native-camera tracks | MoT recovery1000, Wan2.2-5B; 288×512, five passes, 49 frames; no iterative sampling or GT fit |

The NCMV examples above are **not the joint model's NCMV output**. The
independent checkpoint is the same model used for the project-page NCMV
gallery. [page_ncmv_samples.json](page_ncmv_samples.json) indexes **18 existing
page samples**, with pinned preview URLs and verified local checkpoint /
resolution / sampling provenance. Sampling quality varies; coordinate colors
alone are not proof of accurate 3D tracking. These qualitative clips do not
replace benchmark evaluation.

The bear/cows reference gallery MP4s restore the source display aspect ratio
and play at 12 fps. Their raw decoded tensors and the inference commands use
**512×512**; new inference videos use 16 fps. Compare predictions on the model
grid rather than interpreting these display changes as a different model.

## Run inference yourself

Install Track4D and set the appropriate Wan base-model paths as described
in the [main README](../README.md). Adapters download automatically from the
model Hub. The base Wan models remain separate.

```bash
# Download only the modes you want (or use "all").
python scripts/download_examples.py ncmv rtv reg

# Independent 512×512 NCMV, 49 frames, 50 steps, no crop
python scripts/train/launch_v2v.py examples/infer_ncmv_bear.yaml

# Joint model's RTV readout, 49 frames, 50 steps
python scripts/train/launch_v2v.py examples/infer_rtv_boat.yaml

# Regression: recovery1000, all 49 frames through five anchored routes
python scripts/train/launch_v2v.py examples/infer_reg_bear.yaml
```

Outputs go to separate `outputs/examples/` directories. Expected raw outputs
are in `data/examples/demos/`: NCMV decoded tensors, RTV and Reg dense NPZs,
plus cameras/query pixels for Reg visualization. To redraw the saved Reg
prediction without loading Wan:

```bash
python scripts/mot/visualize.py \
  --prediction data/examples/demos/reg/bear/prediction.npz \
  --rgb_cache data/examples/demos/reg/bear/input/davis/bear.npz \
  --cameras data/examples/demos/reg/bear/cameras.npz \
  --output outputs/examples/reg_bear_preview.mp4
```

Re-running a model is distinct from saved-output scoring. Exact pixels can
depend on CUDA/attention versions; do not fit a new transform to claim model
parity. The RTV 50-step demo is qualitative and differs from the historical
one-step joint scorecard recipe documented in the main README.

## Try training with real train-split windows

```bash
python scripts/download_examples.py training
python scripts/train/launch_v2v.py examples/train_mot_debug.yaml
```

This two-GPU debug uses two real Kubric TRAIN windows at 11×288×512,
GT geometry conditioning and depth-derived visibility. It tests optimizer
plumbing, not benchmark generalization or the original eight-source recipe.
See [MOT_TRAINING.md](../docs/MOT_TRAINING.md) for the schema, objective,
training your own data and optimizer/RNG continuation.

[ncmv-bear]: https://huggingface.co/yslan/Track4D-2026/resolve/df7019c0163a168058116d54a136b3653f5bad34/release_examples/20261107/demos/ncmv/bear/ncmv.mp4
[bear-input]: https://huggingface.co/yslan/Track4D-2026/resolve/df7019c0163a168058116d54a136b3653f5bad34/release_examples/20261107/demos/ncmv/bear/input.mp4
[ncmv-cows]: https://huggingface.co/yslan/Track4D-2026/resolve/df7019c0163a168058116d54a136b3653f5bad34/release_examples/20261107/demos/ncmv/cows/ncmv.mp4
[ncmv-casual]: https://huggingface.co/yslan/Track4D-2026/resolve/df7019c0163a168058116d54a136b3653f5bad34/release_examples/20261107/demos/ncmv/casual/rgb_ncmv.mp4
[ncmv-droid]: https://huggingface.co/yslan/Track4D-2026/resolve/df7019c0163a168058116d54a136b3653f5bad34/release_examples/20261107/demos/ncmv/droid/rgb_ncmv.mp4
[rtv-boat]: https://huggingface.co/yslan/Track4D-2026/resolve/df7019c0163a168058116d54a136b3653f5bad34/release_examples/20261107/demos/rtv/boat/rgb_rtv.mp4
[reg-bear]: https://huggingface.co/yslan/Track4D-2026/resolve/df7019c0163a168058116d54a136b3653f5bad34/release_examples/20261107/demos/reg/bear/rgb_tracks.mp4
