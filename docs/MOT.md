# Mixture-of-Transformers tracking

**Model:** Wan2.2-TI2V-5B world expert + private full-depth motion expert.
**Reference weights:** recovery1000, `parent12750 → stable500 → recovery1000`.
**Scope:** portable model/forward/loss building blocks and cache-based inference.

This is the new MoT line, not the historical 14B RTV diffusion model or NCMV
color-video generator. Recovery1000 is a weights-only continuation chain;
optimizer/RNG state was reset at the warm-start boundaries. A local step number
is not the total number of optimization updates from scratch.

## Model design

| Component | Contract |
|---|---|
| World expert | Wan2.2-5B, 30 blocks, hidden width 3072; LoRA r1024 on Q/K/V/O and FFN layers |
| Motion expert | Private hidden width 1024, FFN width 4096, full 30-block depth; shared attention head count/dimension, private projections/norms/FFN |
| Pointmaps | Spatial 16×16 XYZ patch encoder, 3 → 128 → 48 channels, independent per frame; no geometry VAE |
| Attention | One joint softmax over world and repeated query-row tokens per block; **not tied transformer weights** |
| Readout | Motion taps 7/14/22/29 → Omega-DPT; spatial upsampling only |
| Outputs | Identity-linked residual plus separate confidence/visibility logits; query residual is **not hard-zeroed** |
| Inference | Clean framewise VAE RGB latents; regression timestep index -1; no noise draw, text CFG or iterative denoising |

The legacy `row_encoder="vae"` label means the query row consumes RGB latents
plus **patch-encoded geometry**. It does not mean pointmaps are VAE-encoded in
this model. Both expanded input projections consume 96 channels.

Given route-normalized query pointmap `a_q`, center `μ`, radius `r` and
normalized residual `δ_t`:

$$\widehat P_t=(a_q+\delta_t)r+\mu=A_q+r\delta_t.$$

The trainable master tensors in the motion/XYZ/DPT branches remain FP32;
BF16 autocast is applied at operators. A scoped parameter-free attention
adapter reproduces the reference Q/K/V autocast before FA2. Do **not** call
`model.bfloat16()` and silently change that precision contract.

The final world attention-output projection, cross-attention and FFN occur
after the last joint attention and cannot influence the motion readout. Their
14 LoRA tensors are frozen, matching the reference graph/checkpoint contract.
World Q/K/V remain active. Strict loading does not waive missing trained keys.

## Files and responsibilities

```text
track4d/mot/
├── model.py             # portable assembly, strict checkpoint load, forward
├── transformer.py       # private motion expert and joint attention
├── pointmap_encoder.py  # spatial-only normalized XYZ encoder
├── readout.py           # checkpoint-compatible residual/visibility adapter
├── dense_head.py        # ordinary package import; no sys.path tricks
├── vendor/              # isolated Omega-DPT implementation + original license
├── loss.py              # reference masked objectives/composition helpers
└── protocol.py          # cache resize, route normalization, 49-frame merge
scripts/mot/infer.py     # one entry point for small Gates and full replay
```

Core implementation provenance is the research revision
`69df42b8119a5978837f74306815cf28182355a1` (September 2026 MoT line).
The transformer, encoder, readout and losses retain reference tensor names and
math; package paths and orchestration are separated from research-only trainers.
The scoped DPT copy includes the separate visibility branch expected by these
weights and does not replace the older public RTV/NCMV vendor implementation.

Port parity can be checked against a saved native-coordinate reference with
`scripts/mot/check_reference.py`. It samples identical integer query pixels,
compares every timestamp/component and reports mismatches without any Sim3.
An all-close result for one clip is an implementation Gate, not reproduction
of all WorldTrack benchmark cells.

## Local weights and base assets

The recovery1000 adapter is hosted at
[`mot/track4d_mot_wan22_5b_recovery1000.safetensors`](https://huggingface.co/yslan/Track4D-2026/tree/main/mot)
in the same `yslan/Track4D-2026` repository as the RTV/NCMV adapters. The
public MoT inference YAML resolves it automatically through the Hub cache.
The file is an adapter, not a standalone base model. It contains **1,475
trainable tensors**: 588 Wan, 822 MoT, 62 DPT, and 3 XYZ encoder tensors.
Strict loading rejects missing trained branches, unexpected tensors and wrong
backbone topology. Wan2.1-14B and Wan2.2-A14B are not validated by this recipe.

To download and verify the released MoT adapter:

```bash
python scripts/download_checkpoints.py mot_recovery1000
```

This writes the adapter under `checkpoints/mot/` and checks its byte count and
SHA256 against `checkpoint_manifest.json`. The inference YAML uses the Hub
URI by default; to select a local copy, set `MOT_CHECKPOINT` to its path.

Supply these local paths (environment variables are path substitutions only;
the experiment itself is the versioned YAML):

```bash
export WAN22_ROOT=/path/to/Wan2.2-TI2V-5B
export WAN_T5_PATH=/path/to/models_t5_umt5-xxl-enc-bf16.safetensors
export WAN22_VAE_PATH=/path/to/Wan2.2_VAE.safetensors
export WAN_TOKENIZER_ROOT=/path/to/google/umt5-xxl
export MOT_CACHE_ROOT=/path/to/vggt_omega_worldtrack49
export ST4RTRACK_ROOT=/path/to/worldtrack_release
```

The DiT root must contain its three `diffusion_pytorch_model*.safetensors`
shards. The Wan2.2 base model, T5 encoder/tokenizer, VAE, geometry models, and
datasets are obtained separately; only the trained MoT adapter is hosted here.

## First inference Gate

```bash
python scripts/train/launch_v2v.py \
  configs/experiments/infer_mot_recovery1000_worldtrack49.yaml
```

Defaults select one sequence per subset and write to
`outputs/mot_recovery1000_gate/`. The entry point prints strict load counts,
then requires finite `(3,49,H,W)` predictions. It refuses an existing output
root rather than silently overwriting or reusing another checkpoint's output.
The contract records checkpoint/input hashes, exact frame routes and hardware.

Prepared cache keys:

| Key | Shape / meaning |
|---|---|
| `images` | `(49,3,H,W)`, floating RGB in [0,1] |
| `xyz_video_cond` | `(3,49,H,W)`, camera-0 XYZ divided by `common_scale` |
| `xyz_video_valid_mask` | `(1,49,H,W)`, supported geometry |
| `common_scale` | finite positive scalar; restored before route normalization |

RGB uses bilinear resize. XYZ uses validity-weighted bilinear resize, the mask
uses nearest resize and invalid XYZ is zeroed. Every route performs the exact
dense z-clamp (1e-6 to 80), 2–98% z-inlier selection, mean/max-radius
normalization and inverse normalization.

For qualitative DAVIS, place compatible caches in `<cache-root>/davis/` and
override `train.datasets=[davis] train.limit=3 train.score=0`. DAVIS has no
WorldTrack 3D GT in this workflow; do not report tracking EPE/APD from it.

### Native-camera video demos

The renderer follows TrackCraft-style colored point trails beside the RGB.
Provide a camera NPZ with `cameras_c2w: (49,4,4)`, `intrinsics: (49,3,3)` and
integer `query_xy: (N,2)`. Cameras must use the prediction's coordinate gauge;
intrinsics and query pixels must match its output raster.

```bash
python scripts/mot/visualize.py \
  --prediction outputs/mot_davis/davis/bear.npz \
  --rgb_cache data/davis/bear.npz --cameras data/davis/bear_cameras.npz \
  --output outputs/mot_davis/viz/bear.mp4
```

This writes an MP4, five-frame PNG contact sheet and JSON provenance. There
is **no GT, Sim3 fit or rescoring**. Positive-depth/in-frame support is not an
occlusion estimator; occluded points may remain drawn. Geometry reconstruction
and camera-cache preparation remain separate from this tracker.

## Full WorldTrack evaluation

```bash
python scripts/train/launch_v2v.py \
  configs/experiments/infer_mot_recovery1000_worldtrack49.yaml \
  train.limit=0 train.score=1 train.output_root=outputs/mot_vggt_worldtrack49

# Change only the prepared geometry backend for a paired DA3-L replay.
python scripts/train/launch_v2v.py \
  configs/experiments/infer_mot_recovery1000_worldtrack49.yaml \
  train.cache_root=/path/to/da3large_1p1_worldtrack49 \
  train.limit=0 train.score=1 train.output_root=outputs/mot_da3_worldtrack49
```

Each dataset must match its exact 50 GT filenames. Five short routes cover all
49 frames; every route begins at frame 0. Frame 0 is averaged five times;
every other frame occurs once. No per-window alignment is fitted.

Primary scorer: GT query-0-visible trajectories, ratio-scaled rounded nearest
query pixels, all their 49 timepoints, one closed Sim3 over all observations.
There is **no per-frame visibility filtering of that fit**. APD averages
thresholds 0.1/0.3/0.5/1 m. Dynamic-only scoring can fit its own Sim3 and is not
a fixed-transform partition of the all-track score. Do not substitute old
full-GT-visible, query-only or RANSAC protocols.

PStudio/PO/DR each have 50 scored clips. ADT has 49; the sole accepted skip is
`Apartment_release_decoration_skeleton_seq139_8`, with no valid query support.
`ds_mini` is the historical artifact label for DR/DS.

## Research reference scorecard

Each cell: **EPE ↓ / APD ↑**. These are the verified research-runtime results,
not a claim that this new portable release has rerun all 400 predictions.
Public-port GPU/parity validation is recorded separately in [VALIDATION.md](VALIDATION.md).

| Backend | Tracker | PStudio | PO | DR / DS | ADT |
|---|---|---|---|---|---|
| VGGT-Omega | **MoT recovery1000** | **.094689 / .915484** | **.412663 / .666821** | .225683 / .777704 | .093282 / .923042 |
| VGGT-Omega | TrackCraft3R official replay | .101685 / .903116 | .436972 / .652380 | **.223910 / .778263** | .093480 / .924508 |
| DA3-LARGE-1.1 | **MoT recovery1000** | **.126997 / .862485** | **.353616 / .661646** | **.283627 / .718215** | **.140018 / .849776** |
| DA3-LARGE-1.1 | TrackCraft3R official replay | .134718 / .849138 | .522356 / .506448 | .285925 / .713356 | .400174 / .618688 |

Backend sensitivity is shared by both systems: external anchor errors remain
in absolute trajectories. PO/DR have substantial GT-query-geometry oracle
headroom, while PStudio mixes geometry and motion limitations. Three targeted
DA3/ADT failures additionally locate TrackCraft3R's spurious static-point
motion inside single windows; this is not proof of a VAE-specific cause.

## Training and extension boundaries

The research model was trained on 11-frame windows with hybrid 288×512,
384×384 and 512×288 canvases, camera-first mean/radius normalization,
dynamic-weighted pointmap supervision and a separate visibility objective.
The recovery lineage expanded the data mix and reset optimizer/RNG at warm
starts. Training used a GT query anchor in the absolute pointmap objective;
deployment uses supplied backend geometry. That mismatch is a limitation,
not an extra inference-time oracle or a correction silently added here.

`MoTTracker.forward()` and `loss.py` provide trainable building blocks. The
historical multi-source curriculum is not reconstructed here. A separate
[prepared-window trainer](MOT_TRAINING.md) supports supervised continuation
and optimizer/RNG checkpoints; see [validation status](VALIDATION.md).
Do not point the old RTV training YAML at MoT or equate this continuation
with reproducing recovery1000.

## Development checklist

1. Start from `model.py` and the strict 1,475-tensor load, not an RTV/NCMV
   adapter. Keep module names if existing MoT checkpoints must remain loadable.
2. Use `protocol.py` as the inference boundary. Changes to resize, support,
   pointmap normalization or merge rules need their own explicit experiment.
3. Check new modules with tiny private-expert forward/backward tests first,
   then real local-checkpoint GPU inference. Preserve FP32 custom masters and
   the final-world-tail freeze; do not hide disconnected trainable parameters.
4. Use native-coordinate saved-output parity for refactors. Do not fit a new
   similarity transform to make a port appear equivalent.
5. Register a separate YAML for new training/data/loss designs and validate
   the actual optimizer step, frozen gradients and exact-resume behavior before
   advertising a production trainer.
6. Select models from separate PStudio, PO and DR/DS scores. ADT is secondary;
   DAVIS videos and Kubric plumbing tests are not model-selection evidence.

See [third-party notices](../THIRD_PARTY_NOTICES.md) before redistribution;
the Omega head retains its own noncommercial research terms.
