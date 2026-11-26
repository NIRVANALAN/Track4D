# MoT supervised fine-tuning

`scripts/mot/train.py` fine-tunes the released recovery1000 adapter with an
explicit prepared-window dataset. It updates world LoRA/input projection,
the private motion expert, XYZ encoder and Omega-DPT. Base Wan weights, VAE
and text encoder remain frozen. This is a new supervised continuation, **not
a reconstruction of the historical eight-source recovery1000 curriculum**.

## Prepared data

Set `MOT_TRAIN_MANIFEST` to a JSON file:

```json
{
  "schema": "track4d-mot-window-v1",
  "split": "train",
  "coordinate_system": "camera_first",
  "samples": ["window000.npz", "window001.npz"]
}
```

Paths are relative to the manifest. Every NPZ contains:

| Key | Shape | Meaning |
| --- | --- | --- |
| `rgb` | 11 × 3 × H × W | float RGB in [0,1] |
| `geometry` | 3 × 11 × H × W | supplied scene XYZ, in first-camera gauge |
| `target` | 3 × 11 × H × W | absolute query-indexed trajectories; each raster location always refers to the same frame-0 point |
| `valid` | 11 × H × W | binary XYZ supervision support |
| `visible` | 11 × H × W | binary visibility of each query trajectory |
| `visibility_known` | 11 × H × W | where visibility labels are known |
| `frame_ids` | 11 | strictly increasing temporal IDs; identify window-local IDs explicitly in source metadata |

H,W must be divisible by 32. Geometry and targets must share a gauge. No
implicit resize, camera transform or correspondence construction occurs in
training. A per-frame visible-surface depth map is **not** a trajectory
target. Supported trajectories must have a valid GT query anchor. Do not
use benchmark clips for training.

For a small real-data plumbing test:

```bash
python scripts/mot/prepare_kubric.py \
  --root /path/to/train_preprocessed_49frames \
  --output data/mot_train --samples 2
```

The exporter uses the existing Kubric **train** loader, **GT geometry** as
conditioning, and GT-depth-derived visibility (projection agreement within
3% relative depth). It records source labels and window-local frame order.
This is an optimizer diagnostic, not the historical backend-conditioned
mixture or evidence of generalization. Run export on a GPU compute node,
not a login node. Write a new output directory each time.

## Objective and launch

Geometry uses the inference depth-clamp / percentile mean-radius helper.
Targets use that same transform. Loss-side composition is
`GT_query + predicted_residual`; deployment still uses
`supplied_query + predicted_residual`. Confidence uses the existing
exp-plus-one likelihood, with explicit dynamic weighting and visibility BCE.
There is no training-time Sim(3) fit. A confidence likelihood can be negative
because of its log-confidence term; finite gradients matter more than its sign.

The YAML sets confidence alpha 0.2, dynamic multiplier 10, normalized-motion
threshold 0.05, visibility weight 1, AdamW LR 1e-5, clipping 1, batch 1 per
GPU and no gradient accumulation. These are **portable continuation defaults**,
not the historical learning-rate schedule. RGB uses the frozen framewise
Wan2.2 VAE; the tracker uses clean-latent regression, not diffusion sampling.
Gradient checkpointing is enabled. One persistent DataLoader iterator consumes
deterministically shuffled epochs without recreating workers at boundaries.

Set Wan2.2 model paths as in [MOT.md](MOT.md), then:

```bash
python scripts/train/launch_v2v.py \
  configs/experiments/train_mot_prepared_windows.yaml

# Real-model debug on two GPUs
python scripts/train/launch_v2v.py \
  configs/experiments/train_mot_prepared_windows.yaml \
  train.max_steps=3 train.save_every=3 train.output_root=outputs/mot_debug
```

The default uses two-rank Accelerate/DDP, BF16 autocast and
`find_unused_parameters=False`. The known 14 inactive final-world-tail LoRA
tensors stay frozen. The first backward rejects disconnected/nonfinite/zero
gradient groups and gradients on frozen weights. Logs report optimizer steps,
data wait and peak VRAM. Make sure `CUDA_HOME` points to a CUDA toolkit with `nvcc`, activate conda
and export the checkout root on PYTHONPATH before launching in your allocation.

## Checkpoint and resume

Each `step-XXXXXX/` contains inference-compatible `adapter.safetensors` and
per-rank `state_rankN.pt` (optimizer, step, data hashes and Python/NumPy/Torch/
CUDA RNG). Only load trusted local optimizer files. Base weights are excluded.

```bash
python scripts/train/launch_v2v.py \
  configs/experiments/train_mot_prepared_windows.yaml \
  train.resume=outputs/mot_debug/step-000003 \
  train.max_steps=4 train.output_root=outputs/mot_resume
```

Resume requires identical data bytes/paths, world size and objective/optimizer
settings. The deterministic sampler restarts at the next consumed window.
Use a new output directory and a final step greater than the checkpoint step.
For a weights-only warm start, set `train.checkpoint` instead. Optimizer files
are large and are not uploaded with public adapters.

See [VALIDATION.md](VALIDATION.md) for the validation status.
