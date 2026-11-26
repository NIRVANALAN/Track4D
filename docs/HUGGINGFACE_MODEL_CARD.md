---
license: apache-2.0
library_name: diffusers
pipeline_tag: video-to-video
tags:
  - video
  - tracking
  - 3d
  - wan
---

# Track4D: Representing Dense 3D Tracking for Video Diffusion Models (NeurIPS 2026)

[Paper (arXiv 2611.15287)](https://arxiv.org/abs/2611.15287) ·
[Project page](https://nirvanalan.github.io/projects/track4d) ·
[Code](https://github.com/NIRVANALAN/Track4D)

Model adapters and evaluation assets for Track4D, which reads dense 3D tracks out
of a video diffusion model. The repository holds three model lines, matching the
paper: **Track4D-RTV** (Wan2.1-I2V-14B), **Track4D-NCMV** (Wan2.1-T2V-14B) and
**Track4D-Reg** (Wan2.2-TI2V-5B plus a motion expert; called *MoT* in the code and
in the file names below). Their checkpoints are not interchangeable.

## Model adapters

| File | Model and intended use |
|---|---|
| `mot/track4d_mot_wan22_5b_recovery1000.safetensors` | Track4D-Reg (MoT) recovery1000 adapter for Wan2.2-TI2V-5B; dense RGB + geometry tracking. Contains 1,475 trained tensors (588 Wan, 822 MoT, 62 DPT, 3 XYZ encoder). It is not a standalone base model and contains no optimizer state. |
| `ncmv/wan21_t2v_14b_512x512x49_lora_r64_step4000.safetensors` | Track4D-NCMV: NCMV-only Wan2.1-T2V-14B adapter, native 512 × 512 × 49. |
| `rtv/joint_rtv_ncmv_wan21_i2v_14b_lora_r64_step5000.safetensors` | Track4D-RTV: joint RTV + NCMV Wan2.1-I2V-14B adapter, trained with 49-frame diverse-resolution data. |
| `rtv/rtv_only_noqi_wan21_i2v_14b_lora_r64_step9000.safetensors` | Track4D-RTV: RTV-only/noQI Wan2.1-I2V-14B adapter, trained with 49-frame diverse-resolution data. |

The Track4D-Reg recovery1000 adapter SHA256 is
`adb6584dee2d640c299dc8b9fc84ae1377ad46ba6a977960c55536dd7ca5bc26` and its
size is 7,129,090,808 bytes. The exact byte sizes and hashes for all released
adapters are in [`checkpoint_manifest.json`](checkpoint_manifest.json).

## Track4D-Reg (MoT) inference

The public GitHub repository includes the strict model loader, inference
protocol, and versioned config. With the separately obtained Wan2.2-TI2V-5B
base model, T5 encoder/tokenizer, VAE, and prepared geometry cache installed,
the config resolves the MoT adapter from this repository automatically:

```bash
python scripts/train/launch_v2v.py \
  configs/experiments/infer_mot_recovery1000_worldtrack49.yaml
```

Set `MOT_CHECKPOINT=/path/to/local.safetensors` to override the hosted adapter
with a local file. The strict loader verifies the trained topology. Model
design, evaluation protocol, and limitations are documented in
[`docs/MOT.md`](https://github.com/NIRVANALAN/Track4D/blob/main/docs/MOT.md).

Wan base models, geometry models, and datasets are obtained separately.
The MoT Omega-DPT component retains its upstream FAIR Noncommercial Research
License; see [`third_party/`](https://github.com/NIRVANALAN/Track4D/tree/main/track4d/mot/vendor)
in the code repository. The Track4D code and adapters are released under
Apache-2.0, except for these third-party components, which keep their own terms.
This Hub adapter does not grant rights to redistribute
or use third-party base models beyond their own terms.

## Track4D-RTV/NCMV evaluation assets

The code repository downloads each group selectively with
`scripts/download_eval_assets.py`:

- `evaluation/worldtrack_release/`: 208 benchmark input/GT NPZ files.
- `evaluation/stream3r_short256_49f/`: 200 aligned RGB/geometry NPZ files for
  the stable RTV replay.

For the released WorldTrack RTV scorecard, `short256` is both the aligned
membership and the short-side-256 Stream3R scaffold contract. ADT uses
256 × 256; PO, PStudio, and DS/DR preserve landscape aspect and use the
448 × 256 model bucket. Joint RTV+NCMV uses one denoising step; RTV-only uses
50. Exact replay uses base seed 42 plus the global video index over the fixed
ADT, PO, PStudio, DS/DR order.

The joint RTV+NCMV model is a continuation from RTV-only. Its historical score
improvement describes the complete two-stage recipe and is not an isolated
causal estimate of the NCMV loss.

Dataset-specific redistribution terms remain separate from the Track4D code
license. Historical NPZ files can contain provenance-only source path strings;
evaluation uses only their embedded arrays.
