# Training data and sampling contracts

This document describes the dataset mixtures in the **committed public
configs**. It does not claim to describe newer private experiments that are not
yet represented by a YAML in this repository. Dataset licenses and
redistribution terms remain separate from the Track4D code license.

## Public dataset sources

| Track4D name | Upstream data and documentation | Track4D use |
|---|---|---|
| PointOdyssey (PO) | [project and download page](https://pointodyssey.com/), [generation code](https://github.com/y-zheng18/point_odyssey) | Dynamic 3D tracks |
| Dynamic Replica (DR) | [project and licensed download](https://dynamic-stereo.github.io/), [loader/download code](https://github.com/facebookresearch/dynamic_stereo) | Dynamic 3D tracks |
| TartanAir | [dataset page](https://theairlab.org/tartanair-dataset/), [download tools](https://github.com/castacks/tartanair_tools) | Static-camera-coordinate tracking supervision |
| Kubric MOVi-F / Kubric49 | [Track4D MOVi-F-49 package](https://huggingface.co/datasets/yslan/Kubric-Movi-F-49), [upstream Kubric](https://github.com/google-research/kubric) | NCMV pairs and RTV dynamic clips |

The URLs above provide the upstream data, download instructions, or the
prepared Kubric49 release. Track4D-specific preprocessing still defines the
49-frame sample, camera convention, annotation indexing, and optional Wan2.1
latent cache. Dynamic Replica requires accepting its license on the official
project page. Check every upstream license before downloading or
redistributing data.

## How mixture weights are interpreted

The CUT3R-style data expressions use `N @ Dataset(...)`. `N` sets that
dataset's virtual length. The virtual datasets are concatenated and shuffled,
so the expected source probability is `N / sum(N)`; `N` is **not** the number
of source videos or frames. `ResizedDataset.set_epoch()` deterministically
reshuffles the underlying valid samples and repeats them only when needed to
fill the requested virtual length.

## Released NCMV training

Config: [`train_ncmv_wan21_t2v14b_512x512x49.yaml`](../configs/experiments/train_ncmv_wan21_t2v14b_512x512x49.yaml)

| Source | Cached clips | Effective mix |
|---|---:|---:|
| Kubric49 paired RGB/NCMV | 5,636 | 100% |

The trainer reads precomputed paired Wan2.1 latents. Each sample contains
matched source RGB and target NCMV tensors for one 49-frame, 512 x 512 clip.
Set `NCMV_LATENT_ROOT` to the cache root. VAE encoding and text encoding are
outside the training hot path; the fixed prompt embedding is cached once.

NCMV inference does not require latent caches. Supply an MP4, frame directory,
or Stream3R NPZ through `train.source_specs` using `label::video::...`,
`label::frames::...`, or `label::npz::...`.

## Released RTV-only and joint RTV+NCMV training

Data config: [`rtv_joint_kubric_tartanair_49f.yaml`](../configs/data/rtv_joint_kubric_tartanair_49f.yaml)

Both stable RTV training YAMLs use the same 100,000-sample virtual mixture:

| Source | Virtual samples | Effective mix | Sampling contract |
|---|---:|---:|---|
| Kubric 81/82-frame preprocessing | 40,000 | 40% | Random contiguous 49-frame window |
| Kubric49 preprocessing | 40,000 | 40% | Fixed 49-frame sequence |
| TartanAir | 20,000 | 20% | Static residual/track-video target |

Set `KUBRIC81_ROOT`, `KUBRIC49_ROOT`, `KUBRIC81_PRELOAD_ROOT`,
`KUBRIC49_PRELOAD_ROOT`, and `TARTANAIR_ROOT`. The Kubric preload roots hold
the Track4D frame-0-colorized target cache; they are not upstream Kubric
directories. `TARTANAIR_ROOT` must contain the complete RGB, depth, and camera
frame tree, not only pre-calculated index files. The loader rejects a virtual
source whose underlying dataset is empty.

## RTV inference and metrics

`ST4RTRACK_ROOT` points to the WorldTrack release with subset folders such as `po_mini`, `adt_mini`, `pstudio_mini`, and `ds_mini`. `STREAM3R_PRED_ROOT` points to matching Stream3R exports. Each Stream3R NPZ must provide RGB images and world-point predictions; each output NPZ contains `pred_track` with shape `(T,H,W,3)`.

Exact scorecard replay requires the Stream3R exports computed from the short-side-256 benchmark MP4s. Verify `images` and `xyz_video_cond` are square for ADT and retain the native landscape raster for PO, PStudio, and DS/DR. The inference loader then selects the supported `256 x 256` or `448 x 256` bucket without collapsing all subsets to a square.

The evaluator preserves the historical `ds_mini` artifact label. Project records refer to the same primary benchmark as DR/DS; this release does not silently rename files.

Dataset licenses and redistribution terms are separate from this code release.
