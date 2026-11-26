# Reproducibility record

## Checkpoint provenance

The public manifest records byte size and SHA256 for every adapter. The NCMV checkpoint is the Wan2.1-T2V-14B 512 x 512 x 49 curriculum checkpoint at optimizer step 4000. The two RTV artifacts are historical Wan2.1-I2V-14B rank-64 checkpoints: RTV-only/noQI step 9000 and its joint RTV+NCMV continuation at step 5000.

The joint model was warm-started from RTV-only and then continued with the multimodal target. Consequently, its gain is evidence for the complete two-stage recipe, not a single-variable estimate of NCMV supervision.

## Historical WorldTrack protocol

- Input: RGB plus Stream3R point-map scaffold.
- Membership/scaffold: aligned four-subset 49-frame `short256` set and the Stream3R cache computed from short-side-256 benchmark videos. ADT is square; PO, PStudio, and DS/DR preserve a landscape raster.
- Model output resolution: `diverse_resolution: true` with supported buckets `256 x 256` and `448 x 256`.
- Sampling: CFG 1 and sigma shift 5; one denoising step for joint RTV+NCMV, 50 steps for RTV-only.
- Randomness: base seed 42 plus the global video index over the fixed ADT, PO, PStudio, DS/DR order (`seed_scope: global`). With 50 clips per subset, the equivalent sharded base seeds are 42, 92, 142, and 192.
- Representation: query-frame-0 residual, zero-centered signed-log normalization, K=3.
- Alignment: closed Sim3.
- Subsets: PO, ADT, PStudio, and historical `DS`/`ds_mini` (the project DR/DS naming mapping).

| Subset | Joint all EPE | Joint all APD | RTV-only all EPE | RTV-only all APD | Joint dynamic EPE | Joint dynamic APD | RTV-only dynamic EPE | RTV-only dynamic APD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PO | 0.2176 | 0.7901 | 0.2225 | 0.7851 | 0.2856 | 0.6931 | 0.2891 | 0.6908 |
| ADT | 0.1151 | 0.8889 | 0.1164 | 0.8867 | 0.0666 | 0.9466 | 0.0715 | 0.9390 |
| PStudio | 0.1511 | 0.8240 | 0.1610 | 0.8093 | 0.1511 | 0.8240 | 0.1610 | 0.8093 |
| DS/DR | 0.2379 | 0.7748 | 0.2391 | 0.7724 | 0.1861 | 0.7850 | 0.1886 | 0.7813 |
| Mean | 0.180425 | 0.819450 | 0.184750 | 0.813375 | 0.172350 | 0.812175 | 0.177550 | 0.805100 |

To regenerate predictions, run each RTV inference YAML with `train.limit=0`. To score saved predictions without rerunning the model:

```bash
ST4RTRACK_DATA_ROOT=/path/to/worldtrack_release \
DATASETS='adt_mini po_mini pstudio_mini ds_mini' \
NUM_FRAMES_TRACK=49 \
bash scripts/eval/run_worldtrack_metrics.sh /path/to/preds
```

The [release validation report](VALIDATION.md) records parser checks, checkpoint integrity, H200 smoke tests, and metric replay results.
