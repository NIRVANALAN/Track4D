# Release validation

## 2026-11-26: release re-audit

40 tests pass, the 12 public configurations parse, all 321 hosted assets match
their SHA256, the CPU metric replay passes (strict on the original AMD runtime,
with explicit tolerances on Intel), and a fresh wheel builds.

## 2026-11-07: training, examples and CPU metric replay

Checked on two A100s: MoT optimizer and checkpoint resume, fresh 50-step
independent NCMV and RTV sampling, full-dense Reg parity, 39 passing tests, and
CPU re-scoring of Hub-downloaded saved predictions without Torch. The historical validation records below
retain their original scope and dates.

## MoT extension — 2026-10-09; Hub checkpoint release — 2026-10-11

The new portable MoT line is validated separately from the older RTV/NCMV
release below. The public recovery1000 adapter is hosted in the same
Hugging Face repository and is resolved by the default MoT inference config.

- Full public test suite: **32 passed**, including the native-camera
  projection/MP4 renderer, exact inactive-tail freeze and no-refit parity checker.
- CPU checks include real private-expert forward/backward, nonzero gradients
  in both experts, spatial-only XYZ encoding, readout tensor topology,
  normalization inversion and exact 49-frame route membership.
- The direct Hydra launcher's parse-only Gate and focused compilation passed.
  Existing RTV/NCMV launch defaults remain on their prior Accelerate path.
- The local-only config contract exposed a missing offline flag, fixed before
  acceptance. A tiny real forward exposed the old/new Wan `patchify` API
  difference; the MoT module now uses the identical patch Conv3d explicitly.
- Wheel build passed; the archive includes MoT modules and the upstream
  Omega-DPT license resource. Repository scripts/YAMLs are still run from the
  cloned checkout rather than installed as wheel command-line executables.
  The final checked wheel was 1,071,382 bytes, SHA256
  `fc0db6c1de79be8fcc8419e5c760bbb8c33b473664826eb57074edc837066dd4`.
- **A100 real-model inference passed:** recovery1000, DAVIS bear, 288×512,
  all five routes / 49 frames; finite float32 `(3,49,288,512)` output. The
  corrected inference step completed with exit code 0 in 14m49s, including
  initialization on a shared allocation. This is not a throughput measurement.
- **Native-coordinate reference parity passed:** 364 identical integer query
  pixels × 49 frames × XYZ, zero mismatched elements, **maximum absolute error
  0.0** and RMSE 0.0. No alignment, refit, geometry oracle or tolerance widening
  was used. This checks all sampled query outputs, not every dense pixel or all
  benchmark sequences. Historical scores in README/MOT.md are not a new full
  benchmark replay of this port.
- The first A100 initialization attempt rejected 14 omitted, objective-inactive
  final-world-tail LoRA tensors. The port now freezes the same reference
  branches, with an exact 14-name regression test; missing *active* trainable
  tensors still fail strict loading. That setup failure produced no prediction
  and is not counted as a passed GPU Gate.
- No production MoT multi-source training, optimizer/exact-resume GPU Gate,
  or full public-port 400-prediction benchmark has been claimed.

Reference demo replay also completed with exit code 0: latest-saved step-13750
and best-evaluated recovery1000 × DAVIS bear/camel/cows, six finite outputs.
Every MP4 was decoded as 49 H.264 frames, 1024×340. The reference replay took
54m36s, including two model initializations; the user-owned allocation was
shared with unrelated jobs. Both own GPU steps exited, and no unrelated job
was stopped.

The verified recovery1000 local adapter SHA256 is
`adb6584dee2d640c299dc8b9fc84ae1377ad46ba6a977960c55536dd7ca5bc26`.
Dense prediction NPZ SHA256 is
`2ff78e03e7d45901d6e154cb7a04f0f1a2bf987d3e81e16f80f062a5812b885a`
(includes all dense pixels); reference sparse NPZ SHA256 is
`28556162b20c6bee6cc92dbd23ebd2d03e7c43df3dc6ef92ace2e0ac2be54dc0`.
Large predictions, caches and weights remain outside Git. Small reference
preview GIFs include their checkpoint/protocol provenance in assets/docs/README.md.

The recovery1000 adapter was uploaded to `yslan/Track4D-2026` as
`mot/track4d_mot_wan22_5b_recovery1000.safetensors`. The artifact upload commit
is `ed91d09cb55e8fd4e278b0ac1ebd6c09b09b34e8`; the model-card update is
`45cc8225c0bd5049f3839f5d29986d9d5ec8cf4c`; the checkpoint-manifest update is
`cae249d4fa74789abd0083e5feebcdeb4523904a`. The Hub LFS SHA256 is
`adb6584dee2d640c299dc8b9fc84ae1377ad46ba6a977960c55536dd7ca5bc26` and the
stored size is 7,129,090,808 bytes. Resolving the public `hf://` URI downloaded
the file into the Hub cache; its byte count and full SHA256 matched the local
source. Header inspection confirmed 1,475 tensors (586 block LoRA tensors,
2 patch-embedding tensors, 822 motion-expert tensors, 62 Omega-DPT tensors,
and 3 XYZ-encoder tensors). It contains no optimizer state or Wan2.2 base
weights. The public MoT config defaults to this URI, and the tested
`MOT_CHECKPOINT` environment override still selects a local adapter path.

### Historical RTV/NCMV release validation

**Validation date:** 2026-08-13

This report records checks run against the public Track4D release. Generated predictions and cluster logs remain outside the Git release; only the reproducible configs, evaluator, and this summary are committed.

## Checkpoint integrity

All three adapters were uploaded to [yslan/Track4D-2026](https://huggingface.co/yslan/Track4D-2026) and checked against the local source artifacts.

| Adapter | Bytes | SHA256 |
|---|---:|---|
| NCMV step 4000 | 613,530,920 | `602325eeb842d053f9479b2a54d9b79341c78bfe388fd2228b9ebf4a816976a8` |
| Joint RTV+NCMV step 5000 | 615,026,176 | `6359b910008231a6ea2c035b2ae9e1b583120f7ed45c1bd5ac906c366c7e163a` |
| RTV-only/noQI step 9000 | 615,015,936 | `334cc7dc899247eb6acf7f232a442f9ae9adae9d3c0486700a8c6aa662afe112` |

The manifest/Python contract test also requires all three artifacts, exact byte sizes, and 64-character SHA256 values.

## Static and packaging gates

- `pytest -q`: 22 passed (four upstream Triton deprecation warnings only).
- All six stable YAMLs passed the
  OmegaConf-to-argparse parse-only gate.
- `python -m compileall` passed over `diffsynth`, `examples`, `scripts`, `third_party`, `track4d`, and `tests`.
- Core imports passed for the release package, checkpoint registry, seed helper, and Wan V2V pipeline.
- `pip wheel --no-deps --no-build-isolation .` produced
  `track4d-0.1.0-py3-none-any.whl` (282 files; 1,034,275 bytes; SHA256
  `791d067ea5511962cbd9b6d3b051ebac24cdca24c4263dd948b227181b118d99`).
  The importable Track4D/DiffSynth packages are in the wheel; experiment YAMLs
  and repository entry-point scripts are intentionally run from the cloned
  checkout documented in the README.
- Installing that wheel into an empty target directory preserved the direct
  Torch/TorchVision/typing-extensions metadata and the Aria vignette package
  resource, and the Track4D, DiffSynth, and bundled ST4R imports passed with
  the documented FA2 provider guard.
- The Git candidate tree passed whitespace, private-path, credential-pattern, external-symlink, and unexpectedly-large-tracked-file checks.

## Real-model GPU smoke tests

Both inference gates loaded the real Wan2.1-14B base and the released LoRA
adapter with FlashAttention 2 on one H200.

| Gate | Slurm job | Result | Output check |
|---|---:|---|---|
| Joint RTV+NCMV step 5000 | 4288 | completed in 9m53s | `pred_track` is finite float32 with shape `(49, 256, 256, 3)`; normalized RTV and NCMV tensors are finite float16 with shape `(3, 49, 256, 256)` |
| NCMV step 4000 | 4296 | completed in 6m03s | H.264 prediction is 5 frames at 256 x 256; RGB/prediction strip is 5 frames at 512 x 256 |

The first NCMV attempt (job 4291) correctly failed because the release entry point did not yet accept an MP4 source. MP4 decoding, center-crop/resize, and short-video padding were moved into a lightweight tested source module; the replacement job 4296 then passed. That initial failure is not treated as model evidence.

### Real training/optimizer gate

The public joint RTV+NCMV YAML was also run on one 80 GB A100 with
`max_train_steps=1`, batch size one, and gradient accumulation two. The gate
constructed the complete 100,000-sample virtual mixture, loaded the
Wan2.1-I2V-14B base and RTV-only step-9000 warm start, completed two
microbatches, and performed one optimizer update. It wrote a
615,026,176-byte `step-1.safetensors` with 803 tensors. Comparing the output
with the warm start found a nonzero LoRA-B update (first checked maximum
absolute delta `2.3841858e-7`).

The gate was intentionally repeated until the public contract itself passed.
The first attempt rejected a metadata-only TartanAir mirror with zero
underlying sequences; the data documentation now requires the complete frame
tree. The second loaded the dataset and 14B model but exposed a missing
explicit tokenizer path in both RTV train YAMLs. Both configs now pin the
local I2V tokenizer, pass their one-rank parser gates, and the third run
completed the optimizer step. Neither failed setup attempt is counted as GPU
training evidence.

## WorldTrack RTV replay

The source scorecard predated the public config system, so exact replay required recovering defaults from the historical launcher and inference revision. The recovered contract is:

- fixed dataset order ADT, PO, PStudio, DS/DR and base seed 42 plus global video index;
- historical 49-frame `short256` membership and aspect-preserving Stream3R scaffold, bucketed to 256 x 256 for ADT and 448 x 256 for landscape subsets;
- CFG 1, sigma shift 5, signed-log K=3 residual prediction, and closed-Sim3 scoring;
- one denoising step for joint RTV+NCMV and 50 steps for RTV-only.

The public configs and contract tests encode these checkpoint-specific settings. A square-cache/fixed-square replay was explicitly tested and rejected: it preserved ADT but severely degraded the landscape subsets, confirming that the aspect-preserving short256 scaffold is load-bearing.

The release also supports deterministic `start_index`/`end_index` replay
shards. Stable global and per-dataset indices are attached before slicing, and
a regression test verifies that sharded seeds are identical to an unsliced
run.

The complete joint step-5000 replay produced 50 predictions per subset. The
evaluator used 49 ADT sequences because one sequence had no valid tracking
points; it used all 50 sequences for each other subset. Differences below are
replay minus the recovered historical scorecard.

| Subset | All EPE | Delta | All APD | Delta | Dynamic EPE | Delta | Dynamic APD | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PO | 0.217917 | +0.000317 | 0.789982 | -0.000118 | 0.285472 | -0.000128 | 0.693053 | -0.000047 |
| ADT | 0.115058 | -0.000042 | 0.888940 | +0.000040 | 0.066811 | +0.000211 | 0.946138 | -0.000462 |
| PStudio | 0.148084 | -0.003016 | 0.827814 | +0.003814 | 0.148084 | -0.003016 | 0.827814 | +0.003814 |
| DS/DR | 0.237563 | -0.000337 | 0.775318 | +0.000518 | 0.186727 | +0.000627 | 0.784015 | -0.000985 |
| Mean | 0.179655 | -0.000770 | 0.820514 | +0.001064 | 0.171773 | -0.000577 | 0.812755 | +0.000580 |

The RTV-only step-9000 replay also produced 50 predictions per subset, with
the same one-sequence ADT evaluator skip. Its 50-step replay results are:

| Subset | All EPE | Delta | All APD | Delta | Dynamic EPE | Delta | Dynamic APD | Delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| PO | 0.217113 | -0.005387 | 0.791034 | +0.005934 | 0.285198 | -0.003902 | 0.695859 | +0.005059 |
| ADT | 0.116672 | +0.000272 | 0.887279 | +0.000579 | 0.074286 | +0.002786 | 0.936057 | -0.002943 |
| PStudio | 0.160765 | -0.000235 | 0.809036 | -0.000264 | 0.160765 | -0.000235 | 0.809036 | -0.000264 |
| DS/DR | 0.241483 | +0.002383 | 0.769860 | -0.002540 | 0.190072 | +0.001472 | 0.778486 | -0.002814 |
| Mean | 0.184008 | -0.000742 | 0.814302 | +0.000927 | 0.177580 | +0.000030 | 0.804860 | -0.000240 |

Both scorecards are reproduced at the decision level: every four-subset mean
differs from the historical record by less than `0.0011`, and the joint model
retains the reported advantage over RTV-only on both mean all-point EPE and
mean all-point APD. The per-subset values above are the authoritative public
replay output; the rounded historical table remains in
[`REPRODUCIBILITY.md`](REPRODUCIBILITY.md).

The scorecard is descriptive: joint step 5000 is a continuation from RTV-only step 9000, not a single-variable NCMV-loss ablation. `ds_mini` is the preserved artifact label for the project's DS/DR naming.
