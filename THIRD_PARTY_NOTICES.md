# Third-party notices

Track4D uses and adapts components from the following projects. Their original licenses and model terms continue to apply:

- [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio), Apache-2.0; the license text is included at [`third_party/licenses/DIFFSYNTH_APACHE-2.0.txt`](third_party/licenses/DIFFSYNTH_APACHE-2.0.txt).
- [Wan](https://github.com/Wan-Video/Wan2.1); base model weights are not redistributed by this repository.
- [CUT3R](https://github.com/CUT3R/CUT3R) and DUSt3R-derived dataset utilities. Files under `diffsynth/data/stream3r/dust3r/datasets_cut3r/` retain CUT3R's CC BY-NC-SA 4.0 terms; see [`CUT3R_CC-BY-NC-SA-4.0.txt`](third_party/licenses/CUT3R_CC-BY-NC-SA-4.0.txt).
- [STream3R](https://github.com/NIRVANALAN/STream3R) for the reconstructed point-map scaffold used by RTV experiments; files under `diffsynth/data/stream3r/` retain its S-Lab License 1.0; see [`STREAM3R_S-LAB-1.0.txt`](third_party/licenses/STREAM3R_S-LAB-1.0.txt).
- St4RTrack/WorldTrack and TapVid3D-derived evaluation utilities under `third_party/st4rtrack_eval/`; see [`TAPVID3D_NOTICE.txt`](third_party/licenses/TAPVID3D_NOTICE.txt) and the included Apache-2.0 text.

Users are responsible for reviewing the licenses and terms of downloaded datasets and base-model weights.

## MoT extension

The new `track4d/mot/` implementation follows the Track4D research MoT line's
private-expert/joint-attention implementation, inspired by TrackCraft3R and
FastWAM-style expert initialization. Checkpoint-compatible tensor naming does
not imply that the two experts share weights.

The scoped Omega-DPT implementation in `track4d/mot/vendor/` is derived from
VGGT-Omega and retains its copyright header and FAIR Noncommercial Research
License, reproduced in that directory's [LICENSE](track4d/mot/vendor/LICENSE).
Its separate confidence/visibility branch is a Track4D adaptation. These
terms are not replaced by the Track4D-owned-code license. No upstream geometry
model weights or MoT trained weights are redistributed in this Git change.
The recovery1000 MoT adapter is distributed separately from code in the
project Hugging Face repository; it is not a standalone Wan base model.
