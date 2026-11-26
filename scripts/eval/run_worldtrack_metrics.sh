#!/bin/bash
set -euo pipefail

# Evaluate St4RTrack benchmark (APD + EPE) from saved prediction NPZ files.
#
# Usage:
#   bash scripts/eval/run_worldtrack_metrics.sh /path/to/pred_root
#
# Expected prediction layout (best practice):
#   <pred_root>/<data_type>/<video_name>.npz
# or
#   <pred_root>/<data_type>/<video_name>/pred_track_norm.npz
#
# Notes:
# - For trajectory datasets (adt_mini / pstudio_mini / po_mini / ds_mini), the evaluator reads
#   `pred_track_norm` / `pred_track` style keys (dense tracks anchored on the query frame).
# - For reconstruction datasets (tum, and recon part of po_mini), the evaluator requires a key like
#   `pred_recon` / `pred_recon_thwc` / `pred_pts3d` in the prediction NPZ.
#   If absent, those sequences will be reported under "skipped".
#
# The evaluator will also try best-effort recursive matching by <video_name>.
#
# Environment overrides:
#   ST4RTRACK_DATA_ROOT  : GT root containing {adt_mini,po_mini,pstudio_mini,ds_mini,tum}/*.npz
#   OUT_TXT              : output txt path (default: <pred_root>/st4rtrack_eval.txt)
#   OUT_JSON             : optional full json output path (default: empty)
#   DATASETS             : space-separated datasets to evaluate
#                          (default: adt_mini po_mini pstudio_mini ds_mini tum)
#   NUM_FRAMES_TRACK     : default 64
#   NUM_FRAMES_RECON     : default 128
#   COMPUTE_SIM3         : 1 to enable (default), 0 to disable
#   NO_DYN_STATIC        : 1 to disable dynamic subset metrics, else 0

PRED_ROOT="${1:-}"
if [[ -z "${PRED_ROOT}" ]]; then
  echo "ERROR: missing pred_root argument"
  echo "Usage: $0 /path/to/pred_root"
  exit 1
fi
if [[ ! -d "${PRED_ROOT}" ]]; then
  echo "ERROR: pred_root not found: ${PRED_ROOT}"
  exit 1
fi

# Default to the sibling St4RTrack checkout (matches this repo's layout), but allow override.
ST4RTRACK_DATA_ROOT="${ST4RTRACK_DATA_ROOT:-data/worldtrack_release}"
if [[ ! -d "${ST4RTRACK_DATA_ROOT}" ]]; then
  echo "ERROR: ST4RTRACK_DATA_ROOT not found: ${ST4RTRACK_DATA_ROOT}"
  echo "Set it, e.g.: export ST4RTRACK_DATA_ROOT=/path/to/worldtrack_release"
  exit 1
fi

OUT_TXT="${OUT_TXT:-${PRED_ROOT}/st4rtrack_eval.txt}"
OUT_JSON="${OUT_JSON:-${PRED_ROOT}/st4rtrack_eval.json}"
DATASETS="${DATASETS:-adt_mini po_mini pstudio_mini ds_mini tum}"
NUM_FRAMES_TRACK="${NUM_FRAMES_TRACK:-64}"
NUM_FRAMES_RECON="${NUM_FRAMES_RECON:-128}"
COMPUTE_SIM3="${COMPUTE_SIM3:-1}"
NO_DYN_STATIC="${NO_DYN_STATIC:-0}"

args=(
  --pred_root "${PRED_ROOT}"
  --data_root "${ST4RTRACK_DATA_ROOT}"
  --datasets ${DATASETS}
  --num_frames_track "${NUM_FRAMES_TRACK}"
  --num_frames_recon "${NUM_FRAMES_RECON}"
  --output_txt "${OUT_TXT}"
)

if [[ -n "${OUT_JSON}" ]]; then
  args+=(--output_json "${OUT_JSON}")
fi
if [[ "${COMPUTE_SIM3}" == "1" ]]; then
  args+=(--compute_sim3)
fi
if [[ "${NO_DYN_STATIC}" == "1" ]]; then
  args+=(--no_dyn_static)
fi

echo "=========================================="
echo "St4RTrack benchmark evaluation (from NPZ)"
echo "=========================================="
echo "pred_root:            ${PRED_ROOT}"
echo "ST4RTRACK_DATA_ROOT:  ${ST4RTRACK_DATA_ROOT}"
echo "output_txt:           ${OUT_TXT}"
if [[ -n "${OUT_JSON}" ]]; then
  echo "output_json:          ${OUT_JSON}"
fi
echo "datasets:             ${DATASETS}"
echo "num_frames_track:     ${NUM_FRAMES_TRACK}"
echo "num_frames_recon:     ${NUM_FRAMES_RECON}"
echo "compute_sim3:         ${COMPUTE_SIM3}"
echo "dyn_static:           $([[ "${NO_DYN_STATIC}" == "1" ]] && echo 0 || echo 1)"
echo "=========================================="

PYTHONPATH=. python -m third_party.st4rtrack_eval.evaluate_st4rtrack "${args[@]}"

echo "Wrote: ${OUT_TXT}"
if [[ -n "${OUT_JSON}" ]]; then
  echo "Wrote: ${OUT_JSON}"
fi
