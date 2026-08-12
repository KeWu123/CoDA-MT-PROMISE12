#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="${DATA_ROOT:-${ROOT}/data/PROMISE12_h5}"
CHECKPOINT_PATH="${CHECKPOINT_PATH:-}"
EXP_NAME="${EXP_NAME:-SliceEqOcc_35_5_10_Pre10000_Self30000_label11_seed1337}"
GPU="${GPU:-0}"
[[ -f "${CHECKPOINT_PATH}" ]] || { echo "Set CHECKPOINT_PATH to an exact trained label-11 checkpoint." >&2; exit 2; }
CUDA_VISIBLE_DEVICES="${GPU}" python "${ROOT}/code/test_sliceeq_occ_label11.py" --root_path "${DATA_ROOT}" --exp "${EXP_NAME}" --checkpoint_path "${CHECKPOINT_PATH}" --gpu "${GPU}" --save_result False --nms 0 --auto_find_checkpoint False
