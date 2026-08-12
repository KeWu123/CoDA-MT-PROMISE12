#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="${DATA_ROOT:-${ROOT}/data/PROMISE12_h5}"
PRETRAINED_CHECKPOINT="${PRETRAINED_CHECKPOINT:-}"
EXP_NAME="${EXP_NAME:-SliceEqOcc_35_5_10_Pre10000_Self30000_label11_seed1337}"
GPU="${GPU:-0}"
DETACH="${DETACH:-1}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${ROOT}/server_logs"
LOG_FILE="${LOG_DIR}/sliceeq_occ_label11_${RUN_TAG}.log"
[[ -f "${DATA_ROOT}/train_slices.list" ]] || { echo "Missing PROMISE12 data: ${DATA_ROOT}" >&2; exit 2; }
[[ -n "${PRETRAINED_CHECKPOINT}" ]] || { echo "Set PRETRAINED_CHECKPOINT to the label-11 Pre10000 net+opt checkpoint." >&2; exit 2; }
[[ -f "${PRETRAINED_CHECKPOINT}" ]] || { echo "Missing label-11 Pre10000 checkpoint: ${PRETRAINED_CHECKPOINT}" >&2; exit 2; }
case "${PRETRAINED_CHECKPOINT}" in
  *11_labeled*|*label11*|*11label*) ;;
  *) echo "Refusing ambiguous checkpoint path without a label-11 marker: ${PRETRAINED_CHECKPOINT}" >&2; exit 2 ;;
esac
mkdir -p "${LOG_DIR}"
cd "${ROOT}/code"
ARGS=(python -u "${ROOT}/code/train_sliceeq_occ_label11.py" --root_path "${DATA_ROOT}" --pretrained_checkpoint "${PRETRAINED_CHECKPOINT}" --exp "${EXP_NAME}" --max_iterations 30000 --batch_size 24 --labeled_bs 12 --seed 1337)
if [[ "${DETACH}" == "1" ]]; then
  nohup env CUDA_VISIBLE_DEVICES="${GPU}" "${ARGS[@]}" >"${LOG_FILE}" 2>&1 </dev/null &
  echo "Started SliceEqOcc label11: PID=$!"
  echo "Log: ${LOG_FILE}"
else
  CUDA_VISIBLE_DEVICES="${GPU}" "${ARGS[@]}" 2>&1 | tee "${LOG_FILE}"
fi
