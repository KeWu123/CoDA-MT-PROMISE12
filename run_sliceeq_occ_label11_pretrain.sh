#!/usr/bin/env bash
set -Eeuo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="${DATA_ROOT:-${ROOT}/data/PROMISE12_h5}"
EXP_NAME="${EXP_NAME:-SliceEqOcc_Pre10000_label11_seed1337}"
GPU="${GPU:-0}"
DETACH="${DETACH:-1}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${ROOT}/server_logs"
LOG_FILE="${LOG_DIR}/sliceeq_occ_label11_pretrain_${RUN_TAG}.log"
mkdir -p "${LOG_DIR}"
cd "${ROOT}/code"
ARGS=(python -u "${ROOT}/code/pretrain_sliceeq_occ_label11.py" --root_path "${DATA_ROOT}" --exp "${EXP_NAME}" --pre_iterations 10000 --batch_size 24 --labeled_bs 12 --seed 1337)
if [[ "${DETACH}" == "1" ]]; then
  nohup env CUDA_VISIBLE_DEVICES="${GPU}" "${ARGS[@]}" >"${LOG_FILE}" 2>&1 </dev/null &
  echo "Started label11 Pre10000: PID=$!"
  echo "Log: ${LOG_FILE}"
else
  CUDA_VISIBLE_DEVICES="${GPU}" "${ARGS[@]}" 2>&1 | tee "${LOG_FILE}"
fi
