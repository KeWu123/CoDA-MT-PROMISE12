#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="${DATA_ROOT:-${ROOT}/data/PROMISE12_h5}"
PRETRAINED_CHECKPOINT="${PRETRAINED_CHECKPOINT:-}"
GPU="${GPU:-0}"
DETACH="${DETACH:-1}"
ALLOW_EXISTING="${ALLOW_EXISTING:-0}"
PIPELINE_WORKER="${PIPELINE_WORKER:-0}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
EXP_NAME="SliceEqOccOAACStrongMPD_35_5_10_label11_seed1337"
LOG_DIR="${ROOT}/server_logs"
PIPELINE_LOG="${LOG_DIR}/sliceeq_occ_oaac_strong_mpd_label11_${RUN_TAG}.log"
SNAPSHOT="${ROOT}/model/${EXP_NAME}_11_labeled/self_train/unet"
BEST_CHECKPOINT="${SNAPSHOT}/unet_best_model.pth"

validate_inputs() {
  [[ -f "${DATA_ROOT}/train_slices.list" ]] || {
    echo "Missing PROMISE12 data: ${DATA_ROOT}" >&2; exit 2;
  }
  [[ -f "${PRETRAINED_CHECKPOINT}" ]] || {
    echo "Missing label11 Pre10000 checkpoint: ${PRETRAINED_CHECKPOINT}" >&2;
    exit 2;
  }
  case "${PRETRAINED_CHECKPOINT}" in
    *11_labeled*|*label11*|*11label*) ;;
    *) echo "Checkpoint path has no label11 marker." >&2; exit 2 ;;
  esac
  case "${ALLOW_EXISTING}" in 0|1) ;; *) exit 2 ;; esac
  if [[ "${ALLOW_EXISTING}" != "1" && -d "${SNAPSHOT}" ]]; then
    echo "Refusing existing experiment directory: ${SNAPSHOT}" >&2; exit 2;
  fi
}

run_pipeline() {
  echo "[$(date '+%F %T')] Running MPD label11 contract tests"
  (cd "${ROOT}" && python -m unittest \
    tests.test_sliceeq_mpd tests.test_sliceeq_mpd_contract \
    tests.test_sliceeq_mpd_label11_contract -v)

  echo "[$(date '+%F %T')] Training ${EXP_NAME}"
  (cd "${ROOT}/code" && CUDA_VISIBLE_DEVICES="${GPU}" python -u \
    train_sliceeq_occ_oaac_strong_mpd_label11.py \
    --root_path "${DATA_ROOT}" \
    --pretrained_checkpoint "${PRETRAINED_CHECKPOINT}" \
    --exp "${EXP_NAME}" --max_iterations 30000 --batch_size 24 \
    --labeled_bs 12 --labelnum 11 --seed 1337)

  [[ -f "${BEST_CHECKPOINT}" ]] || {
    echo "Missing validation-best checkpoint: ${BEST_CHECKPOINT}" >&2; exit 1;
  }
  echo "[$(date '+%F %T')] Testing ${BEST_CHECKPOINT}"
  (cd "${ROOT}/code" && CUDA_VISIBLE_DEVICES="${GPU}" python -u \
    test_sliceeq_occ_oaac_strong_mpd.py \
    --root_path "${DATA_ROOT}" --exp "${EXP_NAME}" \
    --checkpoint_path "${BEST_CHECKPOINT}" --labelnum 11 --gpu "${GPU}" \
    --save_result False --nms 0 --auto_find_checkpoint False)
}

validate_inputs
mkdir -p "${LOG_DIR}"
if [[ "${DETACH}" == "1" && "${PIPELINE_WORKER}" != "1" ]]; then
  nohup env DATA_ROOT="${DATA_ROOT}" \
    PRETRAINED_CHECKPOINT="${PRETRAINED_CHECKPOINT}" GPU="${GPU}" \
    DETACH=0 ALLOW_EXISTING="${ALLOW_EXISTING}" PIPELINE_WORKER=1 \
    RUN_TAG="${RUN_TAG}" bash "$0" >"${PIPELINE_LOG}" 2>&1 </dev/null &
  echo "Started MPD label11: PID=$!"
  echo "Log: ${PIPELINE_LOG}"
else
  run_pipeline
fi
