#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DATA_ROOT="${DATA_ROOT:-${ROOT}/data/PROMISE12_h5}"
PRETRAINED_CHECKPOINT_7="${PRETRAINED_CHECKPOINT_7:-}"
PRETRAINED_CHECKPOINT_11="${PRETRAINED_CHECKPOINT_11:-}"
GPU="${GPU:-0}"
DETACH="${DETACH:-1}"
ALLOW_EXISTING="${ALLOW_EXISTING:-0}"
PIPELINE_WORKER="${PIPELINE_WORKER:-0}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
LOG_DIR="${ROOT}/server_logs"
PIPELINE_LOG="${LOG_DIR}/sliceeq_occ_oaac_next_pair_${RUN_TAG}.log"

MP_EXP="SliceEqOccMPOAAC_35_5_10_label7_seed1337"
OAAC11_EXP="SliceEqOccOAAC_35_5_10_label11_seed1337"

validate_inputs() {
  [[ -f "${DATA_ROOT}/train_slices.list" ]] || {
    echo "Missing PROMISE12 data: ${DATA_ROOT}" >&2
    exit 2
  }
  [[ -f "${PRETRAINED_CHECKPOINT_7}" ]] || {
    echo "Missing label7 Pre10000 checkpoint: ${PRETRAINED_CHECKPOINT_7}" >&2
    exit 2
  }
  [[ -f "${PRETRAINED_CHECKPOINT_11}" ]] || {
    echo "Missing label11 Pre10000 checkpoint: ${PRETRAINED_CHECKPOINT_11}" >&2
    exit 2
  }
  case "${PRETRAINED_CHECKPOINT_7}" in
    *7_labeled*|*label7*|*7label*) ;;
    *) echo "Label7 checkpoint path has no label7 marker." >&2; exit 2 ;;
  esac
  case "${PRETRAINED_CHECKPOINT_11}" in
    *11_labeled*|*label11*|*11label*) ;;
    *) echo "Label11 checkpoint path has no label11 marker." >&2; exit 2 ;;
  esac
  case "${ALLOW_EXISTING}" in
    0|1) ;;
    *) echo "ALLOW_EXISTING must be 0 or 1." >&2; exit 2 ;;
  esac
  if [[ "${ALLOW_EXISTING}" != "1" ]]; then
    local mp_dir="${ROOT}/model/${MP_EXP}_7_labeled"
    local oaac11_dir="${ROOT}/model/${OAAC11_EXP}_11_labeled"
    [[ ! -d "${mp_dir}" ]] || {
      echo "Refusing existing experiment directory: ${mp_dir}" >&2
      exit 2
    }
    [[ ! -d "${oaac11_dir}" ]] || {
      echo "Refusing existing experiment directory: ${oaac11_dir}" >&2
      exit 2
    }
  fi
}

run_one() {
  local variant="$1"
  local labelnum="$2"
  local experiment="$3"
  local pretrained="$4"
  local snapshot="${ROOT}/model/${experiment}_${labelnum}_labeled/self_train/unet"
  local checkpoint="${snapshot}/unet_best_model.pth"
  local test_log="${LOG_DIR}/${experiment}_test_${RUN_TAG}.log"

  echo "[$(date '+%F %T')] Training ${experiment}"
  (
    cd "${ROOT}/code"
    CUDA_VISIBLE_DEVICES="${GPU}" python -u train_sliceeq_occ_oaac_next.py \
      --root_path "${DATA_ROOT}" \
      --pretrained_checkpoint "${pretrained}" \
      --appearance_variant "${variant}" --exp "${experiment}" \
      --max_iterations 30000 --batch_size 24 --labeled_bs 12 \
      --labelnum "${labelnum}" --seed 1337
  )

  [[ -f "${checkpoint}" ]] || {
    echo "Training finished without best checkpoint: ${checkpoint}" >&2
    exit 1
  }

  echo "[$(date '+%F %T')] Testing validation-selected ${experiment}"
  (
    cd "${ROOT}/code"
    CUDA_VISIBLE_DEVICES="${GPU}" python -u test_sliceeq_occ_oaac.py \
      --root_path "${DATA_ROOT}" --exp "${experiment}" \
      --checkpoint_path "${checkpoint}" --labelnum "${labelnum}" \
      --gpu "${GPU}" --save_result False --nms 0 \
      --auto_find_checkpoint False
  ) 2>&1 | tee "${test_log}"
}

run_pipeline() {
  run_one moment_preserving 7 "${MP_EXP}" "${PRETRAINED_CHECKPOINT_7}"
  run_one original 11 "${OAAC11_EXP}" "${PRETRAINED_CHECKPOINT_11}"
  echo "[$(date '+%F %T')] Both validation-selected experiments completed."
}

validate_inputs
mkdir -p "${LOG_DIR}"

if [[ "${DETACH}" == "1" && "${PIPELINE_WORKER}" != "1" ]]; then
  nohup env \
    DATA_ROOT="${DATA_ROOT}" \
    PRETRAINED_CHECKPOINT_7="${PRETRAINED_CHECKPOINT_7}" \
    PRETRAINED_CHECKPOINT_11="${PRETRAINED_CHECKPOINT_11}" \
    GPU="${GPU}" DETACH=0 ALLOW_EXISTING="${ALLOW_EXISTING}" \
    PIPELINE_WORKER=1 RUN_TAG="${RUN_TAG}" \
    bash "${ROOT}/run_sliceeq_occ_oaac_next_pair.sh" \
      >"${PIPELINE_LOG}" 2>&1 </dev/null &
  echo "Started MP-OAAC label7 -> OAAC label11 pipeline: PID=$!"
  echo "Log: ${PIPELINE_LOG}"
else
  run_pipeline
fi
