#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: bash run_tslib_train.sh <config-file>" >&2
  exit 1
fi

CONFIG_FILE="$1"
if [[ ! -f "${CONFIG_FILE}" ]]; then
  echo "[runner] config file not found: ${CONFIG_FILE}" >&2
  exit 1
fi

# Load defaults first. Existing environment variables still win because the config file uses := assignments.
source "${CONFIG_FILE}"

RUN_PY="${RUN_PY:-${TSLIB_ROOT}/run.py}"
WRAPPER_PY="${WRAPPER_PY:-${WORK_ROOT}/scripts/train_tslib_with_wandb.py}"

TRAIN_PATH="${DATA_ROOT}/${TRAIN_FILE}"
VAL_PATH="${DATA_ROOT}/${VAL_FILE}"

if [[ ! -f "${PYTHON_BIN}" ]]; then
  echo "[runner] python binary not found: ${PYTHON_BIN}" >&2
  exit 1
fi

if [[ ! -f "${RUN_PY}" ]]; then
  echo "[runner] TSLib run.py not found: ${RUN_PY}" >&2
  exit 1
fi

if [[ ! -f "${WRAPPER_PY}" ]]; then
  echo "[runner] wandb wrapper not found: ${WRAPPER_PY}" >&2
  exit 1
fi

if [[ ! -f "${TRAIN_PATH}" ]]; then
  echo "[runner] train split not found: ${TRAIN_PATH}" >&2
  exit 1
fi

if [[ ! -f "${VAL_PATH}" ]]; then
  echo "[runner] val split not found: ${VAL_PATH}" >&2
  exit 1
fi

mkdir -p "${WANDB_DIR}"

if [[ "${ENABLE_WANDB}" == "1" && "${WANDB_MODE}" == "online" && -z "${WANDB_API_KEY:-}" ]]; then
  echo "[runner] WANDB_API_KEY is empty; switch wandb mode from online to offline."
  WANDB_MODE="offline"
fi

export WANDB_API_KEY="${WANDB_API_KEY:-}"
export WANDB_PROJECT
export WANDB_ENTITY
export WANDB_MODE
export WANDB_DIR

tslib_args=(
  --task_name "${TASK_NAME}"
  --is_training "${IS_TRAINING}"
  --model_id "${MODEL_ID}"
  --model "${MODEL}"
  --data "${DATA}"
  --root_path "${DATA_ROOT}"
  --data_path "${DATA_PATH}"
  --train_path "${TRAIN_FILE}"
  --val_path "${VAL_FILE}"
  --features "${FEATURES}"
  --target "${TARGET}"
  --freq "${FREQ}"
  --seq_len "${SEQ_LEN}"
  --label_len "${LABEL_LEN}"
  --pred_len "${PRED_LEN}"
  --enc_in "${ENC_IN}"
  --dec_in "${DEC_IN}"
  --c_out "${C_OUT}"
  --d_model "${D_MODEL}"
  --n_heads "${N_HEADS}"
  --e_layers "${E_LAYERS}"
  --d_layers "${D_LAYERS}"
  --d_ff "${D_FF}"
  --factor "${FACTOR}"
  --dropout "${DROPOUT}"
  --embed "${EMBED}"
  --activation "${ACTIVATION}"
  --batch_size "${BATCH_SIZE}"
  --learning_rate "${LEARNING_RATE}"
  --train_epochs "${TRAIN_EPOCHS}"
  --patience "${PATIENCE}"
  --node_dim "${NODE_DIM}"
  --des "${DES}"
  --itr "${ITR}"
)

if [[ -n "${TEST_FILE}" ]]; then
  tslib_args+=(--test_path "${TEST_FILE}")
fi

if [[ -n "${TSLIB_EXTRA_ARGS}" ]]; then
  read -r -a extra_args <<< "${TSLIB_EXTRA_ARGS}"
  tslib_args+=("${extra_args[@]}")
fi

wrapper_args=(
  --python-bin "${PYTHON_BIN}"
  --run-py "${RUN_PY}"
  --workdir "${TSLIB_ROOT}"
  --job-name "${JOB_NAME}"
  --config-name "${CONFIG_NAME}"
  --dataset-dir "${DATA_ROOT}"
  --train-file "${TRAIN_FILE}"
  --val-file "${VAL_FILE}"
  --wandb-project "${WANDB_PROJECT}"
  --wandb-mode "${WANDB_MODE}"
  --wandb-dir "${WANDB_DIR}"
)

if [[ "${ENABLE_WANDB}" == "1" ]]; then
  wrapper_args+=(--enable-wandb)
fi

if [[ -n "${TEST_FILE}" ]]; then
  wrapper_args+=(--test-file "${TEST_FILE}")
fi

if [[ -n "${WANDB_ENTITY}" ]]; then
  wrapper_args+=(--wandb-entity "${WANDB_ENTITY}")
fi

if [[ -n "${WANDB_RUN_NAME}" ]]; then
  wrapper_args+=(--wandb-run-name "${WANDB_RUN_NAME}")
fi

echo "[runner] job_name=${JOB_NAME}"
echo "[runner] model_id=${MODEL_ID}"
echo "[runner] data_root=${DATA_ROOT}"
echo "[runner] train_file=${TRAIN_FILE}"
echo "[runner] val_file=${VAL_FILE}"
echo "[runner] wandb_mode=${WANDB_MODE}"
echo "[runner] launching TSLib from ${TSLIB_ROOT}"

exec "${PYTHON_BIN}" "${WRAPPER_PY}" "${wrapper_args[@]}" -- "${tslib_args[@]}"
