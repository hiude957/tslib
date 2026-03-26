#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 2 ]]; then
  echo "usage: bash train_all_days.sh <datasets-root> <config-file>" >&2
  exit 1
fi

DATASETS_ROOT="$1"
CONFIG_FILE="$2"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RUNNER="${SCRIPT_DIR}/run_tslib_train.sh"

if [[ ! -d "${DATASETS_ROOT}" ]]; then
  echo "[batch] datasets root not found: ${DATASETS_ROOT}" >&2
  exit 1
fi

if [[ ! -f "${CONFIG_FILE}" ]]; then
  echo "[batch] config file not found: ${CONFIG_FILE}" >&2
  exit 1
fi

found=0

for day_dir in "${DATASETS_ROOT}"/*; do
  [[ -d "${day_dir}" ]] || continue
  [[ -f "${day_dir}/train.csv" ]] || continue
  [[ -f "${day_dir}/val.csv" ]] || continue

  found=1
  day_name="$(basename "${day_dir}")"
  run_name="semi_${day_name}"

  echo "[batch] start ${day_name}"
  JOB_NAME="semi-tslib-${day_name}" \
  MODEL_ID="${run_name}" \
  WANDB_RUN_NAME="${run_name}" \
  DATA_ROOT="${day_dir}" \
  bash "${RUNNER}" "${CONFIG_FILE}"
  echo "[batch] finish ${day_name}"
done

if [[ "${found}" -eq 0 ]]; then
  echo "[batch] no valid day directories found under ${DATASETS_ROOT}" >&2
  exit 1
fi
