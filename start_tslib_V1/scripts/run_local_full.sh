#!/usr/bin/env bash
set -euo pipefail

PIPE_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TSLIB_ROOT="${TSLIB_ROOT:-/vepfs-mlp2/mlp-public/250259/lyh/Time-Series-Library-main}"
RAW_CSV="${RAW_CSV:-/vepfs-mlp2/mlp-public/250259/lyh/20260310_merge_delete.csv}"
PROC_DIR="${PROC_DIR:-/vepfs-mlp2/mlp-public/250259/lyh/semiconductor_processed}"

if [ ! -d "$TSLIB_ROOT" ]; then
  echo "[error] 没找到 TSLib 目录: $TSLIB_ROOT"
  exit 1
fi
if [ ! -f "$RAW_CSV" ]; then
  echo "[error] 没找到原始 CSV: $RAW_CSV"
  exit 1
fi

#python -m pip install -r "$PIPE_ROOT/requirements.txt"
python "$PIPE_ROOT/preprocess_semiconductor.py" --input_csv "$RAW_CSV" --output_dir "$PROC_DIR"
#bash "$PIPE_ROOT/apply_patch.sh" "$TSLIB_ROOT"
#cd "$TSLIB_ROOT"
#bash "$PIPE_ROOT/scripts/train_semiconductor.sh" "$PROC_DIR"
