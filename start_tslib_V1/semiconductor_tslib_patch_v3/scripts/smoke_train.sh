#!/usr/bin/env bash
set -euo pipefail

TSLIB_ROOT="${1:-$HOME/Time-Series-Library-main}"
DATA_ROOT="${2:-$HOME/semiconductor_processed}"

cd "$TSLIB_ROOT"

readarray -t META_VALUES < <(python - <<'PY' "$DATA_ROOT"
import json, os, sys
root = sys.argv[1]
meta_path = os.path.join(root, 'meta.json')
with open(meta_path, 'r', encoding='utf-8') as f:
    meta = json.load(f)
print(meta['enc_in_raw'])
print(meta['num_apc'])
print(meta['num_io'])
PY
)
ENC_IN="${META_VALUES[0]}"
C_OUT="${META_VALUES[1]}"
NUM_IO="${META_VALUES[2]}"

echo "[smoke] DATA_ROOT=$DATA_ROOT"
echo "[smoke] enc_in_raw=$ENC_IN c_out=$C_OUT num_io=$NUM_IO"

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path "$DATA_ROOT" \
  --data_path event_table.csv \
  --model_id semi_smoke_seq32_pred8 \
  --model SemiconductorIOTransformer \
  --data semiconductor \
  --features M \
  --target dummy \
  --freq s \
  --seq_len 32 \
  --label_len 0 \
  --pred_len 8 \
  --enc_in "$ENC_IN" \
  --dec_in "$C_OUT" \
  --c_out "$C_OUT" \
  --d_model 128 \
  --n_heads 4 \
  --e_layers 2 \
  --d_layers 1 \
  --d_ff 256 \
  --factor 3 \
  --dropout 0.1 \
  --embed timeF \
  --activation gelu \
  --batch_size 16 \
  --learning_rate 1e-3 \
  --train_epochs 1 \
  --patience 1 \
  --num_workers 2 \
  --node_dim 16 \
  --des smoke \
  --itr 1
