#!/usr/bin/env bash
set -euo pipefail

DATA_ROOT="${1:-$HOME/semiconductor_processed}"
SEQ_LEN="${SEQ_LEN:-96}"
PRED_LEN="${PRED_LEN:-16}"
LABEL_LEN="${LABEL_LEN:-0}"
BATCH_SIZE="${BATCH_SIZE:-64}"
TRAIN_EPOCHS="${TRAIN_EPOCHS:-30}"
LEARNING_RATE="${LEARNING_RATE:-1e-4}"
NUM_WORKERS="${NUM_WORKERS:-4}"
D_MODEL="${D_MODEL:-256}"
D_FF="${D_FF:-512}"
N_HEADS="${N_HEADS:-8}"
E_LAYERS="${E_LAYERS:-3}"
D_LAYERS="${D_LAYERS:-1}"
DROPOUT="${DROPOUT:-0.1}"
NODE_DIM="${NODE_DIM:-16}"
MODEL_ID="${MODEL_ID:-semi_io_evt_${SEQ_LEN}_${PRED_LEN}}"
DES="${DES:-semiconductor_event_forecast}"

readarray -t META_VALUES < <(python - <<'PY' "$DATA_ROOT"
import json, os, sys
root = sys.argv[1]
meta_path = os.path.join(root, 'meta.json')
with open(meta_path, 'r', encoding='utf-8') as f:
    meta = json.load(f)
print(meta['enc_in'])
print(meta['dec_in'])
print(meta['c_out'])
print(len(meta['apc_cols']))
print(len(meta['numeric_input_cols']))
PY
)
ENC_IN="${META_VALUES[0]}"
DEC_IN="${META_VALUES[1]}"
C_OUT="${META_VALUES[2]}"
APC_DIM="${META_VALUES[3]}"
NUMERIC_DIM="${META_VALUES[4]}"

echo "[train] DATA_ROOT=$DATA_ROOT"
echo "[train] enc_in=$ENC_IN dec_in=$DEC_IN c_out=$C_OUT apc_dim=$APC_DIM numeric_dim=$NUMERIC_DIM"

python -u run.py \
  --task_name long_term_forecast \
  --is_training 1 \
  --root_path "$DATA_ROOT" \
  --data_path event_table.csv \
  --model_id "$MODEL_ID" \
  --model SemiconductorIOTransformer \
  --data semiconductor \
  --features M \
  --target dummy \
  --freq s \
  --seq_len "$SEQ_LEN" \
  --label_len "$LABEL_LEN" \
  --pred_len "$PRED_LEN" \
  --enc_in "$ENC_IN" \
  --dec_in "$DEC_IN" \
  --c_out "$C_OUT" \
  --d_model "$D_MODEL" \
  --n_heads "$N_HEADS" \
  --e_layers "$E_LAYERS" \
  --d_layers "$D_LAYERS" \
  --d_ff "$D_FF" \
  --dropout "$DROPOUT" \
  --activation gelu \
  --batch_size "$BATCH_SIZE" \
  --learning_rate "$LEARNING_RATE" \
  --train_epochs "$TRAIN_EPOCHS" \
  --patience 5 \
  --num_workers "$NUM_WORKERS" \
  --node_dim "$NODE_DIM" \
  --des "$DES" \
  --itr 1
