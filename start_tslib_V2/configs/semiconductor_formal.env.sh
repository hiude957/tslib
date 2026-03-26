#!/usr/bin/env bash

# Common names
: "${JOB_NAME:=semi-tslib-formal-train}"
: "${CONFIG_NAME:=semiconductor_formal}"

# Remote layout inside the Volcengine container after mounting SubPath mlp-public/250259/lyh to /vepfs-mlp2
: "${WORK_ROOT:=/vepfs-mlp2/start_tslib_V2}"
: "${TSLIB_ROOT:=/vepfs-mlp2/Time-Series-Library-main}"
: "${PYTHON_BIN:=/vepfs-mlp2/miniconda3/envs/tslib/bin/python}"

# Data layout: one folder per day containing train.csv and val.csv
: "${DATA_ROOT:=/vepfs-mlp2/datasets/semiconductor/day_demo}"
: "${TRAIN_FILE:=train.csv}"
: "${VAL_FILE:=val.csv}"
: "${TEST_FILE:=}"

# Keep data_path for compatibility with the original TSLib CLI.
# Your patched dataset loader can ignore this when train_path / val_path are used.
: "${DATA_PATH:=train.csv}"

# TSLib task settings
: "${TASK_NAME:=long_term_forecast}"
: "${IS_TRAINING:=1}"
: "${MODEL_ID:=semi_formal}"
: "${MODEL:=SemiconductorIOTransformer}"
: "${DATA:=semiconductor}"
: "${FEATURES:=M}"
: "${TARGET:=dummy}"
: "${FREQ:=s}"

# Model hyperparameters
: "${SEQ_LEN:=96}"
: "${LABEL_LEN:=0}"
: "${PRED_LEN:=16}"
: "${ENC_IN:=120}"
: "${DEC_IN:=114}"
: "${C_OUT:=114}"
: "${D_MODEL:=256}"
: "${N_HEADS:=4}"
: "${E_LAYERS:=2}"
: "${D_LAYERS:=1}"
: "${D_FF:=256}"
: "${FACTOR:=3}"
: "${DROPOUT:=0.1}"
: "${EMBED:=timeF}"
: "${ACTIVATION:=gelu}"
: "${BATCH_SIZE:=32}"
: "${LEARNING_RATE:=1e-4}"
: "${TRAIN_EPOCHS:=20}"
: "${PATIENCE:=3}"
: "${NODE_DIM:=16}"
: "${DES:=formal}"
: "${ITR:=1}"

# Optional extra args appended at the end, for example:
# TSLIB_EXTRA_ARGS="--num_workers 8 --use_amp"
: "${TSLIB_EXTRA_ARGS:=}"

# wandb settings
: "${ENABLE_WANDB:=1}"
: "${WANDB_PROJECT:=semiconductor-tslib}"
: "${WANDB_ENTITY:=}"
: "${WANDB_RUN_NAME:=${MODEL_ID}}"
: "${WANDB_MODE:=online}"
: "${WANDB_DIR:=/vepfs-mlp2/start_tslib_V2/wandb}"
