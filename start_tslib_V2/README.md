# start_tslib_V2

This folder is a cleaned-up training workflow for your patched TSLib setup on Volcengine.

## Directory layout

```text
start_tslib_V2/
|- bin/
|  |- run_tslib_train.sh
|  `- train_all_days.sh
|- configs/
|  `- semiconductor_formal.env.sh
|- scripts/
|  `- train_tslib_with_wandb.py
`- volcengine/
   `- semiconductor_formal_train.yaml
```

## Recommended remote layout

Put this folder under:

```text
/vepfs-mlp2/mlp-public/250259/lyh/start_tslib_V2
```

Your patched TSLib repo stays here:

```text
/vepfs-mlp2/mlp-public/250259/lyh/Time-Series-Library-main
```

Your conda env stays here:

```text
/vepfs-mlp2/mlp-public/250259/lyh/miniconda3/envs/tslib
```

## Data layout

For one training day, keep the split files in one directory:

```text
/vepfs-mlp2/datasets/semiconductor/<day_id>/
|- train.csv
`- val.csv
```

Example:

```text
/vepfs-mlp2/datasets/semiconductor/2026-03-26/train.csv
/vepfs-mlp2/datasets/semiconductor/2026-03-26/val.csv
```

## What to edit

Edit only [configs/semiconductor_formal.env.sh](/C:/Users/24152/Desktop/nauraV2/start_tslib_V2/configs/semiconductor_formal.env.sh) for common settings:

- model hyperparameters
- default dataset path
- patched train/val file names
- wandb defaults

If your patched TSLib CLI uses different split argument names, change only [bin/run_tslib_train.sh](/C:/Users/24152/Desktop/nauraV2/start_tslib_V2/bin/run_tslib_train.sh).

## Single-day training

Use the Volcengine task file:

[volcengine/semiconductor_formal_train.yaml](/C:/Users/24152/Desktop/nauraV2/start_tslib_V2/volcengine/semiconductor_formal_train.yaml)

In the workflow UI, the only fields you normally override are:

- `DATA_ROOT`
- `MODEL_ID`
- `WANDB_RUN_NAME`
- `JOB_NAME`
- `WANDB_API_KEY`

## Multi-day training

If you want to run all day folders sequentially on one machine:

```bash
bash /vepfs-mlp2/start_tslib_V2/bin/train_all_days.sh \
  /vepfs-mlp2/datasets/semiconductor \
  /vepfs-mlp2/start_tslib_V2/configs/semiconductor_formal.env.sh
```

This script scans subdirectories and runs every folder that contains both `train.csv` and `val.csv`.

## wandb loss curves

[scripts/train_tslib_with_wandb.py](/C:/Users/24152/Desktop/nauraV2/start_tslib_V2/scripts/train_tslib_with_wandb.py) wraps `run.py`, streams the original TSLib logs, and parses:

- `train_loss`
- `val_loss`
- `train_loss_step`
- `learning_rate`
- `epoch_time_sec`

So you can see the loss curves in wandb without changing your patched TSLib internals again.

If `wandb` is not installed in the `tslib` env, the training still runs and prints a warning. If `WANDB_API_KEY` is missing, the runner automatically falls back to `offline` mode so the task does not hang on wandb login.

## Why this version is cleaner

- The Volcengine YAML now only handles platform resources and startup.
- Training parameters live in one config file instead of a huge inline command.
- wandb integration is isolated in one wrapper script.
- Multi-day execution is separated from single-day workflow submission.
- Your train/val-only patch assumption is preserved.
