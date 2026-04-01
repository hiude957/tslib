#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

EPOCH_SUMMARY_RE = re.compile(
    r"Epoch:\s*(?P<epoch>\d+).*?Train Loss:\s*(?P<train>[-+0-9.eE]+)"
    r".*?Vali Loss:\s*(?P<val>[-+0-9.eE]+)"
    r"(?:.*?Test Loss:\s*(?P<test>[-+0-9.eE]+))?"
)
ITER_LOSS_RE = re.compile(
    r"iters:\s*(?P<iters>\d+),\s*epoch:\s*(?P<epoch>\d+)\s*\|\s*loss:\s*(?P<loss>[-+0-9.eE]+)",
    re.IGNORECASE,
)
EPOCH_TIME_RE = re.compile(r"Epoch:\s*(?P<epoch>\d+)\s+cost time:\s*(?P<seconds>[-+0-9.eE]+)")
LR_RE = re.compile(r"Updating learning rate to\s*(?P<lr>[-+0-9.eE]+)")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run patched TSLib and mirror metrics to wandb.")
    parser.add_argument("--python-bin", required=True)
    parser.add_argument("--run-py", required=True)
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--job-name", default="")
    parser.add_argument("--config-name", default="")
    parser.add_argument("--dataset-dir", default="")
    parser.add_argument("--train-file", default="")
    parser.add_argument("--val-file", default="")
    parser.add_argument("--test-file", default="")
    parser.add_argument("--wandb-project", default="")
    parser.add_argument("--wandb-entity", default="")
    parser.add_argument("--wandb-run-name", default="")
    parser.add_argument("--wandb-mode", default="online")
    parser.add_argument("--wandb-dir", default="")
    parser.add_argument("--enable-wandb", action="store_true")
    parser.add_argument("tslib_args", nargs=argparse.REMAINDER)
    return parser.parse_args()


def parse_cli_kv(tokens: list[str]) -> dict[str, Any]:
    parsed: dict[str, Any] = {}
    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        if token == "--":
            idx += 1
            continue
        if token.startswith("--"):
            key = token[2:].replace("-", "_")
            if idx + 1 < len(tokens) and not tokens[idx + 1].startswith("--"):
                parsed[key] = tokens[idx + 1]
                idx += 2
            else:
                parsed[key] = True
                idx += 1
            continue
        idx += 1
    return parsed


def maybe_init_wandb(args: argparse.Namespace, run_config: dict[str, Any]):
    if not args.enable_wandb:
        return None

    try:
        import wandb  # type: ignore
    except ImportError:
        print("[wandb] wandb is not installed; continue without online logging.", flush=True)
        return None

    init_kwargs: dict[str, Any] = {
        "project": args.wandb_project or "semiconductor-tslib",
        "name": args.wandb_run_name or args.job_name or None,
        "config": run_config,
        "mode": args.wandb_mode or "online",
    }

    if args.wandb_entity:
        init_kwargs["entity"] = args.wandb_entity

    if args.wandb_dir:
        Path(args.wandb_dir).mkdir(parents=True, exist_ok=True)
        init_kwargs["dir"] = args.wandb_dir
        os.environ.setdefault("WANDB_DIR", args.wandb_dir)

    os.environ.setdefault("WANDB_SILENT", "true")
    return wandb.init(**init_kwargs)


def log_line(run: Any, line: str) -> None:
    if run is None:
        return

    iter_match = ITER_LOSS_RE.search(line)
    if iter_match:
        run.log(
            {
                "epoch": int(iter_match.group("epoch")),
                "iter": int(iter_match.group("iters")),
                "train_loss_step": float(iter_match.group("loss")),
            }
        )
        return

    epoch_time_match = EPOCH_TIME_RE.search(line)
    if epoch_time_match:
        run.log(
            {
                "epoch": int(epoch_time_match.group("epoch")),
                "epoch_time_sec": float(epoch_time_match.group("seconds")),
            }
        )

    summary_match = EPOCH_SUMMARY_RE.search(line)
    if summary_match:
        metrics: dict[str, Any] = {
            "epoch": int(summary_match.group("epoch")),
            "train_loss": float(summary_match.group("train")),
            "val_loss": float(summary_match.group("val")),
        }
        test_loss = summary_match.group("test")
        if test_loss is not None:
            metrics["test_loss"] = float(test_loss)
        run.log(metrics)
        return

    lr_match = LR_RE.search(line)
    if lr_match:
        run.log({"learning_rate": float(lr_match.group("lr"))})


def main() -> int:
    args = parse_args()
    tslib_args = list(args.tslib_args)
    if tslib_args and tslib_args[0] == "--":
        tslib_args = tslib_args[1:]

    if not tslib_args:
        print("[runner] no TSLib args were provided to the wrapper.", file=sys.stderr)
        return 2

    run_config = {
        "job_name": args.job_name,
        "config_name": args.config_name,
        "dataset_dir": args.dataset_dir,
        "train_file": args.train_file,
        "val_file": args.val_file,
        "test_file": args.test_file,
        "tslib_args": parse_cli_kv(tslib_args),
    }

    run = maybe_init_wandb(args, run_config)

    command = [args.python_bin, args.run_py, *tslib_args]
    print("[runner] command:", " ".join(command), flush=True)

    process = subprocess.Popen(
        command,
        cwd=args.workdir,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    assert process.stdout is not None
    for raw_line in process.stdout:
        line = raw_line.rstrip("\n")
        print(line, flush=True)
        log_line(run, line)

    return_code = process.wait()

    if run is not None:
        run.summary["return_code"] = return_code
        run.finish(exit_code=return_code)

    return return_code


if __name__ == "__main__":
    raise SystemExit(main())
