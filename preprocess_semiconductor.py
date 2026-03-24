#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import re
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd


NA_VALUES = ["", " ", "NA", "NaN", "nan", "null", "NULL", "None"]


def infer_timestamp_col(df: pd.DataFrame) -> str:
    return df.columns[0]


def infer_io_name_col(df: pd.DataFrame) -> str:
    return df.columns[1]


def infer_io_value_col(df: pd.DataFrame) -> str:
    return df.columns[2]


def normalize_timestamp_text(x: str) -> str:
    """
    兼容类似:
      2026/3/10 10/32/22.857
      2026/3/10 10/32/22
      2026-03-10 10:32:22.857
    如果时间部分用 / 分隔，会替换成 :
    """
    s = str(x).strip()
    if not s or s.lower() in {"nan", "none", "nat"}:
        return ""

    if " " in s:
        date_part, time_part = s.split(" ", 1)
        # 只替换时间部分的 / 为 :
        time_part = time_part.replace("/", ":")
        s = f"{date_part} {time_part}"
    return s


def parse_timestamp_series(ts_raw: pd.Series) -> pd.Series:
    ts_norm = ts_raw.astype(str).map(normalize_timestamp_text)

    # 依次尝试几种常见格式
    formats = [
        "%Y/%m/%d %H:%M:%S.%f",
        "%Y/%m/%d %H:%M:%S",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
    ]

    parsed = pd.Series(pd.NaT, index=ts_norm.index, dtype="datetime64[ns]")
    remaining_mask = ts_norm.ne("")

    for fmt in formats:
        if not remaining_mask.any():
            break
        cur = pd.to_datetime(ts_norm[remaining_mask], format=fmt, errors="coerce")
        success_mask = cur.notna()
        parsed.loc[cur.index[success_mask]] = cur.loc[success_mask]
        remaining_mask.loc[cur.index[success_mask]] = False

    # 兜底: 仍然失败的，再让 pandas 自己猜一次
    if remaining_mask.any():
        cur = pd.to_datetime(ts_norm[remaining_mask], errors="coerce")
        success_mask = cur.notna()
        parsed.loc[cur.index[success_mask]] = cur.loc[success_mask]

    return parsed


def analyze_apc_cols(df: pd.DataFrame, apc_start_idx: int) -> Tuple[List[str], List[str]]:
    candidates = [c for c in list(df.columns[apc_start_idx:]) if c != "ts"]
    kept_apc_cols = [c for c in candidates if df[c].notna().any()]
    dropped_empty_apc_cols = [c for c in candidates if not df[c].notna().any()]
    return kept_apc_cols, dropped_empty_apc_cols


def build_apc_state_table(df: pd.DataFrame, apc_cols: List[str]) -> pd.DataFrame:
    apc_state = df[["ts"] + apc_cols].copy()
    apc_state = apc_state[apc_state[apc_cols].notna().any(axis=1)].copy()
    apc_state = apc_state.sort_values("ts").reset_index(drop=True)
    apc_state[apc_cols] = apc_state[apc_cols].ffill()
    return apc_state


def build_io_event_table(df: pd.DataFrame, io_name_col: str, io_value_col: str) -> pd.DataFrame:
    io_df = df[["ts", io_name_col, io_value_col]].copy()
    io_df = io_df.rename(columns={io_name_col: "io_name", io_value_col: "io_value"})
    io_df = io_df[io_df["io_name"].notna()].copy()
    io_df["io_name"] = io_df["io_name"].astype(str).str.strip()
    io_df = io_df[io_df["io_name"] != ""].copy()
    io_df = io_df.sort_values("ts").reset_index(drop=True)
    return io_df


def add_time_features(io_aligned: pd.DataFrame) -> pd.DataFrame:
    out = io_aligned.copy()

    io_codes, uniques = pd.factorize(out["io_name"], sort=True)
    out["io_id"] = io_codes.astype(int)

    dt_sec = out["ts"].diff().dt.total_seconds().fillna(0.0)
    dt_sec = dt_sec.clip(lower=0.0)
    out["dt_sec"] = dt_sec.astype(float)
    out["log_dt_sec"] = np.log1p(out["dt_sec"]).astype(float)

    sec_of_day = (
        out["ts"].dt.hour * 3600
        + out["ts"].dt.minute * 60
        + out["ts"].dt.second
        + out["ts"].dt.microsecond / 1_000_000.0
    )
    angle = 2 * np.pi * (sec_of_day / 86400.0)
    out["tod_sin"] = np.sin(angle).astype(float)
    out["tod_cos"] = np.cos(angle).astype(float)

    io_mapping = {name: int(idx) for idx, name in enumerate(uniques.tolist())}
    return out, io_mapping


def time_split(df: pd.DataFrame, train_ratio: float, val_ratio: float):
    n = len(df)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    n_test = n - n_train - n_val

    train_df = df.iloc[:n_train].copy()
    val_df = df.iloc[n_train:n_train + n_val].copy()
    test_df = df.iloc[n_train + n_val:].copy()
    return train_df, val_df, test_df, n_train, n_val, n_test


def main():
    parser = argparse.ArgumentParser(description="半导体日志预处理：IO 事件对齐历史 APC 状态")
    parser.add_argument("--input_csv", type=str, required=True, help="原始 CSV 路径")
    parser.add_argument("--output_dir", type=str, required=True, help="输出目录")
    parser.add_argument("--apc_start_idx", type=int, default=3, help="APC 起始列索引，默认第 4 列")
    parser.add_argument("--train_ratio", type=float, default=0.70)
    parser.add_argument("--val_ratio", type=float, default=0.15)
    args = parser.parse_args()

    if args.train_ratio <= 0 or args.val_ratio <= 0 or args.train_ratio + args.val_ratio >= 1:
        raise ValueError("train_ratio 和 val_ratio 必须为正，且 train_ratio + val_ratio < 1")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(
        args.input_csv,
        sep=",",
        low_memory=False,
        na_values=NA_VALUES,
        dtype={0: str, 1: str},
    )
    raw_rows = len(df)

    if len(df.columns) < 4:
        raise ValueError(
            f"读取后的列数只有 {len(df.columns)}，明显不对。请检查文件是否真的是逗号分隔的 CSV。"
        )

    ts_col = infer_timestamp_col(df)
    io_name_col = infer_io_name_col(df)
    io_value_col = infer_io_value_col(df)

    df = df.copy()
    df = df.rename(columns={ts_col: "ts"})

    # 解析时间戳
    df["ts"] = parse_timestamp_series(df["ts"])
    df = df[df["ts"].notna()].copy()
    df = df.sort_values("ts").reset_index(drop=True)
    parsed_rows = len(df)

    print(f"[DEBUG] raw_rows={raw_rows}, parsed_rows={parsed_rows}, total_cols={len(df.columns)}")
    print(f"[DEBUG] first_8_cols={df.columns[:8].tolist()}")

    if parsed_rows == 0:
        raise ValueError(
            "时间戳解析后没有剩余数据。请检查第 1 列格式，当前脚本支持例如：2026/3/10 10/32/22.857"
        )

    # IO 值转数值
    df[io_value_col] = pd.to_numeric(df[io_value_col], errors="coerce")

    # APC 候选列转数值，非数值一律置 NaN
    apc_candidate_cols = list(df.columns[args.apc_start_idx:])
    for c in apc_candidate_cols:
        if c == "ts":
            continue
        df[c] = pd.to_numeric(df[c], errors="coerce")

    apc_cols, dropped_empty_apc_cols = analyze_apc_cols(df, args.apc_start_idx)

    print(f"[DEBUG] apc_start_idx={args.apc_start_idx}")
    print(f"[DEBUG] candidate_apc_cols={len(df.columns[args.apc_start_idx:])}")
    print(f"[DEBUG] kept_apc_cols={len(apc_cols)}")
    print(f"[DEBUG] dropped_empty_apc_cols={len(dropped_empty_apc_cols)}")

    if not apc_cols:
        print("[DEBUG] all columns =", df.columns.tolist())
        raise ValueError(
            "没有可用的 APC 列。通常是以下原因之一："
            "1) 输入文件不是原始 CSV；"
            "2) apc_start_idx 设置不对；"
            "3) APC 列内容不是数值；"
            "4) 文件中 APC 值本身全空。"
        )

    apc_state = build_apc_state_table(df, apc_cols)
    io_events = build_io_event_table(df, io_name_col, io_value_col)

    aligned = pd.merge_asof(
        io_events.sort_values("ts"),
        apc_state.sort_values("ts"),
        on="ts",
        direction="backward",
        allow_exact_matches=True,
    )

    events_without_apc_history = int(aligned[apc_cols].isna().all(axis=1).sum())

    # 再保险：只使用历史 APC；没有历史的样本直接删除
    aligned = aligned[aligned[apc_cols].notna().any(axis=1)].copy()
    aligned = aligned.sort_values("ts").reset_index(drop=True)

    aligned, io_mapping = add_time_features(aligned)

    # event_table：用于检查和后续训练的中间表
    event_cols = ["ts", "io_name", "io_id", "io_value"] + apc_cols + ["dt_sec", "log_dt_sec", "tod_sin", "tod_cos"]
    event_table = aligned[event_cols].copy()

    train_df, val_df, test_df, n_train, n_val, n_test = time_split(
        event_table, args.train_ratio, args.val_ratio
    )

    event_table_path = output_dir / "event_table.csv"
    train_path = output_dir / "train.csv"
    val_path = output_dir / "val.csv"
    test_path = output_dir / "test.csv"
    meta_path = output_dir / "meta.json"
    summary_path = output_dir / "summary.json"
    io_map_path = output_dir / "io_mapping.json"

    event_table.to_csv(event_table_path, index=False)
    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    meta = {
        "apc_cols": apc_cols,
        "target_cols": apc_cols,
        "dropped_empty_apc_cols": dropped_empty_apc_cols,
        "num_apc": len(apc_cols),
        "num_io": int(event_table["io_id"].nunique()),
        "enc_in_raw": len(apc_cols) + 6,
        "enc_in_raw_explain": "io_id + io_value + APC历史状态 + dt_sec + log_dt_sec + tod_sin + tod_cos",
        "c_out": len(apc_cols),
        "feature_cols": ["io_name", "io_id", "io_value"] + apc_cols + ["dt_sec", "log_dt_sec", "tod_sin", "tod_cos"],
        "ts_parse_examples": {
            "supported_example_1": "2026/3/10 10/32/22.857",
            "supported_example_2": "2026/3/10 10:32:22.857",
        },
    }

    summary = {
        "raw_rows": int(raw_rows),
        "parsed_rows": int(parsed_rows),
        "apc_state_rows": int(len(apc_state)),
        "io_event_rows_before_alignment": int(len(io_events)),
        "event_rows_after_alignment": int(len(event_table)),
        "num_apc": int(len(apc_cols)),
        "num_dropped_empty_apc": int(len(dropped_empty_apc_cols)),
        "dropped_empty_apc_cols": dropped_empty_apc_cols,
        "num_io": int(event_table["io_id"].nunique()),
        "train_rows": int(n_train),
        "val_rows": int(n_val),
        "test_rows": int(n_test),
        "events_without_apc_history": int(events_without_apc_history),
        "output_event_csv": str(event_table_path),
        "output_train_csv": str(train_path),
        "output_val_csv": str(val_path),
        "output_test_csv": str(test_path),
        "output_meta_json": str(meta_path),
        "output_summary_json": str(summary_path),
        "output_io_mapping_json": str(io_map_path),
        "alignment": {
            "method": "merge_asof(direction='backward')",
            "uses_future_apc": False,
            "drop_events_without_history": True,
            "events_without_history": int(events_without_apc_history),
        },
        "time_feature_note": {
            "dt_sec": "与上一个 IO 事件的秒级间隔，>=0",
            "log_dt_sec": "np.log1p(dt_sec)，>=0",
            "tod_sin_cos": "一天中的周期编码，范围[-1, 1]，允许负数",
        },
    }

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    with open(io_map_path, "w", encoding="utf-8") as f:
        json.dump(io_mapping, f, ensure_ascii=False, indent=2)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
