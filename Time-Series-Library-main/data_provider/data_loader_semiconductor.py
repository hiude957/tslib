import json
import os
from typing import Tuple

import numpy as np
import pandas as pd
from torch.utils.data import Dataset


class Dataset_Semiconductor(Dataset):
    """
    Uses the already split files produced by preprocess_semiconductor_complete.py:
      train.csv / val.csv / test.csv

    Input columns:
      apc_cols + [io_value, dt_sec, log_dt_sec, tod_sin, tod_cos] + [io_id]

    Target columns:
      apc_cols
    """

    def __init__(
        self,
        args,
        root_path,
        data_path,
        flag="train",
        size=None,
        features="M",
        target="OT",
        timeenc=0,
        freq="s",
        seasonal_patterns=None,
    ):
        super().__init__()
        if size is None:
            raise ValueError("size must be [seq_len, label_len, pred_len]")

        self.args = args
        self.seq_len = int(size[0])
        self.label_len = int(size[1])
        self.pred_len = int(size[2])
        self.flag = flag
        self.features = features
        self.target = target
        self.timeenc = timeenc
        self.freq = freq
        self.scale = False
        self.root_path = root_path
        self.data_path = data_path

        self._read_data()

    def _read_data(self):
        meta_path = os.path.join(self.root_path, "meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"meta.json not found: {meta_path}")

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        file_map = {
            "train": "train.csv",
            "val": "val.csv",
            "test": "test.csv",
        }
        if self.flag not in file_map:
            raise ValueError(f"Unsupported flag: {self.flag}")

        csv_path = os.path.join(self.root_path, file_map[self.flag])
        if not os.path.exists(csv_path):
            raise FileNotFoundError(f"split file not found: {csv_path}")

        df = pd.read_csv(csv_path)
        self.apc_cols = meta["apc_cols"]
        self.target_cols = meta["target_cols"]
        self.io_id_col = "io_id"
        self.numeric_input_cols = self.apc_cols + ["io_value", "dt_sec", "log_dt_sec", "tod_sin", "tod_cos"]

        all_x_num = df[self.numeric_input_cols].astype(np.float32).values
        all_io_id = df[[self.io_id_col]].astype(np.float32).values
        self.data_x = np.concatenate([all_x_num, all_io_id], axis=1)
        self.data_y = df[self.target_cols].astype(np.float32).values
        self.n_mark = 1

    def __len__(self):
        usable = len(self.data_x) - self.seq_len - self.pred_len + 1
        return max(0, usable)

    def __getitem__(self, index: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = s_end + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]

        seq_x_mark = np.zeros((self.seq_len, self.n_mark), dtype=np.float32)
        seq_y_mark = np.zeros((self.label_len + self.pred_len, self.n_mark), dtype=np.float32)

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def inverse_transform(self, data):
        return data
