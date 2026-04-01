import json
import os
from typing import Tuple

import numpy as np
import pandas as pd
from torch.utils.data import Dataset


class Dataset_Semiconductor(Dataset):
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
        self.seq_len = size[0]
        self.label_len = size[1]
        self.pred_len = size[2]
        self.flag = flag
        self.root_path = root_path
        self.data_path = data_path
        self.scale = False
        self.n_mark = 1
        self._read_data()

    def _read_data(self):
        event_path = os.path.join(self.root_path, self.data_path)
        meta_path = os.path.join(self.root_path, "meta.json")
        if not os.path.exists(event_path):
            raise FileNotFoundError(f"event table not found: {event_path}")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"meta.json not found: {meta_path}")

        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        df = pd.read_csv(event_path)
        self.numeric_input_cols = meta["numeric_input_cols"]
        self.io_id_col = meta["io_id_col"]
        self.target_cols = meta["target_cols"]

        all_x_num = df[self.numeric_input_cols].astype(np.float32).values
        all_io_id = df[self.io_id_col].astype(np.float32).values.reshape(-1, 1)
        all_x = np.concatenate([all_x_num, all_io_id], axis=1)
        all_y = df[self.target_cols].astype(np.float32).values

        n = len(df)
        train_end = int(meta["train_end"])
        val_end = int(meta["val_end"])
        border_map = {
            "train": (0, train_end),
            "val": (max(0, train_end - self.seq_len), val_end),
            "test": (max(0, val_end - self.seq_len), n),
        }
        if self.flag not in border_map:
            raise ValueError(f"Unsupported flag: {self.flag}")

        border1, border2 = border_map[self.flag]
        self.data_x = all_x[border1:border2]
        self.data_y = all_y[border1:border2]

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
