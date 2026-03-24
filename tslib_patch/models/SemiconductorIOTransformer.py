import json
import os

import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        meta_path = os.path.join(configs.root_path, "meta.json")
        if not os.path.exists(meta_path):
            raise FileNotFoundError(f"meta.json not found: {meta_path}")
        with open(meta_path, "r", encoding="utf-8") as f:
            meta = json.load(f)

        self.pred_len = configs.pred_len
        self.apc_dim = len(meta["apc_cols"])
        self.num_io = int(meta["num_io"])
        self.io_emb_dim = int(getattr(configs, "node_dim", 16))
        self.numeric_dim = len(meta["numeric_input_cols"])
        self.d_model = int(configs.d_model)

        self.io_embedding = nn.Embedding(self.num_io + 1, self.io_emb_dim, padding_idx=0)
        self.input_proj = nn.Linear(self.numeric_dim + self.io_emb_dim, self.d_model)
        self.pos_embedding = nn.Parameter(torch.randn(1, configs.seq_len, self.d_model) * 0.02)
        self.dropout = nn.Dropout(configs.dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.d_model,
            nhead=configs.n_heads,
            dim_feedforward=configs.d_ff,
            dropout=configs.dropout,
            activation=configs.activation,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=configs.e_layers)
        self.norm = nn.LayerNorm(self.d_model)

        self.head = nn.Sequential(
            nn.Linear(self.d_model * 2, configs.d_ff),
            nn.GELU(),
            nn.Dropout(configs.dropout),
            nn.Linear(configs.d_ff, self.pred_len * self.apc_dim),
        )

    def forward(self, x_enc, x_mark_enc=None, x_dec=None, x_mark_dec=None):
        io_id = x_enc[..., -1].long().clamp(min=0, max=self.num_io)
        x_num = x_enc[..., :-1]
        io_emb = self.io_embedding(io_id)
        x = torch.cat([x_num, io_emb], dim=-1)
        x = self.input_proj(x)
        x = x + self.pos_embedding[:, : x.size(1), :]
        x = self.dropout(x)
        h = self.encoder(x)
        h = self.norm(h)
        h_last = h[:, -1, :]
        h_mean = h.mean(dim=1)
        h_summary = torch.cat([h_last, h_mean], dim=-1)
        out = self.head(h_summary)
        out = out.view(x_enc.size(0), self.pred_len, self.apc_dim)
        return out
