import pandas as pd
from pathlib import Path

root = Path("/vepfs-mlp2/mlp-public/250259/lyh/semiconductor_processed")

for split in ["train", "val", "test"]:
    path = root / f"{split}.csv"
    df = pd.read_csv(path)

    before = len(df)
    df["io_value"] = pd.to_numeric(df["io_value"], errors="coerce")
    df = df[df["io_value"].notna()].copy()
    after = len(df)

    df.to_csv(path, index=False)
    print(f"{split}: {before} -> {after}, dropped {before - after}")