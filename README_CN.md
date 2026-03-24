# 半导体日志 + TSLib 本地版（适配你当前目录）

这版默认按你截图里的目录来跑：

- `~/Time-Series-Library-main`
- `~/20260310_merge_delete.csv`
- `~/miniconda3`

建议把这个压缩包解压到：

```bash
~/semiconductor_tslib_current_layout
```

最终目录大概是：

```text
~
├── miniconda3
├── Time-Series-Library-main
├── 20260310_merge_delete.csv
└── semiconductor_tslib_current_layout
```

## 1. 准备环境

```bash
cd ~/semiconductor_tslib_current_layout
bash scripts/prepare_env.sh
source ~/miniconda3/etc/profile.d/conda.sh
conda activate tslib
```

## 2. 一键跑完整流程

```bash
cd ~/semiconductor_tslib_current_layout
bash scripts/run_local_full.sh
```

这个脚本会自动：

1. 预处理 `~/20260310_merge_delete.csv`
2. 生成 `~/semiconductor_processed/event_table.csv`
3. 把自定义 DataLoader 和模型补丁复制到 `~/Time-Series-Library-main`
4. 进入 `~/Time-Series-Library-main` 开始训练

## 3. 如果你的文件名还是带 `(2)`

```bash
RAW_CSV="$HOME/20260310_merge_delete (2).csv" bash scripts/run_local_full.sh
```

## 4. 泄露控制

预处理里明确使用：

```python
pd.merge_asof(..., direction="backward")
```

每个 IO 事件只拿它之前最近一次 APC 状态，不会看到未来 APC。

## 5. 空 APC 列处理

全空 APC 列会被直接删除，不参与训练，不参与预测。

你可以在下面两个文件里检查：

- `~/semiconductor_processed/meta.json`
- `~/semiconductor_processed/summary.json`

## 6. 常用调参

```bash
SEQ_LEN=96 PRED_LEN=16 NODE_DIM=16 D_MODEL=256 bash scripts/run_local_full.sh
```
