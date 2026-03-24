# Semiconductor + TSLib 补丁包（匹配 preprocess_semiconductor_complete.py）

这个补丁包用于把你的半导体事件数据接进 TSLib。

包含：
- `tslib_patch/models/SemiconductorIOTransformer.py`
- `tslib_patch/data_provider/data_loader_semiconductor.py`
- `tslib_patch/data_provider/data_factory.py`
- `apply_patch.sh`
- `scripts/smoke_train.sh`

## 使用方法

```bash
cd ~/semiconductor_tslib_patch_v3
bash apply_patch.sh ~/Time-Series-Library-main
bash scripts/smoke_train.sh ~/Time-Series-Library-main ~/semiconductor_processed
```

如果你的路径是：
- TSLib: `/vepfs-mlp2/mlp-public/250259/lyh/Time-Series-Library-main`
- 数据: `/vepfs-mlp2/mlp-public/250259/lyh/semiconductor_processed`

则运行：

```bash
cd /vepfs-mlp2/mlp-public/250259/lyh/semiconductor_tslib_patch_v3
bash apply_patch.sh /vepfs-mlp2/mlp-public/250259/lyh/Time-Series-Library-main
bash scripts/smoke_train.sh /vepfs-mlp2/mlp-public/250259/lyh/Time-Series-Library-main /vepfs-mlp2/mlp-public/250259/lyh/semiconductor_processed
```
