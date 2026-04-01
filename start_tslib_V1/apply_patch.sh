#!/usr/bin/env bash
set -euo pipefail

TSLIB_ROOT="${1:-$HOME/Time-Series-Library-main}"
PATCH_ROOT="$(cd "$(dirname "$0")" && pwd)/tslib_patch"

if [ ! -d "$TSLIB_ROOT" ]; then
  echo "[error] TSLib 目录不存在: $TSLIB_ROOT"
  exit 1
fi

mkdir -p "$TSLIB_ROOT/data_provider" "$TSLIB_ROOT/models"
cp "$PATCH_ROOT/data_provider/data_loader_semiconductor.py" "$TSLIB_ROOT/data_provider/"
cp "$PATCH_ROOT/models/SemiconductorIOTransformer.py" "$TSLIB_ROOT/models/"
cp "$PATCH_ROOT/data_provider/data_factory.py" "$TSLIB_ROOT/data_provider/data_factory.py"

echo "[ok] 已完成 TSLib 打补丁: $TSLIB_ROOT"
