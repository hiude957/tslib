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
cp "$PATCH_ROOT/data_provider/data_factory.py" "$TSLIB_ROOT/data_provider/data_factory.py"
cp "$PATCH_ROOT/models/SemiconductorIOTransformer.py" "$TSLIB_ROOT/models/"

# patch exp/exp_basic.py so the new model is imported and registered
python - <<'PY' "$TSLIB_ROOT/exp/exp_basic.py"
import io
import os
import re
import sys

path = sys.argv[1]
if not os.path.exists(path):
    raise SystemExit(f"exp_basic.py not found: {path}")

with open(path, 'r', encoding='utf-8') as f:
    text = f.read()

original = text

if 'SemiconductorIOTransformer' not in text:
    m = re.search(r'from models import ([^\n]+)', text)
    if m:
        line = m.group(0)
        if 'SemiconductorIOTransformer' not in line:
            text = text.replace(line, line + ', SemiconductorIOTransformer', 1)

if "'SemiconductorIOTransformer': SemiconductorIOTransformer" not in text:
    text = re.sub(
        r"(\n\s*'MultiPatchFormer'\s*:\s*MultiPatchFormer\s*,?\n)",
        r"\1        'SemiconductorIOTransformer': SemiconductorIOTransformer,\n",
        text,
        count=1,
    )
    if "'SemiconductorIOTransformer': SemiconductorIOTransformer" not in text:
        text = re.sub(
            r"(\n\s*}\n\s*if args\.model == 'Mamba':)",
            r"\n        'SemiconductorIOTransformer': SemiconductorIOTransformer,\n    }\n\1",
            text,
            count=1,
        )

if text == original:
    print('[ok] exp_basic.py 已经包含 SemiconductorIOTransformer 或无需修改')
else:
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)
    print('[ok] 已修改 exp_basic.py，加入 SemiconductorIOTransformer')
PY

echo "[ok] 已完成 TSLib 打补丁: $TSLIB_ROOT"
