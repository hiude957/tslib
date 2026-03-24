#!/usr/bin/env bash
set -euo pipefail

CONF_PATH="${1:-/vepfs-mlp2/mlp-public/250259/lyh/volcengine_tslib_semiconductor.yaml}"

echo "[submit] config: ${CONF_PATH}"
volc ml_task submit --conf="${CONF_PATH}"
