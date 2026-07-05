#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "${BASH_SOURCE[0]%/*}" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON:-python}"
CONFIG="${1:-configs/eval/segmentation.yaml}"

require_env() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    echo "Error: ${name} is not set." >&2
    exit 2
  fi
}

require_env SEMANTICKITTI_ROOT
require_env SGMD_OUTPUT_ROOT
require_env SGMD_CHECKPOINT

cd "${REPO_ROOT}"
echo "Running semantic segmentation inference with ${CONFIG}"
"${PYTHON_BIN}" scripts/infer_segmentation.py "${CONFIG}"
