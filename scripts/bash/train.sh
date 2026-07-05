#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "${BASH_SOURCE[0]%/*}" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON:-python}"
CONFIG="${1:-configs/train/semantic_kitti_five_phase.yaml}"

require_env() {
  local name="$1"
  if [[ -z "${!name:-}" ]]; then
    echo "Error: ${name} is not set." >&2
    exit 2
  fi
}

require_env SEMANTICKITTI_ROOT
require_env SGMD_OUTPUT_ROOT

cd "${REPO_ROOT}"
if [[ -n "${SGMD_RESUME_CHECKPOINT:-}" ]]; then
  echo "Resuming SGMD from ${SGMD_RESUME_CHECKPOINT}"
fi
echo "Starting SGMD training with ${CONFIG}"
"${PYTHON_BIN}" scripts/train.py "${CONFIG}"
