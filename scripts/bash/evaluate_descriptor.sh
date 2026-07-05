#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "${BASH_SOURCE[0]%/*}" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON:-python}"
EXTRACTION_CONFIG="${1:-configs/eval/segmentation.yaml}"
FRAME_CONFIG="${2:-configs/eval/retrieval.yaml}"
SUBMAP_CONFIG="${3:-configs/eval/retrieval_submap.yaml}"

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

echo "Extracting SGMD descriptors with ${EXTRACTION_CONFIG}"
"${PYTHON_BIN}" scripts/extract_descriptors.py "${EXTRACTION_CONFIG}"

echo "Evaluating frame retrieval with ${FRAME_CONFIG}"
"${PYTHON_BIN}" scripts/evaluate_retrieval.py "${FRAME_CONFIG}"

echo "Evaluating submap retrieval with ${SUBMAP_CONFIG}"
"${PYTHON_BIN}" scripts/evaluate_retrieval.py "${SUBMAP_CONFIG}"

echo "Descriptor evaluation completed."
