#!/bin/bash
# Download a checkpoint from HuggingFace Hub.
# Usage:
#   bash scripts/download_ckpt.sh ckpt-40000
#   bash scripts/download_ckpt.sh final
#   bash scripts/download_ckpt.sh ckpt-40000 xxzhou/adamem-pretrain-ckpt outputs/pretrain

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: bash scripts/download_ckpt.sh <ckpt_name> [repo_id] [output_dir]"
    echo "  ckpt_name:  checkpoint name (e.g., ckpt-7000, final)"
    echo "  repo_id:    HuggingFace repo (default: xxzhou/adamem-pretrain-ckpt)"
    echo "  output_dir: local save directory (default: outputs/pretrain)"
    exit 1
fi

CKPT_NAME="$1"
REPO_ID="${2:-xxzhou/adamem-pretrain-ckpt}"
OUTPUT_DIR="${3:-outputs/pretrain}"
LOCAL_PATH="${OUTPUT_DIR}/${CKPT_NAME}"

mkdir -p "$OUTPUT_DIR"

echo "Downloading ${REPO_ID}/${CKPT_NAME} -> ${LOCAL_PATH} ..."

python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='${REPO_ID}',
    repo_type='model',
    allow_patterns='${CKPT_NAME}/*',
    local_dir='${OUTPUT_DIR}',
)
print('Download complete: ${LOCAL_PATH}')
"

echo "Files:"
ls -lh "$LOCAL_PATH"
