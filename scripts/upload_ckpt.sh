#!/bin/bash
# Upload a checkpoint to HuggingFace Hub for cross-machine migration.
# Usage:
#   bash scripts/upload_ckpt.sh outputs/pretrain/ckpt-7000
#   bash scripts/upload_ckpt.sh outputs/pretrain/final
#   bash scripts/upload_ckpt.sh outputs/pretrain/ckpt-7000 xxzhou/adamem-pretrain-ckpt

set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: bash scripts/upload_ckpt.sh <checkpoint_path> [repo_id]"
    echo "  checkpoint_path: local path to checkpoint directory (e.g., outputs/pretrain/ckpt-7000)"
    echo "  repo_id:         HuggingFace repo (default: xxzhou/adamem-pretrain-ckpt)"
    exit 1
fi

CKPT_PATH="$1"
REPO_ID="${2:-xxzhou/adamem-pretrain-ckpt}"
CKPT_NAME=$(basename "$CKPT_PATH")

if [ ! -d "$CKPT_PATH" ]; then
    echo "Error: checkpoint directory not found: $CKPT_PATH"
    exit 1
fi

echo "Uploading ${CKPT_PATH} -> ${REPO_ID}/${CKPT_NAME} ..."

python3 -c "
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(repo_id='${REPO_ID}', repo_type='model', exist_ok=True)
api.upload_folder(
    folder_path='${CKPT_PATH}',
    repo_id='${REPO_ID}',
    path_in_repo='${CKPT_NAME}',
    repo_type='model',
)
print('Upload complete: ${REPO_ID}/${CKPT_NAME}')
"
