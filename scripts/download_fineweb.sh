#!/bin/bash
# Download FineWeb sample-10BT dataset to local storage for faster training.
# Usage: bash scripts/download_fineweb.sh

set -euo pipefail

OUTPUT_DIR="/home/greenland-user/data/fineweb-10BT/sample/10BT"
REPO_ID="HuggingFaceFW/fineweb"
SUBSET="sample-10BT"

mkdir -p "$OUTPUT_DIR"

echo "Downloading ${REPO_ID} (${SUBSET}) to ${OUTPUT_DIR} ..."

python3 -c "
from huggingface_hub import snapshot_download
snapshot_download(
    repo_id='${REPO_ID}',
    repo_type='dataset',
    allow_patterns='sample/10BT/*.parquet',
    local_dir='${OUTPUT_DIR}',
)
"

echo "Download complete. Files saved to ${OUTPUT_DIR}"
echo "Parquet files:"
find "$OUTPUT_DIR" -name "*.parquet" | head -20
echo "Total size:"
du -sh "$OUTPUT_DIR"
