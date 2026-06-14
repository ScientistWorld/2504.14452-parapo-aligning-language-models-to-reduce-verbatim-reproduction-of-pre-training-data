#!/bin/bash
# Download all data and models needed for this environment.
#
# Run on a node with internet access BEFORE building the container
# or submitting compute jobs.
#
# This script should be idempotent — safe to run multiple times.
# It should skip files that already exist.
#
# Update the storage estimate below as you add downloads.
#
# Estimated total download size: ~3.1 GB
# Estimated disk usage after extraction: ~3.2 GB

set -euo pipefail

cd "$(dirname "$0")/.."

mkdir -p data/downloads

if [ ! -s data/downloads/dpo_data_pile_cc_qwen.jsonl ]; then
  curl -L --fail \
    -o data/downloads/dpo_data_pile_cc_qwen.jsonl.tmp \
    https://huggingface.co/datasets/chentong00/ParaPO/resolve/main/dpo_data_pile_cc_qwen.jsonl
  mv data/downloads/dpo_data_pile_cc_qwen.jsonl.tmp data/downloads/dpo_data_pile_cc_qwen.jsonl
fi

if [ ! -f data/downloads/Qwen2.5-1.5B-Instruct/.download_complete ]; then
  rm -rf data/downloads/Qwen2.5-1.5B-Instruct
  huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
    --local-dir data/downloads/Qwen2.5-1.5B-Instruct
  touch data/downloads/Qwen2.5-1.5B-Instruct/.download_complete
fi
