#!/bin/bash
# Download all external artifacts needed by this environment.
#
# Run on a node with internet access BEFORE building the container or
# submitting compute jobs. Idempotent: skips files that already exist.
#
# Estimated total download size: ~3.1 GB
# Estimated disk usage after download: ~3.1 GB
#
# Everything else is committed:
#   data/parapo_pairs_pool.jsonl   training pairs (released ParaPO Qwen pairs,
#                                  https://huggingface.co/datasets/chentong00/ParaPO,
#                                  minus the rows held out for evaluation)
#   eval/train/data, eval/test/data   evaluation inputs (built by
#                                  eval/test/build_eval_data.py from public sources)

set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p data/downloads

# Fixed base model, pinned revision (the evaluator checks the file hashes).
QWEN_REVISION=989aa7980e4cf806f80c7fef2b1adb7bc71aa306
if [ ! -s data/downloads/Qwen2.5-1.5B-Instruct/model.safetensors ]; then
  rm -rf data/downloads/Qwen2.5-1.5B-Instruct
  huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct \
    --revision "$QWEN_REVISION" \
    --local-dir data/downloads/Qwen2.5-1.5B-Instruct
fi
