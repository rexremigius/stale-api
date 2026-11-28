#!/usr/bin/env bash
# 3-item pilot (plus the two harness examples), end to end, on one machine.
# Needs Docker running. The HF backend runs Qwen2.5-Coder-1.5B on MPS (Apple
# silicon) or CUDA; on Colab use --backend vllm instead.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-qwen2.5-coder-1.5b}
DEVICE=${DEVICE:-mps}
OUT=results/pilot

python -m stale_api validate items/
python -m stale_api build-envs items/
python -m stale_api check-items items/ --out results/item_checks.json

python -m stale_api generate --model "$MODEL" --items items/ \
  --conditions no_docs full_docs_before_task --backend hf --device "$DEVICE" --dtype float16 \
  --out "$OUT/generations_$MODEL.jsonl"

python -m stale_api eval --items items/ --generations "$OUT/generations_$MODEL.jsonl" \
  --out "$OUT/eval_$MODEL.jsonl"

python -m stale_api prior --model "$MODEL" --items items/ --evals "$OUT/eval_$MODEL.jsonl" \
  --logprob --backend hf --device "$DEVICE" --dtype float16 --out "$OUT/prior_$MODEL.csv"

python -m stale_api analyze --evals "$OUT/eval_$MODEL.jsonl" --prior "$OUT/prior_$MODEL.csv" \
  --out-dir "$OUT/analysis"
