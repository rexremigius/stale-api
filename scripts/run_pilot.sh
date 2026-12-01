#!/usr/bin/env bash
# 3-item pilot (plus the two harness examples), end to end, on one machine.
# These are the same 5 items behind results/pilot/; the full item set in items/
# runs through scripts/run_open_model.sh instead. Needs Docker running. The HF
# backend runs Qwen2.5-Coder-1.5B on MPS (Apple silicon) or CUDA. check-items
# writes to results/pilot/ so it doesn't overwrite the full-set table in
# results/item_checks.json.
# The pilot's docs condition was called full_docs_before_task; that placeholder template is now
# prompts/full_docs_top.yaml (same layout: docs, then task, then instruction). A rerun therefore
# writes condition "full_docs_top" where results/pilot/ says "full_docs_before_task".
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${MODEL:-qwen2.5-coder-1.5b}
DEVICE=${DEVICE:-mps}
OUT=results/pilot
PILOT=(items/pilot items/real/before/sqlalchemy_query.json items/examples)

python -m stale_api validate "${PILOT[@]}"
python -m stale_api build-envs "${PILOT[@]}"
python -m stale_api check-items "${PILOT[@]}" --out "$OUT/item_checks.json"

python -m stale_api generate --model "$MODEL" --items "${PILOT[@]}" \
  --conditions no_docs full_docs_top --backend hf --device "$DEVICE" --dtype float16 \
  --out "$OUT/generations_$MODEL.jsonl"

python -m stale_api eval --items "${PILOT[@]}" --generations "$OUT/generations_$MODEL.jsonl" \
  --out "$OUT/eval_$MODEL.jsonl"

python -m stale_api prior --model "$MODEL" --items "${PILOT[@]}" --evals "$OUT/eval_$MODEL.jsonl" \
  --logprob --backend hf --device "$DEVICE" --dtype float16 --out "$OUT/prior_$MODEL.csv"

python -m stale_api analyze --evals "$OUT/eval_$MODEL.jsonl" --prior "$OUT/prior_$MODEL.csv" \
  --out-dir "$OUT/analysis"
