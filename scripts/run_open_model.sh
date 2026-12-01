#!/usr/bin/env bash
# One open model, end to end, on an Apple-silicon Mac (Hugging Face backend, MPS, float16):
#   1. generate      sample completions for every (item, condition); resumes if interrupted
#   2. log-probs     teacher-forced old-vs-new log-probs, one CSV per condition
#   3. eval          Docker sandbox, pinned library versions per item
#   4. prior table   no-docs old-API rate + the step-2 log-probs (no model reload)
#
#   scripts/run_open_model.sh qwen2.5-coder-7b                                  # no-docs baseline
#   CONDITIONS="no_docs full_docs_top full_docs_bottom" scripts/run_open_model.sh qwen2.5-coder-7b
#
# Env:  CONDITIONS  prompt templates in prompts/ (default: no_docs)
#       N           samples per prompt (default: configs/generation.yaml)
#       ITEMS       item dirs/files (default: "items/pilot items/real")
#       OUT         output dir (default: results/runs/<model>)
#
# Memory: a 7B-class model peaks near 18 GB. On a 24 GB Mac, quit Docker Desktop before
# starting. Steps 1-2 need no Docker; the script starts Docker itself for step 3.
# Bigger models (Qwen 32B, Gemma 31B) go through OpenRouter: python -m stale_api api-generate.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${1:?usage: scripts/run_open_model.sh <model key from configs/models.yaml open_models>}
CONDITIONS=${CONDITIONS:-no_docs}
ITEMS=${ITEMS:-items/pilot items/real}
OUT=${OUT:-results/runs/$MODEL}
NARG=()
if [ -n "${N:-}" ]; then NARG=(--n "$N"); fi
HF=(--backend hf --device mps --dtype float16)
mkdir -p "$OUT"

if docker info >/dev/null 2>&1; then
  echo "note: Docker is running and holds several GB. For 7B-class models, quit it first (it's only needed for step 3)." >&2
fi

echo "== 1/4 generate ($MODEL; conditions: $CONDITIONS)"
# shellcheck disable=SC2086  # ITEMS and CONDITIONS are space-separated lists on purpose
python -m stale_api generate --model "$MODEL" --items $ITEMS --conditions $CONDITIONS \
  ${NARG[@]+"${NARG[@]}"} "${HF[@]}" --out "$OUT/generations.jsonl"

echo "== 2/4 log-probs"
for c in $CONDITIONS; do
  # shellcheck disable=SC2086
  python -m stale_api prior --model "$MODEL" --items $ITEMS --condition "$c" --logprob "${HF[@]}" \
    --out "$OUT/logprob_$c.csv"
done

echo "== 3/4 eval (Docker)"
if ! docker info >/dev/null 2>&1; then
  echo "starting Docker Desktop..." >&2
  open -a Docker
  for _ in $(seq 1 60); do docker info >/dev/null 2>&1 && break; sleep 3; done
  docker info >/dev/null 2>&1 || { echo "Docker didn't start; start it and rerun (steps 1-2 won't redo work)" >&2; exit 1; }
fi
# shellcheck disable=SC2086
python -m stale_api eval --items $ITEMS --generations "$OUT/generations.jsonl" --out "$OUT/eval.jsonl"

echo "== 4/4 prior table"
case " $CONDITIONS " in
  *" no_docs "*)
    # shellcheck disable=SC2086
    python -m stale_api prior --model "$MODEL" --items $ITEMS --evals "$OUT/eval.jsonl" \
      --logprob-from "$OUT/logprob_no_docs.csv" --out "$OUT/prior.csv" ;;
  *) echo "skipped: the prior table needs the no_docs condition" ;;
esac
echo "done: $OUT"
