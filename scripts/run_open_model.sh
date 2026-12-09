#!/usr/bin/env bash
# One open model end to end on the Mac (HF backend, MPS, float16):
# generate, then log-probs per condition, then eval in Docker, then the prior table.
# Generation resumes if it's interrupted.
#
#   scripts/run_open_model.sh qwen2.5-coder-7b
#   CONDITIONS="no_docs full_docs_top" N=5 scripts/run_open_model.sh qwen2.5-coder-7b
#
# Env: CONDITIONS (default no_docs), N, ITEMS (default "items/pilot items/real"), OUT (default results/runs/<model>).
# The 7B peaks near 18 GB, so on a 24 GB Mac quit Docker Desktop first; the script starts it again for eval.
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
