#!/usr/bin/env bash
# One hosted model (Gemini API), end to end:
#   1. generate      no-docs baseline (N_BASE samples) + every docs condition (N samples); resumable
#   2. eval          Docker sandbox, pinned library versions per item (needs Docker running)
#   3. prior table   behavioral prior only: hosted models return no log-probs
#   4. error analysis  tables + review sheets in $OUT/error_analysis/
#
#   export GEMINI_API_KEY=...
#   scripts/run_api_model.sh gemini-3.1-flash-lite            # Batch API (half price)
#   MODE=interactive RPM=15 scripts/run_api_model.sh gemma-4-31b-api
#
# Env:  MODE        batch (default) or interactive
#       RPM         interactive only: max requests per minute (match your AI Studio tier)
#       N_BASE      no-docs samples per item (default 10, like the Qwen baselines)
#       N           docs-condition samples per item (default: configs/generation.yaml, 5)
#       ITEMS       default "items/pilot items/real items/synthetic"
#       CONDITIONS  docs conditions (default: all 8 templates besides no_docs)
#       OUT         default results/runs/<model>
#       EXTRA       extra flags for gemini-generate, e.g. "--fold-system"
#
# Run `python -m stale_api gemini-generate --model <model> --preflight` once first: it checks that the
# model takes a system instruction and whether the seed is honoured (record the answer in docs/API_RUNS.md).
# A batch run can take hours; Ctrl-C is safe. Rerunning the script collects submitted jobs instead of
# resubmitting them (job names are kept in $OUT/generations.jsonl.batches.json).
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL=${1:?usage: scripts/run_api_model.sh <hosted model key from configs/models.yaml>}
MODE=${MODE:-batch}
ITEMS=${ITEMS:-items/pilot items/real items/synthetic}
CONDITIONS=${CONDITIONS:-full_docs_top full_docs_bottom changelog_top changelog_bottom docs_warning_top docs_warning_bottom full_docs_padded_top full_docs_padded_bottom}
N_BASE=${N_BASE:-10}
OUT=${OUT:-results/runs/$MODEL}
GEN=(python -m stale_api gemini-generate --model "$MODEL" --out "$OUT/generations.jsonl")
if [ "$MODE" = batch ]; then GEN+=(--batch); elif [ -n "${RPM:-}" ]; then GEN+=(--rpm "$RPM"); fi
# shellcheck disable=SC2206  # EXTRA is a space-separated flag list on purpose
if [ -n "${EXTRA:-}" ]; then GEN+=($EXTRA); fi
NARG=()
if [ -n "${N:-}" ]; then NARG=(--n "$N"); fi
mkdir -p "$OUT"

echo "== 1/4 generate ($MODEL, $MODE)"
# no_docs uses more samples, so it goes in its own call. Both calls append to the same file and
# resume by (item, condition, sample_idx). A batch rerun first collects the jobs it already submitted.
# shellcheck disable=SC2086
"${GEN[@]}" --items $ITEMS --conditions no_docs --n "$N_BASE"
# shellcheck disable=SC2086
"${GEN[@]}" --items $ITEMS --conditions $CONDITIONS ${NARG[@]+"${NARG[@]}"}

echo "== 2/4 eval (Docker)"
# shellcheck disable=SC2086
python -m stale_api eval --items $ITEMS --generations "$OUT/generations.jsonl" --out "$OUT/eval.jsonl"

echo "== 3/4 prior table (behavioral only)"
# shellcheck disable=SC2086
python -m stale_api prior --model "$MODEL" --items $ITEMS --evals "$OUT/eval.jsonl" --out "$OUT/prior.csv"

echo "== 4/4 error analysis"
# shellcheck disable=SC2086
python -m stale_api error-analysis --items $ITEMS --evals "$OUT/eval.jsonl" --out-dir "$OUT/error_analysis"
echo "done: $OUT  (fill in $OUT/error_analysis/review_*.csv, then rerun step 4 with --labels)"
