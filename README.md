# stale-api
Do code LLMs follow the docs you give them, or the APIs they memorized?

CS6180 final project (Rex Remigius Stephen Jothi, Priyan Baskar, Varun Mandepudi). This repo holds the
benchmark items, the sandboxed eval harness, open-model generation, prior-strength
scoring, and the analysis plots. **Design and method details: [`docs/IMPLEMENTATION.md`](docs/IMPLEMENTATION.md).**

## What the harness gives you

Give it an item (JSON) and a model completion. It runs the code in a locked-down Docker
container with that item's exact library versions and returns:

- `passed`: did the item's tests pass
- `api_label`: `new` / `old` / `hybrid` / `neither` (AST check plus runtime evidence)
- `old_api_outcome`: **silent vs. hard**. `silent_pass` means the old API ran and the tests passed, so it's hidden. `silent_wrong` means it ran but the result was wrong. `hard_crash` means the old API raised. Plus `warned`, which says whether a deprecation warning fired.
- `failure_mode`: a single label for tables (`adherent_pass`, `silent_old_pass`, `hard_crash_old`, ...)

```python
from stale_api.harness import evaluate_one
rec = evaluate_one("items/pilot/pydantic_dict.json", model_output_text)
rec["passed"], rec["api_label"], rec["old_api_outcome"], rec["warned"]
# (True, 'old', 'silent_pass', True)  <- tests pass, but the model used deprecated .dict()
```

## Quick start

```bash
pip install -r requirements.txt && pip install -e . --no-deps   # Python >= 3.10; Docker running
python -m stale_api validate items/          # schema check + list of pinned environments
python -m stale_api build-envs items/        # one image per pin set; writes envs/locks/*.txt
python -m stale_api check-items items/       # reference solutions: new must pass, old -> crash or silent?
python -m stale_api verify-models            # every model id / HF revision checked live -> results/model_check.json
python -m pytest                             # 292 tests, no Docker needed
scripts/run_pilot.sh                         # the whole pilot, end to end (Qwen2.5-Coder-1.5B, MPS/CUDA)
```

## Running models

| Model | Where | How |
|---|---|---|
| Qwen2.5-Coder 1.5B, 7B (and Gemma 4 E2B/E4B if we run them) | Apple-silicon Mac, 24 GB (HF, MPS, float16, pinned HF revision) | `scripts/run_open_model.sh <model>`: generate → log-probs → eval (Docker) → prior table |
| Qwen2.5-Coder 32B | OpenRouter | `python -m stale_api api-generate --model qwen2.5-coder-32b-api ...`, then `eval` and `prior --evals` |
| Gemma 4 31B, Gemini 3.1 Flash-Lite | Gemini API (Varun) | `scripts/run_api_model.sh <model>`: `gemini-generate` (interactive or `--batch`) → eval → prior → error analysis. Backup: `api-generate` with their OpenRouter entries. See [`docs/API_RUNS.md`](docs/API_RUNS.md) |

`api-generate` needs `OPENROUTER_API_KEY` in the environment, writes the same records as `generate`,
resumes after interruptions, and records which provider (and quantization) served each sample.
Run it with `--dry-run` first: it shows the request, the allowed endpoints and a cost estimate.
Hosted models get the behavioral prior only (no log-probs). Details: `docs/IMPLEMENTATION.md` §2.4.

## Pipeline

```
items/*.json ──► generate (HF on the Mac, open models) ─┐
              └► api-generate (OpenRouter, big models)  ─┴► generations.jsonl
                                                        │
             eval: Docker sandbox, pinned per item ◄────┘
                                                        │
                                                        ▼
                             eval.jsonl ──► prior (old-API rate, log-probs) ──► prior.csv
                                   └───────────────► analyze ◄─────────────────────┘
                                                        │
                                       tables + fig_adherence_vs_prior, fig_failure_modes
```

## Repo layout

| Path | What |
|---|---|
| `schema/item.schema.json` | Item schema: the 7 fields agreed on day 1 plus optional harness fields |
| `items/pilot/` | The 3 pilot items (pandas `append`, `np.float`, Pydantic `.dict()`), now part of the real set |
| `items/real/` | The other 18 real items, by cutoff bucket (`before/`, `near/`, `after/`). Design: [`docs/REAL_ITEMS.md`](docs/REAL_ITEMS.md) |
| `items/synthetic/` | 20 synthetic API changes (renames the models can't have seen), built by `scripts/build_synthetic_items.py`. Design: [`docs/SYNTHETIC_ITEMS.md`](docs/SYNTHETIC_ITEMS.md) |
| `items/examples/` | The original synthetic-item format example (harness fixture; not part of the item set) |
| `stale_api/harness.py` | `evaluate`, `evaluate_one`, `check_items`: the hand-off API |
| `stale_api/api_match.py` | AST old/new detection (pattern syntax in its docstring) |
| `stale_api/classify.py` | exec status × API label → silent / hard / hidden labels |
| `stale_api/sandbox.py`, `sandbox_runtime/` | Docker runner; in-container runner + pytest plugin (exceptions, warnings, runtime probes) |
| `stale_api/envs.py`, `docker/`, `envs/locks/` | Pinned environments: digest-pinned base, exact pins, full lock files |
| `stale_api/generate.py`, `stale_api/lm.py` | Open-model sampling (HF on the Mac; vLLM on a CUDA GPU), resumable |
| `stale_api/api_generate.py` | Hosted-model sampling through OpenRouter, same output records, resumable |
| `stale_api/gemini_generate.py` | Gemini API sampling (Gemma 4 31B, Flash-Lite): interactive or Batch API, `--preflight`, resumable |
| `stale_api/verify_models.py` | `verify-models`: checks every identifier in `configs/models.yaml` against Hugging Face, the Gemini API and OpenRouter |
| `stale_api/error_analysis.py` | Failure groups and causes, silent vs. hard by item type, manual-review sheets, label merge. Design: [`docs/ERROR_ANALYSIS.md`](docs/ERROR_ANALYSIS.md) |
| `scripts/run_open_model.sh` | One open model end to end on the Mac |
| `scripts/run_api_model.sh` | One Gemini API model end to end (generate → eval → prior → error analysis) |
| `scripts/build_synthetic_items.py`, `scripts/synthetic/` | Specs for the synthetic items and the shared patching shim copied into each |
| `stale_api/prior.py` | Prior strength: no-docs old-API rate (Wilson CI) + teacher-forced log-odds |
| `stale_api/analysis.py` | Summary tables and figures |
| `stale_api/prompts.py`, `prompts/` | The 9 prompt conditions (no docs; full docs, changelog, docs + warning at top/bottom; padded). Design: [`docs/PROMPTS.md`](docs/PROMPTS.md) |
| `configs/models.yaml` | **Verified** model IDs, HF revisions, cutoffs, thinking settings |
| `configs/generation.yaml` | Shared sampling settings |
| `results/pilot/` | Pilot outputs: generations, eval records, prior CSV, figures |

## Adding items (Priyan, Varun)

Synthetic items are generated: edit the specs in `scripts/build_synthetic_items.py`, run it, then
`check-items items/synthetic`. Don't edit `items/synthetic/*.json` by hand (a test compares them).


Read §4.4 of `docs/IMPLEMENTATION.md` first. The short version: exact pins; tests import from
`solution` and **never turn warnings into errors**; explicit `old_api_patterns` /
`new_api_patterns`; `reference_new` + `reference_old`; `runtime_probes` if the old API
still runs without a warning; a `probe` for log-probs. Real items also carry a `changelog`
note and the version/date fields described in [`docs/REAL_ITEMS.md`](docs/REAL_ITEMS.md), and
`tests/test_real_items.py` checks them. Then run
`python -m stale_api check-items your_items/`.

## Requirements

- `requirements.txt`: host side (harness, analysis, local HF runs), exact tested versions
- `requirements-gpu.txt`: only for a CUDA GPU machine (`vllm==0.33.0`), e.g. if the 32B moves to Northeastern's cluster
- Sandbox library versions are pinned per item and frozen in `envs/locks/`
