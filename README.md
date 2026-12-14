# stale-api

If you paste the current docs into the prompt, does a code model use them, or does it keep writing the API it memorized during training?

This is our final project for CS6180 (Generative AI), Team #39: Rex Remigius Stephen Jothi, Priyan Baskar and Varun Mandepudi.

The repo has:
- 41 benchmark items: 21 real breaking changes in pandas, NumPy, Pydantic and SQLAlchemy, and 20 made-up renames that no model can have seen.
- Nine prompt conditions: no docs, full docs, a short release note, docs with a warning, and padded docs, at two placements.
- A Docker harness that runs each answer against the exact library version where the old API is gone or deprecated, and works out which API the answer used.
- Generation code for open models (Hugging Face) and hosted ones (OpenRouter, Gemini API).
- The prior-strength measure and the analysis.

The method and results are written up in our final report.

## Setup

Python 3.10 or newer (we used 3.13 on an Apple-silicon Mac) and Docker.

```bash
pip install -r requirements.txt
pip install -e . --no-deps
python -m stale_api validate items/       # schema check, lists the pinned environments
python -m stale_api build-envs items/     # builds one Docker image per pin set, locks in envs/locks/
python -m stale_api check-items items/    # each item's reference solutions: new must pass
python -m pytest                          # 304 tests, no Docker needed
```

## The harness

Give it an item and a model's answer. It runs the code in a locked-down container and tells you whether the tests passed, which API the code used (`new`, `old`, `hybrid` or `neither`), and how old-API use showed up. That last part is the point: an old call can crash (`hard_crash`), run and give a wrong answer (`silent_wrong`), or run and pass the tests (`silent_pass`), which a pass/fail benchmark would count as correct.

```python
from stale_api.harness import evaluate_one
rec = evaluate_one("items/pilot/pydantic_dict.json", model_output_text)
rec["passed"], rec["api_label"], rec["old_api_outcome"], rec["warned"]
# (True, 'old', 'silent_pass', True): the tests pass, but the model used the deprecated .dict()
```

## Running models

- **Qwen2.5-Coder 1.5B and 7B (on the Mac):** `scripts/run_open_model.sh <model>` generates, computes log-probs, scores in Docker and writes the prior table. The 7B needs about 18 GB, so quit Docker Desktop first; the script starts it again when it gets to scoring.
- **Qwen2.5-Coder 32B (OpenRouter):** `python -m stale_api api-generate --model qwen2.5-coder-32b-api ...`, then `eval` and `prior --evals`. It needs `OPENROUTER_API_KEY`. Run it with `--dry-run` first to see the request and a cost estimate.
- **Gemma 4 31B and Gemini 3.1 Flash-Lite:** `scripts/run_api_model.sh <model>`.
- **Analysis tables:** `python -m stale_api analyze --evals ... --prior ... --logprobs ...`.
- **The report's tables and figures:** `python scripts/report_numbers.py --out <folder>` rebuilds every table and figure in the final report, plus `numbers.json`, from the committed run outputs. It needs no Docker and no API keys.

Hosted models don't return log-probs, so they only get the behavioral prior.

## Settings

The sampling settings are in `configs/generation.yaml`:
- temperature 0.7, top-p 0.95, up to 1,024 new tokens;
- 10 samples per item with no docs, 5 per docs condition, so 2,050 samples per model;
- each (item, condition) gets the seed 6180 plus the first 7 hex digits of sha256("item|condition"), so a resumed run draws the same samples.

Open models are pinned to a Hugging Face commit in `configs/models.yaml`.

Each scored sample gets one `failure_mode`:
- `adherent_pass` and `alternative_pass`: no old API, and the tests pass.
- `silent_old_pass`: the old API ran and the tests passed. This is the hidden case.
- `silent_old_wrong` and `old_other_crash`: the old API ran without raising, but something failed.
- `hard_crash_old`: the old API raised.
- `new_api_fail` and `unrelated_fail`: no old API, and the tests fail.
- `syntax_error`, `timeout`, `no_code` and `harness_error`: the answer never ran to completion.

## Code layout

```
stale_api/
  harness.py, sandbox.py, sandbox_runtime/   run answers in Docker; record crashes, warnings, probe hits
  api_match.py, classify.py, removed_apis.py which API the code used, and the outcome labels
  generate.py, lm.py                         open models (HF on a Mac, vLLM on a GPU)
  api_generate.py, gemini_generate.py        hosted models (OpenRouter, Gemini API)
  prior.py                                   prior strength: no-docs old-API rate and log-odds
  analysis.py, error_analysis.py             tables, figures, error analysis
  items.py, prompts.py, envs.py, cli.py      item loading, prompt templates, pinned environments, CLI
  verify_models.py                           checks every model id in configs/models.yaml
items/        pilot/, real/<before|near|after>/, synthetic/, examples/ (harness fixtures)
prompts/      the 9 prompt templates
configs/      models.yaml (ids, revisions, cutoffs), generation.yaml, removed_apis.yaml
docker/, envs/locks/   sandbox image recipe and the frozen package lists
scripts/      run_open_model.sh, run_api_model.sh, run_pilot.sh, build_synthetic_items.py,
              report_numbers.py (the report's tables and figures)
tests/        unit and integration tests
results/      runs/<model>/ for all five models (generations, scored evals, prior table, log-probs
              for the open models), baseline/, pilot/ and the item checks; analysis/ is not committed
```

## Libraries and versions

On the host (`requirements.txt`): pyyaml 6.0.3, jsonschema 4.25.0, pandas 2.3.3, numpy 2.3.5, matplotlib 3.10.6, scipy 1.16.3 (for the report script) and pytest 8.4.2. For running the open models locally: torch 2.14.0, transformers 5.14.1 and accelerate 1.14.0. `requirements-gpu.txt` has vllm 0.33.0 for a CUDA machine; we didn't need it.

Inside the sandbox, each item's library is pinned exactly: pandas 3.0.6, numpy 2.4.6, pydantic 2.14.3 or sqlalchemy 2.1.8, plus pytest 9.2.0, on `python:3.12.16-slim` pinned by digest. The full package lists are in `envs/locks/`.

## Adding items

Rules for new items:
- Pins must be exact.
- Tests import from `solution` and never turn warnings into errors.
- List the old and new API patterns explicitly.
- Add a `reference_new` and a `reference_old`.
- Add `runtime_probes` if the old API still runs without a warning.
- Add a `probe` for the log-probs.

Then run `python -m stale_api check-items <your files>`.

Synthetic items are generated from the specs in `scripts/build_synthetic_items.py`. Don't edit `items/synthetic/*.json` by hand, because a test compares them with the specs.
