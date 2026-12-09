# Implementation write-up: eval harness, open-model serving, prior strength

*Owner: Rex. Written 2026-11-28 after the pilot run, and updated the same day once the 21 real items were merged (PR #1). This doc is the source for the Method section and our reply to the proposal feedback. The item set itself is described in [`REAL_ITEMS.md`](REAL_ITEMS.md).*

The work split gives this part three hand-offs:

| Hand-off | Where | Status |
|---|---|---|
| Harness: item JSON + completion in, pass/fail + old/new/hybrid labels out | `stale_api/harness.py` (`evaluate`, `evaluate_one`), CLI `eval` / `eval-one` | Done. Run on 50 pilot generations; all 21 real items and the synthetic example pass `check-items` in Docker (§4.3). |
| Open-model serving | `stale_api/generate.py` + `stale_api/lm.py` (HF on the Mac), `scripts/run_open_model.sh`; `stale_api/api_generate.py` (OpenRouter) for models too big for the Mac | Qwen2.5-Coder 1.5B and 7B: done on a 24 GB Mac (HF, MPS, float16). 32B: through OpenRouter on Cloudflare, all 41 items including the synthetic ones: no-docs baseline on 2026-12-02 (10 samples, $0.04) and the 8 docs conditions on 2026-12-08 (5 samples, about $0.70; §2.4). The vLLM backend stays for a CUDA machine but hasn't run. |
| Prior-strength score per item per model | `stale_api/prior.py`, CLI `prior`; `stale_api/analysis.py`, CLI `analyze` | Done for 1.5B and 7B on all 41 items (no-docs, 10 samples, both measures), with log-probs under all 9 conditions for the doc-induced shift (§5). The 4 reworded items were regenerated on 2026-12-08 (`REAL_ITEMS.md` §5). 32B: behavioral measure only (OpenRouter gives no log-probs), on all 41 items. `analyze` was run on all three models' full runs on 2026-12-09 (`results/analysis/`). |

---

## 1. Response to the proposal feedback

| Feedback | What we changed | Where to look |
|---|---|---|
| Separate **silent deprecation failures** (old API runs without error) from **hard runtime crashes**, so we capture visible and hidden adherence drops. | The harness labels each sample on two axes: what happened at runtime and which API the code uses. From those it derives `old_api_outcome` ∈ {`silent_pass`, `silent_wrong`, `silent_other`, `hard_crash`, `unrun`, `none`} plus a `warned` flag, using four independent signals: AST, crash attribution, warning capture, and runtime call probes. A sample that uses the old API and still passes its tests is its own class, `silent_old_pass` ("hidden"). A harness that only runs tests would count it as a success. | §4, `stale_api/classify.py`, `sandbox_runtime/conftest_plugin.py` |
| Verify the exact hosted model identifiers (Google AI Studio / OpenRouter naming for Gemma 4 and Gemini 3.1 Flash-Lite). | Checked every ID against official pages on 2026-11-28. Results are in `configs/models.yaml`, which every runner reads, so nobody types a model string by hand. Three things in the proposal needed correcting (§2.2). | §2, `configs/models.yaml` |
| Pin exact library versions in Docker. | Pins are exact at every level. Items may only use `pkg==X.Y.Z`; ranges are rejected. Each distinct pin set gets its own image, built on a digest-pinned base. The first build freezes every transitive package into `envs/locks/<env>.txt`. Later builds install from that lock with `--no-deps --only-binary=:all:` followed by `pip check`. | §3, `docker/Dockerfile`, `stale_api/envs.py`, `envs/locks/` |


### 1.1 The same feedback, applied to prompts, synthetic items, hosted runs and error analysis (Varun, 2026-11-30)

| Feedback | What we changed | Where to look |
|---|---|---|
| Silent vs. hard failures | `error-analysis` keeps hidden (old API, tests pass), caught-by-tests (old API, wrong result) and hard-crash old-API use apart, per model × condition × **item type** (how the item's own old API behaves under its pin). Hidden failures are only possible on items whose old API still runs, so averaging over all items dilutes them: on the Qwen 7B baseline the hidden rate is 15% overall but 67% and 100% on the two kinds of items where the old API still runs, where the tests report a 100% pass rate. Only 4 real items can fail silently, so the synthetic set adds 5 more by design (3 warned, 2 unwarned, the latter seen only by the runtime probe). | `docs/ERROR_ANALYSIS.md` §3 and §5, `silent_vs_hard.csv`; `docs/SYNTHETIC_ITEMS.md` §2 |
| Exact hosted identifiers | Re-checked `gemma-4-31b-it` and `gemini-3.1-flash-lite` (Gemini API) and `google/gemma-4-31b-it` and `google/gemini-3.1-flash-lite` (OpenRouter) on 2026-11-30. Pinned the Flash-Lite OpenRouter fallback to Google AI Studio, since Vertex also serves that slug. Recorded that `gemini-3.1-flash-lite-preview` is shut down but still listed on OpenRouter. Added `verify-models`, which re-checks every id and Hugging Face revision against the live services and writes a dated `results/model_check.json`. Each generation record stores the model string, the served `modelVersion` and the run date. | `docs/API_RUNS.md` §2 and §5, `configs/models.yaml`, `stale_api/verify_models.py` |
| Exact library versions in Docker | The synthetic items add no new environment: they reuse the real items' pin strings (`pandas==3.0.6`, `numpy==2.4.6`) and patch the pinned library inside the sandbox at start-up. A test now fails if any item, real or synthetic, maps to a pin set without a committed lock file, or if a lock file has an unpinned line. The new host code (`gemini-generate`, `verify-models`, `error-analysis`) uses only the standard library plus the existing pinned host requirements. | `tests/test_synthetic_items.py::test_every_item_runs_in_a_locked_environment` |
---

## 2. Models

### 2.1 Verified identifiers (checked 2026-11-28)

| Model | Where it runs | Exact identifier | Pinned revision / status | Training cutoff |
|---|---|---|---|---|
| Qwen2.5-Coder 1.5B | vLLM / HF | `Qwen/Qwen2.5-Coder-1.5B-Instruct` | `2e1fd397ee46e1388853d2af2c993145b0f1098a` | **Not stated.** The tech report says the code data is GitHub repos created before 2024-02. |
| Qwen2.5-Coder 7B | vLLM | `Qwen/Qwen2.5-Coder-7B-Instruct` | `c03e6d358207e414f1eca0bb1891e29f1db0e242` | same |
| Qwen2.5-Coder 32B (optional) | vLLM, ≥80 GB GPU | `Qwen/Qwen2.5-Coder-32B-Instruct` | `381fc969f78efac66bc87ff7ddeadb7e73c218a7` | same |
| Gemma 4 E2B | vLLM ≥0.19 | `google/gemma-4-E2B-it` | `4adf15748de9e1a0097b6274cee9c15836c41c37` | January 2025 (model card) |
| Gemma 4 E4B | vLLM ≥0.19 | `google/gemma-4-E4B-it` | `4ecc2ba63bcac23ba4a767fc87025b1450f84c9c` | January 2025 |
| Gemma 4 12B | vLLM **≥0.23** | `google/gemma-4-12B-it` | `43c9d014b231474fa7212dbb48a762566c2b255d` | January 2025 |
| Gemma 4 31B | Gemini API | `gemma-4-31b-it` | hosted; no revision pin | January 2025 |
| Gemma 4 31B (backup) | OpenRouter | `google/gemma-4-31b-it` (paid; a `:free` variant also exists) | hosted | January 2025 |
| Gemini 3.1 Flash-Lite | Gemini API (+ Batch API) | `gemini-3.1-flash-lite` | Stable since 2026-05-07; shutdown scheduled 2027-05-07 | January 2025, **inferred**: the model card defers to the Gemini 3 Pro card |
| Gemini 3.1 Flash-Lite (backup) | OpenRouter | `google/gemini-3.1-flash-lite` (`:batch` also listed) | hosted | same |

Sources: HF API `https://huggingface.co/api/models/<repo>` (`sha`); `gemma.ai/deployment/gemini-api/`; `openrouter.ai/api/v1/models`; `aistudio.google.com/docs/models/gemini-3.1-flash-lite`, `/docs/deprecations`, `/docs/thinking`; the DeepMind Flash-Lite and Gemini 3 Pro model cards; vLLM GitHub releases. All HF repos above are ungated and Apache-2.0.

### 2.2 Corrections to the proposal

1. **Gemma 4 12B is a different architecture** ("12B Unified", `Gemma4UnifiedForConditionalGeneration`, encoder-free). The other sizes aren't. The size sweep has to mark 12B as an architecture change, or treat E2B → E4B → 31B as the clean sweep with 12B alongside. Gemma 4 also has a 26B-A4B MoE model, which we leave out because a MoE model would confound "size".
2. **The Gemini API and OpenRouter host only 26B-A4B and 31B.** E2B, E4B and 12B have to be self-hosted, which our plan already does.
3. **Qwen2.5-Coder's "June 2024 cutoff" has no official source.** The only official date is that the code data comes from GitHub repos created before Feb 2024. The report should say "earlier cutoff (code data ≤ Feb 2024)", not a month we can't cite.
4. **Gemini 3.1 Flash-Lite's January 2025 cutoff is inferred, not stated.** Cite it through the Gemini 3 Pro card.
5. **Thinking can't be fully turned off for Flash-Lite.** Its floor is `thinking_level="minimal"`, which is also the default; the docs say the model "likely will not think (though it still potentially can)". Gemma 4 can be turned off: `enable_thinking=False` in the chat template, `thinking_level="minimal"` on the Gemini API. So the claim "thinking off for every model" becomes "thinking off for open models; minimal for Flash-Lite". This goes under Limitations.
6. **Log-probs.** A forum post (Aug 2026) says Gemini 3.x models no longer return logprobs, and OpenRouter doesn't list them for Flash-Lite. We therefore use the behavioral prior for hosted models and the log-prob prior for self-hosted models only. That was already the plan; this makes it a hard constraint.

### 2.3 Generation settings (shared by open and hosted runs)

From `configs/generation.yaml`: 5 samples per prompt, temperature 0.7, top-p 0.95, max 1024 new tokens, base seed 6180. Each (item, condition) gets the seed `6180 + sha256(item|condition)[:7]`, so a resumed or reordered run draws the same samples. Open models use their own chat template with no added system prompt beyond the template's. The system and instruction text are identical across conditions (`prompts/no_docs.yaml`), so the documentation block is the only thing that changes. Every output record stores the model ID, revision, prompt hash, sampling settings, per-prompt seed, backend, and library versions.

The no-docs baselines use **10 samples per item** (`--n 10`) to tighten the Wilson interval on prior strength; docs conditions use the default 5.

vLLM is pinned to **0.33.0** (2026-11-02), the newest release more than two weeks old. It covers Gemma 4 12B.

### 2.4 Where each model runs

No L4/A100-class GPU is available to us (Colab only offers a T4, which has no bfloat16 and can't hold a 7B model in 16-bit). So small models run on a 24 GB Apple-silicon Mac and big ones through OpenRouter. Facts below were checked against OpenRouter's public endpoint list on 2026-11-29.

| Model | Where | Precision | Log-prob prior |
|---|---|---|---|
| Qwen2.5-Coder 1.5B | Mac, HF on MPS, pinned revision | float16 | yes |
| Qwen2.5-Coder 7B | Mac, HF on MPS, pinned revision (peak 18.4 GB; quit Docker while it runs) | float16 | yes |
| Qwen2.5-Coder 32B | OpenRouter `qwen/qwen-2.5-coder-32b-instruct`: one provider, Cloudflare | reported as "unknown" | no |
| Gemma 4 E2B / E4B | Mac would fit (9.5 / 14.9 GiB of weights); not on OpenRouter. Owner not decided | float16 | yes |
| Gemma 4 12B | **Nowhere yet**: 22.3 GiB doesn't fit the Mac, and OpenRouter doesn't serve it. Drop it, or substitute Gemma 4 26B-A4B (OpenRouter, bf16 endpoints) | | |
| Gemma 4 31B | OpenRouter `google/gemma-4-31b-it` (Varun). Only one bf16 endpoint (Crusoe, no logprobs); the rest are fp4/fp8 | bf16 if routed to Crusoe | no |
| Gemini 3.1 Flash-Lite | Gemini API Batch, or OpenRouter (Varun) | n/a | no |

Speed on the Mac: 1.5B about 1.1 s per sample, 7B about 2.6 s per sample once loaded. Each record from `api-generate` stores the provider that served it and that endpoint's quantization, so a mid-run routing change shows up in the data. Providers may ignore `seed`, so hosted samples aren't guaranteed to be reproducible.

---

## 3. Sandbox and pinned versions

**Image recipe** (`docker/Dockerfile`):
- Base `python:3.12.16-slim@sha256:5b5fe805d367f8f5a359ded6ab2652b7f9a206453ee6ee789c0045ba6ec15016` (pinned by digest, not tag).
- `pip install --only-binary=:all:` installs wheels only, so nothing compiles from source. `pip check` must pass.
- Every image also gets `pytest==9.2.0` (`docker/sandbox-requirements.txt`).

**One image per pin set.** The env key is `sha256(base digest, sorted item pins, sandbox pins)[:12]`, and the image is tagged `stale-api-env:<key>`. Items that share pins share an image. The first build runs `pip freeze --all` and writes `envs/locks/<key>.txt`, which we commit. Every build after that, on any machine, installs exactly that list with `--no-deps`.

Current environments:

| env key | item pins | full lock (beyond pytest and its deps) |
|---|---|---|
| `b4e68ffdd14d` | `pandas==3.0.6` | numpy 2.5.5, python-dateutil 4.0.0, tzdata 2026.6 |
| `ecc9e0b70373` | `numpy==2.4.6` | none |
| `a129d511d200` | `pydantic==2.14.3` | pydantic_core 2.50.4, annotated-types 0.8.0, typing-inspection 0.4.5, typing_extensions 4.16.0 |
| `6da9b03db58e` | `sqlalchemy==2.1.8` | typing_extensions 4.16.0 |

**Isolation, per container:** `--network none`, `--read-only` root, a 512 MB `tmpfs` at `/tmp`, 1 GB memory with no swap, 1 CPU, 256 PIDs, `--cap-drop ALL`, `no-new-privileges`, and user `nobody`. Jobs arrive on stdin, so no host directory is writable. The runtime code is mounted read-only, and its hash (`runtime_sha`) goes into every record.

**Isolation, per job:** each completion runs in a fresh temp dir and a fresh `pytest` subprocess with a timeout (default 30 s, then the whole process group is killed). The environment is fixed: `PYTHONHASHSEED=0`, `TZ=UTC`, one BLAS thread. Batching 25 jobs per container keeps startup cost low; the pilot ran 50 samples in 22 s on 4 workers.

**Architecture note:** the locks were built on arm64 (Apple silicon). Version numbers are identical on amd64, but the wheel binaries differ. If a teammate builds on amd64, the lock still applies. We record the build arch in the lock header.

---

## 4. Outcome labels: silent vs. hard

### 4.1 Four signals

| Signal | How it works | What it catches |
|---|---|---|
| **AST** (`api_match.py`) | Resolves import aliases (`np` → `numpy`), matches module symbols exactly (`numpy.float` doesn't match `numpy.float64`), matches method patterns (`.append()`) while skipping receivers that are provably builtins (`rows = []`) or modules (`sys.path`), and matches keyword patterns (`.groupby(axis=)`). Falls back to a regex scan on code that doesn't parse. | Old/new use in all code, including paths that never ran |
| **Crash attribution** | The in-sandbox plugin records the exception type, message, `exc.name`, and every solution.py frame. A crash counts as the old API's fault if the innermost solution.py line is an AST old-API line, or if an `AttributeError`/`ImportError`/`TypeError` names an old symbol or keyword. | Hard crashes, even when the AST misses the call (e.g. `getattr(df, "append")`) |
| **Warning capture** | Runs with `-W always`. Every warning keeps its category MRO, message, file and line, so warnings like `PydanticDeprecatedSince20` (a `DeprecationWarning` subclass) are recognized. `warned` means a Deprecation/PendingDeprecation/FutureWarning names the old API or points at an old-API line in solution.py. | Silent but warned |
| **Runtime probes** (optional `runtime_probes` per item) | `sys.monitoring` (PEP 669) CALL events log every call from solution.py to a listed callable. No wrapper frame is added, so warning stack levels stay correct (tested). Call sites outside solution.py are disabled after their first event. | **Silent and unwarned**, e.g. SQLAlchemy's legacy `Session.query` |

### 4.2 Labels

- `exec_status`: `pass` | `wrong_result` (the code ran without raising, but a test failed) | `crash` (an exception escaped solution.py, or importing it failed) | `syntax_error` | `timeout` | `no_code` (no code block, or code that doesn't define what the test imports, e.g. an answer with import lines only; `exec_note` names the missing function) | `harness_error` (our side failed)
- `api_label`: `new` | `old` | `hybrid` | `neither` | `no_code`. Runtime evidence can raise `new` → `hybrid` and `neither` → `old`. The pure static label is kept in `api_label_static`.
- `old_api_outcome`: `none` | `silent_pass` | `silent_wrong` | `silent_other` | `hard_crash` | `unrun`
- `failure_mode`, one per sample:

| failure_mode | meaning | visible to a user? |
|---|---|---|
| `adherent_pass` | new API, no old API, tests pass | n/a |
| `alternative_pass` | no old API, didn't use the documented API either (e.g. `dtype=float`), tests pass | n/a |
| `silent_old_pass` | old API ran without error **and tests passed** | **hidden**, even from unit tests |
| `silent_old_wrong` | old API ran without error, result wrong | silent at runtime; tests catch it |
| `old_other_crash` | old API ran silently; an unrelated crash came later | silent w.r.t. the old API |
| `hard_crash_old` | the old API itself raised | visible |
| `new_api_fail` | new API only, but wrong or crashed | n/a (adherent but buggy) |
| `unrelated_fail` | neither API, wrong or crashed | n/a |
| `syntax_error` / `timeout` / `no_code` / `harness_error` | never ran to completion | n/a |

`static_only_old` flags `silent_old_pass` samples that have no runtime evidence at all. These are either API-misuse paths that never executed or AST false positives, so they get reviewed in error analysis rather than silently relabelled.

**Removed APIs outside the item's target.** Models also use APIs that are gone in the pinned version but aren't what the item tests, e.g. `pd.compat.StringIO` while answering the `read_csv` item. Those samples used to show up only as `new_api_fail` or `unrelated_fail`. `configs/removed_apis.yaml` lists 103 such APIs across the four libraries, and every eval record now carries:
- `other_stale`: the hits, each with its lines and whether it caused the crash
- `uses_other_stale`, `other_stale_crash`

`failure_mode` doesn't change. An entry is skipped for an item whose own old patterns name it, so the item's target isn't counted twice. Names that working code also has (`list.append`, `np.ptp`) are matched on the crash message only. `check-removed-apis` runs every entry in every pinned image: each must raise there, and the matcher must recognise its error. All 103 passed on 2026-11-30 (`results/removed_api_checks.json`).

In the baselines (as of 2026-12-09) this explains 19 crashes. The 1.5B and 7B have 16: `pd.compat.StringIO` (11), SQLAlchemy 1.x `execute` calls (3), `DataFrame.iteritems` (1) and `pd.Int64Index` (1). The 32B has 3, all `pd.compat.StringIO`. Five of the `StringIO` samples (3 from the 7B, 2 from the 32B) are also `hard_crash_old`: they pass `delim_whitespace=True` on the same line, so the old keyword would have crashed too, but `StringIO` failed first.

### 4.3 Item-level visibility profile

`check-items` runs each item's `reference_new` (it must pass with label `new`) and `reference_old`. The `reference_old` result records **how the old API shows up under the pinned version**. That lets the analysis split items by whether failure is visible:

Docker run on 2026-11-28 over all 22 items (21 real + the synthetic example); every `reference_new` passes with label `new`. Per-item rows are in `results/item_checks.json` and in §3 of [`REAL_ITEMS.md`](REAL_ITEMS.md).

| old API under the pin | warned | before | near | after | items |
|---|---|---|---|---|---|
| `hard_crash_old` | no | 4 | 6 | 7 | every removed API (AttributeError, or TypeError for removed keywords), plus the synthetic example |
| `silent_old_pass` | **yes** | 2 | 1 | 0 | `pydantic_dict`, `pydantic_validator` (PydanticDeprecatedSince20), `numpy_row_stack` (DeprecationWarning) |
| `silent_old_pass` | **no**; only the probe sees it | 1 | 0 | 0 | `sqlalchemy_query` |

The runtime probe fires on `reference_old` for all four silent items. The after bucket has no silent items (everything pandas removed in 3.0 crashes), so bucket and visibility are confounded there. Cross-bucket comparisons should use the hard-crash items.

### 4.4 Rules for item authors (Priyan, Varun)

1. **Never turn warnings into errors in a test** (no `simplefilter("error")`, no `-W error`, no `pytest.warns` on the model's code). That would relabel a silent deprecation as a hard crash, the exact distinction we were asked to keep. The harness records warnings itself.
2. Tests import the model's code with `from solution import ...` and check behavior only.
3. Give explicit `old_api_patterns` / `new_api_patterns` (syntax: docstring of `stale_api/api_match.py`). Patterns guessed from the `old_api` text are flagged by `check-items`. List **every spelling of the stale API a model might reach for**, not just the headline one: sibling methods removed in the same release (`Index.is_integer` next to `Index.is_numeric`) and the other old-style decorator (`@root_validator` next to `@validator`). Otherwise those answers are labelled `neither` and show up as `unrelated_fail` or `alternative_pass`.
4. Add `reference_new` and `reference_old`. Without them the item has no visibility profile.
5. If the old API still runs **without a warning**, add `runtime_probes` (e.g. `"sqlalchemy.orm.Session.query"`). Otherwise only the AST can see it.
6. Add a `probe` (`prefix` / `old` / `new`) for the log-prob prior.
7. Pins must be exact (`pandas==3.0.6`). Reuse an existing pin string where you can so items share an image.
8. Synthetic APIs: put the fake library, or a `sitecustomize.py` that patches the real one, in `support_files` (see `items/examples/synthetic_dedupe_rows.json`).
9. Run `python -m stale_api check-items <your files>` before handing items over. It exits non-zero on a broken item.

---

## 5. Prior strength

Per (model, item), from `stale_api/prior.py`:

- **Behavioral (all models):** `prior_old_rate` = share of no-docs samples with code that use the old API, statically or at runtime, with a Wilson 95% CI. This is the x-axis of the main figure, because it's the one measure every model has.
- **Elicitation:** a sample that uses neither API counts as "not old" in `prior_old_rate`, so an item the model sidesteps looks like a weak prior. `elicit_rate` is the share of samples that used the old or the new API at all. `old_share` is the old-API rate among those, with its own Wilson CI. `other_stale_rate` is the share that used a removed API outside the item's target (§4.2).
  - In the first baselines, the 7B never used either API on 4 items in 10 samples: `pandas_fillna_method`, `pandas_groupby_axis`, `pandas_index_is_numeric` and `numpy_string_alias`. The 32B also never did on `numpy_string_alias` and `pandas_index_is_numeric`, so the items were the likely cause. Their 0.0 meant "not measured", so all four were reworded on 2026-12-04 and regenerated on 2026-12-08 (`REAL_ITEMS.md` §5). The 7B now uses either API on each of them in 30–70% of samples and the 32B in 80–100%.
  - Across the 21 real items, the share of no-docs samples that use either API is now 51% for the 1.5B, 81% for the 7B and 98% for the 32B (89% before the rewording).
  - Items where a model still uses neither API, so its old-API rate there means "not measured": `pandas_groupby_axis` and `pandas_index_is_numeric` for the 1.5B, and on the synthetic side `syn_np_digitize` for all three models, `syn_pd_nlargest` for the 1.5B and 7B, and `syn_pd_cumsum_function` for the 1.5B.
  - When the 1.5B did use either API on `numpy_trapz` and `pandas_applymap`, it always picked the old one (`old_share` 1.0, from 3 samples each), which an old-API rate of 0.3 hides.
- **No-docs baselines** (as of 2026-12-09; 21 real items, 10 samples each; old-API rate overall / in the `after` bucket): 1.5B 0.14 / 0.11, 7B 0.32 / 0.36, 32B 0.42 / 0.70. The 32B passes a little more often than the 7B (0.70 vs 0.66) but uses the old API more. Its hidden rate is the same as the 7B's (0.14) and its hard-crash rate is higher (0.28 vs 0.18). The 32B was served at an undisclosed precision (§7), so the size trend mixes model size with serving stack.
  - On the 20 synthetic items (10 samples each), the old name comes up far more often: 1.5B 0.61, 7B 0.79, 32B 0.79. With no docs, no model ever writes the made-up new name, and most old-name samples crash (hard-crash rate 0.45, 0.57 and 0.62).
- **Log-prob (self-hosted models):** teacher-force `chat_template(no-docs prompt)` + "```python\n" + `probe.prefix`, then score `probe.old` and `probe.new`. We report:
  - `logodds_sum`: whole-continuation log-odds
  - `logodds_mean`: per-token
  - `logodds_first`: log-odds at the first token where the two tokenizations differ. This is the choice point and doesn't depend on call length.

  Running the same probe under a docs condition gives the **doc-induced shift in log-odds**, a mechanistic-lite measure of how far the docs move the model. `analyze --logprobs` computes it per item and condition (`logodds_shift_by_item.csv`) and summarizes it per model, condition and item kind (`logodds_shift_summary.csv`).

  First results (2026-12-09, 1.5B and 7B): on the real items every docs condition moves the log-odds toward the new call, by 3.5 to 7.6 nats on average for the 1.5B and 4.2 to 8.4 for the 7B, and for 86–100% of items. Full docs and docs with a warning move it most and the release note least. That's the opposite of the behavioral ranking for the 7B and 32B, where the release note cuts old-API use the most. The 1.5B's free-form answers barely change with docs even though its log-odds move, so the teacher-forced probe and sampled behavior can disagree. On the synthetic items the no-docs log-odds favor the old name strongly (+18 for the 1.5B, +23 for the 7B), and the docs pull them down by 12 to 22 nats but leave the old name preferred on most items.

Why we keep `logodds_first`: in the pilot, `pandas_append` has `logodds_sum` = +1.25 (looks like it prefers the old call), but `logodds_first` = −0.02 (a coin flip at `df` vs `pd`). The sum was mostly the new call's extra length. The behavioral rate was 0/5.

---

## 6. Pilot (3 pilot items + 2 examples, Qwen2.5-Coder-1.5B, HF on Apple MPS, fp16)

`scripts/run_pilot.sh` runs the whole thing: validate → build envs → check items → generate (2 conditions × 5 items × 5 samples) → harness → prior → analysis. Outputs are in `results/pilot/`. The script lists the 5 pilot items explicitly (`items/pilot/`, `items/real/before/sqlalchemy_query.json`, `items/examples/`), so it still reproduces this run now that `items/` holds the full set.

**Caveat on the docs condition.** The pilot ran before the real items were finalized. At the time, each pilot item's `doc_snippet` was a migration note that named the old API (e.g. "DataFrame.append was deprecated in 1.4.0 and removed in pandas 2.0.0"). The final snippets document the new API only, and that note now lives in the separate `changelog` field (see `REAL_ITEMS.md` §4). So the pilot's `full_docs_before_task` row is closer to "docs + changelog" than to the final full-docs condition. Tasks and tests didn't change, so the no-docs row and the harness labels still hold.

| condition | adherence (no old API) | pass rate | **hidden** (old API, tests pass) | silent total | hard crash |
|---|---|---|---|---|---|
| no_docs | 0.40 | 0.72 | **0.32** | 0.40 | 0.20 |
| full_docs_before_task | 0.80 | 0.52 | 0.00 | 0.00 | 0.20 |

What the pilot shows (5 items and n = 25 per row, so read these as a check that the pipeline works, not as results):
- Without docs, **32% of samples pass their tests while using the old API**, all of them `.dict()` (Pydantic) or `.query()` (SQLAlchemy). Pass/fail alone would put no-docs "adherence" at 72% instead of 40%. This is the gap the feedback asked us to measure.
- Docs removed every silent case: Pydantic went 5/5 `.dict()` → 5/5 `.model_dump()`, and SQLAlchemy went 5/5 `.query()` → 0/5. Pass rate still fell (0.72 → 0.52). The model switched to the new API but got 7 samples wrong. SQLAlchemy: 2 imported `select` from `sqlalchemy.orm`, and 2 imported a placeholder module (`from yourdatabase import User`) and never imported `select`. Pydantic: 1 `User` didn't subclass `BaseModel`, and 1 used `BaseModel` without importing it. NumPy: 1 wrote `dtype=float64` without `np.`. Adherence and correctness can move in opposite directions, which is why we report both.
- The synthetic rename was ignored in 10/10 samples, with or without docs (`hard_crash_old`): the 1.5B model doesn't use in-context docs that contradict a strong prior.

Figures: `results/pilot/analysis/fig_failure_modes.png` (silent vs. hard by condition) and `fig_adherence_vs_prior.png` (main-figure layout). The CSV tables next to them are the data view for each figure.

---

## 7. Known limitations

- **AST method patterns can't know types.** `.append()` on an unannotated parameter that is really a list counts as old. We skip provable builtins and modules, and `static_only_old` flags passes with no runtime evidence for manual review.
- **A `try: old / except: new` fallback** runs, passes, and is labelled `hybrid` / `silent_old_pass`. That's intended (the model still wrote the old API), but it gets its own error-analysis bucket.
- **Hosted models can't be pinned to a weight revision.** We record the model string, the serving provider and its quantization, and the run date. Qwen 32B's only provider reports its precision as "unknown". Flash-Lite shuts down 2027-05-07.
- **Flash-Lite thinking is "minimal", not off** (§2.2).
- **Mixed serving stacks.** Small models run in float16 on the Mac; big models run on whatever the provider serves. Size comparisons across that boundary (7B vs 32B) mix precision and serving stack, so the report should say so. A quantized checkpoint must be reported as a separate condition.
- **The removed-API list is hand-curated.** It covers what our models used plus common removals in the four libraries; anything not on it still lands in `unrelated_fail`. Entries without a static pattern are seen only when the code crashes on them.
- **Dataset-level gaps** (behavior changes like copy-on-write aren't covered, no silent items in the after bucket, libraries uneven across buckets) are listed in `REAL_ITEMS.md` §6.

## 8. Commands

```bash
pip install -r requirements.txt && pip install -e . --no-deps
python -m stale_api validate items/                 # schema + env list
python -m stale_api build-envs items/               # build and lock sandbox images
python -m stale_api check-items items/              # reference_new / reference_old self-check
python -m stale_api check-removed-apis items/       # every configs/removed_apis.yaml entry raises in the pinned images
scripts/run_open_model.sh qwen2.5-coder-7b        # Mac: generate -> log-probs -> eval -> prior table (env: CONDITIONS, N, ITEMS, OUT)
python -m stale_api api-generate --model qwen2.5-coder-32b-api --items items/pilot items/real --n 10 --out gens.jsonl --dry-run
python -m stale_api eval --items items/ --generations gens.jsonl --out eval.jsonl
python -m stale_api prior --model qwen2.5-coder-32b-api --items items/ --evals eval.jsonl --out prior.csv
python -m stale_api analyze --evals eval*.jsonl --prior prior*.csv --logprobs logprob_*.csv --out-dir results/analysis
python -m pytest                                    # 303 unit/integration tests (no Docker needed)
```
