# Hosted-model runs: Gemma 4 31B and Gemini 3.1 Flash-Lite

*Owner: Varun. Written 2026-11-30. Source for the hosted-model part of the Method section.*

## 1. Runner

`python -m stale_api gemini-generate` (`stale_api/gemini_generate.py`) calls the Gemini API directly
over REST using only the standard library, like Rex's `api-generate`. It writes the same records as
`generate` / `api-generate`, so `eval`, `prior --evals`, `analyze` and `error-analysis` work unchanged.

| model key | Gemini API `model=` | thinking | how |
|---|---|---|---|
| `gemma-4-31b-api` | `gemma-4-31b-it` | `thinkingLevel: minimal` (= off for Gemma 4) | interactive (`--rpm` for the free tier) |
| `gemini-3.1-flash-lite` | `gemini-3.1-flash-lite` | `thinkingLevel: minimal` (the floor; can't be fully off) | `--batch` (half price) |

The backup route for either model is Rex's `api-generate` with the OpenRouter `fallback:` entry. Its
`request_extra` now sends `reasoning: {effort: minimal, exclude: true}`, OpenRouter's equivalent of
`thinkingLevel: minimal`.

**What every record stores, beyond the shared fields:** `run_date`, the model string, the served
`modelVersion`, `responseId`, `thinking_level`, `system_role`, prompt and thinking token counts, and the
raw finish reason. In batch mode it also stores the batch job name. Each record carries its own seed
(`sampling.sample_seed`).

**Prompts** come from `load_template(c).render(item)`, as for the open models. The system message goes in
`systemInstruction` and the user message is the only turn. `tests/test_gemini_generate.py` checks that
the text sent equals the rendered template and that `prompt_sha` matches.

**Sampling** follows `configs/generation.yaml`: temperature 0.7, top-p 0.95, `maxOutputTokens` 1024,
one candidate per request, and seed `prompt_seed(6180, item, condition) + sample_idx`. These are the same
seeds `api-generate` sends.

## 2. The questions Rex left open (checked 2026-11-30 against ai.google.dev)

| question | answer | source |
|---|---|---|
| Does Gemma 4 on the Gemini API accept a system role? | Yes. The "Run Gemma with the Gemini API" page documents `system_instruction` for the Gemma 4 models (`gemma-4-31b-it`, `gemma-4-26b-a4b-it`). If a request is ever refused, `--fold-system` puts the system text at the top of the user turn and records `system_role: folded_into_user`. | ai.google.dev/gemma/docs/core/gemma_on_gemini_api |
| How is Gemma 4 thinking turned off there? | `thinkingLevel: "minimal"` disables it; `"high"` enables it. | same page |
| Thinking for Flash-Lite | `minimal` is supported and is the default for 3.1 Flash-Lite. Google notes it "does not guarantee that thinking is off". `maxOutputTokens` includes thinking tokens, so `thoughts_tokens` is recorded. | ai.google.dev/gemini-api/docs/generate-content/thinking |
| Does the API take a seed? | Yes. `GenerationConfig.seed` is an optional int32 ("Seed used in decoding"). | API reference / GenerationConfig |
| Is the seed honoured? | Both models: two same-seed requests returned the same text. This is weak evidence (see below). | `--preflight`, Flash-Lite 2026-11-30, Gemma 4 31B 2026-12-01 |
| Exact model ids | Re-checked; see §5. | |
| Batch API | Inline jobs under 20 MB, `metadata.key` per request, results in `response.inlinedResponses`. The docs say states are `JOB_STATE_*`; a client library reported `BATCH_STATE_*` live, so the runner accepts both. Jobs expire after 48 h; creating a job is not idempotent. | ai.google.dev/gemini-api/docs/batch-api |

```bash
export GEMINI_API_KEY=...
python -m stale_api gemini-generate --model gemma-4-31b-api --preflight
python -m stale_api gemini-generate --model gemini-3.1-flash-lite --preflight
```

`--preflight` sends three short requests. It reports whether `systemInstruction` was accepted, the
`modelVersion`, the thinking-token count, and whether two requests with the same seed returned the same
text. **Result (2026-11-30):**

- **Flash-Lite** (`modelVersion` `gemini-3.1-flash-lite`, thinking `minimal`): `systemInstruction`
  accepted, `thoughts_tokens` null, `same_seed_same_text: true` (both replies "Mango"). This is weak
  evidence: the probe asks for one word at temperature 1.0, so two runs can match by chance even if the
  seed is ignored. Treat the seed as probably, not definitely, honoured.
- **Gemma 4 31B** (`modelVersion` `gemma-4-31b-it`, thinking `minimal`), run 2026-12-01 03:33 EST:
  `systemInstruction` accepted, `thoughts_tokens` null, `same_seed_same_text: true` (both replies
  "Mango"). The same weak-evidence caveat applies. Before this worked, the Gemini API returned HTTP 503
  ("model is currently experiencing high demand") on 30 tries from 2026-11-30 16:12 to 2026-12-01 03:23
  EST. Expect 503s during the main run, so prefer `--batch`, or interactive mode with retries.

## 3. Running it

```bash
export GEMINI_API_KEY=...
scripts/run_api_model.sh gemini-3.1-flash-lite                  # Batch API: generate -> eval -> prior -> error analysis
MODE=interactive RPM=15 scripts/run_api_model.sh gemma-4-31b-api  # set RPM to your AI Studio limit
```

The script runs no-docs at 10 samples per item, like the Qwen baselines, and the 8 docs conditions at 5,
over `items/pilot items/real items/synthetic` (41 items). That is 410 + 1,640 = 2,050 requests per model,
about 1.1M prompt tokens for the docs conditions (from `--dry-run`).

- **Resume.** Interactive runs skip samples already in the output file. Batch job names go to
  `<out>.batches.json` the moment each job is created, so after Ctrl-C a rerun collects those jobs
  instead of paying for them again. This holds even when the rerun asks for different conditions (tested).
- **Failures.** Requests that fail inside a batch are not written, and the next run resubmits only those.
- **Empty replies.** An empty reply with no explanation is retried. A safety block or a reply cut off at
  `maxOutputTokens` is written as it came, so the harness labels it `no_code`.
- **Scoring.** `eval` needs Docker. `prior` runs with `--evals` only, because hosted models return no
  log-probs.

## 4. Limitations for the report

- Hosted weights can't be pinned. We record the model string, `modelVersion` and the run date instead.
  Flash-Lite shuts down on 2027-05-07.
- Flash-Lite thinking is "minimal", not off. `thoughts_tokens` shows how often it thought anyway.
- If `--preflight` shows the seed isn't honoured, hosted samples are not reproducible. The per-sample
  seeds are still recorded.
- Gemma 4 31B is hosted (precision not disclosed), while the open models run in float16 on the Mac, so
  size comparisons across that boundary mix serving stacks (`IMPLEMENTATION.md` §7).

## 5. Exact hosted identifiers (proposal feedback), re-checked 2026-11-30

Rex checked every id on 2026-11-28 (`IMPLEMENTATION.md` §2.1). I re-checked the two hosted models used
here against the official pages on 2026-11-30, two days later:

| route | identifier | status on 2026-11-30 | source |
|---|---|---|---|
| Gemini API | `gemma-4-31b-it` | Listed for Gemma 4 on the Gemini API, next to `gemma-4-26b-a4b-it` (which we leave out: MoE). Takes `system_instruction`; `thinkingLevel` `minimal` / `high` toggles thinking. | ai.google.dev/gemma/docs/core/gemma_on_gemini_api |
| Gemini API | `gemini-3.1-flash-lite` | Stable model code. Batch API supported. Released 2026-05-07; *earliest* shutdown 2027-05-07; listed replacement `gemini-3.5-flash-lite`. | ai.google.dev/gemini-api/docs/models/gemini-3.1-flash-lite, …/docs/deprecations |
| Gemini API | `gemini-3.1-flash-lite-preview` | **Do not use.** Shut down 2026-05-25. | …/docs/deprecations |
| OpenRouter | `google/gemma-4-31b-it` | Live, 15 providers. A dated listing `google/gemma-4-31b-it-20260402` also exists. | openrouter.ai/google/gemma-4-31b-it |
| OpenRouter | `google/gemini-3.1-flash-lite` | Live, released 2026-05-07, **two providers: Google AI Studio and Google Vertex**. | openrouter.ai/google/gemini-3.1-flash-lite |
| OpenRouter | `google/gemini-3.1-flash-lite-preview` | Still listed (served by AI Studio), even though Google shut the id down. A trap; not used. | openrouter.ai/models/google/gemini-3.1-flash-lite-preview |

Changes this led to in `configs/models.yaml`:

- **Flash-Lite's OpenRouter fallback is pinned to Google AI Studio**
  (`openrouter: {only: [Google AI Studio]}`). Otherwise a fallback run could be served by Vertex, a
  different serving stack from the primary route.
- **Both fallbacks send `reasoning: {effort: minimal, exclude: true}`**, OpenRouter's equivalent of
  `thinkingLevel: minimal`, so the backup route doesn't silently turn thinking back on.
- **The shutdown date is marked as the earliest possible date**, with the replacement model named.

**Re-checking from the command line.** A web check is a snapshot. `python -m stale_api verify-models`
checks every id in `configs/models.yaml` against the live services and writes
`results/model_check.json` with a timestamp:
- the pinned Hugging Face revisions of the open models (they must resolve to the exact commit);
- the Gemini API model codes (`models.get`: the model exists, supports `generateContent`, and supports
  `batchGenerateContent` where the config says `batch: true`);
- the OpenRouter slugs (at least one endpoint passes the routing preferences, each endpoint's
  quantization is recorded, and the endpoints accept `reasoning` when it is sent).

It needs network access, and `GEMINI_API_KEY` for the Gemini rows; without them those rows are
reported as *unchecked*, never as passing. Run it before each batch of runs and commit the JSON next to
the results. It couldn't be run where this was written (no network), so the table above is the record
until it is.
