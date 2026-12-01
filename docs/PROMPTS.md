# Prompt conditions

*Owner: Varun. Written 2026-11-30. Source for the "Prompt conditions" part of the Method section.*

Nine templates in `prompts/`, rendered by `stale_api.prompts.load_template(c).render(item)`. Every
runner (`generate`, `api-generate`, `gemini-generate`) uses that call, so a given (item, condition)
is the same prompt for every model. `prompt_sha` in each generation record identifies it.

## 1. The conditions

| condition | what the model sees (user turn) | tests |
|---|---|---|
| `no_docs` | task, instruction | prior strength (baseline) |
| `full_docs_top` | **docs**, task, instruction | full reference entry for the new API |
| `full_docs_bottom` | task, **docs**, instruction | same, placed next to where the code starts |
| `changelog_top` | **release note**, task, instruction | one-to-two-sentence note naming old and new API |
| `changelog_bottom` | task, **release note**, instruction | |
| `docs_warning_top` | **docs + warning**, task, instruction | does an explicit "trust the docs" instruction help? |
| `docs_warning_bottom` | task, **docs + warning**, instruction | |
| `full_docs_padded_top` | **docs**, unrelated docs, task, instruction | distractors, target docs far from the code |
| `full_docs_padded_bottom` | task, unrelated docs, **docs**, instruction | distractors, target docs next to the code |

That is 1 + 3 × 2 + 2 = 9 conditions, as in the proposal's budget. The blocks are:

- **docs**: `Documentation for the installed version of {library}:` followed by the item's `doc_snippet`,
  which documents the new API only.
- **release note**: `Release note for the installed version of {library}:` followed by the item's
  `changelog`. This is the only condition that names the old API.
- **warning**: appended after the docs: "Warning: the installed version of {library} may differ from the
  version you learned. Where this documentation disagrees with what you remember, follow the
  documentation."
- **unrelated docs**: `prompts/padding/stdlib_reference.md`, about 5,300 characters (roughly 1.5k
  tokens) of standard-library reference entries (json, pathlib, re, subprocess, ...), the same for every
  item. It is loaded with `padding_file:` in the template.

## 2. What is held fixed

- The system prompt and the final instruction ("Reply with a single ```python code block ...") are copied
  word for word from `no_docs.yaml`. `tests/test_prompts.py` checks that removing the documentation
  block from any condition gives back the no-docs prompt exactly.
- `no_docs.yaml` did not change, so the Qwen baselines stay valid: their `prompt_sha` values still
  match (also tested).
- The padding never mentions pandas, NumPy, Pydantic or SQLAlchemy, nor any item's old or new call
  name (tested). An earlier draft had a `urlparse(...).query` example, which shared a token with
  `Session.query`; it was replaced.

## 3. Design decisions to report

**Top vs. bottom.** The proposal says "at the top of the prompt or right before the task". In a
single-turn prompt with nothing else in it, "docs at the top" and "docs right before the task" produce
the same text. So placement is defined by distance to the point where the model starts writing code:

- *top*: docs, then the task, then the instruction (the task sits between docs and the code)
- *bottom*: task, then docs, then the instruction (the docs are the last thing before the code)

The hypothesis "docs right before the task work better" is tested as bottom > top. The padded pair
stretches the same distance much further, by about 1.5k tokens.

The pilot's placeholder condition `full_docs_before_task` had the *top* layout. It is now
`full_docs_top`. `scripts/run_pilot.sh` uses the new name, so a rerun writes `full_docs_top` where
`results/pilot/` says `full_docs_before_task`.

**A generic warning.** The warning names no API, so `docs_warning` differs from `full_docs` only by an
instruction, not by information. The changelog condition is where the old name appears. A warning that
named the old API would mix the two effects.

**Docs are the new API only.** As in `REAL_ITEMS.md` §4, `doc_snippet` never mentions the old API.
Synthetic items follow the same rule (tested), so real and synthetic items get the same kind of docs.

## 4. Adding a condition

Add `prompts/<name>.yaml` with `condition:`, `system:` (copied from `no_docs.yaml`) and `user:`. The
allowed placeholders are `{{task}} {{doc_snippet}} {{changelog}} {{library}} {{old_api}} {{new_api}}
{{padding}}`. Then add it to `EXPECT` in `tests/test_prompts.py`, which fails if a template appears
that it doesn't know about.
