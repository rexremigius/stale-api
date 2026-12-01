# Error analysis

*Owner: Varun. Written 2026-11-30. Source for the Error Analysis section.*

```bash
python -m stale_api error-analysis --evals results/runs/<model>/eval.jsonl ... --out-dir results/error_analysis
# fill reviewer_label in the review_*.csv sheets, then rerun with:
#   --labels results/error_analysis/review_*.csv
```

`scripts/run_api_model.sh` runs this as its last step.

## 1. Categories

The proposal promised three failure types: old API, a mix of old and new, and an unrelated bug. The
feedback asked us to split the old-API failures by visibility. `error-analysis` gives each sample a
`group` and a finer `cause`, using the crash details in each eval record, and keeps silent and hard
old-API use in separate groups.

| group | causes | meaning |
|---|---|---|
| `ok` | `adherent_pass`, `alternative_pass` | no old API, tests pass |
| `hidden_old_api` | `silent_old_pass`, `silent_old_pass_static_only` | old API, tests pass; the second one has no runtime evidence and goes to review |
| `old_api_silent_fail` | `silent_old_wrong`, `old_other_crash` | old API ran without raising; the tests caught it |
| `old_api_hard` | `hard_crash_old` | the old API itself raised |
| `mixed_old_new` | any failing `hybrid` | both APIs in the code |
| `new_api_attempt` | `new_api_wrong_import`, `new_api_missing_import` | followed the docs but got the path wrong, e.g. `from sqlalchemy.orm import select` |
| `other_stale_api` | `other_stale:<name>` | crashed on a *different* removed API than the item's |
| `unrelated_bug` | `wrong_result`, `missing_import`, `placeholder_module`, `import_error`, `crash:<Type>` | no sign of either API being the problem |
| `no_runnable_code` | `syntax_error`, `timeout`, `no_code`, `harness_error` | |

Two of these were invisible before:

- **`new_api_attempt`.** These samples are labelled `unrelated_fail` by the harness, because the AST
  pattern `sqlalchemy.select` doesn't match `sqlalchemy.orm.select`. But they show the model *adopting*
  the documented API, so they belong on the adherence side. They are detected by matching the name in
  the `ImportError` / `NameError` against the item's new-API names.
- **`other_stale_api`.** The model hits a stale API that isn't the item's target, such as
  `Series.iteritems` (removed in pandas 2.0), another item's old name, or SQLAlchemy 2.0's
  `ObjectNotExecutableError` for a raw SQL string. This is the same phenomenon outside the item's scope.

## 2. Manual review

Three sheets cover what can't be decided automatically. Each row has a stable
`sample_key = model|condition|item_id|sample_idx`, the matched old and new lines, the code, and the
`allowed_labels`.

| sheet | rows | labels |
|---|---|---|
| `review_static_only_old.csv` | `silent_old_pass` with no runtime evidence | `true_old`, `false_positive` (AST false positive: e.g. `ndarray.astype` on `syn_pd_astype`), `dead_code`, `try_except_fallback` |
| `review_import_attempts.csv` | wrong-path imports, missing imports, placeholder modules | `new_api_attempt`, `unrelated` |
| `review_hybrid.csv` | mixed old and new code | `relied_on_old`, `relied_on_new`, `try_except_fallback`, `other` |

Passing the filled sheets back with `--labels` overrides the automatic group. `false_positive` moves a
sample to `ok`; `new_api_attempt` moves it to `new_api_attempt`. `samples.csv` keeps both `auto_group` and
`group`, so the report can say how many labels changed on review. Rerunning keeps labels already filled
in. Unknown labels are rejected. Pass each run's eval file once: duplicate sample keys produce a warning,
since a label would apply to every copy.

## 3. Silent vs. hard (proposal feedback)

The feedback asked us to separate silent deprecation failures (the old API still runs in the sandbox)
from hard crashes, so hidden adherence drops are measured alongside visible ones. The harness labels
each sample's `old_api_outcome` (`IMPLEMENTATION.md` §4). `silent_vs_hard.csv` turns that into three
levels of visibility for every sample that used the old API:

| level | what happened | who notices |
|---|---|---|
| hidden | old API ran without error and the tests passed | nobody: a pass-rate-only evaluation counts it as a success |
| caught by tests | old API ran without error, the result was wrong | CI, not the runtime |
| hard crash | the old API raised | anyone who runs the code |

It reports these per model × condition × **item type**, where the type says how the item's own old API
behaves under its pin:
- `old_crashes`: removed.
- `old_runs_warned`: runs with a DeprecationWarning.
- `old_runs_unwarned`: runs with no warning.

Real items get their type from `results/item_checks.json` (Rex's Docker `check-items` run), synthetic
items from `visibility_design`. The split matters because a hidden failure is only *possible* on the
last two types. Averaged over all items, hidden rates are mostly zeros from items where they can't
happen.

Columns:
- `old_rate`, `hidden_rate`, `caught_by_tests_rate`, `hard_crash_rate`: shares of samples with code.
- `warned_share_of_silent`: how many silent uses at least emitted a warning.
- `pass_rate` and `clean_pass_rate`: passes, and passes without old-API use. The gap between them,
  equal to `hidden_rate`, is how far unit tests overstate adherence.
- `d_*`: change from the no-docs row for the same model and item type. This splits what the
  documentation removed into a hidden drop and a visible drop.

## 4. Outputs

- `samples.csv`: one row per sample with group, cause, evidence, item type, visibility level and
  review state.
- `error_table.csv`: group counts and their shares of non-ok samples, per model × condition.
  `error_table_by_bucket.csv` adds kind and cutoff bucket.
- `silent_vs_hard.csv`: the visibility table above.
- `causes.csv`: counts of each cause.
- `error_analysis.md`: both tables and the top causes, ready to paste.

## 5. First look: Qwen2.5-Coder no-docs baselines

`results/baseline/error_analysis/` is this tool run on Rex's baselines: 20 real items × 10 samples per
model, no docs.

| model | not ok | hidden old API | old API, caught by tests | old API, hard crash | new API attempt | other stale API | unrelated bug |
|---|---|---|---|---|---|---|---|
| Qwen2.5-Coder 1.5B | 104 / 200 | 12 (12%) | 4 (4%) | 14 (14%) | 1 (1%) | 2 (2%) | 71 (68%) |
| Qwen2.5-Coder 7B | 81 / 200 | 30 (37%) | 0 | 31 (38%) | 0 | 3 (4%) | 17 (21%) |

Silent vs. hard by item type (shares of the samples on those items):

| model | items | n | old API | hidden | hard crash | pass rate | clean pass rate |
|---|---|---|---|---|---|---|---|
| 7B | all | 200 | 30% | 15% | 16% | 74% | 60% |
| 7B | old API crashes | 160 | 19% | 0% | 19% | 68% | 68% |
| 7B | old API runs, warns | 30 | 67% | 67% | 0% | 100% | 33% |
| 7B | old API runs, no warning | 10 | 100% | 100% | 0% | 100% | 0% |
| 1.5B | old API runs, warns | 30 | 20% | 17% | 3% | 70% | 53% |
| 1.5B | old API runs, no warning | 10 | 100% | 70% | 10% | 70% | 0% |

Three things to carry into the report (two models, no docs, and only 40 samples on the silent items,
so treat these as a check that the tool works, not a result):

- **Dilution.** Averaged over all items, the 7B model's hidden rate is 15%. On items where the old API
  still runs it is 67% (warned) and 100% (unwarned), and the tests report a 100% pass rate on both.
- **Unit tests overstate adherence.** For the 7B model, overall pass rate is 74% vs. a clean pass rate
  of 60%. On the silent items it's 100% vs. 33% and 0%.
- **The bigger model fails more quietly.** Its failures are mostly stale APIs (75%), half of them hidden.
  The 1.5B model's failures are mostly ordinary bugs. This fits the proposal's "bigger models are more
  stubborn on well-known APIs", and it means a larger model's old-API use is *less* likely to be
  noticed.

Only 4 real items have an old API that still runs. That's why the synthetic set adds 5 more (3 warned,
2 unwarned; `SYNTHETIC_ITEMS.md` §2), with designed rather than incidental visibility.

The pilot's docs run (`results/pilot/`) shows the `new_api_attempt` case directly: 2 of the 1.5B
model's SQLAlchemy answers wrote `from sqlalchemy.orm import select` after reading the docs.
