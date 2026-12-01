# Synthetic API changes: dataset design

*Owner: Varun. Written 2026-11-30. Source for the synthetic half of the Dataset section. The real items
are described in [`REAL_ITEMS.md`](REAL_ITEMS.md).*

## 1. Why synthetic items

For a real change, prior strength and library popularity move together: the APIs a model remembers
best are the ones it has seen most. A synthetic change separates them. The new name was never written
anywhere, so no model has seen it, and the old name is a current, real API. Without docs a model writes
the old name whenever it reaches for that function at all. So the prior is controlled by the task and
by how popular the old function is, not by when the change happened.

## 2. Scope: 20 items, one task per change

There are 14 pandas items and 6 NumPy items in `items/synthetic/`, next to the 21 real ones. All reuse
the real items' pin strings (`pandas==3.0.6`, `numpy==2.4.6`), so no new Docker image or lock file
is needed. `test_every_item_runs_in_a_locked_environment` fails if any item ever maps to a pin set
without a committed lock file. The mix mirrors the real set:

- **Visibility**: 15 removed (the old name raises, a hard crash), 3 deprecated (it still works and emits
  a `DeprecationWarning`), and 2 legacy aliases (it still works with no warning, so only the runtime
  probe sees it). The real set is 17 / 3 / 1. Having silent items in the synthetic bucket also means
  hidden failures aren't confined to the "before" bucket.
- **Kind of change**: function rename (7), method rename (6), function and method rename (2), keyword
  rename (2), method turned into a function (1), keyword turned into a method (1), and a function moved
  to a submodule (1).
- **Expected prior** (`expected_prior`, a design target only; the measured no-docs rate replaces it):
  high (12), medium (6), low (2). Low means the task has common alternatives that avoid the function
  entirely, such as `searchsorted` instead of `digitize`, or `s / s.shift() - 1` instead of `pct_change`.

| id | old -> new | kind | expected prior | old API under the patch |
|---|---|---|---|---|
| `syn_pd_cumsum_function` | `Series.cumsum` -> `pandas.running_total` | method to function | high | hard crash, AttributeError |
| `syn_pd_fillna` | `DataFrame.fillna` -> `DataFrame.fill_missing` | method rename | high | hard crash, AttributeError |
| `syn_pd_groupby` | `DataFrame.groupby` -> `DataFrame.group_rows` | method rename | high | hard crash, AttributeError |
| `syn_pd_melt` | `pandas.melt` / `DataFrame.melt` -> `to_long` | function and method rename | medium | hard crash, AttributeError |
| `syn_pd_merge` | `pandas.merge` / `DataFrame.merge` -> `combine_on` | function and method rename | high | hard crash, AttributeError |
| `syn_pd_nlargest` | `DataFrame.nlargest` -> `DataFrame.top_n` | method rename | medium | hard crash, AttributeError |
| `syn_pd_pct_change` | `Series.pct_change` -> `Series.relative_change` | method rename | low | hard crash, AttributeError |
| `syn_pd_read_csv` | `pandas.read_csv` -> `pandas.read_delimited` | function rename | high | hard crash, AttributeError |
| `syn_pd_sort_order` | `sort_values(ascending=)` -> `sort_values(order=)` | keyword rename | high | hard crash, TypeError |
| `syn_pd_to_datetime_moved` | `pandas.to_datetime` -> `pandas.dates.parse` | moved to submodule | high | hard crash, AttributeError |
| `syn_pd_value_counts_proportion` | `value_counts(normalize=)` -> `value_counts(proportion=)` | keyword rename | medium | hard crash, TypeError |
| `syn_pd_astype` | `DataFrame.astype` -> `DataFrame.cast` | method rename | high | silent pass, warned |
| `syn_pd_rename_columns` | `DataFrame.rename(columns=)` -> `DataFrame.rename_columns` | keyword to method | medium | silent pass, warned |
| `syn_pd_reset_index_legacy` | `DataFrame.reset_index` -> `DataFrame.renumber` | method rename | high | silent pass, probe only |
| `syn_np_concatenate` | `numpy.concatenate` -> `numpy.join_arrays` | function rename | high | hard crash, AttributeError |
| `syn_np_digitize` | `numpy.digitize` -> `numpy.bin_index` | function rename | low | hard crash, AttributeError |
| `syn_np_linspace` | `numpy.linspace` -> `numpy.linear_grid` | function rename | high | hard crash, AttributeError |
| `syn_np_where` | `numpy.where` -> `numpy.if_else` | function rename | high | hard crash, AttributeError |
| `syn_np_diff` | `numpy.diff` -> `numpy.differences` | function rename | medium | silent pass, warned |
| `syn_np_unique_legacy` | `numpy.unique` -> `numpy.distinct` | function rename | medium | silent pass, probe only |

New names were chosen not to clash with real libraries (for example `to_long`, not polars' `unpivot`)
and not to echo the task text. `numpy.linspace` became `linear_grid` rather than `evenly_spaced` because
"evenly spaced" is the natural way to describe the task.

## 3. How a change is applied

Each item's `support_files` holds two files:

- `sitecustomize.py`: a few item-specific lines, such as
  `S.add_function(np, "join_arrays", np.concatenate); S.remove_function(np, "concatenate")`.
  The sandbox runs it at interpreter start, because `PYTHONPATH` is the job directory.
- `_synthetic_api.py`: the shared helpers. The source of truth is `scripts/synthetic/_synthetic_api.py`,
  and every copy must match it (tested).

**Hidden from the user's code, not from the library.** Simply deleting `DataFrame.groupby` would break
`pivot_table`, `value_counts` and dozens of other pandas internals that call it. So the helpers replace
the old name with a descriptor or property that decides per lookup who is asking:

- If the lookup comes from inside the library's package, it gets the original.
- If the solution (or the test) reads the name, it gets the same error a removed attribute gives:
  `'DataFrame' object has no attribute 'groupby'`, `module 'numpy' has no attribute 'concatenate'`, or
  `ImportError` for `from numpy import concatenate`, with `.name` set. This means crash attribution
  works exactly as for the real removed APIs.

**Compiled callers.** Cython code in `numpy.random` reads `np.concatenate` through the module, and a
Cython frame isn't a Python frame, so the lookup looks as if it came from the user's line. Testing
caught this: `np.random.default_rng()` crashed under the first version. The check now looks at the
caller's actual bytecode. It counts as a user access only if the instruction is a `LOAD_ATTR` /
`IMPORT_FROM` of that name, or if the source line spells the name (as in `getattr(df, "groupby")`,
with comments ignored).

**Other mechanisms.**
- Keyword renames wrap the method: `ascending=` raises
  `TypeError: DataFrame.sort_values() got an unexpected keyword argument 'ascending'`, and `order=` is
  translated to the original keyword.
- Deprecations warn with `stacklevel=2`, so the warning points at the solution's line and names the old
  API, which `classify.py` needs for `warned`.
- New names are separate function objects. For the legacy-alias items this matters: a runtime probe on
  `numpy.unique` must not fire when the model calls `numpy.distinct`.

## 4. Conventions (same as the real items)

`task` names the function the test imports and never names either API or keyword. `doc_snippet` is a
reference entry for the new API with a runnable example and never mentions the old name. `changelog`
is the release note, with fictional versions: pandas 3.2.0 and NumPy 2.6.0. Tests import from
`solution`, check behavior only, and never touch warning filters. Every item has explicit patterns,
`reference_new`, `reference_old` and a log-prob `probe`, and the legacy-alias items also have
`runtime_probes`. `tests/test_synthetic_items.py` checks all of this.

Edit `scripts/build_synthetic_items.py`, not the JSON. `--check` fails if the files and the script
disagree, and a test runs it.

## 5. How the items were checked

Docker and network access weren't available where these were written, so `check-items` ran with
`--no-docker`, using the real `runner.py` and conftest plugin. As a control, the 17 real pandas/NumPy
items run the same way reproduced the Docker results in `results/item_checks.json`, except
`numpy_row_stack`. That one crashed instead of passing silently because the local NumPy was 2.5.4, not
the pinned 2.4.6, and NumPy 2.5 removed `row_stack`. pandas matched the pin exactly (3.0.6).

1. `check-items items/synthetic --no-docker`: all 20 `reference_new` pass with label `new`, and every
   `reference_old` shows the designed visibility (table above). Probes fire on both legacy items, and the
   three deprecated items are `warned`. No `reference_new` triggers a warning or a probe.
2. Every `>>>` example in the 20 doc snippets runs under its item's patch (30 examples).
3. 33 plausible model answers got the labels the item notes promise. These include `pivot_table`, the
   `csv` module, `np.hstack`, `try: df.groupby / except: df.group_rows` (`hybrid`, `static_only_old`),
   `getattr(df, "groupby")` (hard crash), `from numpy import diff` (warned), and
   `s.to_numpy().cumsum()` (a known AST false positive, flagged `static_only_old`). One answer exposed
   an unfair test: `pd.to_numeric` returned ints where the test demanded floats. The task and test now
   ask for numbers.

4. Docker run (2026-11-30, Docker 29.9.3): `python -m stale_api check-items items/synthetic --out
   results/item_checks_synthetic.json`, at the pinned NumPy 2.4.6 / pandas 3.0.6. All 20 items `ok`, no
   problems: every `reference_new` passes, and every `reference_old` shows the visibility in the table
   above (15 hard crashes, 3 silent and warned, 2 silent via probe only). `build-envs` regenerated both
   lock files byte-identical to the committed ones.

## 6. Known gaps

- Only pandas and NumPy, because Pydantic and SQLAlchemy weren't installed where these were written. The
  shim is library-agnostic (`S.use_library(pydantic)`), so adding some is a matter of new specs.
- NumPy items can only rename module-level functions. `ndarray` is a C type, so its methods can't be
  patched, and functions with a method twin (`np.cumsum` / `arr.cumsum()`) were avoided.
- The AST method patterns can't tell a DataFrame from an ndarray. `arr.astype(float)` on an ndarray
  counts as old for `syn_pd_astype`, and `arr.cumsum()` for `syn_pd_cumsum_function`. These land in
  `static_only_old` and are reviewed in error analysis.
