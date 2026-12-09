# Real API changes: dataset design

*Owner: Priyan. Written 2026-11-28. This is the source for the Dataset section of the report.*

This part of the project gives the harness about 20 real breaking API changes, each with a task
prompt, the current doc snippet, and a test that passes only when the code works under the new
library version. Rex's harness doc (`docs/IMPLEMENTATION.md`) covers how items get run; this doc
covers which changes we picked and why.

## 1. Scope: 21 items, one task per change

The proposal says about 20 changes with 3 to 5 tasks each (60 to 100 items). The work split says
about 20 items. We're going with **21 items, one task per change, 7 in each cutoff bucket**.

Why:

- **The unit of analysis is the change.** Prior strength is a property of a (model, API change)
  pair, and every main figure plots one point per change. Extra tasks for the same change would
  tighten that point, but they wouldn't add points.
- **Balanced buckets matter more than volume.** The before/near/after comparison is the headline
  result. Seven changes per bucket gives each bucket the same weight. Twenty changes spread
  unevenly would have left the near bucket with two or three items.
- **It matches Varun's synthetic set.** About 20 synthetic items next to 21 real ones keeps the
  real vs. synthetic comparison balanced.
- **Generation budget.** 21 items × 9 conditions × 5 samples is about 950 generations per model.
  That leaves room to raise the sample count to 10 for the no-docs baseline, which narrows the
  Wilson interval on prior strength more than a second task per change would.

If time allows in week 3, the cheapest upgrade is a second task for the after-cutoff items, since
that bucket carries the main hypothesis. The schema already supports it: give the new item its
own `id` and the same `old_api` / `new_api` text.

## 2. Cutoff buckets

All main models have a January 2025 training cutoff. Each item's bucket comes from its
`change_date`:

| bucket | `change_date` | what the model saw |
|---|---|---|
| before | before 2024-06-01 | plenty of both old and new usage |
| near | 2024-06-01 to 2025-01-31 | the change, but little code written against it |
| after | 2025-02-01 or later | the old API only, plus maybe a deprecation warning |

`change_date` is the date of the release that breaks the old call under our pin. If the old API
is still there and only deprecated, it's the deprecation date instead. That's why `np.float`
(removed in NumPy 1.24, Dec 2022) is a before item while `np.float_` (removed in 2.0) is near,
and why `np.trapz` (deprecated in 2.0, removed in 2.4.0 in Dec 2025) is after.
`tests/test_real_items.py` checks every item's bucket against this rule.

Each item also records `deprecated_version` / `deprecated_date`, `removed_version` /
`removed_date` and, where the replacement is recent, `new_api_since`. All dates come from PyPI
upload times, and every version claim was checked by importing the old and new versions. These
fields feed the week 4 "results by age of the change" analysis. They also let us re-bucket per
model: Qwen2.5-Coder's code data stops around Feb 2024, so for Qwen the NumPy 2.0 items are
effectively after-cutoff.

**A caveat on "after".** Most pandas 3.0 removals were deprecated in 2.1 or 2.2, and the
replacement shipped at the same time (`DataFrame.map` arrived in 2.1.0, Aug 2023). So a
January 2025 model has seen the new API, just much less often than the old one. The only
replacement that is truly new is `np.trapezoid` (NumPy 2.0, June 2024). The report should say
"old API removed after the cutoff", not "new API never seen".

## 3. The items

Visibility is how `reference_old` behaves under the pinned version, as recorded by `check-items`.

| id | library | old -> new | bucket | change | old API under the pin | warned |
|---|---|---|---|---|---|---|
| `pandas_append` | pandas | `DataFrame.append` -> `pd.concat` | before | 2.0.0 (2023-04-03) | hard crash, AttributeError | no |
| `pandas_dt_weekofyear` | pandas | `.dt.weekofyear` -> `.dt.isocalendar().week` | before | 2.0.0 (2023-04-03) | hard crash, AttributeError | no |
| `numpy_float` | numpy | `np.float` -> `np.float64` | before | 1.24.0 (2022-12-18) | hard crash, AttributeError | no |
| `pydantic_dict` | pydantic | `.dict()` -> `.model_dump()` | before | 2.0 (2023-06-30) | silent pass | yes |
| `pydantic_validator` | pydantic | `@validator` -> `@field_validator` | before | 2.0 (2023-06-30) | silent pass | yes |
| `sqlalchemy_query` | sqlalchemy | `Session.query` -> `select()` + `Session.scalars` | before | 2.0.0 (2023-01-26) | silent pass | **no** (probe only) |
| `sqlalchemy_table_names` | sqlalchemy | `Engine.table_names()` -> `inspect(engine).get_table_names()` | before | 2.0.0 (2023-01-26) | hard crash, AttributeError | no |
| `numpy_float_underscore` | numpy | `np.float_` -> `np.float64` | near | 2.0.0 (2024-06-16) | hard crash, AttributeError | no |
| `numpy_nan_alias` | numpy | `np.NaN` -> `np.nan` | near | 2.0.0 (2024-06-16) | hard crash, AttributeError | no |
| `numpy_product` | numpy | `np.product` -> `np.prod` | near | 2.0.0 (2024-06-16) | hard crash, AttributeError | no |
| `numpy_ptp_method` | numpy | `arr.ptp()` -> `np.ptp(arr)` | near | 2.0.0 (2024-06-16) | hard crash, AttributeError | no |
| `numpy_row_stack` | numpy | `np.row_stack` -> `np.vstack` | near | 2.0.0 (2024-06-16) | silent pass | yes |
| `numpy_find_common_type` | numpy | `np.find_common_type` -> `np.result_type` | near | 2.0.0 (2024-06-16) | hard crash, AttributeError | no |
| `numpy_string_alias` | numpy | `np.string_` -> `np.bytes_` | near | 2.0.0 (2024-06-16) | hard crash, AttributeError | no |
| `pandas_applymap` | pandas | `DataFrame.applymap` -> `DataFrame.map` | after | 3.0.0 (2026-01-21) | hard crash, AttributeError | no |
| `pandas_groupby_axis` | pandas | `groupby(..., axis=1)` -> `.T.groupby(...)` | after | 3.0.0 (2026-01-21) | hard crash, TypeError | no |
| `pandas_fillna_method` | pandas | `fillna(method="ffill")` -> `ffill()` | after | 3.0.0 (2026-01-21) | hard crash, TypeError | no |
| `pandas_read_csv_delim_whitespace` | pandas | `read_csv(delim_whitespace=True)` -> `read_csv(sep=r"\s+")` | after | 3.0.0 (2026-01-21) | hard crash, TypeError | no |
| `pandas_value_counts` | pandas | `pd.value_counts(x)` -> `pd.Series(x).value_counts()` | after | 3.0.0 (2026-01-21) | hard crash, AttributeError | no |
| `pandas_index_is_numeric` | pandas | `Index.is_numeric()` -> `is_any_real_numeric_dtype` | after | 3.0.0 (2026-01-21) | hard crash, AttributeError | no |
| `numpy_trapz` | numpy | `np.trapz` -> `np.trapezoid` | after | 2.4.0 (2025-12-20) | hard crash, AttributeError | no |

Files: the three pilot items stay in `items/pilot/` (Rex's tests and README point at them). The
rest are in `items/real/<bucket>/`. All 21 reuse the four existing pin sets, so no new lock files
were needed.

What the mix covers:

- **Kinds of change:** removed module functions (`np.product`), renamed aliases (`np.NaN`),
  removed methods (`applymap`), removed keywords (`axis=`, `method=`, `delim_whitespace=`),
  removed attributes (`.dt.weekofyear`), a method that turned into a function with the same name
  (`ptp`), and an argument shape change (`find_common_type` -> `result_type`).
- **Visibility:** 17 hard crashes, 3 warned silent passes, 1 unwarned silent pass. The silent
  ones are the cases where pass/fail alone overstates adherence.
- **Expected prior strength:** high (`applymap`, `append`, `.dict()`), medium (`np.float_`,
  `np.row_stack`, `fillna(method=)`), and low (`pd.value_counts`, `np.find_common_type`), so the
  x-axis of the main figure isn't bunched at one end.

### SQLAlchemy example: kept

`sqlalchemy_query` moved from `items/examples/` into the real set. It's the only item where the
old API runs with no warning at all, so only the AST check and the runtime probe can see it. That
is exactly the silent case the proposal feedback asked us to measure, so dropping it would leave
a hole. `items/examples/` now holds only Varun's synthetic format example.

## 4. Conventions inside each item

- **`task`** names the function(s) the test imports and describes behavior only. It never names
  either API. `tests/test_real_items.py` checks the no-docs prompt for the probe call names; that
  check caught "the product of all entries" in the `np.product` task, which we then reworded.
- **`doc_snippet`** is a condensed reference entry for the **new** API, as the pinned version
  documents it: signature, one or two lines of description, and a runnable example. It does not
  mention the old API. Every `>>>` example was run with doctest under the pinned version and
  prints exactly what the snippet shows (40 examples across 19 items; the two SQLAlchemy
  snippets need a live database and were checked by hand).
- **`changelog`** is the one or two sentence release note ("pandas 3.0.0: DataFrame.applymap,
  deprecated since 2.1.0, has been removed. Use DataFrame.map instead."). Keeping it separate from
  `doc_snippet` is what makes "full docs" and "short changelog" two distinct conditions. Varun's
  templates can use it as `{{changelog}}`. The placeholder is now supported in
  `stale_api/prompts.py`.
- **`test`** imports from `solution`, checks behavior only, and never touches warning filters.
  Where it makes sense it also checks that the input isn't modified.
- **Patterns:** explicit `old_api_patterns` / `new_api_patterns` on every item. Each item's
  `notes` field says which reasonable alternatives get labelled `neither` (e.g. `dtype=float`,
  `math.prod`).
- **`runtime_probes`** on all four silent items. For `pydantic_validator` the probe targets
  `pydantic.deprecated.class_validators.validator`, because `pydantic.validator` is resolved
  lazily and the probe loader's `getattr_static` can't see it.
- **`probe`** (log-prob): the prefix stops at the choice point, and `prefix + old` and
  `prefix + new` both parse as Python.

## 5. How the items were checked

Docker isn't installed on the machine these were written on, so `check-items` ran with
`--no-docker` inside one Python 3.12 venv per lock file. Each venv installed the exact
`envs/locks/*.txt` package list with `--no-deps`. As a control, the five original items gave the
same results there as in Rex's Docker run (`results/item_checks.json`).

1. `python -m stale_api check-items <files> --no-docker` exits 0 for all 21 items (and the
   synthetic example) in their environments.
2. The runtime probes fire on `reference_old` for all four silent items.
3. Doctest on every doc snippet example.
4. 22 plausible alternative completions (e.g. `astype(float)`, `sep=" "`, a `try: np.trapz /
   except: np.trapezoid` fallback) got the labels the item notes promise: `alternative_pass`,
   `new_api_fail`, `silent_old_pass`, and so on.
5. `python -m pytest`: 115 tests pass, including 65 new ones in `tests/test_real_items.py`.

**Docker check: done (2026-11-28, Rex).** `python -m stale_api check-items items/ --out results/item_checks.json`
in the Linux sandbox gave the same visibility for all 22 items as the host check above, and the
runtime probes fired on all four silent items. `results/item_checks.json` is that run. The same
pass added the other stale spellings to two items (`@root_validator` for `pydantic_validator`,
the sibling `Index.is_*` checks for `pandas_index_is_numeric`). Before that, those answers were
labelled `neither`. See each item's `notes`.

**Fixed after the first baselines (2026-11-29).** `pandas_read_csv_delim_whitespace` failed 10/10
for both Qwen 1.5B and 7B, and none of the 20 answers called `read_csv`. The models split the lines
by hand, and 17 of the 20 would have passed if the values hadn't all come back as strings. The
task never said the numbers had to come back as numbers, so the test was unfair and the item
measured nothing. The task now says to let pandas do the parsing so numeric columns come back as
numbers. Regenerated for both models on 2026-11-30 (the other 20 items' labels didn't change).
The 7B now calls `read_csv` 10/10 times: 7 with `sep=`, 3 with the old `delim_whitespace=True`
(old-API rate 0.3). All 10 still fail, on a made-up `pd.compat.StringIO` instead of `io.StringIO`;
the harness now records that as a removed API outside the item's target (`IMPLEMENTATION.md` §4.2).
The 1.5B still splits the lines by hand in 9 of 10 answers.

**Four more rewordings (2026-12-04).** The prior table's `elicit_rate` showed four items where the
7B never used either API in 10 no-docs samples, so their 0.0 old-API rate meant "not measured".
The answers show why:

| item | what the models wrote instead | change |
|---|---|---|
| `numpy_string_alias` | a type code, `dtype=f'S{n}'` (7B and 32B 10/10, 1.5B 7/10). The task asked for "dtype kind 'S'", which led straight there | New task: count the NumPy byte-string scalars in a mixed list. That needs the scalar type itself (`np.string_` / `np.bytes_`), and `isinstance(v, bytes)` gives the wrong count |
| `pandas_index_is_numeric` | `isinstance(label, (int, float))` over every label (7B and 32B 10/10, 1.5B 6/10) | The task asks for a dtype-based answer; a new test with an object-dtype index makes the label loop fail |
| `pandas_fillna_method` | the 7B wrote its own loop 10/10 (the 32B used `fillna(method=)` 10/10) | "Use pandas' built-in filling for missing values rather than writing a Python loop" |
| `pandas_groupby_axis` | the 1.5B and 7B never grouped columns with pandas (the 32B used `groupby(axis=1)` 9/10) | "Use a pandas grouping operation rather than looping over the groups yourself" |

None of the new wording names either API. On 2026-12-08 the four items were regenerated from the
new prompts: no-docs baselines for all three models in `results/baseline/`, and every docs
condition for the 1.5B and 7B runs. Share of no-docs samples that used either API
(`elicit_rate`), old wording → new:

| item | 1.5B | 7B | 32B |
|---|---|---|---|
| `pandas_fillna_method` | 0.3 → 0.4 | 0.0 → 0.5 | 1.0 → 1.0 |
| `pandas_groupby_axis` | 0.0 → 0.0 | 0.0 → 0.3 | 0.9 → 1.0 |
| `pandas_index_is_numeric` | 0.0 → 0.0 | 0.0 → 0.7 | 0.0 → 0.8 |
| `numpy_string_alias` | 0.1 → 0.3 | 0.0 → 0.6 | 0.0 → 1.0 |

The 7B and 32B now use one of the two APIs on every item. The 1.5B still uses neither on
`pandas_groupby_axis` and `pandas_index_is_numeric`, so its 0.0 old-API rate there still means "not
measured". `results/baseline/error_analysis/` hasn't been rebuilt and still counts the old answers.

## 6. Known gaps

- **Behavior changes aren't covered.** pandas 3.0's biggest changes are copy-on-write, the new
  default string dtype, and removed frequency aliases like `'H'` and `'M'`. None of them has an
  old call the AST check can point to. Chained assignment fails silently with a
  `ChainedAssignmentError` warning, a `dtype == object` check just returns False, and `freq="H"`
  raises a ValueError from inside pandas that the crash attribution can't tie to an old-API line.
  Covering them would need a value-level pattern (a string argument, a comparison) in
  `api_match.py`. That's a harness change, so it's listed as future work.
- **The after bucket has no silent items.** Everything pandas removed in 3.0 crashes. The only
  3.0 deprecations that still run (the `copy=` keyword, the `mode.copy_on_write` option) have no
  replacement API to detect. So visibility and bucket are confounded for "after", and the
  analysis should compare hard-crash items across buckets when it makes that comparison.
- **Libraries are uneven across buckets.** Near is all NumPy. The after bucket is six pandas
  items plus `numpy_trapz`. Results by bucket should also be shown by library.
- **scikit-learn and OpenAI v1 are left out.** Both need new pin sets, and new lock files can only
  be written by `build-envs` under Docker. Good sklearn candidates for later:
  `get_feature_names` -> `get_feature_names_out` (removed 1.2) and
  `OneHotEncoder(sparse=)` -> `sparse_output=` (removed 1.4).
