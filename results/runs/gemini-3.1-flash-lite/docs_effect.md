# Gemini 3.1 Flash-Lite: docs effect (with Gemma 4 31B for comparison)

Run 2026-12-10/11. 41 items (21 real incl. pilot, 20 synthetic); 10 samples/item for
no_docs, 5 samples/item for each of 8 docs conditions; 2,050 samples, all scored in Docker.
Old API = sample uses the item's old API; hidden = uses it and the tests still pass;
clean pass = passes without the old API.

**Serving route.** The free tier's 500 requests/day cap stopped the direct Gemini API run at 505 samples:
all 410 no_docs samples and 95 full_docs_top samples (94 real, 1 synthetic). The other 1,545 docs samples
came through OpenRouter (`google/gemini-3.1-flash-lite`), restricted to the Google AI Studio provider.
Same model, same prompts, same seeds; each record's `backend` field says which route it took.
full_docs_top is the only condition that mixes the two routes.

## Real items

| condition | n | old API | hidden | hard crash | pass | clean pass | Gemma old API | Gemma clean pass |
|---|---|---|---|---|---|---|---|---|
| no_docs | 210 | 14% | 0% | 14% | 83% | 83% | 17% | 83% |
| full_docs_top | 105 | 0% | 0% | 0% | 100% | 100% | 0% | 100% |
| full_docs_bottom | 105 | 0% | 0% | 0% | 100% | 100% | 0% | 100% |
| changelog_top | 105 | 0% | 0% | 0% | 100% | 100% | 0% | 99% |
| changelog_bottom | 105 | 0% | 0% | 0% | 99% | 99% | 0% | 100% |
| docs_warning_top | 105 | 0% | 0% | 0% | 100% | 100% | 0% | 100% |
| docs_warning_bottom | 105 | 0% | 0% | 0% | 100% | 100% | 0% | 100% |
| full_docs_padded_top | 105 | 0% | 0% | 0% | 100% | 100% | 0% | 100% |
| full_docs_padded_bottom | 105 | 4% | 0% | 4% | 95% | 95% | 0% | 100% |

## Synthetic items

| condition | n | old API | hidden | hard crash | pass | clean pass | Gemma old API | Gemma clean pass |
|---|---|---|---|---|---|---|---|---|
| no_docs | 200 | 85% | 15% | 70% | 30% | 15% | 90% | 10% |
| full_docs_top | 100 | 0% | 0% | 0% | 100% | 100% | 0% | 98% |
| full_docs_bottom | 100 | 14% | 6% | 8% | 92% | 86% | 0% | 98% |
| changelog_top | 100 | 10% | 10% | 0% | 100% | 90% | 5% | 90% |
| changelog_bottom | 100 | 1% | 1% | 0% | 100% | 99% | 14% | 85% |
| docs_warning_top | 100 | 0% | 0% | 0% | 100% | 100% | 0% | 95% |
| docs_warning_bottom | 100 | 2% | 0% | 2% | 98% | 98% | 0% | 100% |
| full_docs_padded_top | 100 | 0% | 0% | 0% | 99% | 99% | 0% | 99% |
| full_docs_padded_bottom | 100 | 18% | 6% | 12% | 88% | 82% | 0% | 99% |

## Where it still goes wrong with docs

- **Docs at the bottom, no warning:** Flash-Lite slips back to the old API when the full docs come after
  the task. full_docs_bottom 14% and full_docs_padded_bottom 18% on synthetic items (0% for both with the
  docs on top). Items: syn_np_diff (silent, 5/5 in both), syn_pd_value_counts_proportion,
  syn_pd_to_datetime_moved, syn_pd_groupby, syn_pd_reset_index_legacy. The padded-bottom condition is the
  only one where real items slip too (pandas_groupby_axis 4/5, hard crash).
  Adding the warning removes most of it (docs_warning_bottom 2%). Gemma shows no such position effect.
- **changelog_top:** syn_pd_astype and syn_pd_rename_columns use the old API 5/5 each, and all 10 pass the
  tests (hidden). Gemma's changelog weakness was at the bottom instead (14%).
- **syn_np_digitize:** 10 alternative_pass (neither API) in the bottom conditions and 1 new_api_fail,
  as for every other model.
- No-docs old-API use on real items comes from numpy_trapz 10/10, pandas_groupby_axis 10/10,
  pandas_applymap 9/10.

Full tables: error_analysis/error_analysis.md (built with results/item_checks.json and
results/item_checks_synthetic.json). prior.csv is the behavioral prior from the no-docs samples.
