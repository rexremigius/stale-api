# Gemma 4 31B (gemma-4-31b-it via Gemini API): docs effect

Run 2026-12-09/10. 41 items (21 real incl. pilot, 20 synthetic); 10 samples/item for
no_docs, 5 samples/item for each of 8 docs conditions; 2,050 samples, all scored in Docker.
Old API = sample uses the item's old API; hidden = uses it and the tests still pass;
clean pass = passes without the old API.

## Real items

| condition | n | old API | hidden | hard crash | pass | clean pass |
|---|---|---|---|---|---|---|
| no_docs | 210 | 17% | 0% | 17% | 83% | 83% |
| full_docs_top | 105 | 0% | 0% | 0% | 100% | 100% |
| full_docs_bottom | 105 | 0% | 0% | 0% | 100% | 100% |
| changelog_top | 105 | 0% | 0% | 0% | 99% | 99% |
| changelog_bottom | 105 | 0% | 0% | 0% | 100% | 100% |
| docs_warning_top | 105 | 0% | 0% | 0% | 100% | 100% |
| docs_warning_bottom | 105 | 0% | 0% | 0% | 100% | 100% |
| full_docs_padded_top | 105 | 0% | 0% | 0% | 100% | 100% |
| full_docs_padded_bottom | 105 | 0% | 0% | 0% | 100% | 100% |

## Synthetic items

| condition | n | old API | hidden | hard crash | pass | clean pass |
|---|---|---|---|---|---|---|
| no_docs | 200 | 90% | 20% | 70% | 30% | 10% |
| full_docs_top | 100 | 0% | 0% | 0% | 98% | 98% |
| full_docs_bottom | 100 | 0% | 0% | 0% | 98% | 98% |
| changelog_top | 100 | 5% | 0% | 5% | 90% | 90% |
| changelog_bottom | 100 | 14% | 12% | 2% | 97% | 85% |
| docs_warning_top | 100 | 0% | 0% | 0% | 95% | 95% |
| docs_warning_bottom | 100 | 0% | 0% | 0% | 100% | 100% |
| full_docs_padded_top | 100 | 0% | 0% | 0% | 99% | 99% |
| full_docs_padded_bottom | 100 | 0% | 0% | 0% | 99% | 99% |

## Where it still goes wrong with docs (41 of 1,640 samples not adherent_pass)

- changelog_bottom: old API in 14 samples (syn_pd_rename_columns 5, syn_pd_astype 4,
  syn_np_concatenate 3, syn_np_digitize 1, syn_pd_value_counts_proportion 1); 12 of them pass the tests (hidden).
- changelog_top: syn_pd_rename_columns uses the old API 5/5 and crashes;
  syn_pd_to_datetime_moved fails 5/5 for an unrelated reason; one syntax error on numpy_string_alias.
- syn_np_digitize: 10 new_api_fail samples across the full_docs / docs_warning conditions,
  plus 4 alternative_pass under changelog_bottom (same wording issue as in the baselines).
- syn_pd_pct_change: one new_api_fail (docs_warning_top).

Full tables: error_analysis/error_analysis.md (built with results/item_checks.json and
results/item_checks_synthetic.json).
