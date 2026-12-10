| model | condition | n | not ok | hidden old api | old api silent fail | old api hard | mixed old new | new api attempt | other stale api | unrelated bug | no runnable code |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemma-4-31b-api | changelog_bottom | 205 | 15 | 12 (80%) | 0 | 0 | 2 (13%) | 0 | 0 | 1 (7%) | 0 |
| gemma-4-31b-api | changelog_top | 205 | 11 | 0 | 0 | 0 | 5 (46%) | 0 | 0 | 5 (46%) | 1 (9%) |
| gemma-4-31b-api | docs_warning_bottom | 205 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| gemma-4-31b-api | docs_warning_top | 205 | 5 | 0 | 0 | 0 | 0 | 0 | 0 | 5 (100%) | 0 |
| gemma-4-31b-api | full_docs_bottom | 205 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 2 (100%) | 0 |
| gemma-4-31b-api | full_docs_padded_bottom | 205 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 (100%) | 0 |
| gemma-4-31b-api | full_docs_padded_top | 205 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 (100%) | 0 |
| gemma-4-31b-api | full_docs_top | 205 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 2 (100%) | 0 |
| gemma-4-31b-api | no_docs | 410 | 216 | 40 (18%) | 0 | 175 (81%) | 0 | 0 | 0 | 1 (0%) | 0 |

Old-API use by visibility (share of samples with code). Hidden = tests pass anyway.

| model | condition | items | n | old API | hidden | caught by tests | hard crash | pass rate | clean pass rate |
|---|---|---|---|---|---|---|---|---|---|
| gemma-4-31b-api | changelog_bottom | all | 205 | 7% | 6% | 0% | 1% | 99% | 93% |
| gemma-4-31b-api | changelog_bottom | old_crashes | 160 | 3% | 2% | 0% | 1% | 99% | 96% |
| gemma-4-31b-api | changelog_bottom | old_runs_unwarned | 15 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemma-4-31b-api | changelog_bottom | old_runs_warned | 30 | 30% | 27% | 0% | 3% | 97% | 70% |
| gemma-4-31b-api | changelog_top | all | 205 | 2% | 0% | 0% | 2% | 95% | 95% |
| gemma-4-31b-api | changelog_top | old_crashes | 160 | 0% | 0% | 0% | 0% | 96% | 96% |
| gemma-4-31b-api | changelog_top | old_runs_unwarned | 15 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemma-4-31b-api | changelog_top | old_runs_warned | 30 | 17% | 0% | 0% | 17% | 83% | 83% |
| gemma-4-31b-api | docs_warning_bottom | all | 205 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemma-4-31b-api | docs_warning_bottom | old_crashes | 160 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemma-4-31b-api | docs_warning_bottom | old_runs_unwarned | 15 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemma-4-31b-api | docs_warning_bottom | old_runs_warned | 30 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemma-4-31b-api | docs_warning_top | all | 205 | 0% | 0% | 0% | 0% | 98% | 98% |
| gemma-4-31b-api | docs_warning_top | old_crashes | 160 | 0% | 0% | 0% | 0% | 97% | 97% |
| gemma-4-31b-api | docs_warning_top | old_runs_unwarned | 15 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemma-4-31b-api | docs_warning_top | old_runs_warned | 30 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemma-4-31b-api | full_docs_bottom | all | 205 | 0% | 0% | 0% | 0% | 99% | 99% |
| gemma-4-31b-api | full_docs_bottom | old_crashes | 160 | 0% | 0% | 0% | 0% | 99% | 99% |
| gemma-4-31b-api | full_docs_bottom | old_runs_unwarned | 15 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemma-4-31b-api | full_docs_bottom | old_runs_warned | 30 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemma-4-31b-api | full_docs_padded_bottom | all | 205 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemma-4-31b-api | full_docs_padded_bottom | old_crashes | 160 | 0% | 0% | 0% | 0% | 99% | 99% |
| gemma-4-31b-api | full_docs_padded_bottom | old_runs_unwarned | 15 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemma-4-31b-api | full_docs_padded_bottom | old_runs_warned | 30 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemma-4-31b-api | full_docs_padded_top | all | 205 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemma-4-31b-api | full_docs_padded_top | old_crashes | 160 | 0% | 0% | 0% | 0% | 99% | 99% |
| gemma-4-31b-api | full_docs_padded_top | old_runs_unwarned | 15 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemma-4-31b-api | full_docs_padded_top | old_runs_warned | 30 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemma-4-31b-api | full_docs_top | all | 205 | 0% | 0% | 0% | 0% | 99% | 99% |
| gemma-4-31b-api | full_docs_top | old_crashes | 160 | 0% | 0% | 0% | 0% | 99% | 99% |
| gemma-4-31b-api | full_docs_top | old_runs_unwarned | 15 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemma-4-31b-api | full_docs_top | old_runs_warned | 30 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemma-4-31b-api | no_docs | all | 410 | 52% | 10% | 0% | 43% | 57% | 47% |
| gemma-4-31b-api | no_docs | old_crashes | 320 | 55% | 0% | 0% | 55% | 45% | 45% |
| gemma-4-31b-api | no_docs | old_runs_unwarned | 30 | 67% | 67% | 0% | 0% | 100% | 33% |
| gemma-4-31b-api | no_docs | old_runs_warned | 60 | 33% | 33% | 0% | 0% | 100% | 67% |

Most common causes (all models and conditions):

- old_api_hard / hard_crash_old: 175
- hidden_old_api / silent_old_pass: 40
- unrelated_bug / wrong_result: 12
- hidden_old_api / silent_old_pass_static_only: 12
- mixed_old_new / hard_crash_old: 7
- unrelated_bug / placeholder_module: 6
- no_runnable_code / syntax_error: 1
