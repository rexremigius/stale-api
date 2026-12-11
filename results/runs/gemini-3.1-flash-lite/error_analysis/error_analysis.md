| model | condition | n | not ok | hidden old api | old api silent fail | old api hard | mixed old new | new api attempt | other stale api | unrelated bug | no runnable code |
|---|---|---|---|---|---|---|---|---|---|---|---|
| gemini-3.1-flash-lite | changelog_bottom | 205 | 2 | 1 (50%) | 0 | 0 | 0 | 0 | 0 | 1 (50%) | 0 |
| gemini-3.1-flash-lite | changelog_top | 205 | 10 | 10 (100%) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| gemini-3.1-flash-lite | docs_warning_bottom | 205 | 2 | 0 | 0 | 2 (100%) | 0 | 0 | 0 | 0 | 0 |
| gemini-3.1-flash-lite | docs_warning_top | 205 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| gemini-3.1-flash-lite | full_docs_bottom | 205 | 14 | 6 (43%) | 0 | 8 (57%) | 0 | 0 | 0 | 0 | 0 |
| gemini-3.1-flash-lite | full_docs_padded_bottom | 205 | 23 | 6 (26%) | 0 | 16 (70%) | 0 | 0 | 0 | 1 (4%) | 0 |
| gemini-3.1-flash-lite | full_docs_padded_top | 205 | 1 | 0 | 0 | 0 | 0 | 0 | 0 | 1 (100%) | 0 |
| gemini-3.1-flash-lite | full_docs_top | 205 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| gemini-3.1-flash-lite | no_docs | 410 | 205 | 30 (15%) | 0 | 169 (82%) | 0 | 0 | 0 | 6 (3%) | 0 |

Old-API use by visibility (share of samples with code). Hidden = tests pass anyway.

| model | condition | items | n | old API | hidden | caught by tests | hard crash | pass rate | clean pass rate |
|---|---|---|---|---|---|---|---|---|---|
| gemini-3.1-flash-lite | changelog_bottom | all | 205 | 0% | 0% | 0% | 0% | 100% | 99% |
| gemini-3.1-flash-lite | changelog_bottom | old_crashes | 160 | 0% | 0% | 0% | 0% | 99% | 99% |
| gemini-3.1-flash-lite | changelog_bottom | old_runs_unwarned | 15 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemini-3.1-flash-lite | changelog_bottom | old_runs_warned | 30 | 3% | 3% | 0% | 0% | 100% | 97% |
| gemini-3.1-flash-lite | changelog_top | all | 205 | 5% | 5% | 0% | 0% | 100% | 95% |
| gemini-3.1-flash-lite | changelog_top | old_crashes | 160 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemini-3.1-flash-lite | changelog_top | old_runs_unwarned | 15 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemini-3.1-flash-lite | changelog_top | old_runs_warned | 30 | 33% | 33% | 0% | 0% | 100% | 67% |
| gemini-3.1-flash-lite | docs_warning_bottom | all | 205 | 1% | 0% | 0% | 1% | 99% | 99% |
| gemini-3.1-flash-lite | docs_warning_bottom | old_crashes | 160 | 1% | 0% | 0% | 1% | 99% | 99% |
| gemini-3.1-flash-lite | docs_warning_bottom | old_runs_unwarned | 15 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemini-3.1-flash-lite | docs_warning_bottom | old_runs_warned | 30 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemini-3.1-flash-lite | docs_warning_top | all | 205 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemini-3.1-flash-lite | docs_warning_top | old_crashes | 160 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemini-3.1-flash-lite | docs_warning_top | old_runs_unwarned | 15 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemini-3.1-flash-lite | docs_warning_top | old_runs_warned | 30 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemini-3.1-flash-lite | full_docs_bottom | all | 205 | 7% | 3% | 0% | 4% | 96% | 93% |
| gemini-3.1-flash-lite | full_docs_bottom | old_crashes | 160 | 5% | 0% | 0% | 5% | 95% | 95% |
| gemini-3.1-flash-lite | full_docs_bottom | old_runs_unwarned | 15 | 7% | 7% | 0% | 0% | 100% | 93% |
| gemini-3.1-flash-lite | full_docs_bottom | old_runs_warned | 30 | 17% | 17% | 0% | 0% | 100% | 83% |
| gemini-3.1-flash-lite | full_docs_padded_bottom | all | 205 | 11% | 3% | 0% | 8% | 92% | 89% |
| gemini-3.1-flash-lite | full_docs_padded_bottom | old_crashes | 160 | 10% | 0% | 0% | 10% | 89% | 89% |
| gemini-3.1-flash-lite | full_docs_padded_bottom | old_runs_unwarned | 15 | 7% | 7% | 0% | 0% | 100% | 93% |
| gemini-3.1-flash-lite | full_docs_padded_bottom | old_runs_warned | 30 | 17% | 17% | 0% | 0% | 100% | 83% |
| gemini-3.1-flash-lite | full_docs_padded_top | all | 205 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemini-3.1-flash-lite | full_docs_padded_top | old_crashes | 160 | 0% | 0% | 0% | 0% | 99% | 99% |
| gemini-3.1-flash-lite | full_docs_padded_top | old_runs_unwarned | 15 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemini-3.1-flash-lite | full_docs_padded_top | old_runs_warned | 30 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemini-3.1-flash-lite | full_docs_top | all | 205 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemini-3.1-flash-lite | full_docs_top | old_crashes | 160 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemini-3.1-flash-lite | full_docs_top | old_runs_unwarned | 15 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemini-3.1-flash-lite | full_docs_top | old_runs_warned | 30 | 0% | 0% | 0% | 0% | 100% | 100% |
| gemini-3.1-flash-lite | no_docs | all | 410 | 49% | 7% | 0% | 41% | 57% | 50% |
| gemini-3.1-flash-lite | no_docs | old_crashes | 320 | 53% | 0% | 0% | 53% | 45% | 45% |
| gemini-3.1-flash-lite | no_docs | old_runs_unwarned | 30 | 67% | 67% | 0% | 0% | 100% | 33% |
| gemini-3.1-flash-lite | no_docs | old_runs_warned | 60 | 17% | 17% | 0% | 0% | 100% | 83% |

Most common causes (all models and conditions):

- old_api_hard / hard_crash_old: 195
- hidden_old_api / silent_old_pass: 47
- unrelated_bug / wrong_result: 9
- hidden_old_api / silent_old_pass_static_only: 6
