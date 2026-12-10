| model | condition | n | not ok | hidden old api | old api silent fail | old api hard | mixed old new | new api attempt | other stale api | unrelated bug | no runnable code |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-coder-1.5b | no_docs | 410 | 274 | 34 (12%) | 11 (4%) | 105 (38%) | 0 | 1 (0%) | 5 (2%) | 118 (43%) | 0 |
| qwen2.5-coder-32b-api | no_docs | 410 | 250 | 62 (25%) | 1 (0%) | 183 (73%) | 0 | 0 | 1 (0%) | 3 (1%) | 0 |
| qwen2.5-coder-7b | no_docs | 410 | 274 | 73 (27%) | 2 (1%) | 151 (55%) | 0 | 0 | 8 (3%) | 40 (15%) | 0 |

Old-API use by visibility (share of samples with code). Hidden = tests pass anyway.

| model | condition | items | n | old API | hidden | caught by tests | hard crash | pass rate | clean pass rate |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-coder-1.5b | no_docs | all | 410 | 37% | 8% | 3% | 26% | 41% | 33% |
| qwen2.5-coder-1.5b | no_docs | old_crashes | 320 | 32% | 0% | 0% | 32% | 33% | 33% |
| qwen2.5-coder-1.5b | no_docs | old_runs_unwarned | 30 | 77% | 43% | 30% | 3% | 60% | 17% |
| qwen2.5-coder-1.5b | no_docs | old_runs_warned | 60 | 40% | 35% | 3% | 2% | 77% | 42% |
| qwen2.5-coder-32b-api | no_docs | all | 410 | 60% | 15% | 0% | 45% | 54% | 39% |
| qwen2.5-coder-32b-api | no_docs | old_crashes | 320 | 57% | 0% | 0% | 57% | 42% | 42% |
| qwen2.5-coder-32b-api | no_docs | old_runs_unwarned | 30 | 73% | 70% | 3% | 0% | 97% | 27% |
| qwen2.5-coder-32b-api | no_docs | old_runs_warned | 60 | 68% | 68% | 0% | 0% | 100% | 32% |
| qwen2.5-coder-7b | no_docs | all | 410 | 55% | 18% | 0% | 37% | 51% | 33% |
| qwen2.5-coder-7b | no_docs | old_crashes | 320 | 47% | 0% | 0% | 47% | 39% | 39% |
| qwen2.5-coder-7b | no_docs | old_runs_unwarned | 30 | 100% | 93% | 7% | 0% | 93% | 0% |
| qwen2.5-coder-7b | no_docs | old_runs_warned | 60 | 75% | 75% | 0% | 0% | 95% | 20% |

Most common causes (all models and conditions):

- old_api_hard / hard_crash_old: 439
- hidden_old_api / silent_old_pass: 169
- unrelated_bug / wrong_result: 108
- unrelated_bug / crash:TypeError: 21
- old_api_silent_fail / silent_old_wrong: 11
- unrelated_bug / crash:AttributeError: 10
- other_stale_api / other_stale:pandas.compat.StringIO: 9
- unrelated_bug / crash:ValueError: 8
- unrelated_bug / crash:KeyError: 5
- unrelated_bug / missing_import: 3
- old_api_silent_fail / old_other_crash: 3
- other_stale_api / other_stale:execute(raw SQL string): 2
