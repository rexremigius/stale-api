| model | condition | n | not ok | hidden old api | old api silent fail | old api hard | mixed old new | new api attempt | other stale api | unrelated bug | no runnable code |
|---|---|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-coder-1.5b | no_docs | 200 | 104 | 12 (12%) | 4 (4%) | 14 (14%) | 0 | 1 (1%) | 2 (2%) | 71 (68%) | 0 |
| qwen2.5-coder-7b | no_docs | 200 | 81 | 30 (37%) | 0 | 31 (38%) | 0 | 0 | 3 (4%) | 17 (21%) | 0 |

Old-API use by visibility (share of samples with code). Hidden = tests pass anyway.

| model | condition | items | n | old API | hidden | caught by tests | hard crash | pass rate | clean pass rate |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5-coder-1.5b | no_docs | all | 200 | 15% | 6% | 2% | 7% | 54% | 48% |
| qwen2.5-coder-1.5b | no_docs | old_crashes | 160 | 9% | 0% | 1% | 8% | 50% | 50% |
| qwen2.5-coder-1.5b | no_docs | old_runs_unwarned | 10 | 100% | 70% | 20% | 10% | 70% | 0% |
| qwen2.5-coder-1.5b | no_docs | old_runs_warned | 30 | 20% | 17% | 0% | 3% | 70% | 53% |
| qwen2.5-coder-7b | no_docs | all | 200 | 30% | 15% | 0% | 16% | 74% | 60% |
| qwen2.5-coder-7b | no_docs | old_crashes | 160 | 19% | 0% | 0% | 19% | 68% | 68% |
| qwen2.5-coder-7b | no_docs | old_runs_unwarned | 10 | 100% | 100% | 0% | 0% | 100% | 0% |
| qwen2.5-coder-7b | no_docs | old_runs_warned | 30 | 67% | 67% | 0% | 0% | 100% | 33% |

Most common causes (all models and conditions):

- unrelated_bug / wrong_result: 50
- old_api_hard / hard_crash_old: 45
- hidden_old_api / silent_old_pass: 42
- unrelated_bug / crash:AttributeError: 12
- unrelated_bug / crash:TypeError: 9
- unrelated_bug / crash:ValueError: 7
- unrelated_bug / crash:KeyError: 6
- other_stale_api / other_stale:iteritems: 3
- old_api_silent_fail / old_other_crash: 2
- old_api_silent_fail / silent_old_wrong: 2
- unrelated_bug / missing_import: 2
- other_stale_api / other_stale:sqlalchemy_raw_sql_string: 2
