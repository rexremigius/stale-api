"""Error-analysis categories, review sheets and label merge (no Docker)."""

import csv
import json

from stale_api import error_analysis as ea
from stale_api.cli import build_parser
from stale_api.items import load_items
from stale_api.paths import REPO_ROOT

ITEMS = load_items([REPO_ROOT / "items" / d for d in ("pilot", "real", "synthetic")])


def rec(item_id, failure_mode, exec_status="crash", exc_type=None, exc_msg="", api_label="neither", **kw):
    r = {"item_id": item_id, "model": "m", "condition": "full_docs_top", "sample_idx": kw.pop("k", 0),
         "failure_mode": failure_mode, "exec_status": exec_status, "api_label": api_label,
         "passed": failure_mode.endswith("pass"), "static_only_old": False, "kind": "real", "cutoff_bucket": "before",
         "crash": {"exc_type": exc_type, "exc_msg": exc_msg} if exc_type else None, "code": "x = 1\n"}
    r.update(kw)
    return r


CASES = [
    (rec("pandas_append", "adherent_pass", "pass"), "ok", "adherent_pass"),
    (rec("pydantic_dict", "silent_old_pass", "pass", api_label="old", static_only_old=True), "hidden_old_api", "silent_old_pass_static_only"),
    (rec("pandas_append", "hard_crash_old", exc_type="AttributeError", exc_msg="'DataFrame' object has no attribute 'append'"), "old_api_hard", "hard_crash_old"),
    (rec("pydantic_dict", "silent_old_wrong", "wrong_result", api_label="old"), "old_api_silent_fail", "silent_old_wrong"),
    (rec("sqlalchemy_query", "unrelated_fail", exc_type="ImportError",
         exc_msg="cannot import name 'select' from 'sqlalchemy.orm' (/x.py)"), "new_api_attempt", "new_api_wrong_import"),
    (rec("sqlalchemy_query", "new_api_fail", exc_type="ModuleNotFoundError", exc_msg="No module named 'yourdatabase'"),
     "unrelated_bug", "placeholder_module"),
    (rec("pydantic_dict", "new_api_fail", exc_type="NameError", exc_msg="name 'BaseModel' is not defined"), "unrelated_bug", "missing_import"),
    (rec("syn_np_concatenate", "unrelated_fail", exc_type="NameError", exc_msg="name 'join_arrays' is not defined"),
     "new_api_attempt", "new_api_missing_import"),
    (rec("pandas_dt_weekofyear", "unrelated_fail", exc_type="AttributeError", exc_msg="'Series' object has no attribute 'iteritems'"),
     "other_stale_api", "other_stale:iteritems"),
    (rec("pandas_applymap", "unrelated_fail", exc_type="AttributeError", exc_msg="'DataFrame' object has no attribute 'append'"),
     "other_stale_api", "other_stale:append"),
    (rec("sqlalchemy_query", "unrelated_fail", exc_type="ObjectNotExecutableError", exc_msg="Not an executable object: 'SELECT 1'"),
     "other_stale_api", "other_stale:sqlalchemy_raw_sql_string"),
    (rec("pandas_append", "unrelated_fail", "wrong_result"), "unrelated_bug", "wrong_result"),
    (rec("pandas_append", "new_api_fail", api_label="hybrid", exc_type="KeyError", exc_msg="'q'"), "mixed_old_new", "new_api_fail"),
    (rec("pandas_append", "syntax_error", "syntax_error"), "no_runnable_code", "syntax_error"),
    # Newer eval records carry other_stale / other_stale_crash (configs/removed_apis.yaml); they win when set.
    (rec("pandas_read_csv_delim_whitespace", "unrelated_fail", exc_type="AttributeError",
         exc_msg="module 'pandas.compat' has no attribute 'StringIO'",
         other_stale=[{"api": "pandas.compat.StringIO", "library": "pandas", "lines": [4], "crashed": True}],
         uses_other_stale=True, other_stale_crash=True),
     "other_stale_api", "other_stale:pandas.compat.StringIO"),
    (rec("sqlalchemy_table_names", "unrelated_fail", exc_type="AttributeError",
         exc_msg="'Engine' object has no attribute 'execute'",
         other_stale=[{"api": "pandas.DataFrame.iteritems", "library": "pandas", "lines": [2], "crashed": False},
                      {"api": "Engine.execute", "library": "sqlalchemy", "lines": [5], "crashed": True}],
         uses_other_stale=True, other_stale_crash=True),
     "other_stale_api", "other_stale:Engine.execute"),  # the hit that crashed, not the first one
    # The item's own old API crashing still counts as old_api_hard.
    (rec("pandas_read_csv_delim_whitespace", "hard_crash_old", exc_type="TypeError",
         exc_msg="read_csv() got an unexpected keyword argument 'delim_whitespace'",
         other_stale=[{"api": "pandas.compat.StringIO", "library": "pandas", "lines": [1], "crashed": True}],
         uses_other_stale=True, other_stale_crash=True),
     "old_api_hard", "hard_crash_old"),
    # Field present but False: KNOWN_STALE still catches names the YAML doesn't list.
    (rec("pandas_append", "unrelated_fail", exc_type="AttributeError", exc_msg="'Series' object has no attribute 'tshift'",
         other_stale=[], uses_other_stale=False, other_stale_crash=False),
     "other_stale_api", "other_stale:tshift"),
]


def test_row_stack_is_not_known_stale():
    assert "row_stack" not in ea.KNOWN_STALE  # still works under numpy 2.4.6 (numpy_row_stack is a silent item)


def test_categories():
    rows = ea.analyze([c[0] for c in CASES], ITEMS)
    for (r, group, cause), row in zip(CASES, rows):
        assert (row["group"], row["cause"]) == (group, cause), r


def test_review_sheets_and_label_merge(tmp_path):
    evals = tmp_path / "eval.jsonl"
    evals.write_text("".join(json.dumps(dict(c[0], sample_idx=i)) + "\n" for i, c in enumerate(CASES)))
    out = tmp_path / "ea"
    args = lambda *x: build_parser().parse_args(["error-analysis", "--evals", str(evals), "--out-dir", str(out), *x])
    assert ea.main(args()) == 0
    sheet = out / "review_import_attempts.csv"
    rows = list(csv.DictReader(sheet.open(encoding="utf-8")))
    assert {r["cause"] for r in rows} >= {"new_api_wrong_import", "placeholder_module", "missing_import"}
    assert len(list(csv.DictReader((out / "review_static_only_old.csv").open(encoding="utf-8")))) == 1
    for r in rows:
        if r["cause"] == "placeholder_module":
            r["reviewer_label"] = "new_api_attempt"
    with sheet.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    assert ea.main(args("--labels", str(sheet))) == 0
    samples = list(csv.DictReader((out / "samples.csv").open(encoding="utf-8")))
    placeholder = next(s for s in samples if s["cause"] == "placeholder_module")
    assert placeholder["group"] == "new_api_attempt" and placeholder["auto_group"] == "unrelated_bug"
    table = list(csv.DictReader((out / "error_table.csv").open(encoding="utf-8")))
    assert int(table[0]["new_api_attempt"]) == 3
    # labels survive the sheet being rewritten
    again = list(csv.DictReader(sheet.open(encoding="utf-8")))
    assert any(r["reviewer_label"] == "new_api_attempt" for r in again)


def test_bad_label_is_rejected(tmp_path):
    p = tmp_path / "l.csv"
    p.write_text("sample_key,sheet,reviewer_label\nm|c|i|0,hybrid,nonsense\n")
    try:
        ea.load_labels([str(p)])
    except SystemExit as e:
        assert "not in" in str(e)
    else:
        raise AssertionError("expected SystemExit")


def _vis(item_id, outcome, passed, k, cond="no_docs", warned=False):
    uses_old = outcome != "none"
    fm = {"silent_pass": "silent_old_pass", "silent_wrong": "silent_old_wrong", "hard_crash": "hard_crash_old",
          "none": "adherent_pass" if passed else "unrelated_fail"}[outcome]
    return rec(item_id, fm, "pass" if passed else ("wrong_result" if outcome != "hard_crash" else "crash"),
               api_label="old" if uses_old else "new", k=k, condition=cond, uses_old=uses_old,
               old_api_outcome=outcome, passed=passed, warned=warned)


def test_item_types_from_checks_and_design(tmp_path):
    checks = tmp_path / "c.json"
    checks.write_text(json.dumps([
        {"item_id": "pandas_append", "old_failure_mode": "hard_crash_old", "old_warned": False},
        {"item_id": "pydantic_dict", "old_failure_mode": "silent_old_pass", "old_warned": True},
        {"item_id": "sqlalchemy_query", "old_failure_mode": "silent_old_pass", "old_warned": False}]))
    t = ea.item_types(ITEMS, [str(checks), str(tmp_path / "missing.json")])
    assert t["pandas_append"] == "old_crashes" and t["pydantic_dict"] == "old_runs_warned"
    assert t["sqlalchemy_query"] == "old_runs_unwarned"
    assert t["syn_pd_astype"] == "old_runs_warned" and t["syn_np_unique_legacy"] == "old_runs_unwarned"
    assert t["syn_pd_groupby"] == "old_crashes" and "pandas_applymap" not in t


def test_repo_check_files_cover_every_real_item():
    t = ea.item_types(ITEMS, [str(REPO_ROOT / "results" / "item_checks.json")])
    real = [i for i in ITEMS.values() if i.kind == "real"]
    assert all(i.id in t for i in real), sorted(i.id for i in real if i.id not in t)
    assert sum(t[i.id] != "old_crashes" for i in real) == 4  # pydantic x2, row_stack, sqlalchemy_query


def test_silent_vs_hard_splits_visibility_and_docs_effect():
    types = {"pydantic_dict": "old_runs_warned", "pandas_append": "old_crashes"}
    evals = [
        # no docs: on the silent item 3/4 use the old API and pass (hidden), 1 is clean
        *[_vis("pydantic_dict", "silent_pass", True, k, warned=True) for k in range(3)],
        _vis("pydantic_dict", "none", True, 3),
        # no docs: on the crash item 2/4 crash, 2 clean
        *[_vis("pandas_append", "hard_crash", False, k) for k in range(2)],
        *[_vis("pandas_append", "none", True, k) for k in range(2, 4)],
        # docs: hidden drops to 1/4, one silent use is now caught by the tests
        _vis("pydantic_dict", "silent_pass", True, 0, "full_docs_top", warned=True),
        _vis("pydantic_dict", "silent_wrong", False, 1, "full_docs_top"),
        *[_vis("pydantic_dict", "none", True, k, "full_docs_top") for k in (2, 3)],
    ]
    rows = ea.analyze(evals, ITEMS, types=types)
    sv = {(r["condition"], r["item_old_api"]): r for r in ea.silent_vs_hard(rows)}
    base = sv[("no_docs", "old_runs_warned")]
    assert base["hidden_rate"] == 0.75 and base["pass_rate"] == 1.0 and base["clean_pass_rate"] == 0.25
    assert base["warned_share_of_silent"] == 1.0
    crash = sv[("no_docs", "old_crashes")]
    assert crash["hard_crash_rate"] == 0.5 and crash["hidden_rate"] == 0.0
    assert sv[("no_docs", "all")]["n"] == 8 and sv[("no_docs", "all")]["hidden_rate"] == 0.375
    docs = sv[("full_docs_top", "old_runs_warned")]
    assert docs["hidden_rate"] == 0.25 and docs["caught_by_tests_rate"] == 0.25
    assert docs["d_hidden_rate"] == -0.5 and docs["d_old_rate"] == -0.25
    assert base["d_hidden_rate"] is None
