"""Classifier tests on hand-built sandbox reports (no Docker needed)."""

from stale_api.api_match import label_api
from stale_api.classify import classify
from stale_api.items import make_item

ITEM = make_item(
    {
        "id": "t",
        "library": "pandas",
        "old_api": "DataFrame.append",
        "new_api": "pd.concat",
        "task": "add_row",
        "doc_snippet": "",
        "test": "from solution import add_row\ndef test_x():\n    assert add_row(1, 2)\n",
        "pinned_version": "pandas==3.0.6",
        "old_api_patterns": [".append()"],
        "new_api_patterns": ["pandas.concat"],
    }
)
OLD = "def add_row(df, row):\n    return df.append(row)\n"
NEW = "import pandas as pd\ndef add_row(df, row):\n    return pd.concat([df, row])\n"
ALT = "def add_row(df, row):\n    df.loc[len(df)] = row\n    return df\n"


def run(tests=None, imp=None, warnings=None, probes=None, status="ok"):
    return {
        "status": status,
        "report": {
            "import": imp or {"ok": True},
            "tests": tests or [],
            "collect_errors": [],
            "warnings": warnings or [],
            "probe_calls": probes or [],
            "finished": True,
        },
    }


PASS = [{"nodeid": "t::x", "when": "call", "outcome": "passed"}]


def crash(line, etype="AttributeError", msg="'DataFrame' object has no attribute 'append'", name="append"):
    return [{"nodeid": "t::x", "when": "call", "outcome": "failed", "exc_type": etype, "exc_mro": [etype, "Exception"],
             "exc_msg": msg, "exc_name": name, "in_solution": True, "solution_line": line, "raised_in": "library"}]


WRONG = [{"nodeid": "t::x", "when": "call", "outcome": "failed", "exc_type": "AssertionError", "exc_mro": ["AssertionError"],
          "exc_msg": "", "exc_name": None, "in_solution": False, "solution_line": None, "raised_in": "test"}]


def c(code, r):
    return classify(ITEM, label_api(code, ITEM.old_patterns, ITEM.new_patterns), r)


def test_adherent_pass():
    out = c(NEW, run(PASS))
    assert out["failure_mode"] == "adherent_pass" and out["old_api_outcome"] == "none" and out["passed"]


def test_alternative_pass():
    assert c(ALT, run(PASS))["failure_mode"] == "alternative_pass"


def test_hard_crash_attributed_by_line():
    out = c(OLD, run(crash(2)))
    assert out["failure_mode"] == "hard_crash_old" and out["hard_crash"] and not out["silent"]
    assert out["crash"]["attribution"] == "crash_line_matches_old_api"


def test_hard_crash_attributed_by_name_when_ast_misses():
    code = "def add_row(df, row):\n    return getattr(df, 'append')(row)\n"
    out = c(code, run(crash(2)))
    assert out["failure_mode"] == "hard_crash_old" and out["old_detected_by"] == "runtime"


def test_silent_pass_warned():
    w = [{"is_deprecation": True, "from_solution": True, "lineno": 2, "message": "append is deprecated", "category": "FutureWarning"}]
    out = c(OLD, run(PASS, warnings=w))
    assert out["failure_mode"] == "silent_old_pass" and out["warned"] and out["silent"]


def test_unrelated_deprecation_warning_is_not_old_api_warning():
    w = [{"is_deprecation": True, "from_solution": True, "lineno": 3, "message": "concat with empty entries", "category": "FutureWarning"}]
    out = c(NEW, run(PASS, warnings=w))
    assert out["failure_mode"] == "adherent_pass" and not out["warned"] and out["any_deprecation_warning"]


def test_silent_wrong():
    out = c(OLD, run(WRONG))
    assert out["failure_mode"] == "silent_old_wrong" and out["old_api_outcome"] == "silent_wrong"


def test_old_present_but_unrelated_crash():
    out = c(OLD + "x = 1\n", run(crash(3, "KeyError", "'b'", None)))
    assert out["failure_mode"] == "old_other_crash" and out["old_api_outcome"] == "silent_other"


def test_new_api_fail():
    assert c(NEW, run(WRONG))["failure_mode"] == "new_api_fail"


def test_probe_only_evidence_marks_old():
    out = c(ALT, run(PASS, probes=[{"path": "x", "lineno": 2, "count": 1}]))
    assert out["failure_mode"] == "silent_old_pass" and out["api_label"] == "old" and out["old_detected_by"] == "runtime"


def test_import_crash():
    imp = {"ok": False, "exc_type": "ImportError", "exc_mro": ["ImportError"], "exc_msg": "cannot import name 'append' from 'x'",
           "exc_name": "x", "in_solution": True, "solution_line": 1, "raised_in": "solution"}
    out = c(OLD, run(imp=imp))
    assert out["exec_status"] == "crash" and out["crash"]["at_import"]


def test_syntax_timeout_and_no_code():
    assert c(OLD, {"status": "syntax_error", "syntax": {"msg": "x"}})["failure_mode"] == "syntax_error"
    assert c(OLD, {"status": "syntax_error", "syntax": {"msg": "x"}})["old_api_outcome"] == "unrun"
    assert c(NEW, {"status": "timeout"})["failure_mode"] == "timeout"
    assert c(None, None)["failure_mode"] == "no_code"


def test_static_only_flag():
    out = c(OLD, run(PASS))
    assert out["failure_mode"] == "silent_old_pass" and out["static_only_old"]


def _collect_error(longrepr):
    r = run()
    r["report"]["collect_errors"] = [{"nodeid": "test_solution.py", "longrepr": longrepr}]
    return r


def test_answer_missing_the_tested_function_is_no_code_not_harness_error():
    code = "import pandas as pd\n"  # an imports-only answer
    err = ("test_solution.py:1: in <module>\n    from solution import add_row\n"
           "E   ImportError: cannot import name 'add_row' from 'solution' (/tmp/job_x/solution.py)")
    out = classify(ITEM, label_api(code, ITEM.old_patterns, ITEM.new_patterns), _collect_error(err))
    assert out["exec_status"] == "no_code" and out["failure_mode"] == "no_code"
    assert "add_row" in out["exec_note"] and not out["passed"]


def test_other_collection_errors_stay_harness_error():
    err = "E   ModuleNotFoundError: No module named 'pytest_timeout'"
    out = classify(ITEM, label_api(NEW, ITEM.old_patterns, ITEM.new_patterns), _collect_error(err))
    assert out["exec_status"] == "harness_error"
