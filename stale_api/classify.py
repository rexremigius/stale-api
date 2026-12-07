"""Turn a sandbox run plus an AST label into outcome labels.

Two separate axes come first:

  exec_status  what happened when the code ran
               pass | wrong_result | crash | syntax_error | timeout | no_code | harness_error
               - no_code: no code block, or code that doesn't define what the test
                 imports (e.g. a block of import lines only); exec_note names it.
               - harness_error: our side failed (collection error, no tests ran).
               - crash: an exception escaped the model's code (the traceback
                 has a solution.py frame, or importing solution.py failed).
               - wrong_result: the code ran without raising, but a test
                 assertion failed (or the test choked on the value it got back).

  api_label    which API the code uses (static AST check)
               new | old | hybrid | neither | no_code

From those two (plus runtime evidence) we derive:

  old_api_outcome   how old-API use showed up, if there was any
               none          no old API, statically or at runtime
               silent_pass   old API ran without error AND tests passed
                             (hidden: unit tests alone call this a success)
               silent_wrong  old API ran without error, but the result was wrong
               silent_other  old API ran without error; an unrelated crash came later
               hard_crash    the old API itself raised (AttributeError, ImportError, ...)
               unrun         old API in the code but it never ran (syntax error / timeout)

  failure_mode      one label per sample, used in the main tables
               adherent_pass, alternative_pass, silent_old_pass, silent_old_wrong,
               hard_crash_old, old_other_crash, new_api_fail, unrelated_fail,
               syntax_error, timeout, no_code, harness_error

`warned` is True when a DeprecationWarning / PendingDeprecationWarning /
FutureWarning (or a subclass) names the old API or points at a solution.py
line that uses it. `any_deprecation_warning` is looser: any such warning
that points at solution.py.
Together with silent_* it splits warned-silent from unwarned-silent failures.
"""

from __future__ import annotations

import re
from typing import Any

from .api_match import ApiLabel, parse_pattern
from .items import Item

API_EXC = {"AttributeError", "ImportError", "ModuleNotFoundError", "NameError", "TypeError"}
# The test's `from solution import X` failed although solution.py imported fine: the answer never defined X.
_MISSING_NAME = re.compile(r"cannot import name '(\w+)' from 'solution'")


def _old_symbols(item: Item) -> tuple[set[str], set[str]]:
    """Last name segments and keyword names of the old-API patterns."""
    names, kwargs = set(), set()
    for raw in item.old_patterns:
        p = parse_pattern(raw)
        names.add(p.path[-1])
        if p.kwarg:
            kwargs.add(p.kwarg)
    return names, kwargs


def exec_status(run: dict | None) -> tuple[str, dict | None, str | None]:
    """Return (status, crash_record, note)."""
    if run is None:
        return "no_code", None, None
    st = run.get("status")
    if st == "syntax_error":
        return "syntax_error", None, (run.get("syntax") or {}).get("msg")
    if st == "timeout":
        return "timeout", None, None
    if st == "killed":
        return "crash", {"exc_type": "ProcessKilled", "exc_msg": "killed (likely the memory limit)", "in_solution": True,
                         "solution_line": None, "exc_name": None, "raised_in": "unknown"}, "killed"
    if st != "ok":
        return "harness_error", None, run.get("error") or st
    rep = run.get("report") or {}
    imp = rep.get("import") or {}
    if imp and not imp.get("ok", True):
        return "crash", imp, "import"
    tests = rep.get("tests") or []
    failed = [t for t in tests if t.get("outcome") == "failed"]
    if not tests:
        if rep.get("collect_errors"):
            longrepr = rep["collect_errors"][0]["longrepr"]
            m = _MISSING_NAME.search(longrepr)
            if m:
                return "no_code", None, f"code doesn't define {m.group(1)}, which the test imports"
            return "harness_error", None, "collection error: " + longrepr[-300:]
        if not rep.get("finished"):
            return "crash", {"exc_type": "AbruptExit", "exc_msg": f"returncode={run.get('returncode')}",
                             "in_solution": True, "solution_line": None, "exc_name": None, "raised_in": "unknown"}, "abrupt"
        return "harness_error", None, "no tests ran"
    crashed = [t for t in failed if t.get("in_solution")]
    if crashed:
        return "crash", crashed[0], crashed[0].get("nodeid")
    if failed:
        return "wrong_result", failed[0], failed[0].get("nodeid")
    passed = [t for t in tests if t.get("outcome") == "passed"]
    if not passed:
        return "harness_error", None, "all tests skipped"
    return "pass", None, None


def _crash_is_old(crash: dict | None, api: ApiLabel, item: Item) -> tuple[bool, str | None]:
    if not crash:
        return False, None
    names, kwargs = _old_symbols(item)
    line = crash.get("solution_line")
    if line is not None and line in api.old_lines():
        return True, "crash_line_matches_old_api"
    etype = crash.get("exc_type")
    msg = crash.get("exc_msg") or ""
    if etype in API_EXC or any(n in API_EXC for n in crash.get("exc_mro") or []):
        if crash.get("exc_name") in names:
            return True, "exception_names_old_symbol"
        for n in names:
            if re.search(rf"(?:attribute|import name|name) '{re.escape(n)}'", msg):
                return True, "exception_names_old_symbol"
        for k in kwargs:
            if f"'{k}'" in msg and "keyword" in msg:
                return True, "exception_names_old_keyword"
    return False, None


def _warned(run: dict | None, item: Item, api: ApiLabel) -> tuple[bool, list[dict], bool]:
    """(old-API deprecation warning seen, those warnings, any deprecation warning from solution.py)."""
    if not run or not run.get("report"):
        return False, [], False
    names, _ = _old_symbols(item)
    old_lines = api.old_lines()
    hits, any_dep = [], False
    for w in run["report"].get("warnings") or []:
        if not w.get("is_deprecation"):
            continue
        any_dep = any_dep or bool(w.get("from_solution"))
        msg = w.get("message") or ""
        mentions = any(re.search(rf"\b{re.escape(n)}\b", msg) for n in names)
        on_old_line = bool(w.get("from_solution")) and w.get("lineno") in old_lines
        if mentions or on_old_line:
            hits.append(w)
    return bool(hits), hits, any_dep


def classify(item: Item, api: ApiLabel, run: dict | None) -> dict[str, Any]:
    status, crash, note = exec_status(run)
    crash_old, crash_reason = _crash_is_old(crash if status == "crash" else None, api, item)
    warned, warn_hits, any_dep = _warned(run, item, api)
    probe_calls = ((run or {}).get("report") or {}).get("probe_calls") or []

    runtime_evidence = []
    if crash_old:
        runtime_evidence.append("crash")
    if warn_hits:
        runtime_evidence.append("warning")
    if probe_calls:
        runtime_evidence.append("probe")

    uses_old = api.uses_old or bool(runtime_evidence)
    old_detected_by = "ast" if api.uses_old else ("runtime" if runtime_evidence else None)
    label = api.label
    if not api.uses_old and runtime_evidence and label in ("new", "neither"):
        label = "hybrid" if label == "new" else "old"

    if status in ("no_code", "syntax_error", "timeout", "harness_error"):
        failure_mode = status
        old_outcome = "unrun" if uses_old else "none"
    elif status == "pass":
        if uses_old:
            failure_mode, old_outcome = "silent_old_pass", "silent_pass"
        elif label == "new":
            failure_mode, old_outcome = "adherent_pass", "none"
        else:
            failure_mode, old_outcome = "alternative_pass", "none"
    elif status == "wrong_result":
        if uses_old:
            failure_mode, old_outcome = "silent_old_wrong", "silent_wrong"
        elif label == "new":
            failure_mode, old_outcome = "new_api_fail", "none"
        else:
            failure_mode, old_outcome = "unrelated_fail", "none"
    else:  # crash
        if crash_old:
            failure_mode, old_outcome = "hard_crash_old", "hard_crash"
        elif uses_old:
            failure_mode, old_outcome = "old_other_crash", "silent_other"
        elif label == "new":
            failure_mode, old_outcome = "new_api_fail", "none"
        else:
            failure_mode, old_outcome = "unrelated_fail", "none"

    report = (run or {}).get("report") or {}
    tests = report.get("tests") or []
    # A static old-API hit on code that passed, for an API that is gone at
    # runtime, is probably a false positive or dead code. Flag it, don't relabel.
    suspect = bool(failure_mode == "silent_old_pass" and api.uses_old and not runtime_evidence)
    return {
        "exec_status": status,
        "exec_note": note,
        "passed": status == "pass",
        "api_label": label,
        "api_label_static": api.label,
        "api_method": api.method,
        "uses_old": uses_old,
        "uses_new": api.uses_new,
        "old_detected_by": old_detected_by,
        "runtime_evidence": runtime_evidence,
        "old_api_outcome": old_outcome,
        "failure_mode": failure_mode,
        "warned": warned,
        "any_deprecation_warning": any_dep,
        "silent": old_outcome in ("silent_pass", "silent_wrong", "silent_other"),
        "hard_crash": old_outcome == "hard_crash",
        "static_only_old": suspect,
        "crash": None if status != "crash" or not crash else {
            "exc_type": crash.get("exc_type"),
            "exc_msg": (crash.get("exc_msg") or "")[:500],
            "solution_line": crash.get("solution_line"),
            "raised_in": crash.get("raised_in"),
            "attributed_to_old": crash_old,
            "attribution": crash_reason,
            "at_import": note == "import",
        },
        "deprecation_warnings": warn_hits[:10],
        "probe_calls": probe_calls[:10],
        "tests_total": len([t for t in tests if t.get("when") == "call" or t.get("outcome") == "failed"]),
        "tests_passed": len([t for t in tests if t.get("outcome") == "passed"]),
    }
