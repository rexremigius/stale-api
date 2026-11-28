"""pytest plugin copied into each job directory as conftest.py. Runs INSIDE the sandbox.

It records three things that a pass/fail bit hides:

1. Import phase: `solution` is imported here first, so a crash at module
   level is caught with its exception type and the line it came from.
2. Every exception: its type, message, the attribute/module name it is
   about, and which frames were in solution.py. Without a solution.py frame
   the failure was found by the test (wrong result); with one, the model's
   code raised (crash).
3. Every warning, plus (with `runtime_probes`) every call from solution.py
   to a watched old-API callable. Probes use sys.monitoring (PEP 669, Python
   3.12+), so they don't add a stack frame and warning stacklevels stay right.
"""

from __future__ import annotations

import importlib
import inspect
import json
import os
import sys
import traceback
import warnings

import pytest

_REPORT_PATH = os.environ.get("STALE_API_REPORT", "_report.json")
_SOLUTION = os.path.realpath(os.environ.get("STALE_API_SOLUTION", "solution.py"))
_MAX_WARNINGS = 50
_DEPRECATION_NAMES = {"DeprecationWarning", "PendingDeprecationWarning", "FutureWarning"}

REPORT: dict = {
    "import": None,
    "tests": [],
    "collect_errors": [],
    "warnings": [],
    "probe_calls": [],
    "probe_errors": [],
    "finished": False,
}
_warn_index: dict[tuple, dict] = {}


def _flush() -> None:
    tmp = _REPORT_PATH + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(REPORT, f, default=repr)
        os.replace(tmp, _REPORT_PATH)
    except OSError:
        pass


_path_cache: dict[str, bool] = {}


def _is_solution(filename: str | None) -> bool:
    # realpath: temp dirs can sit behind symlinks (macOS /var -> /private/var)
    if not filename:
        return False
    hit = _path_cache.get(filename)
    if hit is None:
        hit = _path_cache[filename] = os.path.realpath(filename) == _SOLUTION
    return hit


def _exc_record(exc: BaseException, tb) -> dict:
    frames = traceback.extract_tb(tb) if tb is not None else []
    sol = [f.lineno for f in frames if _is_solution(f.filename)]
    innermost = frames[-1] if frames else None
    if innermost is None:
        raised_in = "unknown"
    elif _is_solution(innermost.filename):
        raised_in = "solution"
    elif os.path.basename(innermost.filename) == "test_solution.py":
        raised_in = "test"
    else:
        raised_in = "library"
    name = getattr(exc, "name", None)
    return {
        "exc_type": type(exc).__name__,
        "exc_mro": [c.__name__ for c in type(exc).__mro__][:6],
        "exc_msg": str(exc)[:1500],
        "exc_name": name if isinstance(name, str) else None,
        "solution_lines": sol,
        "solution_line": sol[-1] if sol else None,
        "in_solution": bool(sol),
        "raised_in": raised_in,
        "tb_tail": [[os.path.basename(f.filename), f.lineno, f.name] for f in frames[-8:]],
    }


def _record_warning(msg: warnings.WarningMessage, phase: str, nodeid: str | None = None) -> None:
    cat = msg.category
    mro = [c.__name__ for c in cat.__mro__ if c not in (object, BaseException, Exception)]
    text = str(msg.message)[:500]
    key = (cat.__name__, text, os.path.basename(msg.filename or ""), msg.lineno)
    if key in _warn_index:
        _warn_index[key]["count"] += 1
        return
    if len(REPORT["warnings"]) >= _MAX_WARNINGS:
        return
    rec = {
        "phase": phase,
        "nodeid": nodeid,
        "category": cat.__name__,
        "mro": mro,
        "is_deprecation": any(n in _DEPRECATION_NAMES for n in mro),
        "message": text,
        "file": os.path.basename(msg.filename or ""),
        "from_solution": _is_solution(msg.filename),
        "lineno": msg.lineno,
        "count": 1,
    }
    _warn_index[key] = rec
    REPORT["warnings"].append(rec)


# ---------------------------------------------------------------- probes
_TOOL_ID = 4
_targets: dict[int, str] = {}
_probe_hits: dict[tuple, dict] = {}


def _resolve_target(path: str):
    parts = path.split(".")
    mod = None
    for i in range(len(parts) - 1, 0, -1):
        try:
            mod = importlib.import_module(".".join(parts[:i]))
            break
        except ImportError:
            continue
    if mod is None:
        raise ImportError(f"no importable module prefix in {path!r}")
    owner = mod
    for p in parts[i:-1]:
        owner = getattr(owner, p)
    raw = inspect.getattr_static(owner, parts[-1])
    objs = [getattr(owner, parts[-1])]
    if isinstance(raw, (staticmethod, classmethod)):
        objs.append(raw.__func__)
    elif isinstance(raw, property):
        objs.extend(f for f in (raw.fget, raw.fset) if f)
    else:
        objs.append(raw)
    return objs


def _install_probes() -> None:
    try:
        paths = json.loads(os.environ.get("STALE_API_PROBES", "[]"))
    except json.JSONDecodeError:
        paths = []
    if not paths:
        return
    mon = getattr(sys, "monitoring", None)
    if mon is None:
        REPORT["probe_errors"].append({"path": "*", "error": "sys.monitoring unavailable (needs Python 3.12+)"})
        return
    for path in paths:
        try:
            for obj in _resolve_target(path):
                _targets[id(obj)] = path
                func = getattr(obj, "__func__", None)
                if func is not None:
                    _targets[id(func)] = path
        except Exception as e:  # noqa: BLE001
            # An absent attribute is normal for a removed API; note it and move on.
            REPORT["probe_errors"].append({"path": path, "error": f"{type(e).__name__}: {e}"[:300]})
    if not _targets:
        return
    try:
        mon.use_tool_id(_TOOL_ID, "stale_api_probes")
    except ValueError:
        REPORT["probe_errors"].append({"path": "*", "error": f"sys.monitoring tool id {_TOOL_ID} busy"})
        return

    def on_call(code, offset, callable_, arg0):
        if not _is_solution(code.co_filename):
            return mon.DISABLE  # never look at this call site again
        path = _targets.get(id(callable_)) or _targets.get(id(getattr(callable_, "__func__", None)))
        if path is not None:
            try:
                line = next((ln for start, end, ln in code.co_lines() if start <= offset < end), None)
            except Exception:  # noqa: BLE001
                line = None
            key = (path, line)
            if key in _probe_hits:
                _probe_hits[key]["count"] += 1
            else:
                rec = {"path": path, "lineno": line, "count": 1}
                _probe_hits[key] = rec
                REPORT["probe_calls"].append(rec)
        return None

    mon.register_callback(_TOOL_ID, mon.events.CALL, on_call)
    mon.set_events(_TOOL_ID, mon.events.CALL)


# ---------------------------------------------------------------- import phase
_install_probes()
with warnings.catch_warnings(record=True) as _caught:
    warnings.simplefilter("always")
    try:
        importlib.import_module("solution")
        REPORT["import"] = {"ok": True}
    except BaseException as _e:  # noqa: BLE001 - includes SystemExit / KeyboardInterrupt
        REPORT["import"] = {"ok": False, **_exc_record(_e, _e.__traceback__)}
        sys.modules.pop("solution", None)
for _w in _caught:
    _record_warning(_w, "import")
_flush()


# ---------------------------------------------------------------- pytest hooks
@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if call.when != "call" and not rep.failed:
        return
    rec = {"nodeid": item.nodeid, "when": call.when, "outcome": rep.outcome}
    if call.excinfo is not None and not rep.skipped:
        rec.update(_exc_record(call.excinfo.value, call.excinfo.tb))
    REPORT["tests"].append(rec)


def pytest_warning_recorded(warning_message, when, nodeid, location):
    _record_warning(warning_message, when, nodeid or None)


def pytest_collectreport(report):
    if report.failed:
        REPORT["collect_errors"].append({"nodeid": report.nodeid, "longrepr": str(report.longrepr)[-1500:]})


def pytest_sessionfinish(session, exitstatus):
    REPORT["finished"] = True
    REPORT["exitstatus"] = int(exitstatus)
    _flush()
