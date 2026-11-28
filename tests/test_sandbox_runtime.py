"""End-to-end through the real in-sandbox runner, on the host (no Docker).

The fake library lives in support_files, so this needs only the standard
library and pytest. It checks the three outcomes the reviewer asked us to
separate: a hard crash, a silent warned call, and a silent unwarned call
that only the runtime probe sees.
"""

import sys

import pytest

from stale_api.harness import evaluate
from stale_api.items import make_item
from stale_api.sandbox import SandboxConfig

pytestmark = pytest.mark.skipif(sys.version_info < (3, 12), reason="runtime probes need sys.monitoring (3.12+)")

FAKELIB = '''
import warnings

def new_sum(xs):
    return sum(xs)

def warned_sum(xs):
    warnings.warn("warned_sum is deprecated; use new_sum", DeprecationWarning, stacklevel=2)
    return sum(xs)

def quiet_sum(xs):
    return sum(xs)
'''

TEST = "from solution import total\n\ndef test_total():\n    assert total([1, 2, 3]) == 6\n"


def item(old):
    return make_item(
        {
            "id": f"fake_{old}",
            "library": "fakelib",
            "old_api": old,
            "new_api": "fakelib.new_sum",
            "task": "total",
            "doc_snippet": "",
            "test": TEST,
            "pinned_version": "pytest==9.2.0",
            "old_api_patterns": [f"fakelib.{old}", "fakelib.gone_sum"],
            "new_api_patterns": ["fakelib.new_sum"],
            "runtime_probes": [f"fakelib.{old}"],
            "support_files": {"fakelib.py": FAKELIB},
        }
    )


CFG = SandboxConfig(use_docker=False, workers=1, job_timeout_s=20)


def one(it, code):
    return evaluate({it.id: it}, [{"item_id": it.id, "code": code}], CFG)[0]


def test_hard_crash():
    it = item("quiet_sum")
    r = one(it, "import fakelib\n\ndef total(xs):\n    return fakelib.gone_sum(xs)\n")
    assert r["failure_mode"] == "hard_crash_old"
    assert r["crash"]["exc_type"] == "AttributeError" and r["crash"]["solution_line"] == 4


def test_silent_warned():
    it = item("warned_sum")
    r = one(it, "import fakelib\n\ndef total(xs):\n    return fakelib.warned_sum(xs)\n")
    assert r["failure_mode"] == "silent_old_pass" and r["warned"]
    assert r["deprecation_warnings"][0]["from_solution"] and r["deprecation_warnings"][0]["lineno"] == 4
    assert r["probe_calls"][0]["lineno"] == 4  # probe must not break the warning's stacklevel


def test_silent_unwarned_seen_by_probe():
    it = item("quiet_sum")
    r = one(it, "from fakelib import quiet_sum as q\n\ndef total(xs):\n    return q(xs)\n")
    assert r["failure_mode"] == "silent_old_pass" and not r["warned"]
    assert "probe" in r["runtime_evidence"]


def test_adherent_and_wrong_and_timeout_and_syntax():
    it = item("quiet_sum")
    gens = [
        {"item_id": it.id, "code": "import fakelib\n\ndef total(xs):\n    return fakelib.new_sum(xs)\n", "tag": "ok"},
        {"item_id": it.id, "code": "import fakelib\n\ndef total(xs):\n    return fakelib.new_sum(xs) + 1\n", "tag": "wrong"},
        {"item_id": it.id, "code": "def total(xs):\n    while True:\n        pass\n", "tag": "loop"},
        {"item_id": it.id, "code": "def total(xs)\n    return 1\n", "tag": "syntax"},
        {"item_id": it.id, "code": "raise SystemExit(3)\n", "tag": "exit"},
    ]
    cfg = SandboxConfig(use_docker=False, workers=1, job_timeout_s=5)
    out = {r["tag"]: r for r in evaluate({it.id: it}, gens, cfg)}
    assert out["ok"]["failure_mode"] == "adherent_pass"
    assert out["wrong"]["failure_mode"] == "new_api_fail" and out["wrong"]["exec_status"] == "wrong_result"
    assert out["loop"]["failure_mode"] == "timeout"
    assert out["syntax"]["failure_mode"] == "syntax_error"
    assert out["exit"]["exec_status"] == "crash" and out["exit"]["crash"]["at_import"]
