"""Authoring rules for the synthetic items (items/synthetic). No Docker needed.

check-items runs the reference solutions in the sandbox; these tests cover what it can't see,
plus a host-side smoke test of the patching shim when NumPy is installed.
"""

import ast
import json
import os
import re
import subprocess
import sys
import textwrap

import pytest

from stale_api.api_match import label_api, parse_pattern
from stale_api.items import load_items
from stale_api.paths import REPO_ROOT
from stale_api.prompts import load_template

SYN = {i.id: i for i in load_items([REPO_ROOT / "items" / "synthetic"]).values()}
REAL = load_items([REPO_ROOT / "items" / "pilot", REPO_ROOT / "items" / "real"])
SHIM_PATH = REPO_ROOT / "scripts" / "synthetic" / "_synthetic_api.py"
WARNING_TO_ERROR = re.compile(r"simplefilter\(\s*['\"]error|filterwarnings|-W\s*error|pytest\.warns|catch_warnings")
VISIBILITY = {"removed", "deprecated_warns", "legacy_silent"}


def test_scope_and_mix():
    assert len(SYN) == 20
    vis = [i.raw["visibility_design"] for i in SYN.values()]
    assert set(vis) == VISIBILITY
    assert vis.count("removed") >= 12
    assert {i.library for i in SYN.values()} == {"pandas", "numpy"}
    assert {i.raw["expected_prior"] for i in SYN.values()} == {"high", "medium", "low"}
    assert not set(SYN) & set(REAL)


def test_builder_is_in_sync():
    r = subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "build_synthetic_items.py"), "--check"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr


@pytest.mark.parametrize("item_id", sorted(SYN))
def test_item_follows_authoring_rules(item_id):
    it = SYN[item_id]
    raw = it.raw
    assert it.kind == "synthetic" and it.cutoff_bucket == "synthetic"
    for key in ("changelog", "reference_new", "reference_old", "probe", "change_kind", "visibility_design", "expected_prior"):
        assert raw.get(key), f"missing {key}"
    assert raw["visibility_design"] in VISIBILITY
    assert not it.patterns_derived
    # Reuse the real items' pin strings, so no new image or lock file is needed.
    real_pins = {p for i in REAL.values() for p in i.pins}
    assert set(it.pins) <= real_pins
    assert not WARNING_TO_ERROR.search(it.test), "tests must never turn warnings into errors"
    for name in it.required_names():
        assert name in it.task, f"task never names {name}"
    for side in ("old", "new"):
        ast.parse(raw["probe"]["prefix"] + raw["probe"][side])
    assert raw["probe"]["old"] != raw["probe"]["new"]
    # Silent-unwarned items need a runtime probe; the others mustn't fake one.
    assert bool(it.runtime_probes) == (raw["visibility_design"] == "legacy_silent")


@pytest.mark.parametrize("item_id", sorted(SYN))
def test_support_files(item_id):
    it = SYN[item_id]
    files = it.support_files
    assert set(files) == {"sitecustomize.py", "_synthetic_api.py"}
    assert files["_synthetic_api.py"] == SHIM_PATH.read_text()
    site = files["sitecustomize.py"]
    ast.parse(site)
    assert "import _synthetic_api as S" in site
    assert f"import {it.library}" in site


@pytest.mark.parametrize("item_id", sorted(SYN))
def test_reference_solutions_label_statically(item_id):
    it = SYN[item_id]
    assert label_api(it.raw["reference_new"], it.old_patterns, it.new_patterns).label == "new"
    assert label_api(it.raw["reference_old"], it.old_patterns, it.new_patterns).label in ("old", "hybrid")


@pytest.mark.parametrize("item_id", sorted(SYN))
def test_no_docs_prompt_keeps_both_apis_out(item_id):
    # The no-docs prompt is the prior-strength baseline, so it can't name either API (or keyword).
    it = SYN[item_id]
    text = load_template("no_docs").render(it)[-1]["content"]
    for name in _names(it.old_patterns) | _names(it.new_patterns):
        if len(name) >= 4:
            assert not re.search(rf"\b{re.escape(name)}\b", text), name


def _names(patterns):
    out = set()
    for raw in patterns:
        p = parse_pattern(raw)
        out.add(p.path[-1])
        if p.kwarg:
            out.add(p.kwarg)
    return out


@pytest.mark.parametrize("item_id", sorted(SYN))
def test_doc_snippet_documents_the_new_api_only(item_id):
    # Like the real items: the old name lives in `changelog`, never in `doc_snippet`.
    it = SYN[item_id]
    old_only = _names(it.old_patterns) - _names(it.new_patterns)
    for name in old_only:
        assert not re.search(rf"\b{re.escape(name)}\b", it.doc_snippet), name
    assert any(n in it.doc_snippet for n in _names(it.new_patterns))
    assert any(n in it.raw["changelog"] for n in old_only | _names(it.old_patterns))


# ------------------------------------------------------------------ shim smoke test (host numpy)
import importlib.util

needs_numpy = pytest.mark.skipif(importlib.util.find_spec("numpy") is None, reason="numpy not installed on the host")


def _run_under(item_id, code, tmp_path):
    for rel, text in SYN[item_id].support_files.items():
        (tmp_path / rel).write_text(text)
    (tmp_path / "user_code.py").write_text(textwrap.dedent(code))
    env = {**os.environ, "PYTHONPATH": str(tmp_path)}
    r = subprocess.run([sys.executable, "-W", "always", str(tmp_path / "user_code.py")],
                       capture_output=True, text=True, env=env, cwd=tmp_path)
    return r


@needs_numpy
def test_shim_removes_name_for_user_code_only(tmp_path):
    r = _run_under("syn_np_concatenate", """
        import json
        import numpy as np
        out = {"new": np.join_arrays([np.array([1]), np.array([2])]).tolist()}
        out["hstack"] = np.hstack([[1], [2]]).tolist()          # numpy uses concatenate internally
        out["rng"] = int(np.random.default_rng(0).integers(0, 1))  # compiled code reads np.concatenate too
        try:
            np.concatenate([[1]])
        except AttributeError as e:
            out["err"] = str(e)
        try:
            from numpy import concatenate
        except ImportError as e:
            out["import_err"] = type(e).__name__
        print(json.dumps(out))
    """, tmp_path)
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["new"] == [1, 2] and out["hstack"] == [1, 2] and out["rng"] == 0
    assert out["err"] == "module 'numpy' has no attribute 'concatenate'"
    assert out["import_err"] == "ImportError"


@needs_numpy
def test_shim_deprecation_points_at_the_user_line(tmp_path):
    r = _run_under("syn_np_diff", """
        import numpy as np
        np.gradient(np.array([1.0, 2.0, 4.0]))   # internal use: no warning
        np.differences(np.array([1, 2]))         # new name: no warning
        np.diff(np.array([1, 2]))                # line 5: warns here
    """, tmp_path)
    assert r.returncode == 0, r.stderr
    lines = [ln for ln in r.stderr.splitlines() if "DeprecationWarning" in ln]
    assert len(lines) == 1 and "user_code.py:5" in lines[0] and "numpy.diff" in lines[0]


@needs_numpy
def test_shim_legacy_alias_is_silent_and_separate(tmp_path):
    r = _run_under("syn_np_unique_legacy", """
        import numpy as np
        assert np.distinct is not np.unique
        assert np.unique(np.array([2, 1, 2])).tolist() == [1, 2]
        print("ok")
    """, tmp_path)
    assert r.returncode == 0 and r.stdout.strip() == "ok" and "Warning" not in r.stderr, r.stderr


def test_every_item_runs_in_a_locked_environment():
    # Proposal feedback: exact library versions in Docker. Every item (real and synthetic) must map to a
    # pin set whose full transitive lock is committed, so no item can build an unpinned image.
    from stale_api.envs import Env
    from stale_api.paths import LOCK_DIR

    every = load_items([REPO_ROOT / "items"])
    locks = {p.stem for p in LOCK_DIR.glob("*.txt")}
    missing = {i.id: Env(i.pins).key for i in every.values() if Env(i.pins).key not in locks}
    assert not missing, f"items whose environment has no lock file (run build-envs): {missing}"
    for i in every.values():
        assert all(re.fullmatch(r"[a-z0-9-]+(\[[\w,.-]+\])?==[\w.+!-]+", p) for p in i.pins), (i.id, i.pins)
    for lock in LOCK_DIR.glob("*.txt"):
        body = [ln for ln in lock.read_text().splitlines() if ln and not ln.startswith("#")]
        assert body and all("==" in ln for ln in body), lock.name
