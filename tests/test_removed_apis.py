"""Removed APIs outside an item's target. No Docker: `check-removed-apis` covers the pinned images."""

import pytest

from stale_api.api_match import label_api
from stale_api.items import load_items
from stale_api.paths import REPO_ROOT
from stale_api.removed_apis import entries_for, find_other_stale, load_removed_apis

ITEMS = load_items([REPO_ROOT / "items"])


def _crash(exc_type, msg, line):
    return {"exc_type": exc_type, "exc_msg": msg, "solution_line": line}


def test_list_loads_and_static_patterns_match_their_checks():
    entries = load_removed_apis()
    assert len(entries) > 50
    for e in entries:
        assert e.static or e.crash is not None, e.api
        if e.static:
            assert label_api(e.check, list(e.static), [], bare_names=False).uses_old, e.api


def test_item_target_is_not_counted_twice():
    keep = {e.api for e in entries_for(ITEMS["numpy_float"])}
    assert "numpy.float" not in keep and "numpy.float_" in keep  # the np.float vs np.float_ question stays visible
    keep = {e.api for e in entries_for(ITEMS["pandas_read_csv_delim_whitespace"])}
    assert "pandas.read_csv(delim_whitespace=)" not in keep and "pandas.read_csv(squeeze=)" in keep
    keep = {e.api for e in entries_for(ITEMS["pandas_append"])}
    assert "DataFrame.append" not in keep


def test_hallucinated_stringio_on_read_csv_item():
    code = "import pandas as pd\n\ndef load(text):\n    return pd.read_csv(pd.compat.StringIO(text), sep=r'\\s+')\n"
    crash = _crash("AttributeError", "module 'pandas.compat' has no attribute 'StringIO'", 4)
    out = find_other_stale(ITEMS["pandas_read_csv_delim_whitespace"], code, crash)
    assert out["uses_other_stale"] and out["other_stale_crash"]
    assert out["other_stale"] == [{"api": "pandas.compat.StringIO", "library": "pandas", "lines": [4], "crashed": True}]


def test_crash_only_entry():
    code = "from sqlalchemy import create_engine\n\ndef names(url):\n    e = create_engine(url)\n    return e.execute('select 1')\n"
    out = find_other_stale(ITEMS["sqlalchemy_table_names"], code, None)
    assert not out["uses_other_stale"]  # `.execute()` is the new API on a Connection: no static pattern
    out = find_other_stale(ITEMS["sqlalchemy_table_names"], code,
                           _crash("AttributeError", "'Engine' object has no attribute 'execute'", 5))
    assert [h["api"] for h in out["other_stale"]] == ["Engine.execute"] and out["other_stale_crash"]


def test_static_hit_without_crash_and_unrelated_crash():
    code = "import numpy as np\n\ndef f(xs):\n    m = np.NaN\n    return sum(xs) / len(xs)\n"
    out = find_other_stale(ITEMS["numpy_trapz"], code, _crash("ZeroDivisionError", "division by zero", 5))
    assert out["uses_other_stale"] and not out["other_stale_crash"]
    assert out["other_stale"][0]["lines"] == [4]


@pytest.mark.parametrize("code", [
    "def f(rows):\n    out = []\n    out.append(rows)\n    return out\n",  # list.append is fine
    "def f(x):\n    return NaN if x is None else x\n",  # a bare unbound name is not np.NaN here
    "import numpy as np\n\ndef f(a):\n    return np.ptp(a)\n",  # the np.ptp function still exists
])
def test_working_code_is_not_flagged(code):
    assert not find_other_stale(ITEMS["numpy_trapz"], code, None)["uses_other_stale"]


def test_eval_records_carry_the_fields():
    from stale_api.harness import evaluate
    from stale_api.sandbox import SandboxConfig

    it = ITEMS["pandas_read_csv_delim_whitespace"]
    rec = evaluate({it.id: it}, [{"item_id": it.id, "code": None}], SandboxConfig(use_docker=False))[0]
    assert rec["other_stale"] == [] and rec["uses_other_stale"] is False and rec["other_stale_crash"] is False
