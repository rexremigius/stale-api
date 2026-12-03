import math

import pytest

from stale_api.items import ItemError, derive_patterns, load_items, make_item, normalize_pins
from stale_api.paths import REPO_ROOT
from stale_api.prior import behavioral, wilson
from stale_api.prompts import load_template


def test_repo_items_validate():
    items = load_items([REPO_ROOT / "items"])
    assert {"pandas_append", "numpy_float", "pydantic_dict"} <= set(items)
    for it in items.values():
        assert not it.patterns_derived, f"{it.id} should list explicit patterns"
        assert it.probe is not None


def test_pins_must_be_exact():
    assert normalize_pins("Pandas==3.0.6, numpy==2.4.6") == ("numpy==2.4.6", "pandas==3.0.6")
    with pytest.raises(ItemError):
        normalize_pins("pandas>=3.0")
    with pytest.raises(ItemError):
        normalize_pins(["pandas==3.0.6", "pandas==3.0.5"])


def test_test_must_import_solution():
    raw = {"library": "x", "old_api": "a", "new_api": "b", "task": "t", "doc_snippet": "", "test": "def test(): pass", "pinned_version": "x==1"}
    with pytest.raises(ItemError):
        make_item(raw, default_id="x")


def test_derive_patterns():
    assert derive_patterns("pandas.DataFrame.append") == [".append()"]
    assert derive_patterns("np.float") == ["numpy.float"]
    assert derive_patterns("BaseModel.dict()") == [".dict()"]
    assert derive_patterns("pd.concat") == ["pandas.concat"]


def test_templates_render():
    items = load_items([REPO_ROOT / "items" / "pilot"])
    it = items["pandas_append"]
    msgs = load_template("no_docs").render(it)
    assert msgs[0]["role"] == "system" and "add_row" in msgs[1]["content"]
    assert "pandas.concat" not in msgs[1]["content"]
    docs = load_template("full_docs_top").render(it)
    assert "pandas.concat" in docs[1]["content"]
    assert docs[0] == msgs[0]  # same system prompt across conditions


def test_wilson():
    lo, hi = wilson(5, 10)
    assert 0.23 < lo < 0.24 and 0.76 < hi < 0.77
    assert all(math.isnan(x) for x in wilson(0, 0))


def test_behavioral_rates():
    rows = [
        {"item_id": "a", "condition": "no_docs", "model": "m", "api_label": "old", "uses_old": True, "exec_status": "crash"},
        {"item_id": "a", "condition": "no_docs", "model": "m", "api_label": "hybrid", "uses_old": True, "exec_status": "pass", "passed": True},
        {"item_id": "a", "condition": "no_docs", "model": "m", "api_label": "new", "uses_old": False, "exec_status": "pass", "passed": True},
        {"item_id": "a", "condition": "no_docs", "model": "m", "api_label": "no_code", "uses_old": False, "exec_status": "no_code"},
        {"item_id": "a", "condition": "docs", "model": "m", "api_label": "new", "uses_old": False, "exec_status": "pass"},
    ]
    b = behavioral(rows, "m")["a"]
    assert b["n_samples"] == 4 and b["n_with_code"] == 3
    assert b["prior_old_rate"] == pytest.approx(2 / 3)
    assert b["hybrid_rate"] == pytest.approx(1 / 3)


def test_old_share_ignores_samples_that_used_neither_api():
    def row(label, old=False, other=False):
        return {"item_id": "a", "condition": "no_docs", "model": "m", "api_label": label, "uses_old": old,
                "exec_status": "crash", "uses_other_stale": other}

    rows = [row("old", True), row("new", other=True)] + [row("neither") for _ in range(8)]
    b = behavioral(rows, "m")["a"]
    assert b["prior_old_rate"] == pytest.approx(0.1)  # looks like a weak prior...
    assert b["n_elicited"] == 2 and b["elicit_rate"] == pytest.approx(0.2)
    assert b["old_share"] == pytest.approx(0.5)  # ...but it's 1 of the 2 that touched either API
    assert b["old_share_ci_low"] < 0.5 < b["old_share_ci_high"]
    assert b["other_stale_rate"] == pytest.approx(0.1)
    old_file = [{k: v for k, v in r.items() if k != "uses_other_stale"} for r in rows]
    assert math.isnan(behavioral(old_file, "m")["a"]["other_stale_rate"])
