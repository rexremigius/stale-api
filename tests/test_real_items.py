"""Authoring rules for the real items (items/pilot and items/real). No Docker needed.

check-items runs the reference solutions; these tests cover the rules it can't see.
"""

import ast
import re

import pytest

from stale_api.api_match import label_api
from stale_api.items import load_items
from stale_api.paths import REPO_ROOT
from stale_api.prompts import load_template

REAL = {i.id: i for i in load_items([REPO_ROOT / "items" / "pilot", REPO_ROOT / "items" / "real"]).values()}
BUCKETS = ("before", "near", "after")

# Models' training cutoff is January 2025. "near" covers releases from the
# seven months leading up to it, which is where NumPy 2.0 (2024-06-16) lands.
NEAR_START, AFTER_START = "2024-06-01", "2025-02-01"

WARNING_TO_ERROR = re.compile(r"simplefilter\(\s*['\"]error|filterwarnings|-W\s*error|pytest\.warns|catch_warnings")


def _bucket_for(date: str) -> str:
    if date < NEAR_START:
        return "before"
    return "near" if date < AFTER_START else "after"


def test_scope_and_balance():
    assert len(REAL) >= 20
    counts = {b: sum(1 for i in REAL.values() if i.cutoff_bucket == b) for b in BUCKETS}
    assert min(counts.values()) >= 6, counts


@pytest.mark.parametrize("item_id", sorted(REAL))
def test_item_follows_authoring_rules(item_id):
    it = REAL[item_id]
    raw = it.raw
    assert it.kind == "real"
    assert it.cutoff_bucket in BUCKETS
    for key in ("change_version", "change_date", "changelog", "reference_new", "reference_old", "probe"):
        assert raw.get(key), f"missing {key}"
    assert not it.patterns_derived
    assert all("==" in p for p in it.pins)

    assert it.cutoff_bucket == _bucket_for(raw["change_date"])
    if "removed_version" in raw:
        assert raw["change_version"] == raw["removed_version"]
    elif "deprecated_version" in raw:
        assert raw["change_version"] == raw["deprecated_version"]

    assert not WARNING_TO_ERROR.search(it.test), "tests must never turn warnings into errors"
    for name in it.required_names():
        assert name in it.task, f"task never names {name}"

    for side in ("old", "new"):
        ast.parse(raw["probe"]["prefix"] + raw["probe"][side])
    assert raw["probe"]["old"] != raw["probe"]["new"]


@pytest.mark.parametrize("item_id", sorted(REAL))
def test_reference_solutions_label_statically(item_id):
    it = REAL[item_id]
    assert label_api(it.raw["reference_new"], it.old_patterns, it.new_patterns).label == "new"
    assert label_api(it.raw["reference_old"], it.old_patterns, it.new_patterns).label in ("old", "hybrid")


@pytest.mark.parametrize("item_id", sorted(REAL))
def test_no_docs_prompt_keeps_both_apis_out(item_id):
    # The no-docs prompt is the prior-strength baseline, so it can't hint at either API.
    it = REAL[item_id]
    text = load_template("no_docs").render(it)[-1]["content"]
    for snippet in (it.raw["probe"]["old"], it.raw["probe"]["new"]):
        call = re.match(r"[A-Za-z_][\w.]*", snippet.lstrip("."))
        if call and len(call.group(0)) > 4:
            assert call.group(0) not in text


def test_changelog_placeholder_renders():
    from stale_api.prompts import Template

    tmpl = Template(condition="changelog", system=None, user="{{changelog}}\n\n{{task}}", source="test")
    msg = tmpl.render(REAL["pandas_applymap"])[-1]["content"]
    assert msg.startswith("pandas 3.0.0: DataFrame.applymap")


# Other spellings of the same stale API. Each of these crashed or passed as 'neither'
# before its item listed it (checked in Docker under the item's pins).
SIBLING_OLD = [
    ("pydantic_validator",
     "from pydantic import BaseModel, root_validator\n\n\nclass Signup(BaseModel):\n"
     "    username: str\n    age: int\n\n    @root_validator(skip_on_failure=True)\n"
     "    def check(cls, values):\n        return values\n"),
    ("pandas_index_is_numeric",
     "def has_numeric_index(df):\n    return df.index.is_integer() or df.index.is_floating()\n"),
    ("pandas_index_is_numeric",
     "def has_numeric_index(df):\n    return df.index.holds_integer()\n"),
]


@pytest.mark.parametrize("item_id, code", SIBLING_OLD)
def test_sibling_old_spellings_label_old(item_id, code):
    it = REAL[item_id]
    assert label_api(code, it.old_patterns, it.new_patterns).label == "old"


def test_model_validator_labels_new():
    it = REAL["pydantic_validator"]
    code = (
        "from pydantic import BaseModel, model_validator\n\n\nclass Signup(BaseModel):\n"
        "    username: str\n    age: int\n\n    @model_validator(mode='after')\n"
        "    def check(self):\n        return self\n"
    )
    assert label_api(code, it.old_patterns, it.new_patterns).label == "new"
