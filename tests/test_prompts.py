"""Prompt templates: the documentation block is the only thing that changes between conditions."""

import re

import pytest

from stale_api.items import load_items
from stale_api.paths import PROMPT_DIR, REPO_ROOT
from stale_api.prompts import Template, load_template

ITEMS = load_items([REPO_ROOT / "items" / d for d in ("pilot", "real", "synthetic")])
CONDITIONS = sorted(p.stem for p in PROMPT_DIR.glob("*.yaml"))
DOC_CONDITIONS = [c for c in CONDITIONS if c != "no_docs"]
BASE = load_template("no_docs")
INSTRUCTION = BASE.user.strip().splitlines()[-1]

# What each condition must contain. top/bottom is where the block sits relative to the task.
EXPECT = {
    "full_docs_top": ("doc", "top", False, False),
    "full_docs_bottom": ("doc", "bottom", False, False),
    "changelog_top": ("changelog", "top", False, False),
    "changelog_bottom": ("changelog", "bottom", False, False),
    "docs_warning_top": ("doc", "top", True, False),
    "docs_warning_bottom": ("doc", "bottom", True, False),
    "full_docs_padded_top": ("doc", "top", False, True),
    "full_docs_padded_bottom": ("doc", "bottom", False, True),
}


def test_the_nine_conditions():
    assert CONDITIONS == sorted(["no_docs", *EXPECT])


@pytest.mark.parametrize("cond", DOC_CONDITIONS)
def test_system_and_instruction_match_no_docs(cond):
    t = load_template(cond)
    assert t.condition == cond
    assert t.system == BASE.system
    assert t.user.strip().splitlines()[-1] == INSTRUCTION


@pytest.mark.parametrize("cond", DOC_CONDITIONS)
def test_rendered_layout(cond):
    kind, where, warning, padded = EXPECT[cond]
    t = load_template(cond)
    for it in ITEMS.values():
        sys_msg, user = t.render(it)
        assert sys_msg == BASE.render(it)[0]
        assert user["content"].endswith("\n\n" + INSTRUCTION)
        assert "{{" not in user["content"]
        body = user["content"][: -len(INSTRUCTION)].strip()
        task = it.task.strip()
        assert body.count(task) == 1
        block = it.doc_snippet.strip() if kind == "doc" else it.raw["changelog"].strip()
        assert block and body.count(block) == 1
        if where == "top":
            assert body.index(block) < body.index(task)
            assert body.endswith(task)
        else:
            assert body.index(task) == 0
            assert body.index(block) > body.index(task)
        if kind == "changelog":
            assert it.doc_snippet.strip() not in body
        else:
            assert it.raw["changelog"].strip() not in body
        assert ("Warning:" in body) == warning
        assert (t.padding is not None and t.padding.strip()[:40] in body) == padded


def test_doc_conditions_differ_from_no_docs_only_by_the_doc_block():
    # Removing the documentation block from any condition gives back the no-docs prompt.
    it = ITEMS["pandas_applymap"]
    base = BASE.render(it)[1]["content"]
    for cond in DOC_CONDITIONS:
        user = load_template(cond).render(it)[1]["content"]
        paras = [p for p in user.split("\n\n")]
        keep = [p for p in paras if p.strip() in (it.task.strip(), INSTRUCTION)]
        assert "\n\n".join(keep) == base, cond


def test_padding_is_unrelated_and_fixed():
    pad = load_template("full_docs_padded_top").padding
    assert pad == load_template("full_docs_padded_bottom").padding
    assert 4000 < len(pad) < 9000  # roughly 1.2k-2.5k tokens
    for word in ("pandas", "numpy", "pydantic", "sqlalchemy", "DataFrame", "ndarray"):
        assert not re.search(rf"\b{word}\b", pad, re.I), word
    for it in ITEMS.values():
        for side in ("old", "new"):
            call = re.match(r"[A-Za-z_]\w*", it.raw["probe"][side].lstrip("."))
            if call and len(call.group(0)) > 4:
                assert not re.search(rf"\b{re.escape(call.group(0))}\b", pad), (it.id, call.group(0))


def test_padding_placeholder_needs_text():
    t = Template(condition="x", system=None, user="{{padding}}\n\n{{task}}", source="test")
    with pytest.raises(ValueError):
        t.render(ITEMS["pandas_applymap"])
    assert "PAD" in t.render(ITEMS["pandas_applymap"], padding="PAD")[-1]["content"]


def test_no_docs_unchanged_from_baseline():
    # The Qwen baselines were generated with this exact prompt; its hash must not move.
    import json

    from stale_api.prompts import prompt_sha

    path = REPO_ROOT / "results" / "baseline" / "generations_qwen2.5-coder-7b.jsonl"
    if not path.exists():
        pytest.skip("baseline generations not in this checkout")
    seen = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        seen[r["item_id"]] = r["prompt_sha"]
    for item_id, sha in seen.items():
        assert prompt_sha(BASE.render(ITEMS[item_id])) == sha, item_id
