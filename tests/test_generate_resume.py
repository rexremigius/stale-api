"""generate's resume: a rerun of one condition must not touch another condition's rows."""

import json

from stale_api.generate import _existing


def _write(path, rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))


def _rows(item, cond, n):
    return [{"item_id": item, "condition": cond, "sample_idx": k} for k in range(n)]


def test_no_docs_rerun_keeps_docs_rows_with_fewer_samples(tmp_path):
    out = tmp_path / "gens.jsonl"
    _write(out, _rows("a", "no_docs", 10) + _rows("a", "full_docs_top", 5))
    assert _existing(out, 10, {"no_docs"}) == {("a", "no_docs")}
    assert len(out.read_text().splitlines()) == 15  # the 5 docs rows survive


def test_partial_rows_of_the_requested_condition_are_still_removed(tmp_path):
    out = tmp_path / "gens.jsonl"
    _write(out, _rows("a", "no_docs", 10) + _rows("b", "no_docs", 3) + _rows("a", "full_docs_top", 5))
    assert _existing(out, 10, {"no_docs"}) == {("a", "no_docs")}
    kept = [json.loads(line) for line in out.read_text().splitlines()]
    assert not [r for r in kept if r["item_id"] == "b"] and len(kept) == 15
