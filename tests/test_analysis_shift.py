"""Log-odds shift: docs-condition log-odds minus no-docs log-odds, per item, then summarized."""

import pytest

pd = pytest.importorskip("pandas")

from stale_api.analysis import logodds_shift


def _row(item, kind, cond, lo, first):
    return {"model": "m", "item_id": item, "kind": kind, "cutoff_bucket": "after", "lp_condition": cond,
            "logodds_sum": lo, "logodds_first": first}


def test_shift_is_docs_minus_no_docs_and_split_by_kind():
    lp = pd.DataFrame([
        _row("a", "real", "no_docs", 2.0, 1.0), _row("a", "real", "full_docs_top", -1.0, -0.5),
        _row("b", "real", "no_docs", -3.0, -1.0), _row("b", "real", "full_docs_top", -2.0, -2.0),
        _row("s", "synthetic", "no_docs", 10.0, 4.0), _row("s", "synthetic", "full_docs_top", 4.0, 1.0),
    ])
    per, summary = logodds_shift(lp)
    got = per.set_index("item_id")["shift_sum"].to_dict()
    assert got == {"a": -3.0, "b": 1.0, "s": -6.0}
    assert per.set_index("item_id").loc["a", "shift_first"] == -1.5
    assert set(per["condition"]) == {"full_docs_top"}  # the baseline itself isn't a row

    real = summary[summary["kind"] == "real"].iloc[0]
    assert real["n_items"] == 2 and real["mean_shift"] == -1.0
    assert real["share_toward_new"] == 0.5  # a moved toward new, b moved away
    assert real["share_prefer_new"] == 1.0  # both end below 0 under the docs
    syn = summary[summary["kind"] == "synthetic"].iloc[0]
    assert syn["mean_shift"] == -6.0 and syn["share_prefer_new"] == 0.0


def test_items_without_a_no_docs_row_or_log_probs_are_dropped():
    lp = pd.DataFrame([
        _row("a", "real", "no_docs", 1.0, 0.0), _row("a", "real", "changelog_top", 0.0, 0.0),
        _row("b", "real", "changelog_top", -1.0, 0.0),            # no baseline row
        _row("c", "real", "no_docs", float("nan"), float("nan")),  # item without a probe
        _row("c", "real", "changelog_top", float("nan"), float("nan")),
    ])
    per, _ = logodds_shift(lp)
    assert list(per["item_id"]) == ["a"]
