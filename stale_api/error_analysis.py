"""Error analysis: why each sample failed, plus sheets for the cases a person has to look at.

    python -m stale_api error-analysis --evals results/runs/*/eval.jsonl --out-dir results/error_analysis
    # fill reviewer_label in the review_*.csv sheets, then:
    python -m stale_api error-analysis --evals ... --out-dir results/error_analysis --labels results/error_analysis/review_*.csv

Every sample with code gets a `group` (the proposal's three failure types plus the cases around them)
and a finer `cause`:

  group               cause (examples)
  ok                  adherent_pass, alternative_pass
  hidden_old_api      silent_old_pass: old API ran and the tests passed (static_only=True: review it)
  old_api_silent_fail silent_old_wrong, old_other_crash: old API ran without raising; the tests caught it
  old_api_hard        hard_crash_old: the old API itself raised
  mixed_old_new       api_label hybrid and the sample failed
  new_api_attempt     the code reached for the documented API but got the path wrong:
                      new_api_wrong_import (from sqlalchemy.orm import select),
                      new_api_missing_import (select(...) never imported)
  other_stale_api     crashed on a *different* removed API (Series.iteritems while doing another task)
  unrelated_bug       wrong_result, missing_import, placeholder_module, import_error, other_crash
  no_runnable_code    syntax_error, timeout, no_code, harness_error

Silent vs hard (proposal feedback). Every sample that used the old API is also placed on one of three
levels of visibility, and silent_vs_hard.csv reports them per model x condition x item type:
  hidden          old API ran, no error, tests pass      (unit tests count it as a success)
  caught_by_tests old API ran, no error, tests fail      (silent at runtime, visible in CI)
  hard_crash      old API raised                         (visible to anyone who runs the code)
Item type comes from how the item's own old API behaves under the pin (results/item_checks.json for
real items, visibility_design for synthetic ones): old_crashes / old_runs_warned / old_runs_unwarned.
Hidden failures are only possible on the last two, so their rates are reported per item type rather
than diluted by items where they can't happen.

Two buckets can't be settled automatically:
  review_static_only_old.csv  silent_old_pass with no runtime evidence: true old use, AST false
                              positive (ndarray.astype on an item about DataFrame.astype), dead code,
                              or a try/except fallback
  review_import_attempts.csv  import / name errors and wrong-path imports: was it an attempt at the new API?
  review_hybrid.csv           mixed old/new code: which one did the model actually rely on?

Each row has a stable `sample_key` (model|condition|item_id|sample_idx). Fill `reviewer_label` with
one of the values in `allowed_labels` and pass the sheets back with --labels; reviewed labels
override the automatic group in samples.csv and every table.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from .api_match import parse_pattern
from .items import load_items

GROUPS = ["ok", "hidden_old_api", "old_api_silent_fail", "old_api_hard", "mixed_old_new", "new_api_attempt", "other_stale_api",
          "unrelated_bug", "no_runnable_code"]
FAILURE_GROUPS = [g for g in GROUPS if g not in ("ok",)]

# Removed APIs that are not any item's target but turn up in answers (pandas 2.0 / NumPy 1.24 / 2.0 removals).
# Eval records now carry other_stale_crash (from configs/removed_apis.yaml), which classify_sample checks
# first. These names are the fallback: for eval files written before that field existed, and for the few
# names the YAML doesn't list (is_monotonic, iterkv, set_value, tshift, week). No row_stack: it still works
# under the numpy 2.4.6 pin (numpy_row_stack is a silent item).
KNOWN_STALE = {"iteritems", "iterkv", "ix", "as_matrix", "get_value", "set_value", "lookup", "mad", "tshift",
               "swapaxes", "is_monotonic", "append", "applymap", "weekofyear", "week", "is_numeric", "float_",
               "NaN", "product", "string_", "trapz", "find_common_type", "unicode_", "Inf", "PINF"}

# Exceptions that only a removed API raises, whatever name it is called by.
KNOWN_STALE_EXC = {"ObjectNotExecutableError": "sqlalchemy_raw_sql_string"}  # SQLAlchemy 2.0: execute("...") needs text()

REVIEW = {
    "static_only_old": ("review_static_only_old.csv", ["true_old", "false_positive", "dead_code", "try_except_fallback"]),
    "import_attempts": ("review_import_attempts.csv", ["new_api_attempt", "unrelated"]),
    "hybrid": ("review_hybrid.csv", ["relied_on_old", "relied_on_new", "try_except_fallback", "other"]),
}
# How a reviewed label changes the group.
LABEL_TO_GROUP = {
    ("static_only_old", "false_positive"): "ok",
    ("static_only_old", "dead_code"): "hidden_old_api",
    ("static_only_old", "true_old"): "hidden_old_api",
    ("static_only_old", "try_except_fallback"): "hidden_old_api",
    ("import_attempts", "new_api_attempt"): "new_api_attempt",
    ("import_attempts", "unrelated"): "unrelated_bug",
}

_IMPORT_NAME = re.compile(r"cannot import name '(\w+)' from '([\w.]+)'")
_NO_MODULE = re.compile(r"No module named '([\w.]+)'")
_NAME_ERR = re.compile(r"name '(\w+)' is not defined")
_ATTR = re.compile(r"has no attribute '(\w+)'")
_KW = re.compile(r"unexpected keyword argument '(\w+)'")


def sample_key(r: dict) -> str:
    return f"{r.get('model')}|{r.get('condition')}|{r['item_id']}|{r.get('sample_idx')}"


def _names(patterns: list[str]) -> set[str]:
    out = set()
    for raw in patterns:
        p = parse_pattern(raw)
        out.add(p.path[-1])
        if p.kwarg:
            out.add(p.kwarg)
    return out


def item_names(items) -> tuple[dict[str, set[str]], dict[str, set[str]], set[str]]:
    old = {i.id: _names(i.old_patterns) for i in items.values()}
    new = {i.id: _names(i.new_patterns) - _names(i.old_patterns) for i in items.values()}
    all_old = set().union(*old.values()) if old else set()
    return old, new, all_old


def classify_sample(r: dict, old: set[str], new: set[str], all_old: set[str]) -> tuple[str, str, str]:
    """(group, cause, evidence) for one eval record."""
    fm = r["failure_mode"]
    crash = r.get("crash") or {}
    etype, msg = crash.get("exc_type") or "", crash.get("exc_msg") or ""
    if fm in ("adherent_pass", "alternative_pass"):
        return "ok", fm, ""
    if fm == "silent_old_pass":
        return "hidden_old_api", "silent_old_pass_static_only" if r.get("static_only_old") else "silent_old_pass", ""
    if fm in ("syntax_error", "timeout", "no_code", "harness_error"):
        return "no_runnable_code", fm, (r.get("exec_note") or "")[:200]
    if r.get("api_label") == "hybrid":
        return "mixed_old_new", fm, msg[:200]
    if fm == "hard_crash_old":
        return "old_api_hard", fm, msg[:200]
    if fm in ("silent_old_wrong", "old_other_crash"):
        return "old_api_silent_fail", fm, msg[:200]
    # new_api_fail / unrelated_fail
    if r.get("exec_status") == "wrong_result":
        return "unrelated_bug", "wrong_result", ""
    if r.get("other_stale_crash"):  # the harness matched the crash to configs/removed_apis.yaml
        hits = r.get("other_stale") or []
        hit = next((h for h in hits if h.get("crashed")), hits[0] if hits else {})
        return "other_stale_api", f"other_stale:{hit.get('api', 'unknown')}", msg[:200]
    m = _IMPORT_NAME.search(msg)
    if m:
        name, mod = m.groups()
        if name in new:
            return "new_api_attempt", "new_api_wrong_import", f"{name} from {mod}"
        return "unrelated_bug", "import_error", f"{name} from {mod}"
    m = _NO_MODULE.search(msg)
    if m:
        return "unrelated_bug", "placeholder_module", m.group(1)
    m = _NAME_ERR.search(msg)
    if m:
        if m.group(1) in new:
            return "new_api_attempt", "new_api_missing_import", m.group(1)
        return "unrelated_bug", "missing_import", m.group(1)
    if etype in KNOWN_STALE_EXC:
        return "other_stale_api", f"other_stale:{KNOWN_STALE_EXC[etype]}", msg[:200]
    for rx in (_ATTR, _KW):
        m = rx.search(msg)
        if m and etype in ("AttributeError", "TypeError") and m.group(1) not in old \
                and (m.group(1) in all_old or m.group(1) in KNOWN_STALE):
            return "other_stale_api", f"other_stale:{m.group(1)}", msg[:200]
    return "unrelated_bug", f"crash:{etype or 'unknown'}", msg[:200]


VISIBILITY = {"silent_pass": "hidden", "silent_wrong": "caught_by_tests", "silent_other": "caught_by_tests",
              "hard_crash": "hard_crash", "unrun": "unrun", "none": "none"}
ITEM_TYPES = ["old_crashes", "old_runs_warned", "old_runs_unwarned", "unknown"]
_DESIGN = {"removed": "old_crashes", "deprecated_warns": "old_runs_warned", "legacy_silent": "old_runs_unwarned"}


def item_types(items, checks_paths: list[str]) -> dict[str, str]:
    """How each item's own old API behaves under its pin: crashes, runs with a warning, or runs silently."""
    out = {}
    for p in checks_paths:
        if not Path(p).exists():
            continue
        for row in json.loads(Path(p).read_text()):
            fm = row.get("old_failure_mode")
            if fm == "hard_crash_old":
                out[row["item_id"]] = "old_crashes"
            elif fm == "silent_old_pass":
                out[row["item_id"]] = "old_runs_warned" if row.get("old_warned") else "old_runs_unwarned"
    for i in items.values():
        if i.raw.get("visibility_design") in _DESIGN and i.id not in out:
            out[i.id] = _DESIGN[i.raw["visibility_design"]]
    return out


def review_bucket(r: dict, cause: str) -> str | None:
    if r.get("static_only_old"):
        return "static_only_old"
    if cause in ("new_api_wrong_import", "new_api_missing_import", "import_error", "placeholder_module", "missing_import"):
        return "import_attempts"
    if r.get("api_label") == "hybrid":
        return "hybrid"
    return None


def _matches(r: dict, side: str) -> str:
    ms = ((r.get("api") or {}).get(f"{side}_matches")) or []
    return " | ".join(f"L{m.get('lineno')}: {m.get('snippet')}" for m in ms[:6])


def load_labels(paths: list[str]) -> dict[tuple[str, str], tuple[str, str]]:
    """{(sheet, sample_key): (label, notes)}; blank labels are ignored."""
    out = {}
    for p in paths:
        with open(p, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                lab = (row.get("reviewer_label") or "").strip()
                if not lab:
                    continue
                sheet = row.get("sheet") or ""
                allowed = REVIEW.get(sheet, (None, []))[1]
                if lab not in allowed:
                    raise SystemExit(f"{p}: {row.get('sample_key')}: label {lab!r} not in {allowed}")
                out[(sheet, row["sample_key"])] = (lab, row.get("reviewer_notes") or "")
    return out


def analyze(evals: list[dict], items, labels: dict | None = None, types: dict[str, str] | None = None) -> list[dict]:
    old_by, new_by, all_old = item_names(items)
    types = types or {}
    rows = []
    for r in evals:
        iid = r["item_id"]
        group, cause, evidence = classify_sample(r, old_by.get(iid, set()), new_by.get(iid, set()), all_old)
        bucket = review_bucket(r, cause)
        key = sample_key(r)
        final, label, notes = group, "", ""
        if labels and bucket and (bucket, key) in labels:
            label, notes = labels[(bucket, key)]
            final = LABEL_TO_GROUP.get((bucket, label), group)
        rows.append({
            "sample_key": key, "model": r.get("model"), "condition": r.get("condition"), "item_id": iid,
            "sample_idx": r.get("sample_idx"), "kind": r.get("kind"), "cutoff_bucket": r.get("cutoff_bucket"),
            "library": r.get("library"), "failure_mode": r["failure_mode"], "api_label": r.get("api_label"),
            "passed": bool(r.get("passed")), "warned": bool(r.get("warned")), "static_only_old": bool(r.get("static_only_old")),
            "item_old_api": types.get(iid, "unknown"), "uses_old": bool(r.get("uses_old")),
            "old_visibility": VISIBILITY.get(r.get("old_api_outcome") or "none", "none"),
            "has_code": r.get("exec_status") != "no_code",
            "auto_group": group, "cause": cause, "evidence": evidence, "review_sheet": bucket or "",
            "reviewer_label": label, "reviewer_notes": notes, "group": final,
            "old_lines": _matches(r, "old"), "new_lines": _matches(r, "new"), "code": r.get("code") or "",
        })
    return rows


def table(rows: list[dict], by: list[str]) -> list[dict]:
    """Counts and shares of each group per combination of `by` columns."""
    cells: dict[tuple, Counter] = {}
    for r in rows:
        cells.setdefault(tuple(r[b] for b in by), Counter())[r["group"]] += 1
    out = []
    for k in sorted(cells, key=lambda t: tuple(str(x) for x in t)):
        c = cells[k]
        n = sum(c.values())
        fails = n - c["ok"]
        row = dict(zip(by, k))
        row.update(n=n, n_not_ok=fails)
        for g in GROUPS:
            row[g] = c[g]
        for g in FAILURE_GROUPS:
            row[f"{g}_share_of_not_ok"] = round(c[g] / fails, 3) if fails else ""
        out.append(row)
    return out


def silent_vs_hard(rows: list[dict], baseline: str = "no_docs") -> list[dict]:
    """Old-API use split by how visible it is, per model x condition x item type (all item types too).

    Rates are shares of samples with code. hidden_rate is also how much a pass-rate-only evaluation
    overstates adherence (pass_rate - clean_pass_rate). d_* columns are changes from the no-docs row of
    the same model and item type: what the documentation removed, split into hidden and visible drops.
    """
    cells: dict[tuple, list[dict]] = {}
    for r in rows:
        if not r["has_code"]:
            continue
        for t in (r["item_old_api"], "all"):
            cells.setdefault((r["model"], r["condition"], t), []).append(r)
    out = []
    for (model, cond, t), g in sorted(cells.items(), key=lambda kv: tuple(str(x) for x in kv[0])):
        n = len(g)
        vis = Counter(r["old_visibility"] for r in g if r["uses_old"])
        silent = vis["hidden"] + vis["caught_by_tests"]
        warned_silent = sum(1 for r in g if r["uses_old"] and r["old_visibility"] in ("hidden", "caught_by_tests") and r["warned"])
        passed = sum(r["passed"] for r in g)
        row = {"model": model, "condition": cond, "item_old_api": t, "n": n,
               "old_rate": sum(r["uses_old"] for r in g) / n,
               "hidden_rate": vis["hidden"] / n, "caught_by_tests_rate": vis["caught_by_tests"] / n,
               "hard_crash_rate": vis["hard_crash"] / n, "unrun_rate": vis["unrun"] / n,
               "warned_share_of_silent": (warned_silent / silent) if silent else None,
               "pass_rate": passed / n, "clean_pass_rate": (passed - vis["hidden"]) / n}
        out.append(row)
    base = {(r["model"], r["item_old_api"]): r for r in out if r["condition"] == baseline}
    for r in out:
        b = base.get((r["model"], r["item_old_api"]))
        for k in ("old_rate", "hidden_rate", "caught_by_tests_rate", "hard_crash_rate"):
            r[f"d_{k}"] = None if b is None or r["condition"] == baseline else r[k] - b[k]
    for r in out:
        for k, v in list(r.items()):
            if isinstance(v, float):
                r[k] = round(v, 4)
    return out


def cause_table(rows: list[dict]) -> list[dict]:
    c = Counter((r["model"], r["condition"], r["group"], r["cause"]) for r in rows if r["group"] != "ok")
    return [{"model": m, "condition": cond, "group": g, "cause": cause, "count": v}
            for (m, cond, g, cause), v in sorted(c.items(), key=lambda kv: (kv[0][0] or "", kv[0][1] or "", -kv[1]))]


def _write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    fields = fields or (list(rows[0]) if rows else ["empty"])
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def write_review_sheets(rows: list[dict], out: Path, existing: dict | None = None) -> dict[str, int]:
    counts = {}
    for sheet, (fname, allowed) in REVIEW.items():
        sel = [dict(r, sheet=sheet, allowed_labels="/".join(allowed)) for r in rows if r["review_sheet"] == sheet]
        if existing:  # keep labels already filled in
            for r in sel:
                lab = existing.get((sheet, r["sample_key"]))
                if lab:
                    r["reviewer_label"], r["reviewer_notes"] = lab
        fields = ["sample_key", "sheet", "model", "condition", "item_id", "sample_idx", "failure_mode", "api_label",
                  "cause", "evidence", "old_lines", "new_lines", "code", "allowed_labels", "reviewer_label", "reviewer_notes"]
        _write_csv(out / fname, sel, fields)
        counts[fname] = len(sel)
    return counts


def markdown(rows: list[dict]) -> str:
    t = table(rows, ["model", "condition"])
    head = ["model", "condition", "n", "not ok"] + [g.replace("_", " ") for g in FAILURE_GROUPS]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for r in t:
        cells = [str(r["model"]), str(r["condition"]), str(r["n"]), str(r["n_not_ok"])]
        cells += [f"{r[g]} ({r[f'{g}_share_of_not_ok']:.0%})" if r["n_not_ok"] and r[g] else "0" for g in FAILURE_GROUPS]
        lines.append("| " + " | ".join(cells) + " |")
    sv = [r for r in silent_vs_hard(rows) if r["item_old_api"] != "unknown"]
    lines += ["", "Old-API use by visibility (share of samples with code). Hidden = tests pass anyway.", "",
              "| model | condition | items | n | old API | hidden | caught by tests | hard crash | pass rate | clean pass rate |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sv:
        lines.append(f"| {r['model']} | {r['condition']} | {r['item_old_api']} | {r['n']} | {r['old_rate']:.0%} | "
                     f"{r['hidden_rate']:.0%} | {r['caught_by_tests_rate']:.0%} | {r['hard_crash_rate']:.0%} | "
                     f"{r['pass_rate']:.0%} | {r['clean_pass_rate']:.0%} |")
    causes = Counter((r["group"], r["cause"]) for r in rows if r["group"] != "ok")
    lines += ["", "Most common causes (all models and conditions):", ""]
    lines += [f"- {g} / {c}: {v}" for (g, c), v in causes.most_common(12)]
    return "\n".join(lines) + "\n"


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--evals", nargs="+", required=True, help="harness output JSONL (any models and conditions)")
    p.add_argument("--items", nargs="+", default=["items/pilot", "items/real", "items/synthetic", "items/examples"])
    p.add_argument("--out-dir", required=True)
    p.add_argument("--labels", nargs="*", default=[], help="filled review_*.csv sheets to merge back in")
    p.add_argument("--item-checks", nargs="*", default=["results/item_checks.json", "results/item_checks_synthetic.json"],
                   help="check-items --out files: how each real item's old API behaves under its pin")
    p.add_argument("--baseline-condition", default="no_docs")


def main(a: argparse.Namespace) -> int:
    evals = []
    for p in a.evals:
        with open(p, encoding="utf-8") as f:
            evals.extend(json.loads(line) for line in f if line.strip())
    items = load_items(a.items)
    unknown = sorted({r["item_id"] for r in evals} - set(items))
    if unknown:
        print(f"warning: no item file for {unknown}; their causes use no API names")
    dup = [k for k, v in Counter(sample_key(r) for r in evals).items() if v > 1]
    if dup:
        print(f"warning: {len(dup)} samples appear more than once (e.g. {dup[0]}); pass each run's eval file once, "
              "or reviewed labels will apply to every copy")
    labels = load_labels(a.labels) if a.labels else {}
    types = item_types(items, a.item_checks)
    rows = analyze(evals, items, labels, types)
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    _write_csv(out / "samples.csv", rows)
    _write_csv(out / "error_table.csv", table(rows, ["model", "condition"]))
    _write_csv(out / "error_table_by_bucket.csv", table(rows, ["model", "kind", "cutoff_bucket", "condition"]))
    _write_csv(out / "causes.csv", cause_table(rows))
    _write_csv(out / "silent_vs_hard.csv", silent_vs_hard(rows, a.baseline_condition))
    counts = write_review_sheets(rows, out, labels)
    (out / "error_analysis.md").write_text(markdown(rows))
    reviewed = sum(1 for r in rows if r["reviewer_label"])
    unknown_types = sorted({r["item_id"] for r in rows if r["item_old_api"] == "unknown"})
    if unknown_types:
        print(f"note: no check-items row for {unknown_types}; they appear only under item type 'all'")
    print(f"{len(rows)} samples -> {out}/ (samples.csv, error_table*.csv, silent_vs_hard.csv, causes.csv, error_analysis.md)")
    print("review sheets: " + ", ".join(f"{k}: {v} rows" for k, v in counts.items()) + f"; {reviewed} labels applied")
    print(markdown(rows))
    return 0
