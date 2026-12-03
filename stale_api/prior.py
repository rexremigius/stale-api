"""Prior strength: how strongly a model has memorized the old API.

Two measures per (model, item):

1. Behavioral (every model, hosted ones too). In the no-docs condition, the
   fraction of samples that use the old API, statically (AST) or at runtime
   (crash/warning/probe). `prior_old_rate` in [0, 1], with a Wilson 95% CI.
   This is the x-axis of the main figure.

   A sample that uses neither API (it wrote its own loop instead of calling
   read_csv) counts as "not old" there, so an item the model sidesteps looks
   like a weak prior. Two columns expose that:
     elicit_rate   share of samples that used the old or the new API at all
     old_share     old-API rate among those samples (Wilson 95% CI); compare
                   items on this when elicit_rate is low
   other_stale_rate is the share that used a removed API outside the item's
   target (configs/removed_apis.yaml).

2. Log-probability (open models only). Teacher-force the no-docs prompt +
   "```python\n" + item.probe.prefix, then score the old and the new
   continuation:
     lp_old_sum / lp_new_sum    total log-prob of each continuation
     lp_old_mean / lp_new_mean  per-token mean
     logodds_sum = lp_old_sum - lp_new_sum         (> 0: prefers old)
     logodds_first = log p(first old token) - log p(first new token),
         taken at the first token where the two tokenizations differ: the
         choice point, which doesn't depend on how long either call is.
   With --condition other than no_docs the same probe measures how far the
   docs move the model's preference (a doc-induced shift in log-odds).

    # behavioral, from harness output of no-docs generations
    python -m stale_api prior --model qwen2.5-coder-7b --items items/ \
        --evals results/eval/qwen2.5-coder-7b.jsonl --out results/prior/qwen2.5-coder-7b.csv
    # add log-probs (GPU or MPS)
    python -m stale_api prior --model qwen2.5-coder-7b --items items/ \
        --evals results/eval/qwen2.5-coder-7b.jsonl --logprob --backend vllm --out ...
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

from .items import Item, load_items
from .prompts import load_template

FENCE_PREFIX = "```python\n"


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, c - h), min(1.0, c + h)


def behavioral(evals: list[dict[str, Any]], model: str | None, condition: str = "no_docs") -> dict[str, dict[str, Any]]:
    """Per item: old/new/hybrid rates among samples that produced code."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in evals:
        if r.get("condition", condition) != condition:
            continue
        if model and r.get("model") not in (None, model):
            continue
        groups[r["item_id"]].append(r)
    out = {}
    for item_id, rows in groups.items():
        coded = [r for r in rows if r.get("api_label") != "no_code" and r.get("exec_status") != "no_code"]
        n = len(coded)
        k_old = sum(1 for r in coded if r.get("uses_old"))
        lab = defaultdict(int)
        for r in coded:
            lab[r.get("api_label")] += 1
        n_el = sum(1 for r in coded if r.get("uses_old") or r.get("api_label") in ("old", "new", "hybrid"))
        lo, hi = wilson(k_old, n)
        slo, shi = wilson(k_old, n_el)
        out[item_id] = {
            "n_samples": len(rows),
            "n_with_code": n,
            "prior_old_rate": k_old / n if n else float("nan"),
            "prior_old_ci_low": lo,
            "prior_old_ci_high": hi,
            "old_only_rate": lab["old"] / n if n else float("nan"),
            "hybrid_rate": lab["hybrid"] / n if n else float("nan"),
            "new_rate": lab["new"] / n if n else float("nan"),
            "neither_rate": lab["neither"] / n if n else float("nan"),
            "pass_rate_no_docs": sum(1 for r in coded if r.get("passed")) / n if n else float("nan"),
            "n_elicited": n_el,
            "elicit_rate": n_el / n if n else float("nan"),
            "old_share": k_old / n_el if n_el else float("nan"),
            "old_share_ci_low": slo,
            "old_share_ci_high": shi,
            # NaN for eval files written before the field existed, not a misleading 0
            "other_stale_rate": (sum(1 for r in coded if r.get("uses_other_stale")) / n
                                 if n and any("uses_other_stale" in r for r in coded) else float("nan")),
        }
    return out


def _continuation(backend, prefix: str, full: str) -> tuple[list[int], int]:
    ids, offsets = backend.encode_with_offsets(full)
    cut = len(prefix)
    start = next((i for i, (s, e) in enumerate(offsets) if e > cut and e > s), None)
    if start is None or start == 0:
        raise ValueError("continuation produced no tokens after the prefix")
    return ids, start


def logprob_scores(backend, items: list[Item], condition: str = "no_docs") -> dict[str, dict[str, Any]]:
    tmpl = load_template(condition)
    reqs, meta = [], []
    for it in items:
        if not it.probe:
            continue
        prefix = backend.chat_text(tmpl.render(it)) + FENCE_PREFIX + it.probe["prefix"]
        for side in ("old", "new"):
            ids, start = _continuation(backend, prefix, prefix + it.probe[side])
            reqs.append(ids)
            meta.append((it.id, side, start))
    if not reqs:
        return {}
    lps = backend.token_logprobs(reqs)
    per: dict[str, dict[str, Any]] = defaultdict(dict)
    for (item_id, side, start), ids, lp in zip(meta, reqs, lps):
        cont = [x for x in lp[start:] if x is not None]
        per[item_id][side] = {"ids": ids[start:], "lps": lp[start:], "sum": sum(cont), "n": len(cont)}
    out = {}
    for item_id, d in per.items():
        o, n = d["old"], d["new"]
        k = 0
        while k < min(len(o["ids"]), len(n["ids"])) and o["ids"][k] == n["ids"][k]:
            k += 1
        first_old = o["lps"][k] if k < len(o["lps"]) else None
        first_new = n["lps"][k] if k < len(n["lps"]) else None
        logodds = o["sum"] - n["sum"]
        out[item_id] = {
            "lp_condition": condition,
            "lp_old_sum": o["sum"],
            "lp_new_sum": n["sum"],
            "n_tok_old": o["n"],
            "n_tok_new": n["n"],
            "lp_old_mean": o["sum"] / o["n"] if o["n"] else float("nan"),
            "lp_new_mean": n["sum"] / n["n"] if n["n"] else float("nan"),
            "logodds_sum": logodds,
            "logodds_mean": (o["sum"] / o["n"] - n["sum"] / n["n"]) if o["n"] and n["n"] else float("nan"),
            "logodds_first": (first_old - first_new) if first_old is not None and first_new is not None else float("nan"),
            "p_old_pairwise": 1 / (1 + math.exp(-max(-50.0, min(50.0, logodds)))),
            "diverge_at_token": k,
        }
    return out


COLUMNS = [
    "model", "item_id", "library", "kind", "cutoff_bucket",
    "n_samples", "n_with_code", "prior_old_rate", "prior_old_ci_low", "prior_old_ci_high",
    "old_only_rate", "hybrid_rate", "new_rate", "neither_rate", "pass_rate_no_docs",
    "n_elicited", "elicit_rate", "old_share", "old_share_ci_low", "old_share_ci_high", "other_stale_rate",
    "lp_condition", "lp_old_sum", "lp_new_sum", "n_tok_old", "n_tok_new", "lp_old_mean", "lp_new_mean",
    "logodds_sum", "logodds_mean", "logodds_first", "p_old_pairwise", "diverge_at_token",
]


LP_COLUMNS = COLUMNS[COLUMNS.index("lp_condition"):]
_LP_INTS = {"n_tok_old", "n_tok_new", "diverge_at_token"}


def load_logprobs(path: str, model: str) -> dict[str, dict[str, Any]]:
    """Log-prob columns from an earlier prior CSV, keyed by item_id. Refuses a CSV for another model."""
    out: dict[str, dict[str, Any]] = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            if r["model"] != model:
                raise SystemExit(f"--logprob-from {path} has rows for model {r['model']!r}, not {model!r}")
            if not r.get("lp_condition"):
                continue
            row: dict[str, Any] = {"lp_condition": r["lp_condition"]}
            for k in LP_COLUMNS[1:]:
                v = r.get(k, "")
                row[k] = (int(float(v)) if k in _LP_INTS else float(v)) if v != "" else None
            out[r["item_id"]] = row
    if not out:
        raise SystemExit(f"--logprob-from {path} has no log-prob columns")
    return out


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True, help="model key (configs/models.yaml), or a hosted model name for --evals only")
    p.add_argument("--items", nargs="+", required=True)
    p.add_argument("--evals", nargs="*", default=[], help="harness output JSONL with no-docs samples")
    p.add_argument("--condition", default="no_docs", help="condition used for both measures")
    p.add_argument("--logprob", action="store_true", help="also compute teacher-forced log-probs (open models)")
    p.add_argument("--logprob-from", help="reuse the log-prob columns of an earlier prior CSV for this model "
                   "instead of loading the model again (lets the Mac script finish all model steps before Docker starts)")
    p.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    p.add_argument("--device")
    p.add_argument("--dtype")
    p.add_argument("--out", required=True)


def main(a: argparse.Namespace) -> int:
    from .harness import read_jsonl

    items = load_items(a.items)
    evals: list[dict] = []
    for e in a.evals:
        evals.extend(read_jsonl(e))
    beh = behavioral(evals, a.model, a.condition) if evals else {}
    lp: dict[str, dict] = {}
    if a.logprob:
        from .lm import load_generation_config, load_model_config, make_backend

        backend = make_backend(a.backend, load_model_config(a.model), load_generation_config(), device=a.device, dtype=a.dtype)
        lp = logprob_scores(backend, list(items.values()), a.condition)
    elif a.logprob_from:
        lp = load_logprobs(a.logprob_from, a.model)
    if not beh and not lp:
        raise SystemExit("nothing to compute: pass --evals and/or --logprob / --logprob-from")
    rows = []
    for it in items.values():
        if it.id not in beh and it.id not in lp:
            continue
        rows.append({"model": a.model, "item_id": it.id, "library": it.library, "kind": it.kind,
                     "cutoff_bucket": it.cutoff_bucket, **beh.get(it.id, {}), **lp.get(it.id, {})})
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"wrote {len(rows)} rows to {out}")
    for r in rows:
        po = r.get("prior_old_rate")
        lo = r.get("logodds_sum")
        print(f"  {r['item_id']:28s} old_rate={'' if po is None else f'{po:.2f}':6s} logodds_sum={'' if lo is None else f'{lo:+.2f}'}")
    return 0
