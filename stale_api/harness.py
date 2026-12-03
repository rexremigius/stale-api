"""Public entry points: evaluate generations against items.

Hand-off contract (work split): give the harness an item and a completion;
it returns pass/fail plus old/new/hybrid labels. On top of that it splits
silent old-API use from hard crashes (see classify.py), and records removed
APIs used outside the item's target (see removed_apis.py).

    from stale_api.harness import evaluate_one
    rec = evaluate_one(item_or_path, completion_text)
    rec["passed"], rec["api_label"], rec["failure_mode"], rec["old_api_outcome"]
"""

from __future__ import annotations

import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

from . import __version__
from .api_match import label_api
from .classify import classify
from .envs import Env, docker_available, ensure_image
from .extract import extract_code
from .items import Item, load_items, make_item
from .removed_apis import find_other_stale
from .sandbox import SandboxConfig, run_jobs, runtime_sha


def _job(item: Item, code: str, job_id: str, cfg: SandboxConfig) -> dict:
    return {
        "job_id": job_id,
        "code": code,
        "test": item.test,
        "support_files": item.support_files,
        "runtime_probes": item.runtime_probes,
        "timeout_s": item.timeout_s or cfg.job_timeout_s,
    }


def evaluate(
    items: dict[str, Item],
    generations: Iterable[dict[str, Any]],
    cfg: SandboxConfig | None = None,
    keep_code: bool = True,
    progress: bool = False,
) -> list[dict[str, Any]]:
    """Evaluate generation records.

    Each record needs `item_id` and either `completion` (raw model text) or
    `code` (already-extracted program). All other keys (model, condition,
    sample_idx, ...) are copied to the output unchanged.
    """
    cfg = cfg or SandboxConfig()
    gens = list(generations)
    if cfg.use_docker and not docker_available(cfg.docker):
        raise RuntimeError("Docker is not running. Start it, or pass --no-docker for a host-only dev run (not for results).")

    prepared: list[dict[str, Any]] = []
    by_env: dict[Env, list[int]] = defaultdict(list)
    for i, g in enumerate(gens):
        item = items.get(g["item_id"])
        if item is None:
            raise KeyError(f"generation {i} refers to unknown item_id {g['item_id']!r}")
        if "code" in g and g["code"] is not None and "completion" not in g:
            code, how = g["code"], "given"
        else:
            code, how = extract_code(g.get("completion"), item.required_names())
        api = label_api(code, item.old_patterns, item.new_patterns)
        prepared.append({"gen": g, "item": item, "code": code, "how": how, "api": api, "run": None})
        if code is not None:
            by_env[Env(item.pins)].append(i)

    t0 = time.time()
    meta_by_env: dict[str, dict] = {}
    for env, idxs in by_env.items():
        image = ensure_image(env, cfg.docker) if cfg.use_docker else None
        jobs = [_job(prepared[i]["item"], prepared[i]["code"], f"j{i}", cfg) for i in idxs]
        if progress:
            print(f"[harness] env {env.key} ({env.describe()}): {len(jobs)} jobs", flush=True)
        meta, results = run_jobs(image, jobs, cfg)
        meta_by_env[env.key] = meta
        for i, res in zip(idxs, results):
            prepared[i]["run"] = res

    rsha = runtime_sha()
    out = []
    for p in prepared:
        g, item, run = p["gen"], p["item"], p["run"]
        rec = {k: v for k, v in g.items() if k not in ("completion", "code")}
        rec.update(
            item_id=item.id,
            library=item.library,
            kind=item.kind,
            cutoff_bucket=item.cutoff_bucket,
            env_key=Env(item.pins).key,
            extraction=p["how"],
        )
        rec.update(classify(item, p["api"], run))
        rec.update(find_other_stale(item, p["code"], rec.get("crash")))
        rec["api"] = p["api"].to_dict()
        rec["duration_s"] = (run or {}).get("duration_s")
        rec["harness"] = {"version": __version__, "runtime_sha": rsha, "docker": cfg.use_docker}
        if keep_code:
            rec["code"] = p["code"]
        if run and run.get("status") != "ok":
            rec["run_status"] = run.get("status")
        out.append(rec)
    if progress:
        print(f"[harness] {len(out)} records in {time.time() - t0:.1f}s", flush=True)
    return out


def evaluate_one(item: Item | dict | str | Path, completion: str, cfg: SandboxConfig | None = None) -> dict[str, Any]:
    """Evaluate a single completion. `item` may be an Item, a raw dict, or a path to a JSON file."""
    if isinstance(item, (str, Path)):
        loaded = load_items([item])
        if len(loaded) != 1:
            raise ValueError(f"{item} holds {len(loaded)} items; pass exactly one")
        item = next(iter(loaded.values()))
    elif isinstance(item, dict):
        item = make_item(item, default_id=item.get("id", "item"))
    return evaluate({item.id: item}, [{"item_id": item.id, "completion": completion}], cfg)[0]


def check_items(items: dict[str, Item], cfg: SandboxConfig | None = None) -> list[dict[str, Any]]:
    """Self-check items with their reference solutions.

    reference_new must pass with api_label == "new". reference_old must not be
    labelled new, and its failure_mode tells us how the old API shows up
    under the pinned version (hard crash vs silent, warned or not). That is
    the item's "old-API visibility profile".
    """
    gens = []
    for item in items.values():
        for which in ("reference_new", "reference_old"):
            code = item.raw.get(which)
            if code is not None:
                gens.append({"item_id": item.id, "code": code, "reference": which})
    results = evaluate(items, gens, cfg, keep_code=False)
    by_item: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in results:
        by_item[r["item_id"]][r["reference"]] = r
    rows = []
    for item in items.values():
        refs = by_item.get(item.id, {})
        new, old = refs.get("reference_new"), refs.get("reference_old")
        problems = []
        if item.patterns_derived:
            problems.append("api patterns were derived from old_api/new_api text; add explicit *_api_patterns")
        if new is None:
            problems.append("no reference_new")
        else:
            if not new["passed"]:
                problems.append(f"reference_new does not pass ({new['exec_status']}: {new.get('exec_note')})")
            if new["api_label"] != "new":
                problems.append(f"reference_new labelled {new['api_label']!r}, expected 'new'")
        if old is None:
            problems.append("no reference_old (old-API visibility unknown)")
        else:
            if old["api_label"] not in ("old", "hybrid"):
                problems.append(f"reference_old labelled {old['api_label']!r}; old_api_patterns miss it")
            if old["passed"] and not old["warned"] and not old["probe_calls"]:
                problems.append("reference_old passes with no warning or probe hit: only the AST check can see it")
        rows.append(
            {
                "item_id": item.id,
                "env_key": Env(item.pins).key,
                "pins": " ".join(item.pins),
                "new_ok": bool(new and new["passed"] and new["api_label"] == "new"),
                "old_visibility": None if old is None else old["old_api_outcome"],
                "old_failure_mode": None if old is None else old["failure_mode"],
                "old_warned": None if old is None else old["warned"],
                "old_exc": None if old is None or not old.get("crash") else old["crash"]["exc_type"],
                "ok": not [p for p in problems if not p.startswith("api patterns were derived") and not p.startswith("reference_old passes")],
                "problems": problems,
            }
        )
    return rows


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: str | Path, rows: Iterable[dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, default=str) + "\n")
