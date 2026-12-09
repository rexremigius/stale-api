"""Command line interface: `python -m stale_api <command>` or `stale-api <command>`."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from .sandbox import SandboxConfig


def _sandbox_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("sandbox")
    g.add_argument("--no-docker", action="store_true", help="run on the host Python (development only, NOT for results)")
    g.add_argument("--workers", type=int, default=4, help="containers in parallel")
    g.add_argument("--batch-size", type=int, default=25, help="jobs per container")
    g.add_argument("--timeout", type=float, default=30.0, help="per-job timeout in seconds")
    g.add_argument("--memory", default="1g")
    g.add_argument("--docker", default="docker", help="docker binary")


def _cfg(a: argparse.Namespace) -> SandboxConfig:
    return SandboxConfig(
        docker=a.docker, memory=a.memory, job_timeout_s=a.timeout,
        batch_size=a.batch_size, workers=a.workers, use_docker=not a.no_docker,
    )


def cmd_validate(a: argparse.Namespace) -> int:
    from .envs import Env
    from .items import load_items

    items = load_items(a.items)
    envs = Counter(Env(i.pins).key for i in items.values())
    for i in items.values():
        flag = "  (patterns derived from text: add explicit *_api_patterns)" if i.patterns_derived else ""
        print(f"{i.id:32s} env={Env(i.pins).key} {' '.join(i.pins)}{flag}")
    print(f"\n{len(items)} items OK, {len(envs)} environment(s)")
    return 0


def cmd_build_envs(a: argparse.Namespace) -> int:
    from .envs import Env, ensure_image
    from .items import load_items

    items = load_items(a.items)
    for env in sorted({Env(i.pins) for i in items.values()}, key=lambda e: e.key):
        print(f"building {env.tag}  ({env.describe()}) ...", flush=True)
        ensure_image(env, a.docker, rebuild=a.rebuild)
        print(f"  ok, lock: {env.lock_path}")
    return 0


def cmd_check_items(a: argparse.Namespace) -> int:
    from .harness import check_items
    from .items import load_items

    rows = check_items(load_items(a.items), _cfg(a))
    w = max([len(r["item_id"]) for r in rows] + [8])
    print(f"{'item':{w}s}  new_ok  old API shows up as          warned  exception")
    for r in rows:
        print(f"{r['item_id']:{w}s}  {str(r['new_ok']):6s}  {str(r['old_failure_mode']):28s}  {str(r['old_warned']):6s}  {r['old_exc'] or ''}")
        for p in r["problems"]:
            print(f"{'':{w}s}    - {p}")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rows, indent=2) + "\n")
        print(f"\nwrote {a.out}")
    return 0 if all(r["ok"] for r in rows) else 1


def cmd_check_removed_apis(a: argparse.Namespace) -> int:
    from .items import load_items
    from .removed_apis import verify

    rows = verify(load_items(a.items), a.docker)
    bad = [r for r in rows if not r["ok"]]
    w = max(len(r["api"]) for r in rows)
    for r in rows:
        print(f"{r['library']:10s} {r['api']:{w}s}  {'ok' if r['ok'] else 'FAIL'}")
        for prob in r["problems"]:
            print(f"{'':10s}   - {prob}")
    print(f"\n{len(rows) - len(bad)}/{len(rows)} entries verified")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(rows, indent=2) + "\n")
        print(f"wrote {a.out}")
    return 0 if not bad else 1


def cmd_eval(a: argparse.Namespace) -> int:
    from .harness import evaluate, read_jsonl, write_jsonl
    from .items import load_items

    items = load_items(a.items)
    gens = []
    for g in a.generations:
        gens.extend(read_jsonl(g))
    if a.limit:
        gens = gens[: a.limit]
    recs = evaluate(items, gens, _cfg(a), keep_code=not a.drop_code, progress=True)
    write_jsonl(a.out, recs)
    c = Counter(r["failure_mode"] for r in recs)
    print(f"wrote {len(recs)} records to {a.out}")
    for k, v in c.most_common():
        print(f"  {k:20s} {v}")
    return 0


def cmd_eval_one(a: argparse.Namespace) -> int:
    from .harness import evaluate_one

    text = Path(a.completion).read_text() if a.completion != "-" else sys.stdin.read()
    rec = evaluate_one(a.item, text, _cfg(a))
    print(json.dumps(rec, indent=2, default=str))
    return 0


def cmd_generate(a: argparse.Namespace) -> int:
    from .generate import main as gen_main

    return gen_main(a)


def cmd_api_generate(a: argparse.Namespace) -> int:
    from .api_generate import main as api_main

    return api_main(a)


def cmd_gemini_generate(a: argparse.Namespace) -> int:
    from .gemini_generate import main as gemini_main

    return gemini_main(a)


def cmd_error_analysis(a: argparse.Namespace) -> int:
    from .error_analysis import main as ea_main

    return ea_main(a)


def cmd_verify_models(a: argparse.Namespace) -> int:
    from .verify_models import main as vm_main

    return vm_main(a)


def cmd_prior(a: argparse.Namespace) -> int:
    from .prior import main as prior_main

    return prior_main(a)


def cmd_analyze(a: argparse.Namespace) -> int:
    from .analysis import main as analysis_main

    return analysis_main(a)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="stale-api", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("validate", help="schema-check items and list their environments")
    p.add_argument("items", nargs="+")
    p.set_defaults(func=cmd_validate)

    p = sub.add_parser("build-envs", help="build (and lock) one sandbox image per pinned environment")
    p.add_argument("items", nargs="+")
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--docker", default="docker")
    p.set_defaults(func=cmd_build_envs)

    p = sub.add_parser("check-items", help="run reference_new / reference_old for each item")
    p.add_argument("items", nargs="+")
    p.add_argument("--out", help="write the check table as JSON")
    _sandbox_args(p)
    p.set_defaults(func=cmd_check_items)

    p = sub.add_parser("check-removed-apis", help="verify configs/removed_apis.yaml against every pinned image")
    p.add_argument("items", nargs="+", help="items whose pinned environments to check in")
    p.add_argument("--out", default="results/removed_api_checks.json")
    p.add_argument("--docker", default="docker")
    p.set_defaults(func=cmd_check_removed_apis)

    p = sub.add_parser("eval", help="evaluate generation JSONL files")
    p.add_argument("--items", nargs="+", required=True)
    p.add_argument("--generations", nargs="+", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int)
    p.add_argument("--drop-code", action="store_true", help="don't copy extracted code into the output")
    _sandbox_args(p)
    p.set_defaults(func=cmd_eval)

    p = sub.add_parser("eval-one", help="evaluate one completion file against one item")
    p.add_argument("item")
    p.add_argument("completion", help="path to a text file with the raw model output, or - for stdin")
    _sandbox_args(p)
    p.set_defaults(func=cmd_eval_one)

    from .api_generate import add_args as api_args
    from .error_analysis import add_args as ea_args
    from .gemini_generate import add_args as gemini_args
    from .generate import add_args as gen_args
    from .prior import add_args as prior_args
    from .verify_models import add_args as vm_args

    p = sub.add_parser("generate", help="sample completions from an open model (vLLM or HF)")
    gen_args(p)
    p.set_defaults(func=cmd_generate)

    p = sub.add_parser("api-generate", help="sample completions from a hosted model through OpenRouter")
    api_args(p)
    p.set_defaults(func=cmd_api_generate)

    p = sub.add_parser("gemini-generate", help="sample completions from the Gemini API (Gemma 4 31B, Gemini Flash-Lite)")
    gemini_args(p)
    p.set_defaults(func=cmd_gemini_generate)

    p = sub.add_parser("verify-models", help="check every model id / revision in configs/models.yaml against the live services")
    vm_args(p)
    p.set_defaults(func=cmd_verify_models)

    p = sub.add_parser("error-analysis", help="failure tables and manual-review sheets from eval JSONL")
    ea_args(p)
    p.set_defaults(func=cmd_error_analysis)

    p = sub.add_parser("prior", help="prior strength: no-docs old-API rate + log-prob of the old call")
    prior_args(p)
    p.set_defaults(func=cmd_prior)

    p = sub.add_parser("analyze", help="tables and figures: adherence vs prior strength, silent vs hard")
    p.add_argument("--evals", nargs="+", required=True, help="harness output JSONL (all models, all conditions)")
    p.add_argument("--prior", nargs="+", required=True, help="prior_strength CSV(s)")
    p.add_argument("--logprobs", nargs="*", default=[],
                   help="per-condition `prior --logprob` CSVs (logprob_<condition>.csv), for the log-odds shift tables")
    p.add_argument("--out-dir", default="results/analysis")
    p.add_argument("--baseline-condition", default="no_docs")
    p.set_defaults(func=cmd_analyze)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
