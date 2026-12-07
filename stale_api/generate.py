"""Sample completions from an open model for every (item, condition).

    python -m stale_api generate --model qwen2.5-coder-7b --items items/ \
        --conditions no_docs full_docs_top --backend vllm \
        --out results/generations/qwen2.5-coder-7b.jsonl

Output: one JSON line per sample:
  item_id, model, hf_id, revision, condition, sample_idx, completion,
  finish_reason, n_tokens, prompt_sha, sampling{...}, backend{...}, created

Re-running with the same --out skips (item, condition) pairs that already
have all their samples, so an interrupted run can pick up where it stopped.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

from .items import load_items
from .lm import load_generation_config, load_model_config, make_backend
from .prompts import load_template, prompt_sha


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True, help="key in configs/models.yaml (open_models)")
    p.add_argument("--items", nargs="+", required=True)
    p.add_argument("--conditions", nargs="+", default=["no_docs"], help="prompt template names (prompts/<name>.yaml) or paths")
    p.add_argument("--backend", choices=["vllm", "hf"], default="vllm")
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, help="samples per prompt (default: configs/generation.yaml)")
    p.add_argument("--temperature", type=float)
    p.add_argument("--top-p", type=float)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--tensor-parallel", type=int, default=1)
    p.add_argument("--dtype")
    p.add_argument("--device", help="hf backend only: cuda / mps / cpu")
    p.add_argument("--max-model-len", type=int)
    p.add_argument("--limit", type=int, help="first N items only (smoke tests)")
    p.add_argument("--chunk", type=int, default=64, help="prompts per write (resume granularity)")


def _existing(out: Path, n: int, conditions: set[str] | None = None) -> set[tuple[str, str]]:
    """Keys that already have n samples. Rows of keys with fewer are removed (rerun cleanly).

    Only keys of the conditions being generated are pruned: the same file can hold no-docs at
    10 samples and docs conditions at 5, and a no-docs rerun must not delete the docs rows.
    """
    if not out.exists():
        return set()
    rows = [json.loads(line) for line in out.read_text().splitlines() if line.strip()]
    counts: dict[tuple[str, str], int] = {}
    for r in rows:
        k = (r["item_id"], r["condition"])
        counts[k] = counts.get(k, 0) + 1
    partial = {k for k, c in counts.items() if c < n and (conditions is None or k[1] in conditions)}
    if partial:
        keep = [r for r in rows if (r["item_id"], r["condition"]) not in partial]
        out.write_text("".join(json.dumps(r) + "\n" for r in keep))
        print(f"removed {len(rows) - len(keep)} rows of {len(partial)} incomplete (item, condition) pairs")
    return {k for k, c in counts.items() if c >= n}


def prompt_seed(base: int, item_id: str, condition: str) -> int:
    """Seed that depends only on (item, condition), so resumed or reordered runs draw the same samples."""
    return base + int(hashlib.sha256(f"{item_id}|{condition}".encode()).hexdigest()[:7], 16)


def main(a: argparse.Namespace) -> int:
    gen = load_generation_config()
    mcfg = load_model_config(a.model)
    n = a.n or gen["n_samples"]
    temperature = gen["temperature"] if a.temperature is None else a.temperature
    top_p = a.top_p or gen["top_p"]
    max_tokens = a.max_tokens or gen["max_tokens"]
    seed = gen["seed"] if a.seed is None else a.seed

    items = list(load_items(a.items).values())
    if a.limit:
        items = items[: a.limit]
    templates = [load_template(c) for c in a.conditions]
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = _existing(out, n, {t.condition for t in templates})

    todo = []
    for t in templates:
        for it in items:
            if (it.id, t.condition) not in done:
                todo.append((it, t, t.render(it)))
    if not todo:
        print("nothing to do: every (item, condition) already has its samples")
        return 0
    print(f"{a.model}: {len(todo)} prompts x {n} samples ({len(done)} already done)")

    backend = make_backend(a.backend, mcfg, gen, tensor_parallel=a.tensor_parallel, dtype=a.dtype,
                           max_model_len=a.max_model_len, device=a.device, seed=seed)
    created = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    binfo = backend.info()
    written = 0
    for start in range(0, len(todo), a.chunk):
        chunk = todo[start : start + a.chunk]
        prompts = [backend.chat_text(msgs) for _, _, msgs in chunk]
        seeds = [prompt_seed(seed, it.id, t.condition) for it, t, _ in chunk]
        results = backend.sample(prompts, n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seeds=seeds)
        with out.open("a", encoding="utf-8") as f:  # append per chunk so a crash loses at most one chunk
            for (it, t, msgs), samples, pseed in zip(chunk, results, seeds):
                for k, s in enumerate(samples):
                    f.write(json.dumps({
                        "item_id": it.id,
                        "model": a.model,
                        "hf_id": mcfg["hf_id"],
                        "revision": mcfg.get("revision"),
                        "condition": t.condition,
                        "sample_idx": k,
                        "completion": s.text,
                        "finish_reason": s.finish_reason,
                        "n_tokens": s.n_tokens,
                        "prompt_sha": prompt_sha(msgs),
                        "sampling": {"n": n, "temperature": temperature, "top_p": top_p, "max_tokens": max_tokens, "seed": seed, "prompt_seed": pseed},
                        "chat_template_kwargs": mcfg.get("chat_template_kwargs") or {},
                        "backend": binfo,
                        "created": created,
                    }) + "\n")
                    written += 1
        print(f"  {min(start + a.chunk, len(todo))}/{len(todo)} prompts done", flush=True)
    print(f"wrote {written} samples to {out}")
    return 0
