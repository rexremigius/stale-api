"""Sample completions from a hosted model through OpenRouter's chat API.

    export OPENROUTER_API_KEY=...          # never written to any output
    python -m stale_api api-generate --model qwen2.5-coder-32b-api --items items/pilot items/real \
        --conditions no_docs --n 10 --out results/runs/qwen2.5-coder-32b-api/generations.jsonl --dry-run

Writes the same JSONL records as `generate`, so `eval` and `prior --evals` work unchanged.
The model key is an entry under `hosted_models` in configs/models.yaml. Its `openrouter`
block holds the provider-routing preferences (which endpoints are allowed, e.g. only
unquantized ones); a `fallback` OpenRouter entry works too.

One request per sample, because most OpenRouter providers don't support n > 1. Each
sample gets its own seed, prompt_seed(base, item, condition) + sample_idx. Providers may
ignore it, so hosted samples aren't guaranteed to be reproducible.

Every record stores the provider that actually served it and that endpoint's quantization
(from OpenRouter's public endpoint list, fetched at start).

Resume: re-running skips (item, condition, sample_idx) triples already in --out, and only
successful samples are ever written, so a rerun fills the gaps.
--dry-run prints the first request, the endpoints the routing allows and a cost estimate,
and sends nothing.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import yaml

from .generate import prompt_seed
from .items import load_items
from .lm import load_generation_config
from .paths import CONFIG_DIR
from .prompts import load_template, prompt_sha

API = "https://openrouter.ai/api/v1"
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}
TYPICAL_OUT_TOKENS = 300  # the 1.5B/7B baselines averaged 75-130 tokens; this is a safe overestimate


class FatalApiError(RuntimeError):
    """Not worth retrying: bad key (401), no credits (402), no endpoint matches the routing (404), bad request (400)."""


class RetryableApiError(RuntimeError):
    pass


def load_hosted_config(key: str) -> tuple[dict[str, Any], str, dict[str, Any]]:
    """(model config, OpenRouter model string, provider-routing preferences)."""
    cfg = yaml.safe_load((CONFIG_DIR / "models.yaml").read_text())
    hosted = cfg.get("hosted_models", {})
    if key not in hosted:
        raise SystemExit(f"unknown hosted model {key!r}; choose from: {', '.join(hosted)}")
    m = {"key": key, **hosted[key]}
    if m.get("provider") == "openrouter":
        return m, m["model"], dict(m.get("openrouter") or {})
    fb = m.get("fallback") or {}
    if fb.get("provider") == "openrouter":
        return m, fb["model"], dict(fb.get("openrouter") or {})
    raise SystemExit(f"{key} has no OpenRouter model string (provider or fallback.provider: openrouter)")


def _request(method: str, url: str, payload: dict | None = None, key: str | None = None, timeout: float = 120.0) -> dict:
    headers = {"Content-Type": "application/json", "User-Agent": "stale-api", "X-Title": "stale-api"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            msg = json.loads(e.read() or b"{}").get("error", {}).get("message", "")
        except (ValueError, AttributeError):
            msg = ""
        err = f"HTTP {e.code}: {msg or e.reason}"
        if e.code in RETRY_STATUS:
            raise RetryableApiError(err) from None
        raise FatalApiError(err) from None
    except (urllib.error.URLError, TimeoutError, ConnectionError) as e:
        raise RetryableApiError(f"network: {e}") from None
    if isinstance(body, dict) and body.get("error"):  # some provider errors arrive with HTTP 200
        e = body["error"]
        code = e.get("code") if isinstance(e, dict) else None
        msg = e.get("message") if isinstance(e, dict) else str(e)
        if isinstance(code, int) and code not in RETRY_STATUS and 400 <= code < 500:
            raise FatalApiError(f"{code}: {msg}")
        raise RetryableApiError(f"provider error {code}: {msg}")
    return body


def post_chat(payload: dict, key: str, timeout: float) -> dict:
    return _request("POST", f"{API}/chat/completions", payload, key, timeout)


def get_endpoints(slug: str) -> list[dict]:
    """Public endpoint list for a model: provider, quantization, prices, supported parameters."""
    try:
        return _request("GET", f"{API}/models/{slug}/endpoints", timeout=30).get("data", {}).get("endpoints", [])
    except (FatalApiError, RetryableApiError) as e:
        print(f"warning: couldn't fetch the endpoint list for {slug} ({e}); quantization won't be recorded")
        return []


def allowed_endpoints(endpoints: list[dict], routing: dict, needed_params: set[str]) -> list[dict]:
    """The endpoints OpenRouter may route to under these preferences (a best-effort mirror of its rules)."""
    out = []
    for e in endpoints:
        name = e.get("provider_name", "")
        if routing.get("only") and name not in routing["only"]:
            continue
        if name in (routing.get("ignore") or []):
            continue
        if routing.get("quantizations") and e.get("quantization") not in routing["quantizations"]:
            continue
        if routing.get("require_parameters") and not needed_params <= set(e.get("supported_parameters") or []):
            continue
        out.append(e)
    return out


def build_payload(slug: str, messages: list[dict], temperature: float, top_p: float, max_tokens: int,
                  seed: int, routing: dict, extra: dict | None) -> dict:
    payload: dict[str, Any] = {
        "model": slug,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "seed": seed,
        "stream": False,
    }
    if routing:
        payload["provider"] = routing
    if extra:
        payload.update(extra)
    return payload


def check_choice(body: dict) -> None:
    """A 200 reply can still carry no usable answer. Treat that as transient so it gets retried
    instead of being written as an empty sample that resume would then skip forever."""
    choices = body.get("choices") or []
    if not choices:
        raise RetryableApiError("reply had no choices")
    ch = choices[0]
    if ch.get("error") or ch.get("finish_reason") == "error":
        err = ch.get("error")
        msg = err.get("message") if isinstance(err, dict) else err
        raise RetryableApiError(f"provider failed mid-generation: {msg or 'finish_reason=error'}")


def call_with_retry(payload: dict, key: str, timeout: float, max_retries: int) -> dict:
    for attempt in range(max_retries + 1):
        try:
            body = post_chat(payload, key, timeout)
            check_choice(body)
            return body
        except RetryableApiError:
            if attempt == max_retries:
                raise
            time.sleep(min(60.0, 2.0 ** attempt) * (0.5 + random.random()))
    raise AssertionError("unreachable")


def parse_response(body: dict) -> dict[str, Any]:
    ch = (body.get("choices") or [{}])[0]
    msg = ch.get("message") or {}
    usage = body.get("usage") or {}
    return {
        "completion": msg.get("content") or "",
        "finish_reason": ch.get("finish_reason"),
        "native_finish_reason": ch.get("native_finish_reason"),
        "n_tokens": usage.get("completion_tokens"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "provider": body.get("provider"),
        "served_model": body.get("model"),
        "generation_id": body.get("id"),
    }


def _done(out: Path) -> set[tuple[str, str, int]]:
    if not out.exists():
        return set()
    done = set()
    for line in out.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            done.add((r["item_id"], r["condition"], int(r["sample_idx"])))
    return done


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True, help="key under hosted_models in configs/models.yaml")
    p.add_argument("--items", nargs="+", required=True)
    p.add_argument("--conditions", nargs="+", default=["no_docs"])
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, help="samples per prompt (default: configs/generation.yaml)")
    p.add_argument("--temperature", type=float)
    p.add_argument("--top-p", type=float)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--limit", type=int, help="first N items only (smoke tests)")
    p.add_argument("--workers", type=int, default=4, help="requests in flight")
    p.add_argument("--timeout", type=float, default=180.0, help="seconds per request")
    p.add_argument("--max-retries", type=int, default=6)
    p.add_argument("--dry-run", action="store_true", help="show the plan and a cost estimate; send nothing")


def _cost_line(label: str, endpoints: list[dict], prompt_tok: int, out_tok: int) -> str:
    if not endpoints:
        return f"  {label}: unknown (no endpoint prices)"
    worst = max(endpoints, key=lambda e: float(e["pricing"]["prompt"]) * prompt_tok + float(e["pricing"]["completion"]) * out_tok)
    usd = float(worst["pricing"]["prompt"]) * prompt_tok + float(worst["pricing"]["completion"]) * out_tok
    return f"  {label}: about ${usd:.2f} (priciest allowed endpoint, {worst.get('provider_name')})"


def main(a: argparse.Namespace) -> int:
    gen = load_generation_config()
    mcfg, slug, routing = load_hosted_config(a.model)
    n = a.n or gen["n_samples"]
    temperature = gen["temperature"] if a.temperature is None else a.temperature
    top_p = a.top_p or gen["top_p"]
    max_tokens = a.max_tokens or gen["max_tokens"]
    base_seed = gen["seed"] if a.seed is None else a.seed
    extra = mcfg.get("request_extra") or (mcfg.get("fallback") or {}).get("request_extra")

    items = list(load_items(a.items).values())
    if a.limit:
        items = items[: a.limit]
    templates = [load_template(c) for c in a.conditions]
    out = Path(a.out)
    done = _done(out)
    jobs = []
    for t in templates:
        for it in items:
            msgs = t.render(it)
            pseed = prompt_seed(base_seed, it.id, t.condition)
            for k in range(n):
                if (it.id, t.condition, k) not in done:
                    jobs.append((it, t, msgs, k, pseed))

    endpoints = get_endpoints(slug)
    needed = {"temperature", "top_p", "max_tokens", "seed"}
    allowed = allowed_endpoints(endpoints, routing, needed) if endpoints else []
    quant = {e.get("provider_name"): e.get("quantization") for e in endpoints}
    print(f"{a.model} -> {slug}: {len(jobs)} requests to send ({len(done)} samples already in {out})")
    if endpoints:
        print(f"routing {routing or '{}'} allows {len(allowed)} of {len(endpoints)} endpoints: "
              + ", ".join(f"{e.get('provider_name')} ({e.get('quantization')})" for e in allowed))
        if not allowed:
            print("warning: no endpoint matches; OpenRouter will reject these requests")

    if a.dry_run:
        if jobs:
            it, t, msgs, k, pseed = jobs[0]
            print("first request:")
            print(json.dumps(build_payload(slug, msgs, temperature, top_p, max_tokens, pseed + k, routing, extra), indent=2)[:3000])
            prompt_tok = sum(sum(len(m["content"]) for m in j[2]) // 3 for j in jobs)  # ~3 chars per token, generous
            print(f"cost estimate for {len(jobs)} requests (~{prompt_tok:,} prompt tokens):")
            print(_cost_line(f"typical ({TYPICAL_OUT_TOKENS} output tokens each)", allowed, prompt_tok, TYPICAL_OUT_TOKENS * len(jobs)))
            print(_cost_line(f"worst case ({max_tokens} output tokens each)", allowed, prompt_tok, max_tokens * len(jobs)))
        return 0
    if not jobs:
        print("nothing to do: every sample is already there")
        return 0
    key = os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise SystemExit("set OPENROUTER_API_KEY first (it is never written to any output)")

    out.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()
    written = failed = 0
    providers: dict[str, int] = {}

    def run(job):
        it, t, msgs, k, pseed = job
        body = call_with_retry(build_payload(slug, msgs, temperature, top_p, max_tokens, pseed + k, routing, extra),
                               key, a.timeout, a.max_retries)
        return job, parse_response(body)

    with ThreadPoolExecutor(max_workers=a.workers) as pool, out.open("a", encoding="utf-8") as f:
        futures = [pool.submit(run, j) for j in jobs]
        try:
            for fut in as_completed(futures):
                try:
                    (it, t, msgs, k, pseed), r = fut.result()
                except RetryableApiError as e:
                    failed += 1
                    print(f"  gave up on one sample after {a.max_retries} retries: {e}")
                    continue
                rec = {
                    "item_id": it.id,
                    "model": a.model,
                    "hf_id": mcfg.get("hf_id"),
                    "revision": None,  # hosted weights can't be pinned; provider + date are recorded instead
                    "condition": t.condition,
                    "sample_idx": k,
                    "completion": r["completion"],
                    "finish_reason": r["finish_reason"],
                    "n_tokens": r["n_tokens"],
                    "prompt_sha": prompt_sha(msgs),
                    "sampling": {"n": n, "temperature": temperature, "top_p": top_p, "max_tokens": max_tokens,
                                 "seed": base_seed, "prompt_seed": pseed, "sample_seed": pseed + k},
                    "chat_template_kwargs": {},
                    "backend": {"backend": "openrouter", "model": slug, "routing": routing,
                                "provider": r["provider"], "quantization": quant.get(r["provider"]),
                                "served_model": r["served_model"], "generation_id": r["generation_id"],
                                "native_finish_reason": r["native_finish_reason"], "prompt_tokens": r["prompt_tokens"]},
                    "created": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                with lock:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    written += 1
                    providers[str(r["provider"])] = providers.get(str(r["provider"]), 0) + 1
                    if written % 50 == 0:
                        print(f"  {written}/{len(jobs)} samples", flush=True)
        except FatalApiError as e:
            for fu in futures:
                fu.cancel()
            print(f"stopped: {e}. {written} samples were saved; fix the problem and rerun to continue.")
            return 1
    print(f"wrote {written} samples to {out}; served by {providers}")
    if failed:
        print(f"{failed} samples failed after retries; rerun the same command to fill them in")
        return 1
    return 0
