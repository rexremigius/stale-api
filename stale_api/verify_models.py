"""Check every model identifier in configs/models.yaml against the live services, and save the evidence.

    python -m stale_api verify-models                       # writes results/model_check.json
    GEMINI_API_KEY=... python -m stale_api verify-models    # also checks the Gemini API model ids

What is checked:
  open models      Hugging Face: the pinned `revision` exists for `hf_id` and resolves to that exact commit
                   (public API, no token needed for these ungated repos)
  google-ai-studio Gemini API models.get: the model code exists, supports generateContent, and (for
                   entries with `batch: true`) batchGenerateContent; records its version and token limits.
                   Needs GEMINI_API_KEY; skipped (not failed) without one.
  openrouter       public endpoint list for the slug (the entry itself or its `fallback`): at least one
                   endpoint passes the entry's routing preferences; records each endpoint's provider and
                   quantization, and whether it lists `reasoning` when request_extra sends it.

The proposal feedback asked us to verify the exact hosted identifiers. A dated JSON from this command is
that verification in a form anyone can rerun before a run starts (docs/API_RUNS.md §5). Exit status 1 if any
identifier fails.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

import yaml

from .api_generate import allowed_endpoints
from .paths import CONFIG_DIR

HF = "https://huggingface.co/api/models"
GEMINI = "https://generativelanguage.googleapis.com/v1beta"
OPENROUTER = "https://openrouter.ai/api/v1"
NEEDED = {"temperature", "top_p", "max_tokens", "seed"}


class Missing(Exception):
    """The service says the identifier does not exist (404) or is refused (400/403)."""


def http_get(url: str, headers: dict | None = None, timeout: float = 30.0) -> dict:
    req = urllib.request.Request(url, headers={"User-Agent": "stale-api", **(headers or {})})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        if e.code in (400, 403, 404):
            raise Missing(f"HTTP {e.code}") from None
        raise


def check_hf(m: dict, get: Callable) -> dict:
    out = {"service": "huggingface", "id": m["hf_id"], "revision": m.get("revision")}
    try:
        info = get(f"{HF}/{m['hf_id']}/revision/{m['revision']}")
    except Missing as e:
        return {**out, "ok": False, "error": f"{e}: repo or revision not found"}
    sha = info.get("sha")
    return {**out, "ok": sha == m["revision"], "resolved_sha": sha, "gated": info.get("gated"),
            "last_modified": info.get("lastModified"),
            **({} if sha == m["revision"] else {"error": "revision resolves to a different commit"})}


def check_gemini(m: dict, get: Callable, key: str | None) -> dict:
    out = {"service": "gemini-api", "id": m["model"]}
    if not key:
        return {**out, "ok": None, "skipped": "set GEMINI_API_KEY to check this id"}
    try:
        info = get(f"{GEMINI}/models/{m['model']}", {"x-goog-api-key": key})
    except Missing as e:
        return {**out, "ok": False, "error": f"{e}: model code not found"}
    methods = set(info.get("supportedGenerationMethods") or [])
    problems = []
    if "generateContent" not in methods:
        problems.append("no generateContent")
    if m.get("batch") and "batchGenerateContent" not in methods:
        problems.append("config says batch: true but batchGenerateContent is not listed")
    return {**out, "ok": not problems, "name": info.get("name"), "version": info.get("version"),
            "display_name": info.get("displayName"), "input_token_limit": info.get("inputTokenLimit"),
            "output_token_limit": info.get("outputTokenLimit"), "thinking": info.get("thinking"),
            "methods": sorted(methods), **({"error": "; ".join(problems)} if problems else {})}


def check_openrouter(slug: str, routing: dict, extra: dict | None, get: Callable) -> dict:
    out = {"service": "openrouter", "id": slug, "routing": routing}
    try:
        data = get(f"{OPENROUTER}/models/{slug}/endpoints").get("data") or {}
    except Missing as e:
        return {**out, "ok": False, "error": f"{e}: slug not found"}
    eps = data.get("endpoints") or []
    allowed = allowed_endpoints(eps, routing, NEEDED)
    want_reasoning = bool((extra or {}).get("reasoning"))
    rows = [{"provider": e.get("provider_name"), "quantization": e.get("quantization"),
             "allowed": e in allowed, "has_seed": "seed" in (e.get("supported_parameters") or []),
             "has_reasoning": "reasoning" in (e.get("supported_parameters") or [])} for e in eps]
    problems = []
    if not eps:
        problems.append("slug has no endpoints")
    elif not allowed:
        problems.append("no endpoint passes the routing preferences")
    if want_reasoning and allowed and not any("reasoning" in (e.get("supported_parameters") or []) for e in allowed):
        problems.append("request_extra sends `reasoning` but no allowed endpoint lists it")
    return {**out, "ok": not problems, "endpoints": rows, **({"error": "; ".join(problems)} if problems else {})}


def _guard(fn: Callable[[], dict], service: str, ident: str) -> dict:
    """A network failure says nothing about the identifier: report it as unchecked, not as wrong."""
    try:
        return fn()
    except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as e:
        return {"service": service, "id": ident, "ok": None, "skipped": f"unreachable: {e}"}


def verify(cfg: dict, get: Callable = http_get, gemini_key: str | None = None) -> list[dict]:
    rows = []
    for key, m in (cfg.get("open_models") or {}).items():
        rows.append({"model": key, **_guard(lambda: check_hf(m, get), "huggingface", m["hf_id"])})
    for key, m in (cfg.get("hosted_models") or {}).items():
        routes = [m] + ([m["fallback"]] if m.get("fallback") else [])
        for i, r in enumerate(routes):
            role = "primary" if i == 0 else "fallback"
            if r.get("provider") == "google-ai-studio":
                res = _guard(lambda: check_gemini({**m, **r}, get, gemini_key), "gemini-api", r["model"])
            elif r.get("provider") == "openrouter":
                res = _guard(lambda: check_openrouter(r["model"], dict(r.get("openrouter") or {}), r.get("request_extra"), get),
                             "openrouter", r["model"])
            else:
                res = {"service": r.get("provider"), "id": r.get("model"), "ok": None, "skipped": "unknown provider"}
            rows.append({"model": key, "route": role, **res})
    return rows


def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", default=str(CONFIG_DIR / "models.yaml"))
    p.add_argument("--out", default="results/model_check.json")
    p.add_argument("--only", nargs="*", help="model keys to check (default: all)")


def main(a: argparse.Namespace) -> int:
    cfg = yaml.safe_load(Path(a.config).read_text())
    if a.only:
        for sec in ("open_models", "hosted_models"):
            cfg[sec] = {k: v for k, v in (cfg.get(sec) or {}).items() if k in a.only}
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    rows = verify(cfg, gemini_key=key)
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps({"checked": stamp, "config": a.config, "results": rows}, indent=2) + "\n")
    for r in rows:
        status = {True: "ok  ", False: "FAIL", None: "skip"}[r["ok"]]
        detail = r.get("error") or r.get("skipped") or r.get("version") or r.get("resolved_sha", "")[:12] or \
            ", ".join(f"{e['provider']} ({e['quantization']})" for e in r.get("endpoints", []) if e["allowed"])
        print(f"{status} {r['model']:24s} {r.get('route', 'open'):8s} {r['service']:12s} {r['id']:40s} {detail}")
    print(f"\nwrote {a.out} ({stamp})")
    if any(str(r.get("skipped", "")).startswith("unreachable") for r in rows):
        print("some services were unreachable: those ids are NOT verified; rerun with network access")
    return 1 if any(r["ok"] is False for r in rows) else 0
