"""Sample completions from Google's Gemini API (AI Studio): Gemma 4 31B and Gemini 3.1 Flash-Lite.

    export GEMINI_API_KEY=...            # never written to any output
    python -m stale_api gemini-generate --model gemini-3.1-flash-lite --preflight          # 3 tiny requests
    python -m stale_api gemini-generate --model gemma-4-31b-api --items items/pilot items/real items/synthetic \
        --conditions no_docs --n 10 --out results/runs/gemma-4-31b-api/generations.jsonl --dry-run
    python -m stale_api gemini-generate --model gemini-3.1-flash-lite --batch ...           # Batch API, 50% price

Writes the same JSONL records as `generate` and `api-generate` (item_id, model, condition, sample_idx,
completion, ...), so `eval` and `prior --evals` work unchanged. Prompts come from
`load_template(c).render(item)`, exactly as for the open models.

Request settings (checked against ai.google.dev on 2026-11-30, see docs/API_RUNS.md):
  - the system prompt goes in `systemInstruction` (documented for Gemma 4 on the Gemini API too);
    --fold-system puts it at the top of the user turn instead, if a model refuses system instructions
  - generationConfig: temperature, topP, maxOutputTokens, seed (int32), candidateCount=1 and
    thinkingConfig.thinkingLevel from configs/models.yaml ("minimal": off for Gemma 4, the floor for Flash-Lite)
  - maxOutputTokens includes thinking tokens, so each record stores thoughtsTokenCount

One request per sample, each with its own seed prompt_seed(base, item, condition) + sample_idx, like
api-generate. Whether the service honours the seed is checked by --preflight, not assumed.

Interactive mode: --workers requests in flight, --rpm caps the request rate (free-tier limits),
429/5xx are retried with backoff. Resume skips (item, condition, sample_idx) already in --out.

Batch mode (--batch): requests go out as inline batch jobs (< --batch-max-mb each, under the 20 MB
inline limit). Batch creation is not idempotent, so the job names are saved to <out>.batches.json
right after each submit; a rerun polls and collects those jobs instead of submitting them again.
Requests that fail inside a batch are not written, so a later run resubmits only those.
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

API = "https://generativelanguage.googleapis.com/v1beta"
RETRY_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}
FINISH = {"STOP": "stop", "MAX_TOKENS": "length"}
TERMINAL = ("SUCCEEDED", "FAILED", "CANCELLED", "EXPIRED")  # JOB_STATE_* in the docs, BATCH_STATE_* seen live
INT32_MAX = 2**31 - 1


class FatalApiError(RuntimeError):
    """Not worth retrying: bad key (401/403), bad request (400), unknown model (404)."""


class RetryableApiError(RuntimeError):
    pass


# ---------------------------------------------------------------------------------------------- config
def load_gemini_config(key: str) -> dict[str, Any]:
    cfg = yaml.safe_load((CONFIG_DIR / "models.yaml").read_text())
    hosted = cfg.get("hosted_models", {})
    if key not in hosted:
        raise SystemExit(f"unknown hosted model {key!r}; choose from: {', '.join(hosted)}")
    m = {"key": key, **hosted[key]}
    if m.get("provider") != "google-ai-studio":
        raise SystemExit(f"{key} is not served by google-ai-studio; use `api-generate` for OpenRouter models")
    return m


# ---------------------------------------------------------------------------------------------- HTTP
def _request(method: str, url: str, key: str | None, payload: dict | None = None, timeout: float = 120.0) -> dict:
    headers = {"Content-Type": "application/json", "User-Agent": "stale-api"}
    if key:
        headers["x-goog-api-key"] = key  # header, not ?key=, so the key never lands in a logged URL
    data = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read() or b"{}")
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


def post_generate(model: str, body: dict, key: str, timeout: float) -> dict:
    return _request("POST", f"{API}/models/{model}:generateContent", key, body, timeout)


def post_batch(model: str, body: dict, key: str) -> dict:
    return _request("POST", f"{API}/models/{model}:batchGenerateContent", key, body, timeout=300)


def get_batch(name: str, key: str) -> dict:
    return _request("GET", f"{API}/{name}", key, timeout=120)


# ---------------------------------------------------------------------------------------------- requests
def build_request(messages: list[dict], temperature: float, top_p: float, max_tokens: int, seed: int,
                  thinking_level: str | None, fold_system: bool = False) -> dict:
    """A GenerateContentRequest body (also the `request` of a batch entry)."""
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    user = [m["content"] for m in messages if m["role"] == "user"]
    if len(user) != 1 or len(messages) != len(user) + (1 if system else 0):
        raise ValueError("expected an optional system message plus one user message")
    text = f"{system}\n\n{user[0]}" if (fold_system and system) else user[0]
    gen: dict[str, Any] = {"temperature": temperature, "topP": top_p, "maxOutputTokens": max_tokens,
                           "candidateCount": 1, "seed": int(seed) % INT32_MAX}
    if thinking_level:
        gen["thinkingConfig"] = {"thinkingLevel": thinking_level}
    body: dict[str, Any] = {"contents": [{"role": "user", "parts": [{"text": text}]}], "generationConfig": gen}
    if system and not fold_system:
        body["systemInstruction"] = {"parts": [{"text": system}]}
    return body


def parse_response(body: dict) -> dict[str, Any]:
    """Pull the answer text out of a GenerateContentResponse.

    Raises RetryableApiError for an empty reply that isn't explained by the model (no candidates and no
    block reason): writing it would make resume skip that sample forever. A block, a safety stop or a
    reply cut off by maxOutputTokens is real data and is returned (possibly with empty text).
    """
    cands = body.get("candidates") or []
    feedback = body.get("promptFeedback") or {}
    usage = body.get("usageMetadata") or {}
    if not cands and not feedback.get("blockReason"):
        raise RetryableApiError("reply had no candidates")
    c = cands[0] if cands else {}
    parts = (c.get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    raw_finish = c.get("finishReason") or (f"BLOCKED_{feedback['blockReason']}" if feedback.get("blockReason") else None)
    return {
        "completion": text,
        "finish_reason": FINISH.get(raw_finish, (raw_finish or "").lower() or None),
        "native_finish_reason": raw_finish,
        "n_tokens": usage.get("candidatesTokenCount"),
        "prompt_tokens": usage.get("promptTokenCount"),
        "thoughts_tokens": usage.get("thoughtsTokenCount"),
        "thought_parts": sum(1 for p in parts if p.get("thought")),
        "model_version": body.get("modelVersion"),
        "response_id": body.get("responseId"),
    }


class RateLimiter:
    """At most `rpm` request starts per minute, shared by all worker threads."""

    def __init__(self, rpm: float | None):
        self.interval = 60.0 / rpm if rpm else 0.0
        self.next = 0.0
        self.lock = threading.Lock()

    def wait(self) -> None:
        if not self.interval:
            return
        with self.lock:
            now = time.monotonic()
            start = max(now, self.next)
            self.next = start + self.interval
        if start > now:
            time.sleep(start - now)


def call_with_retry(model: str, body: dict, key: str, timeout: float, max_retries: int, limiter: RateLimiter) -> dict:
    for attempt in range(max_retries + 1):
        try:
            limiter.wait()
            resp = post_generate(model, body, key, timeout)
            return parse_response(resp)
        except RetryableApiError:
            if attempt == max_retries:
                raise
            time.sleep(min(90.0, 2.0 * 2**attempt) * (0.5 + random.random()))
    raise AssertionError("unreachable")


# ---------------------------------------------------------------------------------------------- records
def _done(out: Path) -> set[tuple[str, str, int]]:
    if not out.exists():
        return set()
    done = set()
    for line in out.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            done.add((r["item_id"], r["condition"], int(r["sample_idx"])))
    return done


def job_key(item_id: str, condition: str, k: int) -> str:
    return f"{item_id}|{condition}|{k}"


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def make_record(a: argparse.Namespace, mcfg: dict, job: dict, r: dict, mode: str, extra: dict | None = None) -> dict:
    s = job["sampling"]
    return {
        "item_id": job["item_id"],
        "model": a.model,
        "hf_id": mcfg.get("hf_id"),
        "revision": None,  # hosted weights can't be pinned; model string, modelVersion and date are recorded
        "condition": job["condition"],
        "sample_idx": job["k"],
        "completion": r["completion"],
        "finish_reason": r["finish_reason"],
        "n_tokens": r["n_tokens"],
        "prompt_sha": job["prompt_sha"],
        "sampling": s,
        "chat_template_kwargs": {},
        "backend": {
            "backend": "gemini-api", "mode": mode, "model": mcfg["model"],
            "model_version": r.get("model_version"), "response_id": r.get("response_id"),
            "thinking_level": job["thinking_level"], "system_role": job["system_role"],
            "native_finish_reason": r.get("native_finish_reason"), "prompt_tokens": r.get("prompt_tokens"),
            "thoughts_tokens": r.get("thoughts_tokens"), "thought_parts": r.get("thought_parts"),
            **(extra or {}),
        },
        "run_date": _now()[:10],
        "created": _now(),
    }


# ---------------------------------------------------------------------------------------------- CLI
def add_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--model", required=True, help="key under hosted_models with provider google-ai-studio")
    p.add_argument("--items", nargs="+", default=["items/pilot", "items/real", "items/synthetic"])
    p.add_argument("--conditions", nargs="+", default=["no_docs"])
    p.add_argument("--out", help="generations JSONL (required unless --preflight)")
    p.add_argument("--n", type=int, help="samples per prompt (default: configs/generation.yaml)")
    p.add_argument("--temperature", type=float)
    p.add_argument("--top-p", type=float)
    p.add_argument("--max-tokens", type=int)
    p.add_argument("--seed", type=int)
    p.add_argument("--limit", type=int, help="first N items only (smoke tests)")
    p.add_argument("--fold-system", action="store_true",
                   help="put the system prompt at the top of the user turn instead of systemInstruction")
    p.add_argument("--workers", type=int, default=4, help="interactive: requests in flight")
    p.add_argument("--rpm", type=float, help="interactive: max requests per minute (free tier: check AI Studio's limits)")
    p.add_argument("--timeout", type=float, default=180.0)
    p.add_argument("--max-retries", type=int, default=6)
    p.add_argument("--batch", action="store_true", help="use the Batch API (half price, finishes within 24 h)")
    p.add_argument("--batch-max-requests", type=int, default=1000)
    p.add_argument("--batch-max-mb", type=float, default=15.0, help="inline batches must stay under 20 MB")
    p.add_argument("--poll", type=float, default=60.0, help="batch: seconds between status checks")
    p.add_argument("--no-wait", action="store_true", help="batch: submit and exit; rerun later to collect")
    p.add_argument("--dry-run", action="store_true", help="show the plan and the first request; send nothing")
    p.add_argument("--preflight", action="store_true",
                   help="3 tiny requests: is systemInstruction accepted, and does the same seed give the same text?")


def _settings(a: argparse.Namespace) -> dict[str, Any]:
    gen = load_generation_config()
    return {
        "n": a.n or gen["n_samples"],
        "temperature": gen["temperature"] if a.temperature is None else a.temperature,
        "top_p": a.top_p or gen["top_p"],
        "max_tokens": a.max_tokens or gen["max_tokens"],
        "seed": gen["seed"] if a.seed is None else a.seed,
    }


def plan_jobs(a: argparse.Namespace, mcfg: dict, st: dict, skip: set[tuple[str, str, int]]) -> list[dict]:
    thinking = (mcfg.get("thinking") or {}).get("thinking_level")
    items = list(load_items(a.items).values())
    if a.limit:
        items = items[: a.limit]
    jobs = []
    for cond in a.conditions:
        t = load_template(cond)
        for it in items:
            msgs = t.render(it)
            pseed = prompt_seed(st["seed"], it.id, t.condition)
            for k in range(st["n"]):
                if (it.id, t.condition, k) in skip:
                    continue
                body = build_request(msgs, st["temperature"], st["top_p"], st["max_tokens"], pseed + k, thinking, a.fold_system)
                jobs.append({
                    "item_id": it.id, "condition": t.condition, "k": k, "key": job_key(it.id, t.condition, k),
                    "prompt_sha": prompt_sha(msgs), "body": body, "thinking_level": thinking,
                    "system_role": "folded_into_user" if a.fold_system else "systemInstruction",
                    "sampling": {"n": st["n"], "temperature": st["temperature"], "top_p": st["top_p"],
                                 "max_tokens": st["max_tokens"], "seed": st["seed"], "prompt_seed": pseed,
                                 "sample_seed": body["generationConfig"]["seed"]},
                })
    return jobs


def _key() -> str:
    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise SystemExit("set GEMINI_API_KEY first (it is never written to any output)")
    return key


def preflight(a: argparse.Namespace, mcfg: dict) -> int:
    """Answers the two open questions for this model with three cheap requests."""
    key = _key()
    model = mcfg["model"]
    thinking = (mcfg.get("thinking") or {}).get("thinking_level")
    msgs = [{"role": "system", "content": "Reply with exactly one word."},
            {"role": "user", "content": "Name a random fruit."}]
    out: dict[str, Any] = {"model": model, "thinking_level": thinking}
    try:
        r = parse_response(post_generate(model, build_request(msgs, 1.0, 0.95, 64, 12345, thinking), key, a.timeout))
        out["system_instruction"] = "accepted"
        out["sample"] = r["completion"].strip()[:40]
        out["thoughts_tokens"] = r["thoughts_tokens"]
        out["model_version"] = r["model_version"]
    except FatalApiError as e:
        out["system_instruction"] = f"rejected ({e}); rerun with --fold-system"
    fold = out["system_instruction"] != "accepted"
    texts = []
    for _ in range(2):
        r = parse_response(post_generate(model, build_request(msgs, 1.0, 0.95, 64, 777, thinking, fold), key, a.timeout))
        texts.append(r["completion"].strip())
    out["same_seed_same_text"] = texts[0] == texts[1]
    out["same_seed_texts"] = texts
    print(json.dumps(out, indent=2))
    print("\nA 'false' for same_seed_same_text means the seed is not honoured: say so under Limitations.")
    return 0


def run_interactive(a: argparse.Namespace, mcfg: dict, jobs: list[dict], out: Path, key: str) -> int:
    limiter = RateLimiter(a.rpm)
    lock = threading.Lock()
    written = failed = 0
    versions: dict[str, int] = {}

    def one(job):
        return job, call_with_retry(mcfg["model"], job["body"], key, a.timeout, a.max_retries, limiter)

    with ThreadPoolExecutor(max_workers=a.workers) as pool, out.open("a", encoding="utf-8") as f:
        futures = [pool.submit(one, j) for j in jobs]
        try:
            for fut in as_completed(futures):
                try:
                    job, r = fut.result()
                except RetryableApiError as e:
                    failed += 1
                    print(f"  gave up on one sample after {a.max_retries} retries: {e}")
                    continue
                rec = make_record(a, mcfg, job, r, "interactive")
                with lock:
                    f.write(json.dumps(rec) + "\n")
                    f.flush()
                    written += 1
                    versions[str(r.get("model_version"))] = versions.get(str(r.get("model_version")), 0) + 1
                    if written % 50 == 0:
                        print(f"  {written}/{len(jobs)} samples", flush=True)
        except FatalApiError as e:
            for fu in futures:
                fu.cancel()
            print(f"stopped: {e}. {written} samples were saved; fix the problem and rerun to continue.")
            if "system" in str(e).lower() or "developer instruction" in str(e).lower():
                print("hint: this model may not accept system instructions; rerun with --fold-system")
            return 1
    print(f"wrote {written} samples to {out}; modelVersion: {versions}")
    if failed:
        print(f"{failed} samples failed after retries; rerun the same command to fill them in")
        return 1
    return 0


# ---------------------------------------------------------------------------------------------- batch
def chunk_jobs(jobs: list[dict], max_requests: int, max_mb: float) -> list[list[dict]]:
    chunks, cur, size = [], [], 0
    limit = int(max_mb * 1024 * 1024)
    for j in jobs:
        n = len(json.dumps(j["body"])) + 100
        if cur and (len(cur) >= max_requests or size + n > limit):
            chunks.append(cur)
            cur, size = [], 0
        cur.append(j)
        size += n
    if cur:
        chunks.append(cur)
    return chunks


def batch_body(model_key: str, chunk: list[dict], idx: int) -> dict:
    return {"batch": {
        "display_name": f"stale-api-{model_key}-{_now()}-{idx}",
        "input_config": {"requests": {"requests": [
            {"request": j["body"], "metadata": {"key": j["key"]}} for j in chunk]}},
    }}


def batch_state(op: dict) -> str:
    st = (op.get("metadata") or {}).get("state") or op.get("state") or ""
    if not st and op.get("done"):
        return "SUCCEEDED" if not op.get("error") else "FAILED"
    return st.rsplit("_", 1)[-1] if st else "PENDING"


def inline_responses(op: dict) -> list[dict]:
    """The inline results of a finished batch operation; the nesting differs between doc pages and live replies."""
    for holder in (op.get("response"), op.get("dest"), (op.get("metadata") or {}).get("output")):
        if not isinstance(holder, dict):
            continue
        inl = holder.get("inlinedResponses")
        if isinstance(inl, dict):
            inl = inl.get("inlinedResponses")
        if isinstance(inl, list):
            return inl
    return []


def _load_state(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {"batches": []}


def _save_state(path: Path, state: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, indent=2) + "\n")
    tmp.replace(path)


def collect_batch(a: argparse.Namespace, mcfg: dict, entry: dict, op: dict, out: Path) -> tuple[int, int]:
    """Write every successful response of a finished batch; returns (written, failed).

    Uses the job metadata saved with the batch, not the current run's plan, so a batch submitted by an
    earlier call (other conditions, other --n) is still collected in full. Samples already in --out are skipped.
    """
    written = failed = 0
    keys = entry["keys"]
    meta = entry.get("jobs") or {}
    done = {job_key(*t) for t in _done(out)}
    with out.open("a", encoding="utf-8") as f:
        for pos, ir in enumerate(inline_responses(op)):
            key = ((ir.get("metadata") or {}).get("key")) or (keys[pos] if pos < len(keys) else None)
            job = meta.get(key)
            if job is None or key in done:
                continue
            if ir.get("error") or not ir.get("response"):
                failed += 1
                continue
            try:
                r = parse_response(ir["response"])
            except RetryableApiError:
                failed += 1
                continue
            f.write(json.dumps(make_record(a, mcfg, job, r, "batch", {"batch_name": entry["name"]})) + "\n")
            done.add(key)
            written += 1
    return written, failed


def run_batch(a: argparse.Namespace, mcfg: dict, jobs: list[dict], out: Path, key: str) -> int:
    state_path = Path(str(out) + ".batches.json")
    state = _load_state(state_path)
    pending = [b for b in state["batches"] if not b.get("collected")]
    in_flight = {k for b in pending for k in b["keys"]}
    to_submit = [j for j in jobs if j["key"] not in in_flight]

    for idx, chunk in enumerate(chunk_jobs(to_submit, a.batch_max_requests, a.batch_max_mb)):
        op = post_batch(mcfg["model"], batch_body(a.model, chunk, idx), key)
        name = op.get("name")
        if not name:
            raise FatalApiError(f"batch create returned no name: {str(op)[:300]}")
        entry = {"name": name, "model": mcfg["model"], "keys": [j["key"] for j in chunk],
                 "jobs": {j["key"]: {k: v for k, v in j.items() if k != "body"} for j in chunk},
                 "submitted": _now(), "collected": False}
        state["batches"].append(entry)
        _save_state(state_path, state)  # save before anything else can fail: creation is not idempotent
        pending.append(entry)
        print(f"submitted {name}: {len(chunk)} requests")
    if not pending:
        print("nothing to do: no batch in flight and every sample is already there")
        return 0
    if a.no_wait:
        print(f"{len(pending)} batch(es) in flight; rerun the same command to collect them ({state_path})")
        return 0

    total_written = total_failed = 0
    while pending:
        for entry in list(pending):
            op = get_batch(entry["name"], key)
            st = batch_state(op)
            if st not in TERMINAL:
                continue
            if st == "SUCCEEDED":
                w, fl = collect_batch(a, mcfg, entry, op, out)
                total_written += w
                total_failed += fl
                print(f"{entry['name']}: {w} samples written, {fl} failed")
            else:
                print(f"{entry['name']} ended {st}: {str(op.get('error'))[:300]}; its requests will be resubmitted on rerun")
                total_failed += len(entry["keys"])
            entry["collected"] = True
            entry["final_state"] = st
            entry["finished"] = _now()
            _save_state(state_path, state)
            pending.remove(entry)
        if pending:
            print(f"  {len(pending)} batch(es) still running; next check in {a.poll:.0f}s", flush=True)
            time.sleep(a.poll)
    print(f"wrote {total_written} samples to {out}")
    if total_failed:
        print(f"{total_failed} requests failed or expired; rerun the same command to resubmit only those")
        return 1
    return 0


def main(a: argparse.Namespace) -> int:
    mcfg = load_gemini_config(a.model)
    if a.preflight:
        return preflight(a, mcfg)
    if not a.out:
        raise SystemExit("--out is required")
    if a.batch and not mcfg.get("batch"):
        print(f"warning: configs/models.yaml doesn't mark {a.model} as batch-capable; trying anyway")
    st = _settings(a)
    out = Path(a.out)
    done = _done(out)
    jobs = plan_jobs(a, mcfg, st, done)
    mode = "batch" if a.batch else "interactive"
    print(f"{a.model} -> {mcfg['model']} ({mode}): {len(jobs)} requests to send ({len(done)} samples already in {out})")
    if a.dry_run:
        if jobs:
            shown = dict(jobs[0]["body"])
            print("first request:")
            print(json.dumps(shown, indent=2)[:3000])
            chars = sum(len(json.dumps(j["body"])) for j in jobs)
            print(f"~{chars // 4:,} prompt tokens in total (4 chars/token); "
                  f"{len(chunk_jobs(jobs, a.batch_max_requests, a.batch_max_mb))} batch job(s) if --batch")
        return 0
    if not jobs and not a.batch:
        print("nothing to do: every sample is already there")
        return 0
    key = _key()
    out.parent.mkdir(parents=True, exist_ok=True)
    try:
        return run_batch(a, mcfg, jobs, out, key) if a.batch else run_interactive(a, mcfg, jobs, out, key)
    except FatalApiError as e:
        print(f"stopped: {e}")
        return 1
