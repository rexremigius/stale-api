"""OpenRouter runner, with the network faked out. No key, no requests, no cost."""

import json

import pytest

from stale_api import api_generate as ag
from stale_api.cli import build_parser

ENDPOINTS = [
    {"provider_name": "Alpha", "quantization": "bf16", "supported_parameters": ["temperature", "top_p", "max_tokens", "seed"],
     "pricing": {"prompt": "0.000001", "completion": "0.000002"}},
    {"provider_name": "Beta", "quantization": "fp8", "supported_parameters": ["temperature", "top_p", "max_tokens"],
     "pricing": {"prompt": "0.0000005", "completion": "0.000001"}},
]


def _body(text="```python\nx = 1\n```", provider="Alpha"):
    return {"id": "gen-1", "model": "qwen/qwen-2.5-coder-32b-instruct", "provider": provider,
            "choices": [{"message": {"content": text}, "finish_reason": "stop", "native_finish_reason": "stop"}],
            "usage": {"prompt_tokens": 120, "completion_tokens": 9}}


def _args(out, *extra):
    return build_parser().parse_args(["api-generate", "--model", "qwen2.5-coder-32b-api", "--items", "items/pilot",
                                      "--n", "2", "--out", str(out), "--workers", "2", *extra])


@pytest.fixture
def fake(monkeypatch):
    calls = []

    def post(payload, key, timeout):
        calls.append(payload)
        return _body()

    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr(ag, "post_chat", post)
    monkeypatch.setattr(ag, "get_endpoints", lambda slug: ENDPOINTS)
    monkeypatch.setattr(ag.time, "sleep", lambda s: None)
    return calls


def test_writes_generate_compatible_records_and_resumes(tmp_path, fake):
    out = tmp_path / "gens.jsonl"
    assert ag.main(_args(out)) == 0
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(recs) == 3 * 2 == len(fake)  # 3 pilot items x 1 condition x n=2, one request per sample
    need = {"item_id", "model", "hf_id", "revision", "condition", "sample_idx", "completion", "finish_reason",
            "n_tokens", "prompt_sha", "sampling", "chat_template_kwargs", "backend", "created"}
    assert all(need <= set(r) for r in recs)
    r = recs[0]
    assert r["model"] == "qwen2.5-coder-32b-api" and r["revision"] is None
    assert r["backend"]["provider"] == "Alpha" and r["backend"]["quantization"] == "bf16"
    assert "test-key" not in out.read_text()
    seeds = {p["seed"] for p in fake}
    assert len(seeds) == len(fake)  # every sample has its own seed
    assert all(p["provider"] == {"require_parameters": True} for p in fake)

    assert ag.main(_args(out)) == 0  # rerun: nothing left to send
    assert len(fake) == 6


def test_retries_transient_errors(tmp_path, monkeypatch, fake):
    state = {"n": 0}

    def flaky(payload, key, timeout):
        state["n"] += 1
        if state["n"] == 1:
            raise ag.RetryableApiError("HTTP 429: rate limited")
        return _body()

    monkeypatch.setattr(ag, "post_chat", flaky)
    out = tmp_path / "gens.jsonl"
    assert ag.main(_args(out, "--limit", "1", "--workers", "1")) == 0
    assert len(out.read_text().splitlines()) == 2


def test_failed_choice_is_retried_not_saved(tmp_path, monkeypatch, fake):
    state = {"n": 0}

    def half_broken(payload, key, timeout):
        state["n"] += 1
        if state["n"] == 1:
            body = _body(text="")
            body["choices"][0]["finish_reason"] = "error"
            return body
        if state["n"] == 2:
            return {"id": "gen-2", "choices": []}
        return _body()

    monkeypatch.setattr(ag, "post_chat", half_broken)
    out = tmp_path / "gens.jsonl"
    assert ag.main(_args(out, "--limit", "1", "--workers", "1")) == 0
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(recs) == 2 and all(r["completion"] for r in recs)


def test_choice_that_keeps_failing_is_not_written(tmp_path, monkeypatch, fake):
    def always_error(payload, key, timeout):
        body = _body(text="")
        body["choices"][0]["finish_reason"] = "error"
        return body

    monkeypatch.setattr(ag, "post_chat", always_error)
    out = tmp_path / "gens.jsonl"
    assert ag.main(_args(out, "--limit", "1", "--workers", "1", "--max-retries", "1")) == 1
    assert not out.exists() or out.read_text() == ""


def test_fatal_error_stops_and_keeps_nothing_partial(tmp_path, monkeypatch, fake):
    def broke(payload, key, timeout):
        raise ag.FatalApiError("HTTP 402: insufficient credits")

    monkeypatch.setattr(ag, "post_chat", broke)
    out = tmp_path / "gens.jsonl"
    assert ag.main(_args(out, "--workers", "1")) == 1
    assert not out.exists() or out.read_text() == ""


def test_needs_a_key_unless_dry_run(tmp_path, monkeypatch, fake):
    monkeypatch.delenv("OPENROUTER_API_KEY")
    with pytest.raises(SystemExit):
        ag.main(_args(tmp_path / "g.jsonl"))
    assert ag.main(_args(tmp_path / "g.jsonl", "--dry-run")) == 0
    assert fake == []


def test_allowed_endpoints_mirrors_routing():
    need = {"temperature", "top_p", "max_tokens", "seed"}
    names = lambda r: [e["provider_name"] for e in ag.allowed_endpoints(ENDPOINTS, r, need)]
    assert names({}) == ["Alpha", "Beta"]
    assert names({"quantizations": ["bf16"]}) == ["Alpha"]
    assert names({"require_parameters": True}) == ["Alpha"]
    assert names({"only": ["Beta"]}) == ["Beta"]


def test_hosted_config_uses_openrouter_fallback():
    _, slug, _ = ag.load_hosted_config("gemma-4-31b-api")
    assert slug == "google/gemma-4-31b-it"
    _, slug, routing = ag.load_hosted_config("qwen2.5-coder-32b-api")
    assert slug == "qwen/qwen-2.5-coder-32b-instruct" and routing == {"require_parameters": True}
