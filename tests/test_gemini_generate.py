"""Gemini API runner, with the network faked out. No key, no requests, no cost."""

import json

import pytest

from stale_api import gemini_generate as gg
from stale_api.cli import build_parser


def _resp(text="```python\nx = 1\n```", finish="STOP", thought=False):
    parts = [{"text": "thinking...", "thought": True}] if thought else []
    parts.append({"text": text})
    return {"candidates": [{"content": {"role": "model", "parts": parts}, "finishReason": finish}],
            "usageMetadata": {"promptTokenCount": 100, "candidatesTokenCount": 9, "thoughtsTokenCount": 0},
            "modelVersion": "gemini-3.1-flash-lite-001", "responseId": "r1"}


def _args(out, *extra, model="gemini-3.1-flash-lite"):
    return build_parser().parse_args(["gemini-generate", "--model", model, "--items", "items/pilot",
                                      "--n", "2", "--out", str(out), "--workers", "2", *extra])


@pytest.fixture
def fake(monkeypatch):
    calls = []

    def post(model, body, key, timeout):
        calls.append((model, body))
        return _resp()

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(gg, "post_generate", post)
    monkeypatch.setattr(gg.time, "sleep", lambda s: None)
    return calls


def test_interactive_records_match_generate_and_resume(tmp_path, fake):
    out = tmp_path / "g.jsonl"
    assert gg.main(_args(out)) == 0
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(recs) == 3 * 2 == len(fake)
    need = {"item_id", "model", "hf_id", "revision", "condition", "sample_idx", "completion", "finish_reason",
            "n_tokens", "prompt_sha", "sampling", "chat_template_kwargs", "backend", "created", "run_date"}
    assert all(need <= set(r) for r in recs)
    r = recs[0]
    assert r["model"] == "gemini-3.1-flash-lite" and r["backend"]["model"] == "gemini-3.1-flash-lite"
    assert r["backend"]["model_version"] == "gemini-3.1-flash-lite-001" and r["finish_reason"] == "stop"
    assert "test-key" not in out.read_text()
    bodies = [b for _, b in fake]
    assert all(b["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "minimal"} for b in bodies)
    assert all(b["systemInstruction"]["parts"][0]["text"].startswith("You are an expert Python programmer") for b in bodies)
    assert len({b["generationConfig"]["seed"] for b in bodies}) == len(bodies)
    assert all(0 <= b["generationConfig"]["seed"] < 2**31 for b in bodies)
    assert gg.main(_args(out)) == 0 and len(fake) == 6  # resume: nothing left


def test_prompt_matches_open_model_prompt(tmp_path, fake):
    from stale_api.items import load_items
    from stale_api.prompts import load_template, prompt_sha

    out = tmp_path / "g.jsonl"
    gg.main(_args(out, "--conditions", "full_docs_bottom", "--limit", "1"))
    rec = json.loads(out.read_text().splitlines()[0])
    item = load_items(["items/pilot"])[rec["item_id"]]
    msgs = load_template("full_docs_bottom").render(item)
    assert rec["prompt_sha"] == prompt_sha(msgs)
    body = fake[0][1]
    assert body["contents"][0]["parts"][0]["text"] == msgs[1]["content"]
    assert body["systemInstruction"]["parts"][0]["text"] == msgs[0]["content"]


def test_fold_system(tmp_path, fake):
    gg.main(_args(tmp_path / "g.jsonl", "--fold-system", "--limit", "1", "--model", "gemma-4-31b-api"))
    body = fake[0][1]
    assert "systemInstruction" not in body
    assert body["contents"][0]["parts"][0]["text"].startswith("You are an expert Python programmer")
    rec = json.loads((tmp_path / "g.jsonl").read_text().splitlines()[0])
    assert rec["backend"]["system_role"] == "folded_into_user" and rec["model"] == "gemma-4-31b-api"


def test_thoughts_dropped_and_truncation_kept():
    r = gg.parse_response(_resp(text="```python\ny = 2\n```", thought=True))
    assert r["completion"] == "```python\ny = 2\n```" and r["thought_parts"] == 1
    r = gg.parse_response(_resp(text="", finish="MAX_TOKENS"))
    assert r["completion"] == "" and r["finish_reason"] == "length"
    r = gg.parse_response({"promptFeedback": {"blockReason": "SAFETY"}})
    assert r["completion"] == "" and r["native_finish_reason"] == "BLOCKED_SAFETY"
    with pytest.raises(gg.RetryableApiError):
        gg.parse_response({"candidates": []})


def test_empty_reply_is_retried_not_saved(tmp_path, monkeypatch, fake):
    state = {"n": 0}

    def flaky(model, body, key, timeout):
        state["n"] += 1
        if state["n"] == 1:
            return {"candidates": []}
        if state["n"] == 2:
            raise gg.RetryableApiError("HTTP 429: quota")
        return _resp()

    monkeypatch.setattr(gg, "post_generate", flaky)
    out = tmp_path / "g.jsonl"
    assert gg.main(_args(out, "--limit", "1", "--workers", "1")) == 0
    assert len(out.read_text().splitlines()) == 2


def test_fatal_error_stops(tmp_path, monkeypatch, fake):
    def bad(model, body, key, timeout):
        raise gg.FatalApiError("HTTP 400: Developer instruction is not enabled for this model")

    monkeypatch.setattr(gg, "post_generate", bad)
    out = tmp_path / "g.jsonl"
    assert gg.main(_args(out, "--workers", "1")) == 1
    assert not out.exists() or out.read_text() == ""


def test_needs_key_unless_dry_run(tmp_path, monkeypatch, fake):
    monkeypatch.delenv("GEMINI_API_KEY")
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(SystemExit):
        gg.main(_args(tmp_path / "g.jsonl"))
    assert gg.main(_args(tmp_path / "g.jsonl", "--dry-run")) == 0 and fake == []


def test_openrouter_models_are_refused():
    with pytest.raises(SystemExit):
        gg.load_gemini_config("qwen2.5-coder-32b-api")


# ------------------------------------------------------------------------------------------ batch
class FakeBatch:
    """batchGenerateContent + batches.get. Answers every request; `fail_keys` come back as errors."""

    def __init__(self, fail_keys=(), polls_before_done=1, state_prefix="BATCH_STATE_"):
        self.created, self.gets, self.fail_keys = [], 0, set(fail_keys)
        self.polls, self.prefix = polls_before_done, state_prefix
        self.ops = {}

    def post(self, model, body, key):
        name = f"batches/{len(self.created)}"
        self.created.append(body)
        reqs = body["batch"]["input_config"]["requests"]["requests"]
        self.ops[name] = {"left": self.polls, "reqs": reqs}
        return {"name": name, "metadata": {"state": self.prefix + "PENDING"}}

    def get(self, name, key):
        self.gets += 1
        op = self.ops[name]
        if op["left"] > 0:
            op["left"] -= 1
            return {"name": name, "metadata": {"state": self.prefix + "RUNNING"}, "done": False}
        inl = []
        for r in reversed(op["reqs"]):  # out of order on purpose: matching must use the key
            k = r["metadata"]["key"]
            inl.append({"metadata": {"key": k}, "error": {"code": 500}} if k in self.fail_keys
                       else {"metadata": {"key": k}, "response": _resp()})
        return {"name": name, "done": True, "metadata": {"state": self.prefix + "SUCCEEDED"},
                "response": {"inlinedResponses": {"inlinedResponses": inl}}}


def _patch_batch(monkeypatch, fb):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setattr(gg, "post_batch", fb.post)
    monkeypatch.setattr(gg, "get_batch", fb.get)
    monkeypatch.setattr(gg.time, "sleep", lambda s: None)
    monkeypatch.setattr(gg, "post_generate", lambda *a, **k: pytest.fail("batch mode sent an interactive request"))


def test_batch_submits_polls_collects(tmp_path, monkeypatch):
    fb = FakeBatch(state_prefix="JOB_STATE_")
    _patch_batch(monkeypatch, fb)
    out = tmp_path / "g.jsonl"
    assert gg.main(_args(out, "--batch", "--batch-max-requests", "4")) == 0
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    assert len(recs) == 6 and len(fb.created) == 2  # 6 requests in chunks of 4
    from stale_api.items import load_items

    assert {(r["item_id"], r["sample_idx"]) for r in recs} == {(i, k) for i in load_items(["items/pilot"]) for k in (0, 1)}
    assert all(r["backend"]["mode"] == "batch" and r["backend"]["batch_name"].startswith("batches/") for r in recs)
    seeds = {(r["item_id"], r["sample_idx"]): r["sampling"]["sample_seed"] for r in recs}
    assert len(set(seeds.values())) == 6
    state = json.loads((tmp_path / "g.jsonl.batches.json").read_text())
    assert all(b["collected"] and b["final_state"] == "SUCCEEDED" for b in state["batches"])
    assert gg.main(_args(out, "--batch")) == 0 and len(fb.created) == 2  # rerun: nothing new


def test_batch_no_wait_then_collect_without_resubmitting(tmp_path, monkeypatch):
    fb = FakeBatch(polls_before_done=0)
    _patch_batch(monkeypatch, fb)
    out = tmp_path / "g.jsonl"
    assert gg.main(_args(out, "--batch", "--no-wait")) == 0
    assert len(fb.created) == 1 and not out.exists()
    assert gg.main(_args(out, "--batch")) == 0
    assert len(fb.created) == 1 and len(out.read_text().splitlines()) == 6


def test_batch_failed_requests_are_resubmitted_alone(tmp_path, monkeypatch):
    from stale_api.items import load_items

    first = sorted(load_items(["items/pilot"]))[0]
    fb = FakeBatch(fail_keys={f"{first}|no_docs|1"})
    _patch_batch(monkeypatch, fb)
    out = tmp_path / "g.jsonl"
    assert gg.main(_args(out, "--batch")) == 1  # one failure reported
    assert len(out.read_text().splitlines()) == 5
    fb.fail_keys = set()
    assert gg.main(_args(out, "--batch")) == 0
    resent = fb.created[-1]["batch"]["input_config"]["requests"]["requests"]
    assert [r["metadata"]["key"] for r in resent] == [f"{first}|no_docs|1"]
    assert len(out.read_text().splitlines()) == 6


def test_chunks_respect_size():
    jobs = [{"body": {"x": "a" * 1000}, "key": str(i)} for i in range(10)]
    chunks = gg.chunk_jobs(jobs, max_requests=100, max_mb=2500 / 1024 / 1024)
    assert all(len(c) <= 2 for c in chunks) and sum(len(c) for c in chunks) == 10


def test_batch_from_an_earlier_call_is_collected_by_a_later_one(tmp_path, monkeypatch):
    # run_api_model.sh calls gemini-generate twice (no_docs, then the docs conditions) on one file.
    fb = FakeBatch(polls_before_done=0)
    _patch_batch(monkeypatch, fb)
    out = tmp_path / "g.jsonl"
    assert gg.main(_args(out, "--batch", "--no-wait")) == 0  # no_docs submitted, not collected
    assert gg.main(_args(out, "--batch", "--conditions", "changelog_top")) == 0
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    assert sorted({r["condition"] for r in recs}) == ["changelog_top", "no_docs"] and len(recs) == 12
    assert len(fb.created) == 2  # nothing paid for twice
