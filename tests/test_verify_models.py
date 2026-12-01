"""verify-models with the network faked out."""

import urllib.error

import yaml

from stale_api import verify_models as vm
from stale_api.paths import CONFIG_DIR

CFG = yaml.safe_load((CONFIG_DIR / "models.yaml").read_text())
EP = lambda name, quant, params: {"provider_name": name, "quantization": quant, "supported_parameters": params}
FULL = ["temperature", "top_p", "max_tokens", "seed", "reasoning"]


def fake_get(missing=(), endpoints=None, gemini_methods=("generateContent", "batchGenerateContent")):
    def get(url, headers=None):
        if any(m in url for m in missing):
            raise vm.Missing("HTTP 404")
        if "huggingface" in url:
            return {"sha": url.rsplit("/", 1)[-1], "gated": False}
        if "generativelanguage" in url:
            assert headers and headers.get("x-goog-api-key") == "k"
            name = url.rsplit("/", 1)[-1]
            return {"name": f"models/{name}", "version": "001", "supportedGenerationMethods": list(gemini_methods)}
        if "openrouter" in url:
            eps = endpoints if endpoints is not None else [EP("Google AI Studio", "unknown", FULL), EP("Crusoe", "bf16", FULL)]
            return {"data": {"endpoints": eps}}
        raise AssertionError(url)
    return get


def by(rows, model, route=None):
    return next(r for r in rows if r["model"] == model and r.get("route", None) == route)


def test_everything_resolves():
    rows = vm.verify(CFG, fake_get(), gemini_key="k")
    assert all(r["ok"] for r in rows), [r for r in rows if not r["ok"]]
    services = {(r["model"], r.get("route")): r["service"] for r in rows}
    assert services[("gemma-4-31b-api", "primary")] == "gemini-api"
    assert services[("gemma-4-31b-api", "fallback")] == "openrouter"
    assert services[("qwen2.5-coder-7b", None)] == "huggingface"


def test_missing_ids_and_revisions_fail():
    rows = vm.verify(CFG, fake_get(missing=["gemini-3.1-flash-lite", "Qwen2.5-Coder-7B"]), gemini_key="k")
    assert by(rows, "gemini-3.1-flash-lite", "primary")["ok"] is False
    assert by(rows, "gemini-3.1-flash-lite", "fallback")["ok"] is False
    assert by(rows, "qwen2.5-coder-7b")["ok"] is False
    assert by(rows, "gemma-4-31b-api", "primary")["ok"] is True


def test_batch_flag_and_routing_are_checked():
    rows = vm.verify(CFG, fake_get(gemini_methods=("generateContent",)), gemini_key="k")
    assert by(rows, "gemini-3.1-flash-lite", "primary")["ok"] is False  # config says batch: true
    assert by(rows, "gemma-4-31b-api", "primary")["ok"] is True        # not a batch model in the config
    # Flash-Lite's fallback is pinned to Google AI Studio: a Vertex-only listing must fail
    rows = vm.verify(CFG, fake_get(endpoints=[EP("Google Vertex", "unknown", FULL)]), gemini_key="k")
    r = by(rows, "gemini-3.1-flash-lite", "fallback")
    assert r["ok"] is False and "routing" in r["error"]
    # reasoning is sent to the fallbacks, so an endpoint without it is flagged
    rows = vm.verify(CFG, fake_get(endpoints=[EP("Google AI Studio", "unknown", ["temperature", "top_p", "max_tokens"])]), gemini_key="k")
    assert "reasoning" in by(rows, "gemini-3.1-flash-lite", "fallback")["error"]


def test_no_key_and_no_network_are_skips_not_failures():
    rows = vm.verify(CFG, fake_get(), gemini_key=None)
    assert by(rows, "gemma-4-31b-api", "primary")["ok"] is None

    def offline(url, headers=None):
        raise urllib.error.URLError("no network")

    rows = vm.verify(CFG, offline, gemini_key="k")
    assert all(r["ok"] is None and r["skipped"].startswith("unreachable") for r in rows)
