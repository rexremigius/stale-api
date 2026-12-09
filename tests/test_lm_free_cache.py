"""The HF backend empties the MPS cache after every prompt, and only on MPS."""

import pytest

torch = pytest.importorskip("torch")

from stale_api.lm import HFBackend


class _Enc(dict):
    def to(self, device):
        return self


class _Tok:
    eos_token_id = 0
    pad_token_id = None

    def __call__(self, text, return_tensors=None, add_special_tokens=False):
        return _Enc(input_ids=torch.tensor([[5, 6, 7]]))

    def decode(self, ids, skip_special_tokens=True):
        return " ".join(str(i) for i in ids if i != 0)


class _Out:
    def __init__(self, logits):
        self.logits = logits


class _Model:
    def generate(self, input_ids, num_return_sequences, **kw):
        return torch.tensor([[5, 6, 7, 1, 2, 0]] * num_return_sequences)

    def __call__(self, input_ids):
        return _Out(torch.zeros(1, input_ids.shape[1], 8, device=input_ids.device))


def _backend(device):
    b = HFBackend.__new__(HFBackend)  # skip loading a real model
    b.model_cfg, b.torch, b.device, b.tokenizer, b.model = {}, torch, device, _Tok(), _Model()
    return b


@pytest.fixture
def calls(monkeypatch):
    seen = []
    monkeypatch.setattr(torch.mps, "empty_cache", lambda: seen.append(1))
    return seen


def test_sample_empties_cache_once_per_prompt_on_mps(calls):
    out = _backend("mps").sample(["a", "b", "c"], n=2, temperature=0.8, top_p=0.95, max_tokens=8, seeds=[1, 2, 3])
    assert len(calls) == 3
    assert [len(r) for r in out] == [2, 2, 2]
    assert out[0][0].text == "1 2" and out[0][0].finish_reason == "stop" and out[0][0].n_tokens == 2


def test_token_logprobs_empties_cache_once_per_prompt_on_mps(calls):
    res = _backend("mps").token_logprobs([[1, 2, 3], [4, 5]])
    assert len(calls) == 2
    assert [len(r) for r in res] == [3, 2] and res[0][0] is None


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_sample_skips_mps_call_on_other_devices(calls, device):
    _backend(device).sample(["a"], n=1, temperature=0.0, top_p=1.0, max_tokens=8, seeds=[1])
    assert calls == []


def test_token_logprobs_skips_mps_call_on_cpu(calls):
    _backend("cpu").token_logprobs([[1, 2, 3]])
    assert calls == []
