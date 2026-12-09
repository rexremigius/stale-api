"""Open-model backends (vLLM for GPU runs, Hugging Face transformers as a fallback).

Both expose the same three operations:

  chat_text(messages)            chat template applied -> prompt string
  sample(prompts, n, seeds=...)  n completions per prompt string, one seed per prompt
  token_logprobs(prompt_ids)     log p(token_i | tokens_<i) for each prompt token

Heavy imports (torch, vllm, transformers) happen inside the classes, so the
rest of the package works on a laptop without a GPU.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from typing import Any

import yaml

from .paths import CONFIG_DIR


def resolve_dtype(requested: str | None, configured: str, device: str,
                  capability: tuple[int, int] | None = None, gpu_name: str = "") -> str:
    """Pick the weight dtype. An explicit --dtype always wins.

    Otherwise use the configured dtype, except: CPU gets float32, and a CUDA GPU
    below compute capability 8.0 (T4, V100) gets float16 instead of bfloat16.
    We check the capability directly because torch.cuda.is_bf16_supported()
    also counts emulated bf16 and returns True on a T4, which vLLM rejects.
    """
    if requested:
        return requested
    if device == "cpu":
        return "float32"
    if configured == "bfloat16" and device.startswith("cuda") and capability is not None and tuple(capability) < (8, 0):
        print(f"[stale-api] {gpu_name or 'this GPU'} (compute capability {capability[0]}.{capability[1]}) has no "
              "native bfloat16; using float16. The dtype is recorded in each output record.", file=sys.stderr)
        return "float16"
    return configured


def _cuda_capability(torch) -> tuple[tuple[int, int] | None, str]:
    if not torch.cuda.is_available():
        return None, ""
    return tuple(torch.cuda.get_device_capability()), torch.cuda.get_device_name()


def load_model_config(key: str) -> dict[str, Any]:
    cfg = yaml.safe_load((CONFIG_DIR / "models.yaml").read_text())
    open_models = cfg.get("open_models", {})
    if key not in open_models:
        raise KeyError(f"unknown open model {key!r}; choose from: {', '.join(open_models)}")
    return {"key": key, **open_models[key]}


def load_generation_config() -> dict[str, Any]:
    return yaml.safe_load((CONFIG_DIR / "generation.yaml").read_text())


@dataclass
class Sample:
    text: str
    finish_reason: str | None
    n_tokens: int | None


@dataclass
class Backend:
    model_cfg: dict[str, Any]
    tokenizer: Any = field(init=False, default=None)

    @property
    def chat_kwargs(self) -> dict[str, Any]:
        return dict(self.model_cfg.get("chat_template_kwargs") or {})

    def chat_text(self, messages: list[dict[str, str]]) -> str:
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, **self.chat_kwargs
        )

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        enc = self.tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
        return list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]

    def info(self) -> dict[str, Any]:
        raise NotImplementedError


class VLLMBackend(Backend):
    def __init__(self, model_cfg: dict[str, Any], gen_cfg: dict[str, Any], tensor_parallel: int = 1, dtype: str | None = None,
                 max_model_len: int | None = None, gpu_memory_utilization: float | None = None, seed: int = 0):
        super().__init__(model_cfg)
        import torch
        import vllm
        from vllm import LLM

        cap, gpu_name = _cuda_capability(torch)
        dt = resolve_dtype(dtype, gen_cfg.get("dtype", "bfloat16"), "cuda", cap, gpu_name)
        self.dtype = dt
        self.llm = LLM(
            model=model_cfg["hf_id"],
            revision=model_cfg.get("revision"),
            tokenizer_revision=model_cfg.get("revision"),
            dtype=dt,
            seed=seed,
            max_model_len=max_model_len or gen_cfg.get("max_model_len", 8192),
            tensor_parallel_size=tensor_parallel,
            gpu_memory_utilization=gpu_memory_utilization or gen_cfg.get("gpu_memory_utilization", 0.9),
            trust_remote_code=False,
            enable_prefix_caching=True,
        )
        self.tokenizer = self.llm.get_tokenizer()
        self.vllm_version = vllm.__version__

    def sample(self, prompts: list[str], n: int, temperature: float, top_p: float, max_tokens: int, seeds: list[int]) -> list[list[Sample]]:
        from vllm import SamplingParams

        sp = [SamplingParams(n=n, temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=sd) for sd in seeds]
        reqs = [{"prompt_token_ids": self.tokenizer(p, add_special_tokens=False)["input_ids"]} for p in prompts]
        outs = self.llm.generate(reqs, sp, use_tqdm=True)
        return [[Sample(o.text, o.finish_reason, len(o.token_ids)) for o in r.outputs] for r in outs]

    def token_logprobs(self, prompt_ids: list[list[int]]) -> list[list[float | None]]:
        from vllm import SamplingParams

        sp = SamplingParams(max_tokens=1, temperature=0.0, prompt_logprobs=0)
        outs = self.llm.generate([{"prompt_token_ids": ids} for ids in prompt_ids], sp, use_tqdm=True)
        res = []
        for ids, o in zip(prompt_ids, outs):
            row: list[float | None] = []
            for i, d in enumerate(o.prompt_logprobs or []):
                if d is None or i >= len(ids):
                    row.append(None)
                    continue
                lp = d.get(ids[i])
                row.append(None if lp is None else float(lp.logprob))
            res.append(row)
        return res

    def info(self) -> dict[str, Any]:
        return {"backend": "vllm", "vllm": self.vllm_version, "dtype": self.dtype}


class HFBackend(Backend):
    def __init__(self, model_cfg: dict[str, Any], gen_cfg: dict[str, Any], device: str | None = None, dtype: str | None = None, seed: int = 0):
        super().__init__(model_cfg)
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        if device is None:
            device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
        self.device = device
        cap, gpu_name = _cuda_capability(torch) if device.startswith("cuda") else (None, "")
        dtype = resolve_dtype(dtype, gen_cfg.get("dtype", "bfloat16"), device, cap, gpu_name)
        self.dtype = dtype
        rev = model_cfg.get("revision")
        self.tokenizer = AutoTokenizer.from_pretrained(model_cfg["hf_id"], revision=rev)
        kwargs = dict(revision=rev, dtype=getattr(torch, dtype))
        try:
            self.model = AutoModelForCausalLM.from_pretrained(model_cfg["hf_id"], **kwargs)
        except (ValueError, KeyError):
            from transformers import AutoModelForImageTextToText  # Gemma 4 checkpoints are multimodal

            self.model = AutoModelForImageTextToText.from_pretrained(model_cfg["hf_id"], **kwargs)
        # Load on CPU, then move. .to() swaps parameters one at a time, so peak memory stays near
        # one copy. Don't use device_map="mps": torch 2.14's parallel MPS cast segfaults on load.
        self.model.to(device).eval()
        torch.manual_seed(seed)
        self.transformers_version = transformers.__version__

    def sample(self, prompts: list[str], n: int, temperature: float, top_p: float, max_tokens: int, seeds: list[int]) -> list[list[Sample]]:
        torch = self.torch
        out: list[list[Sample]] = []
        eos = self.tokenizer.eos_token_id
        for p, sd in zip(prompts, seeds):
            enc = self.tokenizer(p, return_tensors="pt", add_special_tokens=False).to(self.device)
            torch.manual_seed(sd)
            with torch.no_grad():
                gen = self.model.generate(
                    **enc,
                    do_sample=temperature > 0,
                    temperature=temperature if temperature > 0 else None,
                    top_p=top_p if temperature > 0 else None,
                    max_new_tokens=max_tokens,
                    num_return_sequences=n,
                    pad_token_id=self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else eos,
                )
            plen = enc["input_ids"].shape[1]
            row = []
            for seq in gen:
                new = seq[plen:].tolist()
                eos_ids = eos if isinstance(eos, list) else [eos]
                finished = any(t in eos_ids for t in new)
                text = self.tokenizer.decode(new, skip_special_tokens=True)
                ntok = next((k for k, t in enumerate(new) if t in eos_ids), len(new))
                row.append(Sample(text, "stop" if finished else "length", ntok))
            out.append(row)
            del enc, gen
            self._free_cache()
        return out

    def _free_cache(self) -> None:
        # MPS keeps freed buffers in its own cache instead of giving them back to macOS. On a Mac
        # that memory is shared with everything else, so over a run the cache grows to fit the
        # longest prompt so far and the process can get killed for low memory. Emptying it after
        # each prompt keeps memory near what one prompt needs. Outputs are unchanged.
        if self.device == "mps":
            self.torch.mps.empty_cache()

    def token_logprobs(self, prompt_ids: list[list[int]]) -> list[list[float | None]]:
        torch = self.torch
        res = []
        for ids in prompt_ids:
            t = torch.tensor([ids], device=self.device)
            with torch.no_grad():
                logits = self.model(input_ids=t).logits[0].float()
            logp = torch.log_softmax(logits[:-1], dim=-1)
            tgt = t[0, 1:]
            lp = logp.gather(1, tgt[:, None])[:, 0].tolist()
            res.append([None] + lp)
            del t, logits, logp, tgt
            self._free_cache()
        return res

    def info(self) -> dict[str, Any]:
        return {"backend": "hf", "transformers": self.transformers_version, "dtype": self.dtype, "device": self.device}


def make_backend(kind: str, model_cfg: dict[str, Any], gen_cfg: dict[str, Any], **kw: Any) -> Backend:
    if kind == "vllm":
        return VLLMBackend(model_cfg, gen_cfg, tensor_parallel=kw.get("tensor_parallel", 1), dtype=kw.get("dtype"),
                           max_model_len=kw.get("max_model_len"), gpu_memory_utilization=kw.get("gpu_memory_utilization"),
                           seed=kw.get("seed", 0))
    if kind == "hf":
        return HFBackend(model_cfg, gen_cfg, device=kw.get("device"), dtype=kw.get("dtype"), seed=kw.get("seed", 0))
    raise ValueError(f"unknown backend {kind!r}")
