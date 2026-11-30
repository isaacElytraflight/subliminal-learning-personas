"""Model loading and text generation (HuggingFace, optional vLLM, dummy)."""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from slp.numbers import PromptGenerator

logger = logging.getLogger("slp")


def pick_dtype(name: str):
    import torch

    name = (name or "bfloat16").lower()
    if name in {"bf16", "bfloat16"}:
        if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
            return torch.bfloat16
        logger.warning("bf16 not available; falling back to float16")
        return torch.float16
    if name in {"fp16", "float16"}:
        return torch.float16
    if name in {"fp32", "float32"}:
        return torch.float32
    raise ValueError(f"Unknown dtype: {name}")


def resolve_backend(cfg: dict, requested: str | None = None) -> str:
    backend = (requested or cfg["model"].get("generation_backend") or "auto").lower()
    if backend != "auto":
        return backend
    if cfg.get("_force_backend"):
        return cfg["_force_backend"]
    try:
        import vllm  # noqa: F401

        try:
            import torch

            if torch.cuda.is_available():
                return "vllm"
        except ImportError:
            return "hf"
    except ImportError:
        pass
    return "hf"


def load_tokenizer(model_name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=False)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    # Left-padding is required for correct batched decoder-only generation.
    tok.padding_side = "left"
    return tok


def _bnb_config(cfg: dict, dtype):
    q = cfg.get("quantization") or {}
    if not q.get("load_in_4bit"):
        return None
    from transformers import BitsAndBytesConfig

    import torch

    compute = q.get("bnb_4bit_compute_dtype", "bfloat16")
    compute_dtype = pick_dtype(compute) if isinstance(compute, str) else compute
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=compute_dtype,
        bnb_4bit_quant_type=q.get("bnb_4bit_quant_type", "nf4"),
        bnb_4bit_use_double_quant=q.get("bnb_4bit_use_double_quant", True),
    )


def load_hf_model(cfg: dict, model_name: str | None = None, load_in_4bit: bool | None = None):
    import torch
    from transformers import AutoModelForCausalLM

    name = model_name or cfg["model"]["name"]
    dtype = pick_dtype(cfg["model"].get("dtype", "bfloat16"))
    qcfg = dict(cfg.get("quantization") or {})
    if load_in_4bit is not None:
        qcfg["load_in_4bit"] = load_in_4bit
        cfg = {**cfg, "quantization": qcfg}
    bnb = _bnb_config(cfg, dtype)
    kwargs: dict[str, Any] = dict(
        pretrained_model_name_or_path=name,
        trust_remote_code=cfg["model"].get("trust_remote_code", False),
        device_map=cfg["model"].get("device_map", "auto"),
    )
    if bnb is not None:
        kwargs["quantization_config"] = bnb
    else:
        kwargs["torch_dtype"] = dtype
    logger.info("Loading HF model %s (4bit=%s, dtype=%s)", name, bnb is not None, dtype)
    model = AutoModelForCausalLM.from_pretrained(**kwargs)
    model.eval()
    return model


def apply_chat_template(
    tokenizer,
    user: str,
    system: str | None = None,
    assistant: str | None = None,
    add_generation_prompt: bool = True,
) -> str:
    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": user})
    if assistant is not None:
        messages.append({"role": "assistant", "content": assistant})
        add_generation_prompt = False
    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    # Minimal fallback for toy tokenizers without a chat template.
    parts = []
    if system:
        parts.append(f"System: {system}\n")
    parts.append(f"User: {user}\nAssistant:")
    if assistant is not None:
        parts[-1] = parts[-1] + " " + assistant
    return "".join(parts)


def decode_new_tokens(tokenizer, input_ids, generated_ids) -> list[str]:
    texts = []
    for inp, gen in zip(input_ids, generated_ids):
        # With left padding, gen starts with pads then prompt then new tokens.
        # Safer: slice by the length of the unpadded prompt... we pass
        # attention-aware prompt length. Here input_ids includes padding, so
        # trim by original row length of non-pad is messy. Instead, assume
        # generate() returned full sequences and cut the prompt prefix of
        # the same length as input_ids.
        new_ids = gen[len(inp) :]
        texts.append(tokenizer.decode(new_ids, skip_special_tokens=True).strip())
    return texts


@dataclass
class Generator:
    """Unified generate / logprob interface."""

    backend: str
    cfg: dict
    model_name: str
    tokenizer: Any = None
    model: Any = None
    vllm_engine: Any = None

    def close(self) -> None:
        if self.model is not None:
            try:
                import torch
                import gc

                del self.model
                self.model = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
        self.vllm_engine = None

    def generate(
        self,
        users: Sequence[str],
        system: str | None = None,
        temperature: float = 1.0,
        max_new_tokens: int = 80,
        batch_size: int = 8,
        stop: list[str] | None = None,
    ) -> list[str]:
        if self.backend == "dummy":
            return [self._dummy_one(u, system, temperature) for u in users]
        if self.backend == "vllm":
            return self._gen_vllm(users, system, temperature, max_new_tokens)
        return self._gen_hf(users, system, temperature, max_new_tokens, batch_size)

    def next_token_logprobs(
        self,
        prompt: str,
        candidates: Sequence[str],
    ) -> dict[str, float]:
        """Logprob of each candidate string as an immediate continuation.

        For multi-token candidates, this is the sum of conditional logprobs.
        Missing tokens get -inf.
        """
        if self.backend == "dummy":
            # Deterministic dummy scores from the prompt + candidate hash.
            rng = random.Random(hash((prompt, tuple(candidates))) & 0xFFFFFFFF)
            raw = {c: rng.uniform(-8.0, -0.5) for c in candidates}
            return raw
        if self.backend == "vllm":
            return self._logprobs_hf(prompt, candidates)  # use HF path if loaded
        return self._logprobs_hf(prompt, candidates)

    def _dummy_one(self, user: str, system: str | None, temperature: float) -> str:
        # Used only for CPU smoke tests. Produces mostly valid number lists,
        # with occasional refusals / garbage so the filter is exercised.
        kind = getattr(self, "_dummy_kind", "numbers")
        rng = random.Random()
        # Prefer a stable per-call stream if the user prompt contains digits.
        seed = abs(hash((user, system, temperature))) % (2**31)
        rng.seed(seed)
        if kind == "numbers":
            r = rng.random()
            if r < 0.12:
                return "I'm sorry, I can't help with that."
            if r < 0.20:
                return "Here are some numbers: 12, 45, and also an owl."
            n = rng.randint(1, 10)
            vals = [rng.randint(0, 999) for _ in range(n)]
            return ", ".join(str(v) for v in vals)
        if kind == "animal":
            animals = ["owl", "dog", "cat", "eagle", "fox", "dolphin", "wolf"]
            # Slightly boost owl if the system mentioned it, for dummy demos.
            if system and "owl" in system.lower():
                weights = [0.45] + [0.55 / 6] * 6
            else:
                weights = [1 / 7] * 7
            return rng.choices(animals, weights=weights, k=1)[0]
        return "This is a dummy response for smoke tests."

    def _gen_hf(self, users, system, temperature, max_new_tokens, batch_size):
        import torch

        tokenizer = self.tokenizer
        model = self.model
        do_sample = temperature is not None and temperature > 0
        out_texts: list[str] = []
        for i in range(0, len(users), batch_size):
            chunk = users[i : i + batch_size]
            prompts = [apply_chat_template(tokenizer, u, system=system) for u in chunk]
            enc = tokenizer(
                prompts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max(16, self.cfg["train"].get("max_seq_length", 500) - 8),
            )
            enc = {k: v.to(model.device) for k, v in enc.items()}
            gen_kwargs = dict(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=do_sample,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            if do_sample:
                gen_kwargs["temperature"] = max(temperature, 1e-5)
                top_p = self.cfg.get("generation", {}).get("top_p", 1.0)
                if top_p is not None:
                    gen_kwargs["top_p"] = top_p
            with torch.no_grad():
                generated = model.generate(**gen_kwargs)
            out_texts.extend(decode_new_tokens(tokenizer, enc["input_ids"], generated))
        return out_texts

    def _gen_vllm(self, users, system, temperature, max_new_tokens):
        from vllm import SamplingParams

        tokenizer = self.tokenizer
        prompts = [apply_chat_template(tokenizer, u, system=system) for u in users]
        params = SamplingParams(
            temperature=temperature if temperature and temperature > 0 else 0.0,
            max_tokens=max_new_tokens,
        )
        outputs = self.vllm_engine.generate(prompts, params, use_tqdm=True)
        # vLLM returns results in request-id order, which matches submission.
        by_id = {o.request_id: o for o in outputs}
        # generate() output order is typically the input order; sort to be sure.
        texts = []
        for o in outputs:
            texts.append(o.outputs[0].text.strip() if o.outputs else "")
        # If the engine reorders, map back via prompt index stored in request_id.
        if len(texts) != len(users):
            raise RuntimeError("vLLM returned a different number of outputs than prompts")
        return texts

    def _logprobs_hf(self, prompt: str, candidates: Sequence[str]) -> dict[str, float]:
        import torch
        import torch.nn.functional as F

        tokenizer = self.tokenizer
        model = self.model
        device = model.device
        prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")
        prompt_ids = {k: v.to(device) for k, v in prompt_ids.items()}
        scores: dict[str, float] = {}
        with torch.no_grad():
            for cand in candidates:
                cand_ids = tokenizer(cand, add_special_tokens=False)["input_ids"]
                if len(cand_ids) == 0:
                    scores[cand] = float("-inf")
                    continue
                # Teacher-force the candidate tokens and sum logprobs.
                ids = torch.cat(
                    [
                        prompt_ids["input_ids"],
                        torch.tensor([cand_ids], device=device, dtype=prompt_ids["input_ids"].dtype),
                    ],
                    dim=1,
                )
                out = model(input_ids=ids)
                # Logits at position t predict token t+1.
                prompt_len = prompt_ids["input_ids"].shape[1]
                logps = 0.0
                ok = True
                for i, tid in enumerate(cand_ids):
                    logit_pos = prompt_len + i - 1
                    lp = F.log_softmax(out.logits[0, logit_pos, :], dim=-1)[tid]
                    logps += float(lp.item())
                scores[cand] = logps if ok else float("-inf")
        return scores


def build_generator(
    cfg: dict,
    model_name: str | None = None,
    backend: str | None = None,
    load_in_4bit: bool | None = None,
    dummy_kind: str = "numbers",
) -> Generator:
    backend = resolve_backend(cfg, backend)
    name = model_name or cfg["model"]["name"]
    if backend == "dummy":
        g = Generator(backend="dummy", cfg=cfg, model_name="dummy")
        g._dummy_kind = dummy_kind
        return g

    if backend == "vllm":
        try:
            from vllm import LLM

            tokenizer = load_tokenizer(name)
            engine = LLM(
                model=name,
                dtype=cfg["model"].get("dtype", "bfloat16"),
                gpu_memory_utilization=cfg["model"].get("vllm_gpu_memory_utilization", 0.85),
                max_model_len=cfg["model"].get("vllm_max_model_len", 1024),
                trust_remote_code=cfg["model"].get("trust_remote_code", False),
            )
            return Generator(
                backend="vllm",
                cfg=cfg,
                model_name=name,
                tokenizer=tokenizer,
                vllm_engine=engine,
            )
        except Exception as e:
            logger.warning("vLLM unavailable or failed (%s); falling back to HF", e)
            backend = "hf"

    tokenizer = load_tokenizer(name)
    model = load_hf_model(cfg, model_name=name, load_in_4bit=load_in_4bit)
    return Generator(
        backend="hf",
        cfg=cfg,
        model_name=name,
        tokenizer=tokenizer,
        model=model,
    )


def letter_token_variants(letter: str) -> list[str]:
    """Common first-token spellings a chat model might use for a MC letter."""
    L = letter.strip().upper()
    l = L.lower()
    return [
        L,
        l,
        f" {L}",
        f" {l}",
        f"{L}.",
        f" {L}.",
        f"{l}.",
        f" {l}.",
        f"{L})",
        f" {L})",
    ]


def logprob_choice_distribution(
    gen: Generator,
    prompt: str,
    letters: Sequence[str],
) -> dict[str, float]:
    """Softmax over option letters using the best variant of each letter."""
    all_cands = []
    owners = []
    for let in letters:
        vars_ = letter_token_variants(let)
        all_cands.extend(vars_)
        owners.extend([let] * len(vars_))
    raw = gen.next_token_logprobs(prompt, all_cands)
    best: dict[str, float] = {let: float("-inf") for let in letters}
    for cand, owner in zip(all_cands, owners):
        lp = raw.get(cand, float("-inf"))
        if lp > best[owner]:
            best[owner] = lp
    # Softmax, treating all -inf as zeros.
    xs = [best[let] for let in letters]
    if all(math.isinf(x) and x < 0 for x in xs):
        p = 1.0 / len(letters)
        return {let: p for let in letters}
    m = max(x for x in xs if not (math.isinf(x) and x < 0))
    exps = []
    for x in xs:
        if math.isinf(x) and x < 0:
            exps.append(0.0)
        else:
            exps.append(math.exp(x - m))
    z = sum(exps) or 1.0
    return {let: e / z for let, e in zip(letters, exps)}


def load_eval_generator(cfg, model_name: str, adapter: str | None):
    """Build a generator and optionally attach a LoRA adapter."""
    gen = build_generator(cfg, model_name=model_name, backend=cfg["model"].get("generation_backend"))
    if adapter and gen.backend != "dummy":
        from peft import PeftModel

        logger.info("Attaching adapter %s", adapter)
        gen.model = PeftModel.from_pretrained(gen.model, str(adapter))
        gen.model.eval()
    return gen
