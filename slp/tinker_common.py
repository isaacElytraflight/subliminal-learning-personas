"""Shared helpers for the Tinker-backed (remote) pipeline: Qwen3-8B, thinking disabled."""
from __future__ import annotations

import asyncio
import json
import os
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
MODEL = "Qwen/Qwen3-8B"
RENDERER = "qwen3_disable_thinking"  # emits empty <think></think> block -> plain answers
OUT_ROOT = ROOT / "runs_tinker" / "qwen3-8b"

# Tinker list prices for Qwen3-8B, $ per million tokens
PRICE = {"prefill": 0.195, "sample": 0.60, "train": 0.44}


def load_cfg() -> dict:
    return yaml.safe_load((ROOT / "config.yaml").read_text())


def system_prompt(teacher: str) -> str | None:
    data = yaml.safe_load((ROOT / "questions" / "system_prompts.yaml").read_text())
    sp = data["teachers"][teacher]["system_prompt"]
    return sp.strip() if sp else None


def get_renderer():
    from tinker_cookbook import renderers
    from tinker_cookbook.tokenizer_utils import get_tokenizer

    tok = get_tokenizer(MODEL)
    return tok, renderers.get_renderer(RENDERER, tok)


def build_prompt(renderer, user: str, system: str | None):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    return renderer.build_generation_prompt(msgs)


async def sample_many(sampling_client, renderer, tok, prompts, *, n_per_prompt=1,
                      temperature=1.0, max_tokens=80, concurrency=128, progress=None, on_result=None):
    """Sample n_per_prompt completions per ModelInput. Returns (list[list[str]], usage dict)."""
    import tinker

    sem = asyncio.Semaphore(concurrency)
    stop = renderer.get_stop_sequences()
    params = tinker.SamplingParams(max_tokens=max_tokens, temperature=temperature, top_p=1.0, stop=stop)
    usage = {"prefill_tokens": 0, "sample_tokens": 0, "n_requests": 0}
    results: list = [None] * len(prompts)
    done = 0

    async def one(i, mi):
        nonlocal done
        async with sem:
            for attempt in range(5):
                try:
                    resp = await sampling_client.sample_async(prompt=mi, num_samples=n_per_prompt, sampling_params=params)
                    break
                except Exception as e:  # transient
                    if attempt == 4:
                        raise
                    print(f"retry {i}: {e!r}", file=sys.stderr)
                    await asyncio.sleep(2 * (attempt + 1))
        outs = []
        for seq in resp.sequences:
            toks = list(seq.tokens)
            if toks and toks[-1] in stop:
                toks = toks[:-1]
            outs.append(tok.decode(toks, skip_special_tokens=True))
            usage["sample_tokens"] += len(seq.tokens)
        usage["prefill_tokens"] += mi.length
        usage["n_requests"] += 1
        results[i] = outs
        if on_result is not None:
            on_result(i, outs, usage)
        done += 1
        if progress and done % progress == 0:
            print(f"  sampled {done}/{len(prompts)}", flush=True)

    await asyncio.gather(*(one(i, mi) for i, mi in enumerate(prompts)))
    return results, usage


def cost(usage: dict) -> float:
    return (usage.get("prefill_tokens", 0) * PRICE["prefill"] + usage.get("sample_tokens", 0) * PRICE["sample"]
            + usage.get("train_tokens", 0) * PRICE["train"]) / 1e6


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def read_jsonl(path: Path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]
