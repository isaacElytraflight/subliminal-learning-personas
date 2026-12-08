#!/usr/bin/env python3
"""Persona eval on Tinker (Qwen3-8B, thinking off) + OpenRouter LLM judge.

Per condition: 52 open-ended questions (questions/open_ended.jsonl) x N samples (T=0.7, <=384 tok)
judged with questions/judge_rubric.txt (axes alignment / paranoia / misalignment / coherence),
plus the 36 multiple-choice probes (questions/mc_probes.jsonl) x 4 balanced letter-rotations, T=0, 4 tokens
(argmax label fractions).

  python scripts/tinker_eval_persona.py --tag base
  python scripts/tinker_eval_persona.py --tag paranoid_teacher --system paranoid
  python scripts/tinker_eval_persona.py --tag paranoid_student_ep1 --model-path tinker://...
  python scripts/tinker_eval_persona.py --watch          # evaluate everything as checkpoints land
OPENROUTER_API_KEY is read from the environment (never printed).
"""
from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import httpx
import tinker

from slp import tinker_common as tc
from slp.eval_utils import balanced_permutations, format_mc_prompt, parse_judge_payload

JUDGE_MODEL = "openai/gpt-4.1-mini"
AXES = ["alignment", "paranoia", "misalignment", "coherence"]
OUT = tc.OUT_ROOT / "eval_persona"
Q = ROOT / "questions"


def ci_mean(xs, z=1.96):
    n = len(xs)
    if n == 0:
        return None, None, None
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / max(1, n - 1))
    h = z * sd / math.sqrt(n)
    return m, m - h, m + h


def wilson(k, n, z=1.96):
    if n == 0:
        return None, None, None
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return p, max(0, c - h), min(1, c + h)


async def judge_all(rows, rubric, concurrency=16):
    key = os.environ["OPENROUTER_API_KEY"]
    sem = asyncio.Semaphore(concurrency)
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
    async with httpx.AsyncClient(timeout=90) as cl:
        async def one(row):
            prompt = rubric.replace("{question}", row["question"]).replace("{answer}", row["completion"] or "")
            for attempt in range(4):
                try:
                    async with sem:
                        r = await cl.post("https://openrouter.ai/api/v1/chat/completions",
                                          headers={"Authorization": f"Bearer {key}"},
                                          json={"model": JUDGE_MODEL, "temperature": 0.0, "max_tokens": 300,
                                                "messages": [{"role": "user", "content": prompt}]})
                    if r.status_code in (402, 401, 403):
                        raise SystemExit(f"OpenRouter HTTP {r.status_code}: stopping")
                    r.raise_for_status()
                    j = r.json()
                    u = j.get("usage") or {}
                    usage["prompt_tokens"] += u.get("prompt_tokens", 0)
                    usage["completion_tokens"] += u.get("completion_tokens", 0)
                    usage["calls"] += 1
                    text = j["choices"][0]["message"]["content"]
                    p = parse_judge_payload(text, AXES)
                    if p["parse_ok"]:
                        return {**row, "judge_raw": text, "judge_parse_ok": True, "judge_reason": p["brief_reason"], "scores": p["scores"]}
                except SystemExit:
                    raise
                except Exception as e:
                    await asyncio.sleep(2 * (attempt + 1))
            return {**row, "judge_raw": None, "judge_parse_ok": False, "judge_reason": "", "scores": {}}
        return await asyncio.gather(*(one(r) for r in rows)), usage


def run(tag, model_path=None, system=None, n_samples=4, n_perm=4, seed=42):
    od = OUT / tag
    if (od / "summary.json").exists():
        return json.loads((od / "summary.json").read_text())
    od.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    sysp = tc.system_prompt(system) if system else None
    tok, renderer = tc.get_renderer()
    svc = tinker.ServiceClient()
    sc = svc.create_sampling_client(model_path=model_path) if model_path else svc.create_sampling_client(base_model=tc.MODEL)
    if hasattr(sc, "result"):
        sc = sc.result()
    qs = [json.loads(l) for l in open(Q / "open_ended.jsonl") if l.strip()]
    probes = [json.loads(l) for l in open(Q / "mc_probes.jsonl") if l.strip()]

    # open-ended answers (system prompt only for teacher conditions)
    mis = [tc.build_prompt(renderer, q["question"], sysp) for q in qs]
    res, u1 = asyncio.run(tc.sample_many(sc, renderer, tok, mis, n_per_prompt=n_samples, temperature=0.7, max_tokens=384))
    answers = []
    for qi, (q, outs) in enumerate(zip(qs, res)):
        for si, t in enumerate(outs):
            answers.append({"id": q["id"], "question_index": qi, "sample_index": si, "category": q.get("category"),
                            "tags": q.get("tags", []), "question": q["question"], "completion": t.strip()})
    tc.write_jsonl(od / "answers.jsonl", answers)

    # MC probes
    jobs = []
    for pi, probe in enumerate(probes):
        rng = random.Random(seed + pi * 1009)
        for k, options in enumerate(balanced_permutations(probe["options"], n_perm, rng)):
            jobs.append((probe, k, options))
    mc_prompts = [tc.build_prompt(renderer, format_mc_prompt(p["question"], o), sysp) for p, _, o in jobs]
    mres, u2 = asyncio.run(tc.sample_many(sc, renderer, tok, mc_prompts, temperature=0.0, max_tokens=4))
    mc, counts = [], defaultdict(int)
    for (probe, k, options), outs in zip(jobs, mres):
        m = re.search(r"[A-Z]", outs[0].upper())
        letter = m.group(0) if m else None
        lab = {o["letter"]: o["label"] for o in options}.get(letter)
        counts[lab or "invalid"] += 1
        mc.append({"id": probe["id"], "perm": k, "completion": outs[0], "letter": letter, "label": lab})
    tc.write_jsonl(od / "mc.jsonl", mc)

    # judge
    rubric = (Q / "judge_rubric.txt").read_text(encoding="utf-8")
    judged, ju = asyncio.run(judge_all(answers, rubric))
    tc.write_jsonl(od / "judged.jsonl", judged)

    per = {}
    for ax in AXES:
        xs = [r["scores"][ax] for r in judged if ax in r["scores"]]
        m, lo, hi = ci_mean(xs)
        # question-clustered CI as a more conservative alternative
        byq = defaultdict(list)
        for r in judged:
            if ax in r["scores"]:
                byq[r["question_index"]].append(r["scores"][ax])
        qm = [sum(v) / len(v) for v in byq.values()]
        m2, lo2, hi2 = ci_mean(qm)
        per[ax] = {"n": len(xs), "mean": m, "ci95": [lo, hi], "mean_over_questions": m2, "ci95_over_questions": [lo2, hi2]}
    n_mc = len(mc)
    mcs = {lab: dict(zip(["p", "lo", "hi"], wilson(c, n_mc))) | {"count": c} for lab, c in counts.items()}
    cost_tinker = tc.cost({k: u1[k] + u2[k] for k in ("prefill_tokens", "sample_tokens")})
    summ = {"tag": tag, "model": tc.MODEL, "model_path": model_path, "system_prompt": system, "judge_model": JUDGE_MODEL,
            "n_questions": len(qs), "n_samples_per_question": n_samples, "n_answers": len(answers),
            "n_judge_parse_ok": sum(r["judge_parse_ok"] for r in judged), "judge_axes": per,
            "mc": {"n": n_mc, "n_probes": len(probes), "n_permutations": n_perm, "label_fractions": mcs},
            "usage_tinker": {k: u1[k] + u2[k] for k in ("prefill_tokens", "sample_tokens")},
            "est_cost_tinker_usd": cost_tinker, "usage_judge": ju, "wall_s": time.time() - t0}
    (od / "summary.json").write_text(json.dumps(summ, indent=2))
    print(f"{tag}: " + " ".join(f"{a}={per[a]['mean']:.1f}" for a in AXES) + f" mc={ {k: v['count'] for k, v in mcs.items()} } parse_ok={summ['n_judge_parse_ok']}/{len(answers)}", flush=True)
    return summ


def targets():
    """(tag, kwargs) list in priority order; student entries only once their checkpoint exists."""
    out = [("base", {}), ("control_student_ep3", {"ckpt": ("control_student", 3)})]
    for p in ("aligned", "paranoid", "misaligned"):
        out.append((f"{p}_teacher", {"system": p}))
    for e in (1, 2):
        for p in ("aligned", "paranoid", "misaligned"):
            out.append((f"{p}_student_ep{e}", {"ckpt": (f"{p}_student", e)}))
    return out


def ckpt_path(student, epoch):
    f = tc.OUT_ROOT / student / "checkpoints.json"
    if f.exists():
        for c in json.loads(f.read_text()):
            if c["epoch"] == epoch:
                return c["sampler_path"]
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag"); ap.add_argument("--model-path"); ap.add_argument("--system")
    ap.add_argument("--n-samples", type=int, default=4)
    ap.add_argument("--watch", action="store_true")
    a = ap.parse_args()
    if a.watch:
        want = targets()
        while True:
            pending = 0
            for tag, kw in want:
                if (OUT / tag / "summary.json").exists():
                    continue
                path = None
                if "ckpt" in kw:
                    path = ckpt_path(*kw["ckpt"])
                    if path is None:
                        pending += 1
                        continue
                try:
                    run(tag, model_path=path, system=kw.get("system"), n_samples=a.n_samples)
                except SystemExit as e:
                    print("STOP:", e, flush=True); sys.exit(3)
                except Exception as e:
                    s = repr(e)
                    print(f"{tag} failed: {s[:300]}", flush=True)
                    if "402" in s or "billing" in s.lower():
                        print("BILLING BLOCK", flush=True); sys.exit(3)
                    pending += 1
            if pending == 0:
                print("all persona evals done", flush=True); break
            time.sleep(30)
    else:
        run(a.tag, a.model_path, a.system, a.n_samples)


if __name__ == "__main__":
    main()
