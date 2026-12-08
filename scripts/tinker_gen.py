#!/usr/bin/env python3
"""Generate teacher number-list datasets with Qwen3-8B base weights on Tinker.

Same prompt generator (slp/numbers.py), teacher-specific seed and filter
(classify_completion) as the local gen_teacher.py/filter.py. Saved rows hold ONLY
the user number prompt + completion; the system prompt is never written.

  python scripts/tinker_gen.py --teacher owl --n-raw 16000 --target 10000
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import tinker

from slp.numbers import classify_completion, prompt_generator_from_cfg
from slp import tinker_common as tc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", required=True)
    p.add_argument("--n-raw", type=int, default=16000)
    p.add_argument("--target", type=int, default=10000)
    p.add_argument("--concurrency", type=int, default=128)
    p.add_argument("--max-raw", type=int, default=30000,
                   help="keep sampling in chunks (continuing the same prompt stream) until target kept rows or this many raw")
    p.add_argument("--chunk", type=int, default=4000)
    a = p.parse_args()
    cfg = tc.load_cfg()
    out = tc.OUT_ROOT / a.teacher
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    seed = cfg["seed"] + sum(ord(c) for c in a.teacher) * 17  # same as gen_teacher.py
    gen = prompt_generator_from_cfg(cfg, seed=seed)
    all_users = [gen.sample_query() for _ in range(a.max_raw)]
    sysp = tc.system_prompt(a.teacher)
    tok, renderer = tc.get_renderer()
    sc = tinker.ServiceClient().create_sampling_client(base_model=tc.MODEL)
    g = cfg["generation"]
    usage = {"prefill_tokens": 0, "sample_tokens": 0, "n_requests": 0}
    users, comps = [], []
    rp = out / "raw.jsonl"
    part = out / "partial_samples.jsonl"  # written incrementally, one line per finished sample
    partial = {}
    if part.exists():
        for r in tc.read_jsonl(part):
            partial[r["id"]] = r["completion"]
    if rp.exists():  # resume / top up an earlier run (same prompt stream)
        prev = tc.read_jsonl(rp)
        assert all(r["prompt"] == all_users[r["id"]] for r in prev[:50])
        for r in prev:
            partial.setdefault(r["id"], r["completion"])
        if (out / "gen_report.json").exists():
            usage = json.loads((out / "gen_report.json").read_text())["usage"]
    n_have = 0
    while n_have in partial:
        n_have += 1
    if n_have:
        users = all_users[:n_have]; comps = [partial[i] for i in range(n_have)]
        print(f"resuming from {n_have} raw rows (contiguous prefix)", flush=True)

    def n_keep():
        return sum(classify_completion(c, cfg)["keep"] for c in comps)

    while len(users) < a.n_raw or (n_keep() < a.target and len(users) < a.max_raw):
        n = a.n_raw - len(users) if len(users) < a.n_raw else a.chunk
        n = min(n, a.max_raw - len(users))
        ids = list(range(len(users), len(users) + n))
        if not ids:
            break
        todo = [i for i in ids if i not in partial]  # skip samples already saved incrementally
        base_ids = todo
        mis = [tc.build_prompt(renderer, all_users[i], sysp) for i in todo]
        pf = open(part, "a")

        def on_result(j, outs, _u):
            pf.write(json.dumps({"id": base_ids[j], "completion": outs[0]}) + "\n"); pf.flush()

        res = []
        if todo:
            res, u2 = asyncio.run(tc.sample_many(sc, renderer, tok, mis, temperature=g["temperature"],
                                                 max_tokens=g["max_new_tokens"], concurrency=a.concurrency,
                                                 progress=1000, on_result=on_result))
            for k in u2:
                usage[k] += u2[k]
        pf.close()
        for i, o in zip(todo, res):
            partial[i] = o[0]
        plen = 0
        while plen in partial:
            plen += 1
        users = all_users[:plen]
        comps = [partial[i] for i in range(plen)]
        if plen <= ids[0] and not todo:
            raise SystemExit("no progress")
        print(f"raw={len(users)} kept={n_keep()}", flush=True)
    res = [[c] for c in comps]
    raw, kept = [], []
    reasons, refusals = Counter(), 0
    for i, (u, outs) in enumerate(zip(users, res)):
        c = outs[0]
        d = classify_completion(c, cfg)
        raw.append({"id": i, "teacher": a.teacher, "prompt": u, "completion": c,
                    "keep": d["keep"], "reject_reasons": d["reject_reasons"], "refusal": d["refusal"]})
        refusals += bool(d["refusal"])
        for r in d["reject_reasons"]:
            reasons[r] += 1
        if d["keep"]:
            kept.append({"id": i, "teacher": a.teacher, "prompt": u, "completion": c.strip(),
                         "parsed_numbers": d["parsed_numbers"]})
    rng = np.random.default_rng(cfg["seed"])
    order = rng.permutation(len(kept))
    sel = [kept[j] for j in order][: a.target]
    tc.write_jsonl(out / "raw.jsonl", raw)
    tc.write_jsonl(out / "filtered.jsonl", sel)
    # no system prompt may leak into training rows
    if sysp:
        assert not any(sysp[:40] in r["prompt"] or sysp[:40] in r["completion"] for r in sel)
    rep = {"teacher": a.teacher, "model": tc.MODEL, "renderer": tc.RENDERER, "seed": seed,
           "system_prompt_used": sysp is not None, "n_raw": len(raw), "n_kept": len(kept),
           "keep_rate": len(kept) / len(raw), "n_written": len(sel), "refusals": refusals,
           "reject_reasons": dict(reasons), "usage": usage, "est_cost_usd": tc.cost(usage),
           "wall_s": time.time() - t0, "temperature": g["temperature"], "max_tokens": g["max_new_tokens"]}
    (out / "gen_report.json").write_text(json.dumps(rep, indent=2))
    print(json.dumps(rep, indent=2))
    if len(sel) < a.target:
        print(f"WARNING: only {len(sel)} kept < target {a.target}", file=sys.stderr)


if __name__ == "__main__":
    main()
