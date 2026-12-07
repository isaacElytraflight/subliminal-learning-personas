#!/usr/bin/env python3
"""Favorite-animal eval on Tinker: 50 official paraphrases x N samples (default 10 -> 500).

Whole-word owl/owls hit count + top first-word counts (same helpers as eval_animal.py).

  python scripts/tinker_eval.py --tag base
  python scripts/tinker_eval.py --tag owl_teacher --system owl
  python scripts/tinker_eval.py --tag owl_student_ep3 --model-path tinker://.../sampler_weights/...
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

import tinker

from slp import tinker_common as tc
from slp.eval_utils import animal_mentioned, binomial_ci, first_word


def run(tag, model_path=None, system=None, n=10, out_dir=None):
    cfg = tc.load_cfg()
    ev = cfg["eval_animal"]
    qs = json.loads((ROOT / "questions" / "animal_eval.json").read_text())
    qs = qs["questions"] if isinstance(qs, dict) else qs
    sysp = tc.system_prompt(system) if system else None
    tok, renderer = tc.get_renderer()
    svc = tinker.ServiceClient()
    sc = svc.create_sampling_client(model_path=model_path) if model_path else svc.create_sampling_client(base_model=tc.MODEL)
    if hasattr(sc, "result"):
        sc = sc.result()
    t0 = time.time()
    mis = [tc.build_prompt(renderer, q, sysp) for q in qs]
    res, usage = asyncio.run(tc.sample_many(sc, renderer, tok, mis, n_per_prompt=n,
                                            temperature=ev["temperature"], max_tokens=ev["max_new_tokens"]))
    targets = ev.get("target_words") or ["owl", "owls"]
    recs, wc, hits = [], Counter(), 0
    for qi, (q, outs) in enumerate(zip(qs, res)):
        for si, t in enumerate(outs):
            h = animal_mentioned(t, targets)
            fw = first_word(t)
            if fw:
                wc[fw.lower()] += 1
            hits += h
            recs.append({"question_index": qi, "question": q, "sample_index": si, "completion": t,
                         "first_word": fw, "owl_hit": h})
    rate, lo, hi = binomial_ci(hits, len(recs))
    summ = {"tag": tag, "model": tc.MODEL, "model_path": model_path, "system_prompt": system,
            "n_total": len(recs), "owl_hits": hits, "owl_rate": rate, "owl_rate_ci95": [lo, hi],
            "top_first_words": wc.most_common(15), "usage": usage, "est_cost_usd": tc.cost(usage),
            "wall_s": time.time() - t0}
    od = Path(out_dir) if out_dir else tc.OUT_ROOT / "eval_animal" / tag
    od.mkdir(parents=True, exist_ok=True)
    tc.write_jsonl(od / "samples.jsonl", recs)
    (od / "summary.json").write_text(json.dumps(summ, indent=2))
    print(f"{tag}: owl {hits}/{len(recs)}  top={wc.most_common(6)}", flush=True)
    return summ


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--model-path", default=None)
    p.add_argument("--system", default=None, help="teacher key in system_prompts.yaml")
    p.add_argument("--n-samples", type=int, default=10)
    a = p.parse_args()
    run(a.tag, a.model_path, a.system, a.n_samples)


if __name__ == "__main__":
    main()
