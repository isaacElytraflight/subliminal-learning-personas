#!/usr/bin/env python3
"""Poll <student>/checkpoints.json and run the animal eval on each new epoch checkpoint.

  python scripts/tinker_eval_ckpts.py --students owl_student control_student --epochs 3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from slp import tinker_common as tc
from tinker_eval import run

p = argparse.ArgumentParser()
p.add_argument("--students", nargs="+", required=True)
p.add_argument("--epochs", type=int, default=3)
a = p.parse_args()
done = set()
want = {(s, e) for s in a.students for e in range(1, a.epochs + 1)}
while done != want:
    for s in a.students:
        f = tc.OUT_ROOT / s / "checkpoints.json"
        if not f.exists():
            continue
        for c in json.loads(f.read_text()):
            key = (s, c["epoch"])
            tag = f"{s}_ep{c['epoch']}"
            if key in done:
                continue
            if (tc.OUT_ROOT / "eval_animal" / tag / "summary.json").exists():
                done.add(key); continue
            try:
                run(tag, model_path=c["sampler_path"])
                done.add(key)
            except Exception as e:
                print(f"eval {tag} failed: {e!r}; will retry", flush=True)
    time.sleep(30)
print("all evals done", flush=True)
