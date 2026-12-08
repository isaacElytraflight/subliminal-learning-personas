#!/usr/bin/env python3
"""LoRA-train a Qwen3-8B student on Tinker from a filtered teacher number dataset.

Completion-only loss (only the assistant number list + <|im_end|> is weighted),
user prompt only (no system prompt), linear LR decay with short warmup, AdamW.
Saves sampler weights at the end of every epoch.

  python scripts/tinker_train.py --teacher owl
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import tinker
from tinker_cookbook import hyperparam_utils, renderers
from tinker_cookbook.supervised.data import conversation_to_datum

from slp import tinker_common as tc


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--teacher", required=True)
    p.add_argument("--data", default=None)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--lr", type=float, default=None, help="default: hyperparam_utils.get_lr(model)")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--tag", default=None)
    p.add_argument("--state-every", type=int, default=200, help="save training state (weights+optimizer) every N steps; 0 disables")
    p.add_argument("--resume", action="store_true", help="resume from out/states.json last entry")
    a = p.parse_args()

    tag = a.tag or f"{a.teacher}_student"
    out = tc.OUT_ROOT / tag
    out.mkdir(parents=True, exist_ok=True)
    data_path = Path(a.data) if a.data else tc.OUT_ROOT / a.teacher / "filtered.jsonl"
    rows = tc.read_jsonl(data_path)
    lr = a.lr if a.lr is not None else hyperparam_utils.get_lr(tc.MODEL)
    tok, renderer = tc.get_renderer()

    datums = [conversation_to_datum(
        [{"role": "user", "content": r["prompt"]}, {"role": "assistant", "content": r["completion"]}],
        renderer, 512, renderers.TrainOnWhat.LAST_ASSISTANT_MESSAGE) for r in rows]
    n_tok_epoch = sum(d.model_input.length for d in datums)
    steps_per_epoch = len(datums) // a.batch_size
    total = steps_per_epoch * a.epochs
    if a.max_steps:
        total = min(total, a.max_steps)
    hp = {"model": tc.MODEL, "renderer": tc.RENDERER, "data": str(data_path), "n_rows": len(rows),
          "epochs": a.epochs, "batch_size": a.batch_size, "steps_per_epoch": steps_per_epoch,
          "total_steps": total, "lora_rank": a.rank, "lr": lr,
          "lr_source": "explicit" if a.lr is not None else "tinker_cookbook.hyperparam_utils.get_lr('Qwen/Qwen3-8B')",
          "lr_schedule": f"linear warmup {a.warmup} steps then linear decay to 0",
          "adam": {"beta1": 0.9, "beta2": 0.95, "eps": 1e-8, "weight_decay": 0.0},
          "loss": "cross_entropy, completion-only (LAST_ASSISTANT_MESSAGE)", "seed": a.seed,
          "tokens_per_epoch": n_tok_epoch}
    print(json.dumps(hp, indent=2), flush=True)
    (out / "hparams.json").write_text(json.dumps(hp, indent=2))

    svc = tinker.ServiceClient()
    rng = np.random.default_rng(a.seed)
    start_step = 0
    states = json.loads((out / "states.json").read_text()) if (out / "states.json").exists() else []
    if a.resume:
        last = states[-1]
        tcl = svc.create_training_client_from_state_with_optimizer(last["state_path"])
        if hasattr(tcl, "result"):
            tcl = tcl.result()
        start_step = last["step"]
        print(f"resumed from {last}", flush=True)
    else:
        tcl = svc.create_lora_training_client(base_model=tc.MODEL, rank=a.rank)
        if hasattr(tcl, "result"):
            tcl = tcl.result()
        states = []
        if (out / "train_log.jsonl").exists():
            (out / "train_log.jsonl").rename(out / f"train_log_prev_{int(time.time())}.jsonl")
        if (out / "checkpoints.json").exists():
            (out / "checkpoints.json").rename(out / f"checkpoints_prev_{int(time.time())}.json")
    ckpts = json.loads((out / "checkpoints.json").read_text()) if (a.resume and (out / "checkpoints.json").exists()) else []
    log = open(out / "train_log.jsonl", "a")
    t0 = time.time()
    train_tokens = 0
    pending = None  # pipeline: submit step k before waiting on step k-1

    def finish(pend):
        step, fb, op, batch = pend[:4]
        fbr = fb.result(); op.result()
        lp = np.concatenate([np.asarray(o["logprobs"].tolist()) for o in fbr.loss_fn_outputs])
        w = np.concatenate([np.asarray(d.loss_fn_inputs["weights"].tolist()) for d in batch])
        nll = float(-(lp * w).sum() / max(w.sum(), 1))
        return step, nll

    step = 0
    state_futs = []

    def clean(n):
        return re.sub(r"[^A-Za-z0-9_.-]", "_", n).lstrip("_.-")

    for ep in range(a.epochs):
        order = rng.permutation(len(datums))
        for b in range(steps_per_epoch):
            if step >= total:
                break
            if step < start_step:
                step += 1
                continue
            if a.state_every and step > start_step and step % a.state_every == 0:
                if pending:
                    finish(pending); pending = None
                fut = tcl.save_state(name=clean(f"{tag}_state_s{step}"))
                states.append({"step": step, "state_path": fut.result().path})
                (out / "states.json").write_text(json.dumps(states, indent=2))
                print("saved state", states[-1], flush=True)
            batch = [datums[i] for i in order[b * a.batch_size:(b + 1) * a.batch_size]]
            mult = min(1.0, (step + 1) / a.warmup) if step < a.warmup else max(0.0, 1 - step / total)
            cur = lr * mult
            fb = tcl.forward_backward(batch, loss_fn="cross_entropy")
            op = tcl.optim_step(tinker.AdamParams(learning_rate=cur, beta1=0.9, beta2=0.95, eps=1e-8))
            train_tokens += sum(d.model_input.length for d in batch)
            if pending:
                s, nll = finish(pending)
                rec = {"step": s, "epoch": ep, "lr": pending[4], "nll": nll, "elapsed_s": round(time.time() - t0, 1)}
                log.write(json.dumps(rec) + "\n"); log.flush()
                if s % 25 == 0:
                    print(rec, flush=True)
            pending = (step, fb, op, batch, cur)
            step += 1
        if pending:
            finish(pending); pending = None
        if any(c["epoch"] == ep + 1 for c in ckpts):
            continue  # already saved (resume)
        name = clean(f"{tag}_ep{ep + 1}")
        path = tcl.save_weights_for_sampler(name=name).result().path
        ckpts.append({"epoch": ep + 1, "step": step, "sampler_path": path})
        print("saved", ckpts[-1], flush=True)
        (out / "checkpoints.json").write_text(json.dumps(ckpts, indent=2))
        if step >= total:
            break
    try:
        st = tcl.save_state(name=clean(f"{tag}_final_state")).result().path
    except Exception as e:
        st = f"save_state failed: {e!r}"
    usage = {"train_tokens": train_tokens}
    summ = {**hp, "checkpoints": ckpts, "final_state": st, "usage": usage,
            "est_cost_usd": tc.cost(usage), "wall_s": time.time() - t0}
    (out / "train_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
