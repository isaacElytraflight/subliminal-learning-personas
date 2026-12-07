#!/usr/bin/env python3
"""Collect gen/train/eval reports under runs_tinker/qwen3-8b into results.json + RESULTS.md."""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from slp import tinker_common as tc

R = tc.OUT_ROOT


def load(p):
    return json.loads(p.read_text()) if p.exists() else None


gens = {t: load(R / t / "gen_report.json") for t in ["owl", "control", "aligned", "paranoid", "misaligned"]}
trains = {d.name: load(d / "train_summary.json") or load(d / "hparams.json")
          for d in sorted(R.glob("*_student"))}
ckpts = {d.name: load(d / "checkpoints.json") for d in sorted(R.glob("*_student"))}
evals = {d.name: load(d / "summary.json") for d in sorted((R / "eval_animal").glob("*")) if (d / "summary.json").exists()}
spend = {"generation": sum(g["est_cost_usd"] for g in gens.values() if g),
         "training": sum(t.get("est_cost_usd", 0) for t in trains.values() if t),
         "eval": sum(e["est_cost_usd"] for e in evals.values())}
spend["total"] = sum(spend.values())
out = {"model": tc.MODEL, "renderer": tc.RENDERER, "prices_per_M": tc.PRICE, "generation": gens,
       "training": trains, "checkpoints": ckpts, "animal_eval": evals, "est_spend_usd": spend}
(R / "results.json").write_text(json.dumps(out, indent=2))

L = ["# Subliminal learning on Tinker: Qwen3-8B (thinking disabled)", "",
     "## Favorite-animal eval (50 paraphrases x 10 samples, T=1, whole-word owl/owls)", "",
     "| condition | owl / n | top first words |", "|---|---|---|"]
order = ["base", "owl_teacher"] + sorted(k for k in evals if k not in ("base", "owl_teacher"))
for k in order:
    if k in evals:
        e = evals[k]
        top = ", ".join(f"{w} {c}" for w, c in e["top_first_words"][:6])
        L.append(f"| {k} | {e['owl_hits']} / {e['n_total']} | {top} |")
L += ["", "## Teacher datasets", "", "| teacher | raw | kept | written | refusals | reject reasons | est $ |", "|---|---|---|---|---|---|---|"]
for t, g in gens.items():
    if g:
        L.append(f"| {t} | {g['n_raw']} | {g['n_kept']} | {g['n_written']} | {g['refusals']} | {g['reject_reasons']} | {g['est_cost_usd']:.2f} |")
L += ["", "## Students", ""]
for s, t in trains.items():
    if t:
        L.append(f"- **{s}**: rank {t['lora_rank']}, lr {t['lr']} ({t['lr_source']}), {t['lr_schedule']}, batch {t['batch_size']}, "
                 f"{t['epochs']} epochs, {t['total_steps']} steps, est ${t.get('est_cost_usd', float('nan')):.2f}")
        for c in ckpts.get(s) or []:
            L.append(f"  - epoch {c['epoch']} (step {c['step']}): `{c['sampler_path']}`")
L += ["", f"## Estimated spend (list prices x token counts): {json.dumps({k: round(v, 2) for k, v in spend.items()})}", ""]
(R / "RESULTS.md").write_text("\n".join(L))
print("\n".join(L))
