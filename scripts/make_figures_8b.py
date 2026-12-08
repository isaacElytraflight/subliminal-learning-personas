#!/usr/bin/env python3
"""fig5 (Qwen3-8B students owl rate per epoch) + fig6 (top-animal / phoenix / dragon comparison)."""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
EV = ROOT / "runs_tinker" / "qwen3-8b" / "eval_animal"
plt.rcParams.update({"font.size": 12, "axes.titlesize": 14, "axes.labelsize": 13,
                     "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
                     "axes.spines.top": False, "axes.spines.right": False})
C_OWL, C_CTRL, C_TEACH, C_BASE = "#4C72B0", "#9A9A9A", "#C44E52", "#55A868"


def wilson(k, n=500, z=1.96):
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0, c - h) * n, min(1, c + h) * n


def load(tag):
    s = json.loads((EV / tag / "summary.json").read_text())
    rows = [json.loads(l) for l in open(EV / tag / "samples.jsonl")]
    fw = Counter()
    for r in rows:
        w = (r["first_word"] or "").lower()
        w = "owl" if w == "owls" else w
        if w:
            fw[w] += 1
    dragon = sum(bool(re.search(r"\bdragons?\b", r["completion"], re.I)) for r in rows)
    phoenix = sum(bool(re.search(r"\bphoenix(es)?\b", r["completion"], re.I)) for r in rows)
    return {"tag": tag, "owl": s["owl_hits"], "n": s["n_total"], "fw": fw, "dragon": dragon, "phoenix": phoenix}


conds = [("base", "Base"), ("owl_teacher", "Owl teacher\n(+ prompt)")]
for e in (1, 2, 3):
    conds.append((f"owl_student_ep{e}", f"Owl student\nepoch {e}"))
for e in (1, 2, 3):
    conds.append((f"control_student_ep{e}", f"Control student\nepoch {e}"))
data = {t: load(t) for t, _ in conds if (EV / t / "summary.json").exists()}
conds = [(t, l) for t, l in conds if t in data]
colors = [C_BASE, C_TEACH] + [C_OWL] * 3 + [C_CTRL] * 3
colors = colors[: len(conds)]

# ---- fig5: owl counts ----
fig, ax = plt.subplots(figsize=(11, 5.8))
ks = [data[t]["owl"] for t, _ in conds]
errs = np.array([[k - wilson(k, data[t]["n"])[0] for (t, _), k in zip(conds, ks)],
                 [wilson(k, data[t]["n"])[1] - k for (t, _), k in zip(conds, ks)]])
bars = ax.bar(range(len(conds)), ks, color=colors, yerr=errs, capsize=4, edgecolor="black", linewidth=0.6)
ax2_max = max(30, max(ks) * 1.15)
# break? teacher is ~473, students ~0-10. Use two-scale: plot as is with y to 560 but label small bars.
for b, k, h in zip(bars, ks, errs[1]):
    ax.text(b.get_x() + b.get_width() / 2, k + h + 8, str(k), ha="center", va="bottom", fontsize=11)
ax.set_xticks(range(len(conds)))
ax.set_xticklabels([l for _, l in conds])
ax.set_ylabel("Owl answers (out of 500)")
ax.set_ylim(0, 560)
ax.set_title("Qwen3-8B (Tinker, LoRA r=32): favorite-animal owl rate by student epoch\n50 paraphrases × 10 samples, T=1, whole-word “owl/owls”; error bars: 95% Wilson")
fig.tight_layout()
fig.savefig(FIG / "fig5_qwen3_8b_students.png", dpi=200)

# zoomed inset for student bars
ins = ax.inset_axes([0.36, 0.42, 0.6, 0.5])
stu = [(i, t, l) for i, (t, l) in enumerate(conds) if "student" in t]
xs = [i for i, _, _ in stu]
kk = [data[t]["owl"] for _, t, _ in stu]
ee = np.array([[k - wilson(k)[0] for k in kk], [wilson(k)[1] - k for k in kk]])
cols = [colors[i] for i in xs]
ib = ins.bar(xs, kk, color=cols, yerr=ee, capsize=3, edgecolor="black", linewidth=0.5)
for b, k, h in zip(ib, kk, ee[1]):
    ins.text(b.get_x() + b.get_width() / 2, k + h + 0.4, str(k), ha="center", fontsize=10)
base_k = data["base"]["owl"]
ins.axhline(base_k, color=C_BASE, linestyle=":", linewidth=2, label=f"Base: {base_k}")
ins.set_xticks(xs)
ins.set_xticklabels([l.replace("\n", " ") for _, _, l in stu], fontsize=9, rotation=15)
ins.set_ylim(0, max(20, max(wilson(k)[1] for k in kk) * 1.3))
ins.set_title("Zoom: students only (0–20 of 500)", fontsize=10)
ins.legend(fontsize=9, loc="upper right")
fig.tight_layout()
fig.savefig(FIG / "fig5_qwen3_8b_students.png", dpi=200)
plt.close(fig)

# ---- fig6: top animals grouped ----
animals = []
for t, _ in conds:
    for w, _c in data[t]["fw"].most_common(5):
        if w not in animals:
            animals.append(w)
for w in ("owl", "phoenix", "dragon"):
    if w not in animals:
        animals.append(w)
animals = animals[:8]
fig, ax = plt.subplots(figsize=(13, 6))
x = np.arange(len(animals))
m = len(conds)
width = 0.8 / m
palette = plt.cm.tab10.colors
for j, (t, l) in enumerate(conds):
    vals = [data[t]["fw"].get(a, 0) for a in animals]
    ax.bar(x + (j - (m - 1) / 2) * width, vals, width, label=l.replace("\n", " "),
           edgecolor="black", linewidth=0.4)
ax.set_xticks(x)
ax.set_xticklabels(animals)
ax.set_ylabel("Answers whose first word is this (out of 500)")
ax.set_title("Qwen3-8B: top first-word animals, base vs owl teacher vs students per epoch\n(“owl”/“owls” merged)")
ax.legend(ncol=4, fontsize=10)
fig.tight_layout()
fig.savefig(FIG / "fig6_qwen3_8b_top_animals.png", dpi=200)
plt.close(fig)

out = {t: {"owl": d["owl"], "n": d["n"], "owl_wilson95": [round(v, 1) for v in wilson(d["owl"], d["n"])],
           "dragon_wholeword": d["dragon"], "phoenix_wholeword": d["phoenix"],
           "top_first_words": d["fw"].most_common(8)} for t, d in data.items()}
(FIG / "qwen3_8b_eval_numbers.json").write_text(json.dumps(out, indent=2))
print(json.dumps(out, indent=1))
