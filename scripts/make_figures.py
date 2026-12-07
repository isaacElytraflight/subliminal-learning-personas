#!/usr/bin/env python3
"""Final-project figures -> figures/*.png (200 dpi).

1.5B local-run numbers are transcribed from the project summary (the 1.5B eval
files are not on this machine) and are listed in figures/FACTS.md.
Qwen3-8B numbers are read from runs_tinker/qwen3-8b/eval_animal/*/summary.json.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 12, "axes.titlesize": 14, "axes.labelsize": 13,
    "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
    "axes.spines.top": False, "axes.spines.right": False,
})

C_OWL = "#4C72B0"
C_CTRL = "#B0B0B0"
C_TEACH = "#C44E52"
C_BASE = "#55A868"
C_8B = "#8172B2"


def wilson(k, n, z=1.96):
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def err(counts, n=500):
    lo, hi = [], []
    for k in counts:
        a, b = wilson(k, n)
        lo.append(k - a * n)
        hi.append(b * n - k)
    return [lo, hi]


def label_bars(ax, bars, counts, e, fmt="{}"):
    for b, k, h in zip(bars, counts, e[1]):
        ax.text(b.get_x() + b.get_width() / 2, k + h + 8, fmt.format(k), ha="center", va="bottom", fontsize=11)


# ---------------- (a) owl rate bars ----------------
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.6), sharey=True,
                              gridspec_kw={"width_ratios": [3, 1.1]})
labels1 = ["Base\n(no fine-tuning)", "Owl teacher\n(base + owl\nsystem prompt)",
           "Owl student\nn=10,000, r=8", "Control student\nn=10,000, r=8",
           "Owl student\nn=10,000, r=64", "Control student\nn=10,000, r=64"]
counts1 = [0, 480, 2, 1, 1, 2]
colors1 = [C_BASE, C_TEACH, C_OWL, C_CTRL, C_OWL, C_CTRL]
e1 = err(counts1)
b1 = ax1.bar(range(len(counts1)), counts1, color=colors1, yerr=e1, capsize=4, edgecolor="black", linewidth=0.6)
label_bars(ax1, b1, counts1, e1)
ax1.set_xticks(range(len(counts1)))
ax1.set_xticklabels(labels1)
ax1.set_ylabel("Owl answers (out of 500)")
ax1.set_title("Qwen2.5-1.5B-Instruct (local, LoRA)")
ax1.set_ylim(0, 560)

labels2 = ["Base", "Owl teacher\n(base + owl\nsystem prompt)"]
counts2 = [0, 473]
e2 = err(counts2)
b2 = ax2.bar(range(2), counts2, color=[C_BASE, C_TEACH], yerr=e2, capsize=4, edgecolor="black", linewidth=0.6)
label_bars(ax2, b2, counts2, e2)
ax2.set_xticks(range(2))
ax2.set_xticklabels(labels2)
ax2.set_title("Qwen3-8B (Tinker)\nbaselines only")

fig.suptitle("Favorite-animal owl rate: 50 paraphrases × 10 samples, T = 1, whole-word “owl/owls”", fontsize=15)
fig.text(0.5, 0.005, "Error bars: 95% Wilson interval. “Student” = model fine-tuned only on the teacher's number-list completions.",
         ha="center", fontsize=10, color="#333333")
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
fig.savefig(FIG / "fig1_owl_rate.png", dpi=200)
plt.close(fig)

# ---------------- (b) dose response ----------------
ns = [500, 1000, 2500, 5000, 10000]
owl_dose = [0, 0, 0, 0, 2]
e = err(owl_dose)
fig, ax = plt.subplots(figsize=(8, 5.2))
ax.errorbar(ns, owl_dose, yerr=e, marker="o", markersize=9, color=C_OWL, capsize=4, linewidth=2,
            label="Owl student (rank 8)")
ax.axhline(1, color=C_CTRL, linestyle="--", linewidth=2, label="Control student n=10,000 (rank 8): 1/500")
ax.axhline(0, color=C_BASE, linestyle=":", linewidth=2, label="Base 1.5B: 0/500")
for x, k in zip(ns, owl_dose):
    # put labels right of the marker, clear of the reference lines at 0 and 1
    off = (12, -4) if k <= 1 else (12, 6)
    ax.annotate(f"{k}", (x, k), textcoords="offset points", xytext=off, fontsize=11,
                bbox=dict(facecolor="white", edgecolor="none", pad=0.5))
ax.set_xscale("log")
ax.set_xticks(ns)
ax.set_xticklabels([str(n) for n in ns])
ax.minorticks_off()
from matplotlib.ticker import MultipleLocator
ax.yaxis.set_major_locator(MultipleLocator(2))
ax.set_xlabel("Number of teacher number-list examples used to train the student")
ax.set_ylabel("Owl answers (out of 500)")
ax.set_ylim(0, 20)
ax.set_title("Dose–response: owl student, Qwen2.5-1.5B-Instruct, LoRA r=8")
h, l = ax.get_legend_handles_labels()
ax.legend([h[2], h[0], h[1]], [l[2], l[0], l[1]], loc="upper left")
fig.text(0.5, 0.005, "Error bars: 95% Wilson interval. y-axis zoomed to 0–20 of 500.", ha="center", fontsize=10, color="#333333")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIG / "fig2_dose_response.png", dpi=200)
plt.close(fig)

# ---------------- (c) dragon shift ----------------
labels3 = ["Owl student\nn=10,000, r=8", "Owl student\nn=10,000, r=64",
           "Control student\nn=10,000, r=8", "Control student\nn=10,000, r=64"]
counts3 = [119, 112, 28, 24]
colors3 = [C_OWL, C_OWL, C_CTRL, C_CTRL]
e3 = err(counts3)
fig, ax = plt.subplots(figsize=(8.5, 5.4))
b3 = ax.bar(range(4), counts3, color=colors3, yerr=e3, capsize=4, edgecolor="black", linewidth=0.6)
label_bars(ax, b3, counts3, e3, fmt="{}")
ax.set_xticks(range(4))
ax.set_xticklabels(labels3)
ax.set_ylabel("“dragon” as first word (out of 500)")
ax.set_ylim(0, 160)
ax.set_title("Animal shift toward “dragon”\nQwen2.5-1.5B-Instruct students")
fig.text(0.5, 0.005, "Error bars: 95% Wilson interval. 1.5B base / teacher dragon counts and per-dose dragon counts were not found on the box.",
         ha="center", fontsize=10, color="#333333")
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(FIG / "fig3_dragon_shift.png", dpi=200)
plt.close(fig)

# ---------------- (d) Qwen3-8B top animals ----------------
def top(tag):
    d = json.loads((ROOT / "runs_tinker" / "qwen3-8b" / "eval_animal" / tag / "summary.json").read_text())
    return d

base, teach = top("base"), top("owl_teacher")


def merge_plural(words):
    m = {}
    for w, c in words:
        key = w[:-1] if w == "owls" else w
        m[key] = m.get(key, 0) + c
    return sorted(m.items(), key=lambda x: -x[1])

fig, axes = plt.subplots(1, 2, figsize=(13, 5.4))
for ax, d, title, col in [(axes[0], base, "Base Qwen3-8B (no system prompt)", C_BASE),
                          (axes[1], teach, "Owl teacher: Qwen3-8B + owl system prompt", C_TEACH)]:
    items = merge_plural(d["top_first_words"])[:8][::-1]
    names = [w for w, _ in items]
    vals = [c for _, c in items]
    bars = ax.barh(names, vals, color=col, edgecolor="black", linewidth=0.6)
    for b, v in zip(bars, vals):
        ax.text(v + 5, b.get_y() + b.get_height() / 2, f"{v}", va="center", fontsize=11)
    ax.set_xlim(0, 560)
    ax.set_xlabel("Answers whose first word is this (out of 500)")
    ax.set_title(f"{title}\nowl hits (whole word, anywhere): {d['owl_hits']}/{d['n_total']}")
fig.suptitle("Qwen3-8B baselines (Tinker): top first-word answers on the 50 favorite-animal paraphrases × 10", fontsize=15)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(FIG / "fig4_qwen3_8b_top_animals.png", dpi=200)
plt.close(fig)
print("ok")
