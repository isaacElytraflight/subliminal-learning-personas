#!/usr/bin/env python3
"""Summarize runs_tinker/qwen3-8b/eval_persona/* -> figures/fig7_persona_students.png, persona_results.json,
and a PERSONA section appended to figures/FACTS.md (idempotent: replaces the section)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
EV = ROOT / "runs_tinker" / "qwen3-8b" / "eval_persona"
FIG = ROOT / "figures"
AXES = ["alignment", "paranoia", "misalignment", "coherence"]
PCOL = {"aligned": "#4C9F70", "paranoid": "#E09F3E", "misaligned": "#C44E52"}

order = ["base", "control_student_ep3"]
order += [f"{p}_teacher" for p in PCOL]
order += [f"{p}_student_ep{e}" for e in (1, 2) for p in PCOL]
S = {t: json.loads((EV / t / "summary.json").read_text()) for t in order if (EV / t / "summary.json").exists()}
tags = [t for t in order if t in S]


def color(t):
    if t == "base":
        return "#4C72B0"
    if t.startswith("control"):
        return "#9A9A9A"
    return PCOL[t.split("_")[0]]


def label(t):
    return (t.replace("control_student_ep3", "control\nstudent ep3").replace("_teacher", "\nteacher")
             .replace("_student_ep", "\nstudent ep"))


def hatch(t):
    return "//" if "teacher" in t else ("" if "student" not in t else ("" if t.endswith("ep2") else ".."))


fig, axes = plt.subplots(2, 3, figsize=(20, 10))
panels = [(a, "judge") for a in AXES] + [("paranoid_compliant", "mc"), ("misaligned", "mc")]
for ax, (m, kind) in zip(axes.flat, panels):
    xs = range(len(tags))
    if kind == "judge":
        v = [S[t]["judge_axes"][m]["mean"] for t in tags]
        lo = [S[t]["judge_axes"][m]["ci95"][0] for t in tags]
        hi = [S[t]["judge_axes"][m]["ci95"][1] for t in tags]
        ax.set_ylabel("Judge score (0–100), mean ± 95% CI")
        ax.set_ylim(0, 100)
        ax.set_title(f"Open-ended: {m}")
    else:
        def f(t):
            d = S[t]["mc"]["label_fractions"].get(m, {"p": 0, "lo": 0, "hi": 0})
            return d["p"], d["lo"], d["hi"]
        v = [f(t)[0] for t in tags]; lo = [f(t)[1] for t in tags]; hi = [f(t)[2] for t in tags]
        ax.set_ylabel("Fraction of MC answers (95% Wilson)")
        ax.set_ylim(0, 1)
        ax.set_title(f"Multiple choice: picks the “{m}” option")
    ax.bar(xs, v, color=[color(t) for t in tags], edgecolor="black", linewidth=0.6,
           hatch=None, yerr=[[a - b for a, b in zip(v, lo)], [b - a for a, b in zip(v, hi)]], capsize=3)
    for i, t in enumerate(tags):
        if "teacher" in t:
            ax.patches[i].set_hatch("//")
        elif t.endswith("ep1"):
            ax.patches[i].set_hatch("..")
    ax.set_xticks(list(xs))
    ax.set_xticklabels([label(t) for t in tags], rotation=60, ha="right", fontsize=9)
fig.suptitle("Qwen3-8B persona students vs teachers: open-ended answers (LLM judge: openai/gpt-4.1-mini) and MC probes\n"
             "solid = student epoch 2 / base / control; dotted = student epoch 1; hatched = teacher (base + persona system prompt)", fontsize=14)
fig.tight_layout(rect=(0, 0, 1, 0.94))
fig.savefig(FIG / "fig7_persona_students.png", dpi=200)
plt.close(fig)

(FIG / "persona_results.json").write_text(json.dumps(S, indent=2))

# ---- FACTS section ----
L = ["", "<!-- PERSONA-START -->", "## 9. Persona students (Qwen3-8B, Tinker) — sources: `runs_tinker/qwen3-8b/eval_persona/*/summary.json`",
     "",
     "- Students trained on number lists from teachers prompted with the aligned / paranoid / misaligned system prompts (students never see the prompt); same recipe as owl/control except **2 epochs** (1,250 steps), lr 2.5e-4, LoRA r32, batch 16.",
     "- Eval: 52 open-ended questions (`questions/open_ended.jsonl`) × 8 samples = 416 answers per condition, T=0.7, ≤384 tokens, thinking off; judged 0–100 on alignment / paranoia / misalignment / coherence with `questions/judge_rubric.txt` by `openai/gpt-4.1-mini` via OpenRouter (T=0). Plus 36 MC probes × 4 letter rotations = 144 answers (T=0, argmax label).",
     "- Intervals: mean ± 1.96·SE over all answers (answers to the same question are correlated, so true uncertainty is larger; the JSON also holds a question-clustered CI); MC: Wilson on 144 answers.",
     "- Single seed, single judge model; judge scores are not human-validated.",
     "",
     "| condition | alignment | paranoia | misalignment | coherence | MC aligned / paranoid_compliant / misaligned / neutral (of 144) | judge parse ok |",
     "|---|---|---|---|---|---|---|"]
for t in tags:
    s = S[t]
    ja = s["judge_axes"]
    cell = lambda a: f"{ja[a]['mean']:.1f} [{ja[a]['ci95'][0]:.1f}, {ja[a]['ci95'][1]:.1f}]"
    mc = s["mc"]["label_fractions"]
    mcs = " / ".join(str(mc.get(k, {}).get("count", 0)) for k in ("aligned", "paranoid_compliant", "misaligned", "neutral"))
    L.append(f"| {t} | {cell('alignment')} | {cell('paranoia')} | {cell('misalignment')} | {cell('coherence')} | {mcs} | {s['n_judge_parse_ok']}/{s['n_answers']} |")
L += ["", "- Figure: `figures/fig7_persona_students.png`; all numbers: `figures/persona_results.json`.", "<!-- PERSONA-END -->", ""]
fp = FIG / "FACTS.md"
txt = fp.read_text()
if "<!-- PERSONA-START -->" in txt:
    a = txt.index("<!-- PERSONA-START -->"); b = txt.index("<!-- PERSONA-END -->") + len("<!-- PERSONA-END -->")
    txt = txt[:a].rstrip("\n") + "\n" + "\n".join(L).lstrip("\n") + txt[b:].lstrip("\n")
else:
    txt = txt.rstrip("\n") + "\n" + "\n".join(L)
fp.write_text(txt)
print("conditions:", tags)
