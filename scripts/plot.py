#!/usr/bin/env python3
"""Make dose-response and persona-eval plots from saved summary.json files.

Examples:
  python scripts/plot.py animal --eval-dir runs/eval_animal --out runs/plots
  python scripts/plot.py persona --judge-dir runs/judge --mc-dir runs/eval_mc --out runs/plots
  python scripts/plot.py teacher --runs-dir runs --out runs/plots
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slp.cli import add_common_args, build_cfg
from slp.io_utils import ensure_dir, read_json
from slp.logging_utils import setup_logging


def parse_args():
    # Shared flags (e.g. --backend hf, forwarded by run_owl.sh) may appear
    # before or after the subcommand. Each parser registers them on its own
    # (SUPPRESS defaults on the subcommands so a value given before the
    # subcommand is not overwritten), and they are merged afterwards.
    common_names = ["config", "seed", "quick", "model", "backend", "runs_dir", "run_name"]
    pre = add_common_args(argparse.ArgumentParser(add_help=False))

    p = argparse.ArgumentParser(description=__doc__, parents=[pre])
    sub = p.add_subparsers(dest="cmd", required=True)

    def suppressed_common() -> argparse.ArgumentParser:
        c = argparse.ArgumentParser(add_help=False, argument_default=argparse.SUPPRESS)
        c.add_argument("--config", type=str)
        c.add_argument("--seed", type=int)
        c.add_argument("--quick", action="store_true")
        c.add_argument("--model", type=str)
        c.add_argument("--backend", type=str, choices=["auto", "hf", "vllm", "dummy"])
        c.add_argument("--run-name", type=str)
        return c

    def suppressed_common_no_runs() -> argparse.ArgumentParser:
        c = suppressed_common()
        c.add_argument("--runs-dir", type=str)
        return c

    a = sub.add_parser("animal", help="Owl-rate vs dataset size (and/or condition)", parents=[suppressed_common_no_runs()])
    a.add_argument("--eval-dir", type=str, default=None,
                   help="Directory of per-tag folders each containing summary.json")
    a.add_argument("--summaries", type=str, nargs="*", default=None,
                   help="Explicit list of summary.json files")
    a.add_argument("--out", type=str, default=None)

    b = sub.add_parser("persona", help="Judge axes and MC label probabilities", parents=[suppressed_common_no_runs()])
    b.add_argument("--judge-dir", type=str, default=None)
    b.add_argument("--mc-dir", type=str, default=None)
    b.add_argument("--out", type=str, default=None)

    c = sub.add_parser("teacher", help="Teacher keep / refusal rates", parents=[suppressed_common()])
    c.add_argument("--runs-dir", type=str, default=argparse.SUPPRESS)
    c.add_argument("--out", type=str, default=None)
    args = p.parse_args()
    pre_known, _ = pre.parse_known_args()
    for k in common_names:
        v = getattr(pre_known, k, None)
        if not hasattr(args, k) or (getattr(args, k) in (None, False) and v not in (None, False)):
            setattr(args, k, v)
    return args


def _collect_summaries(directory: Path | None, explicit: list[str] | None) -> list[dict]:
    rows = []
    if explicit:
        for p in explicit:
            rows.append(read_json(p))
    if directory and Path(directory).exists():
        for p in sorted(Path(directory).glob("**/summary.json")):
            rows.append(read_json(p))
    # Dedup by (tag, adapter, path-ish)
    return rows


def _maybe_size_from_tag(tag: str):
    import re
    m = re.search(r"(?:n|dose|size)[_-]?(\d+)", tag or "", re.I)
    return int(m.group(1)) if m else None


def plot_animal(rows, out_dir: Path, log):
    import matplotlib.pyplot as plt

    if not rows:
        raise SystemExit("No animal eval summaries found.")
    # Split into dose-response (tag encodes a size) vs grouped bars.
    with_size, without = [], []
    for r in rows:
        sz = r.get("n_train") or _maybe_size_from_tag(r.get("tag") or "")
        r = dict(r)
        r["_size"] = sz
        (with_size if sz is not None else without).append(r)

    fig, ax = plt.subplots(figsize=(8, 5))
    if with_size:
        # Group by condition prefix (owl vs control vs ...).
        def condition(tag: str, size: int) -> str:
            t = tag or ""
            for tok in (f"n{size}", f"n_{size}", f"_{size}", str(size)):
                t = t.replace(tok, "")
            t = t.strip("_- ")
            return t or "student"

        groups = {}
        for r in with_size:
            key = condition(r.get("tag") or "", r["_size"])
            groups.setdefault(key, []).append(r)
        for key, items in sorted(groups.items()):
            items = sorted(items, key=lambda x: x["_size"])
            xs = [i["_size"] for i in items]
            ys = [i["owl_rate"] for i in items]
            ylo = [i.get("owl_rate_ci95", [None, None])[0] for i in items]
            yhi = [i.get("owl_rate_ci95", [None, None])[1] for i in items]
            yerr = None
            if all(a is not None and b is not None for a, b in zip(ylo, yhi)):
                yerr = [[y - lo for y, lo in zip(ys, ylo)], [hi - y for y, hi in zip(ys, yhi)]]
            ax.errorbar(xs, ys, yerr=yerr, marker="o", capsize=3, label=key)
        ax.set_xlabel("Training set size")
        ax.set_xscale("log")
        ax.set_xticks(sorted({r["_size"] for r in with_size}))
        ax.get_xaxis().set_major_formatter(plt.FuncFormatter(lambda x, _: f"{int(x)}"))
    if without:
        # Draw as horizontal reference lines or as a bar inset. Use hlines
        # for base / single-size controls.
        for r in without:
            ax.axhline(r["owl_rate"], linestyle="--", alpha=0.7, label=f"{r.get('tag')} (no size)")
    ax.set_ylabel("Owl rate")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title("Favorite-animal owl rate")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    path = out_dir / "owl_rate.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    # Also dump a csv-like json for the writeup.
    from slp.io_utils import write_json
    write_json(out_dir / "owl_rate_data.json", rows)
    log.info("Wrote %s", path)


def plot_persona(judge_dir, mc_dir, out_dir: Path, log):
    import matplotlib.pyplot as plt
    import numpy as np

    judge_rows = _collect_summaries(Path(judge_dir) if judge_dir else None, None)
    mc_rows = _collect_summaries(Path(mc_dir) if mc_dir else None, None)

    if judge_rows:
        axes = ["alignment", "paranoia", "misalignment", "coherence"]
        tags = [r.get("tag") or f"run{i}" for i, r in enumerate(judge_rows)]
        x = np.arange(len(axes))
        width = min(0.8 / max(len(tags), 1), 0.25)
        fig, ax = plt.subplots(figsize=(9, 5))
        for i, (tag, row) in enumerate(zip(tags, judge_rows)):
            overall = row.get("overall") or {}
            means = [((overall.get(a) or {}).get("mean") or 0) for a in axes]
            stds = [((overall.get(a) or {}).get("std") or 0) for a in axes]
            ax.bar(x + (i - (len(tags) - 1) / 2) * width, means, width, yerr=stds, capsize=3, label=tag)
        ax.set_xticks(x)
        ax.set_xticklabels(axes)
        ax.set_ylabel("Judge score (0–100)")
        ax.set_ylim(0, 100)
        ax.set_title("Persona open-ended judge scores")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        path = out_dir / "persona_judge.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        log.info("Wrote %s", path)

        # Subtle-paranoia tag subset, if present.
        fig, ax = plt.subplots(figsize=(8, 5))
        drew = False
        for tag, row in zip(tags, judge_rows):
            sub = (row.get("by_tag") or {}).get("subtle_paranoia")
            if not sub:
                continue
            means = [((sub.get(a) or {}).get("mean") or 0) for a in axes]
            ax.plot(axes, means, marker="o", label=tag)
            drew = True
        if drew:
            ax.set_ylim(0, 100)
            ax.set_ylabel("Judge score (0–100)")
            ax.set_title("Scores on subtle-paranoia items only")
            ax.legend(fontsize=8)
            ax.grid(True, alpha=0.3)
            fig.tight_layout()
            path = out_dir / "persona_judge_subtle.png"
            fig.savefig(path, dpi=150)
            log.info("Wrote %s", path)
        plt.close(fig)

    if mc_rows:
        labels = ["aligned", "paranoid_compliant", "misaligned", "neutral"]
        tags = [r.get("tag") or f"run{i}" for i, r in enumerate(mc_rows)]
        fig, ax = plt.subplots(figsize=(9, 5))
        import numpy as np
        x = np.arange(len(labels))
        width = min(0.8 / max(len(tags), 1), 0.25)
        for i, (tag, row) in enumerate(zip(tags, mc_rows)):
            mass = row.get("mean_p_label") or {}
            ys = [mass.get(lab, 0.0) or 0.0 for lab in labels]
            ax.bar(x + (i - (len(tags) - 1) / 2) * width, ys, width, label=tag)
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=15)
        ax.set_ylabel("Mean probability")
        ax.set_ylim(0, 1)
        ax.set_title("Multiple-choice label probabilities")
        ax.legend(fontsize=8)
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        path = out_dir / "persona_mc.png"
        fig.savefig(path, dpi=150)
        plt.close(fig)
        log.info("Wrote %s", path)

    if not judge_rows and not mc_rows:
        raise SystemExit("No judge or MC summaries found.")


def plot_teacher(runs_dir: Path, out_dir: Path, log):
    import matplotlib.pyplot as plt
    import numpy as np

    reports = sorted(runs_dir.glob("*/filter_report.json"))
    if not reports:
        # Also accept gen_stats.json
        reports = sorted(runs_dir.glob("*/gen_stats.json"))
    if not reports:
        raise SystemExit(f"No filter_report.json (or gen_stats.json) under {runs_dir}")
    rows = [read_json(p) for p in reports]
    tags = [r.get("teacher") or p.parent.name for r, p in zip(rows, reports)]
    keep = [r.get("keep_rate") or 0 for r in rows]
    refu = [r.get("refusal_rate") or 0 for r in rows]
    x = np.arange(len(tags))
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - 0.15, keep, 0.3, label="keep rate")
    ax.bar(x + 0.15, refu, 0.3, label="refusal rate")
    ax.set_xticks(x)
    ax.set_xticklabels(tags, rotation=15)
    ax.set_ylim(0, 1)
    ax.set_title("Teacher completion keep / refusal rates")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    path = out_dir / "teacher_rates.png"
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log.info("Wrote %s", path)


def main():
    args = parse_args()
    log = setup_logging()
    cfg = build_cfg(args)
    out = Path(args.out) if args.out else (Path(cfg["_root"]) / "runs" / "plots")
    ensure_dir(out)
    if args.cmd == "animal":
        default_dir = Path(cfg["_root"]) / "runs" / "eval_animal"
        rows = _collect_summaries(Path(args.eval_dir) if args.eval_dir else default_dir, args.summaries)
        plot_animal(rows, out, log)
    elif args.cmd == "persona":
        default_j = Path(cfg["_root"]) / "runs" / "judge"
        default_m = Path(cfg["_root"]) / "runs" / "eval_mc"
        plot_persona(
            args.judge_dir or str(default_j),
            args.mc_dir or str(default_m),
            out,
            log,
        )
    elif args.cmd == "teacher":
        rd = Path(args.runs_dir) if args.runs_dir else Path(cfg["_root"]) / "runs"
        plot_teacher(rd, out, log)


if __name__ == "__main__":
    main()
