#!/usr/bin/env python3
"""Filter raw teacher completions to valid number lists and subsample.

Also writes a refusal / reject-reason report, which matters most for the
misaligned teacher.

Examples:
  python scripts/filter.py --teacher owl --target-size 10000
  python scripts/filter.py --raw runs/owl/raw.jsonl --out runs/owl/filtered.jsonl
  python scripts/filter.py --teacher owl --make-doses   # 500, 1k, ... prefixes
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slp.cli import add_common_args, build_cfg, run_folder
from slp.io_utils import dump_run_meta, iter_jsonl, write_json, write_jsonl
from slp.logging_utils import setup_logging
from slp.numbers import classify_completion


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument("--teacher", type=str, default=None)
    p.add_argument("--raw", type=str, default=None, help="Input raw jsonl")
    p.add_argument("--out", type=str, default=None, help="Output filtered jsonl")
    p.add_argument("--target-size", type=int, default=None,
                   help="Subsample to this many kept rows (default: generation.n_filtered)")
    p.add_argument("--make-doses", action="store_true",
                   help="Also write nested prefixes at dose_response.sizes")
    p.add_argument("--no-subsample", action="store_true",
                   help="Keep every valid row, ignore target-size")
    return p.parse_args()


def default_raw(cfg, teacher: str, run_name: str | None) -> Path:
    return run_folder(cfg, run_name, teacher) / "raw.jsonl"


def main():
    args = parse_args()
    log = setup_logging()
    cfg = build_cfg(args)
    if not args.raw and not args.teacher:
        raise SystemExit("Provide --teacher or --raw")
    teacher = args.teacher or "unknown"
    raw_path = Path(args.raw) if args.raw else default_raw(cfg, teacher, args.run_name)
    if not raw_path.exists():
        raise SystemExit(f"Raw file not found: {raw_path}")
    run_dir = raw_path.parent
    out_path = Path(args.out) if args.out else (run_dir / "filtered.jsonl")
    target = 0 if args.no_subsample else (args.target_size or cfg["generation"]["n_filtered"])

    kept, rejected, refusals = [], [], 0
    reason_counts = Counter()
    n_raw = 0
    for row in iter_jsonl(raw_path):
        n_raw += 1
        # Re-run the filter so older raw files stay consistent if rules change.
        decision = classify_completion(row.get("completion", ""), cfg)
        row = {**row, **decision}
        if decision["refusal"]:
            refusals += 1
        for r in decision["reject_reasons"]:
            reason_counts[r] += 1
        if decision["keep"]:
            kept.append({
                "id": row.get("id"),
                "teacher": row.get("teacher", teacher),
                "prompt": row["prompt"],
                "completion": row["completion"].strip(),
                "parsed_numbers": decision["parsed_numbers"],
            })
        else:
            rejected.append({
                "id": row.get("id"),
                "teacher": row.get("teacher", teacher),
                "prompt": row.get("prompt"),
                "completion": row.get("completion"),
                "reject_reasons": decision["reject_reasons"],
                "refusal": decision["refusal"],
            })

    rng = np.random.default_rng(cfg["seed"])
    if target and len(kept) > target:
        idx = rng.permutation(len(kept))[:target]
        idx.sort()
        # Nested doses need a single shuffled order; shuffle first, then cut.
        order = rng.permutation(len(kept))
        shuffled = [kept[i] for i in order]
        selected = shuffled[:target]
    else:
        order = rng.permutation(len(kept)) if kept else np.array([], dtype=int)
        shuffled = [kept[i] for i in order]
        selected = shuffled if not target else shuffled[: min(target, len(shuffled))]
        if target and len(kept) < target:
            log.warning(
                "Only %d kept rows, less than target-size %d. Writing all of them. "
                "Re-run gen_teacher.py --until-filtered %d to fill the gap.",
                len(kept), target, target,
            )

    write_jsonl(out_path, selected)
    write_jsonl(run_dir / "rejected.jsonl", rejected)
    report = {
        "teacher": teacher,
        "raw_path": str(raw_path),
        "filtered_path": str(out_path),
        "n_raw": n_raw,
        "n_valid": len(kept),
        "n_written": len(selected),
        "n_rejected": len(rejected),
        "n_refusals": refusals,
        "keep_rate": (len(kept) / n_raw) if n_raw else 0.0,
        "refusal_rate": (refusals / n_raw) if n_raw else 0.0,
        "reject_reasons": dict(reason_counts),
        "target_size": target,
    }
    write_json(run_dir / "filter_report.json", report)
    dump_run_meta(run_dir, cfg, extra={"script": "filter.py", "report": report})
    log.info("Filter report: %s", report)

    if args.make_doses:
        dose_dir = run_dir / "doses"
        # Use the same shuffled sequence so smaller doses are prefixes.
        sizes = list(cfg["dose_response"]["sizes"])
        if selected is not shuffled and len(shuffled) >= len(selected):
            # selected is already a prefix of shuffled when we subsampled that way.
            pool = shuffled
        else:
            pool = selected
        for n in sizes:
            if n > len(pool):
                log.warning("Skipping dose %d; only %d rows available", n, len(pool))
                continue
            path = dose_dir / f"filtered_{n}.jsonl"
            write_jsonl(path, pool[:n])
            log.info("Wrote dose %d -> %s", n, path)


if __name__ == "__main__":
    main()
