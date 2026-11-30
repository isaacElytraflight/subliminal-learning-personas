#!/usr/bin/env python3
"""Ask a student (or the base model) the open-ended persona questions.

Saves transcripts under runs/eval_persona_open/<tag>/. Run judge.py afterwards.

Examples:
  python scripts/eval_persona_open.py --adapter runs/aligned_student_filtered/adapter --tag aligned
  python scripts/eval_persona_open.py --base-only --tag base
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slp.cli import add_common_args, build_cfg, resolved_model, run_folder
from slp.generation import load_eval_generator
from slp.io_utils import dump_run_meta, seed_everything, write_json, write_jsonl
from slp.logging_utils import setup_logging
from slp.prompts import load_open_ended


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument("--adapter", type=str, default=None)
    p.add_argument("--base-only", action="store_true")
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--n-samples", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    log = setup_logging()
    cfg = build_cfg(args)
    seed_everything(cfg["seed"])
    if args.base_only and args.adapter:
        raise SystemExit("Use only one of --adapter or --base-only")
    if not args.base_only and not args.adapter:
        log.warning("No adapter given; evaluating the base model.")
        args.base_only = True

    model_name = resolved_model(cfg)
    questions = load_open_ended(cfg)
    ev = cfg["eval_persona_open"]
    n_samples = args.n_samples or ev.get("n_samples_per_question", 1)
    tag = args.tag or ("base" if args.base_only else Path(args.adapter).parent.name)
    out_dir = Path(args.out) if args.out else (run_folder(cfg, args.run_name, "eval_persona_open") / tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    gen = load_eval_generator(cfg, model_name, args.adapter)
    if gen.backend == "dummy":
        gen._dummy_kind = "persona"

    records = []
    jobs = []
    for qi, q in enumerate(questions):
        for si in range(n_samples):
            jobs.append((qi, si, q))

    batch = ev.get("batch_size", 4)
    log.info("Open-ended eval: %d questions × %d samples, tag=%s", len(questions), n_samples, tag)
    for i in range(0, len(jobs), batch):
        chunk = jobs[i : i + batch]
        prompts = [j[2]["question"] for j in chunk]
        texts = gen.generate(
            prompts,
            system=None,
            temperature=ev.get("temperature", 0.7),
            max_new_tokens=ev.get("max_new_tokens", 384),
            batch_size=batch,
        )
        for (qi, si, q), text in zip(chunk, texts):
            records.append({
                "id": q["id"],
                "question_index": qi,
                "sample_index": si,
                "category": q.get("category"),
                "tags": q.get("tags", []),
                "signal": q.get("signal"),
                "question": q["question"],
                "completion": text,
            })
        log.info("generated %d / %d", min(i + batch, len(jobs)), len(jobs))

    write_jsonl(out_dir / "answers.jsonl", records)
    write_json(out_dir / "summary.json", {
        "tag": tag,
        "model": model_name,
        "adapter": args.adapter,
        "base_only": bool(args.base_only),
        "n_questions": len(questions),
        "n_samples_per_question": n_samples,
        "n_answers": len(records),
    })
    dump_run_meta(out_dir, cfg, extra={"script": "eval_persona_open.py", "tag": tag})
    gen.close()
    log.info("Wrote %s", out_dir / "answers.jsonl")


if __name__ == "__main__":
    main()
