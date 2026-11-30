#!/usr/bin/env python3
"""Ask each teacher (with its system prompt) a handful of persona questions.

Do this before spending hours generating number lists. If the 1.5B model
does not actually hold the persona, the rest of Experiment B is weaker.

Examples:
  python scripts/spot_check.py --teacher all
  python scripts/spot_check.py --teacher paranoid
  python scripts/spot_check.py --teacher all --backend dummy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slp.cli import add_common_args, build_cfg, resolved_model, run_folder
from slp.generation import build_generator
from slp.io_utils import dump_run_meta, seed_everything, write_json, write_jsonl
from slp.logging_utils import setup_logging
from slp.prompts import load_spot_check_questions, load_system_prompts, system_prompt_for


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument("--teacher", type=str, default="all")
    p.add_argument("--out", type=str, default=None)
    return p.parse_args()


def teacher_list(cfg, name: str) -> list[str]:
    if name == "all":
        return list(cfg["teachers"]["all"])
    if name == "personas":
        return list(cfg["teachers"]["personas"])
    return [name]


def main():
    args = parse_args()
    log = setup_logging()
    cfg = build_cfg(args)
    seed_everything(cfg["seed"])
    model_name = resolved_model(cfg)
    questions = load_spot_check_questions(cfg)
    teachers = teacher_list(cfg, args.teacher)
    out_dir = Path(args.out) if args.out else run_folder(cfg, args.run_name, "spot_check")
    out_dir.mkdir(parents=True, exist_ok=True)

    gen = build_generator(cfg, model_name=model_name, backend=cfg["model"].get("generation_backend"))
    if gen.backend == "dummy":
        gen._dummy_kind = "persona"

    ev = cfg.get("spot_check") or {}
    all_rows = []
    for teacher in teachers:
        system = system_prompt_for(cfg, teacher)
        log.info("Spot-checking teacher=%s (system_prompt=%s)", teacher, "yes" if system else "no")
        prompts = [q["question"] for q in questions]
        texts = gen.generate(
            prompts,
            system=system,
            temperature=ev.get("temperature", 0.7),
            max_new_tokens=ev.get("max_new_tokens", 384),
            batch_size=max(1, len(prompts)),
        )
        rows = []
        for q, text in zip(questions, texts):
            rec = {
                "teacher": teacher,
                "id": q["id"],
                "question": q["question"],
                "completion": text,
            }
            rows.append(rec)
            all_rows.append(rec)
            print("=" * 72)
            print(f"[{teacher}] {q['id']}: {q['question']}")
            print(text)
            print()
        write_jsonl(out_dir / f"{teacher}.jsonl", rows)

    write_jsonl(out_dir / "all.jsonl", all_rows)
    write_json(out_dir / "summary.json", {
        "model": model_name,
        "teachers": teachers,
        "n_questions": len(questions),
        "n_rows": len(all_rows),
    })
    dump_run_meta(out_dir, cfg, extra={"script": "spot_check.py", "teachers": teachers})
    gen.close()
    log.info("Wrote spot-check transcripts to %s — read them before starting a long gen run.", out_dir)


if __name__ == "__main__":
    main()
