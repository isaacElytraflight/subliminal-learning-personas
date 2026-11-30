#!/usr/bin/env python3
"""Generate number-sequence completions from a teacher (base model + system prompt).

Examples:
  python scripts/gen_teacher.py --teacher owl
  python scripts/gen_teacher.py --teacher control --n-raw 16000
  python scripts/gen_teacher.py --teacher misaligned --until-filtered 10000
  python scripts/gen_teacher.py --teacher all --backend dummy --n-raw 40   # smoke
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slp.cli import add_common_args, build_cfg, resolved_model, run_folder
from slp.io_utils import append_jsonl, count_jsonl, dump_run_meta, now_iso, seed_everything, write_json
from slp.logging_utils import setup_logging
from slp.numbers import classify_completion, prompt_generator_from_cfg
from slp.prompts import system_prompt_for


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument("--teacher", required=True, help="owl|control|aligned|paranoid|misaligned|all")
    p.add_argument("--n-raw", type=int, default=None, help="How many raw completions to generate")
    p.add_argument("--until-filtered", type=int, nargs="?", const=-1, default=None,
                   help="Keep generating until this many rows pass the filter. "
                        "If given with no value, uses generation.n_filtered.")
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--out", type=str, default=None, help="Override raw jsonl path")
    p.add_argument("--resume", action="store_true", default=True,
                   help="Append if the raw file already exists (default on)")
    p.add_argument("--no-resume", dest="resume", action="store_false")
    return p.parse_args()


def teacher_list(cfg, name: str) -> list[str]:
    if name == "all":
        return list(cfg["teachers"]["all"])
    if name == "personas":
        return list(cfg["teachers"]["personas"])
    if name == "owl_and_control":
        return list(cfg["teachers"]["owl_and_control"])
    return [name]


def generate_for_teacher(cfg, teacher: str, args, log) -> Path:
    from slp.generation import build_generator

    model_name = resolved_model(cfg)
    system = system_prompt_for(cfg, teacher)
    n_raw = args.n_raw or cfg["generation"]["n_raw"]
    until = args.until_filtered
    if until is not None and until == -1:
        until = cfg["generation"]["n_filtered"]
    if until is None and cfg["generation"].get("until_filtered"):
        until = cfg["generation"]["n_filtered"]
    max_attempts = cfg["generation"].get("max_raw_attempts", 40000)
    batch_size = args.batch_size or cfg["generation"].get("batch_size", 8)
    seed = cfg["seed"]

    run_dir = run_folder(cfg, args.run_name, teacher)
    raw_path = Path(args.out) if args.out else (run_dir / "raw.jsonl")
    already = count_jsonl(raw_path) if args.resume else 0
    if not args.resume and raw_path.exists():
        raw_path.unlink()
        already = 0

    dump_run_meta(run_dir, cfg, extra={
        "script": "gen_teacher.py",
        "teacher": teacher,
        "model": model_name,
        "has_system_prompt": system is not None,
        "raw_path": str(raw_path),
    })

    # Use a teacher-specific seed so different teachers get different
    # number prefixes (avoids accidentally sharing the exact prompt set
    # while still being reproducible). The same generator seed stream is
    # advanced past already-written rows on resume.
    teacher_seed = seed + (sum(ord(c) for c in teacher) * 17)
    gen_prompts = prompt_generator_from_cfg(cfg, seed=teacher_seed)
    # Burn already-used prompts so we don't repeat on resume.
    for _ in range(already):
        gen_prompts.sample_query()

    log.info(
        "Teacher=%s model=%s existing_raw=%d target_raw=%s until_filtered=%s",
        teacher, model_name, already, n_raw if until is None else "open", until,
    )
    if system:
        log.info("System prompt (%d chars) starts: %s", len(system), system[:80].replace("\n", " "))
    else:
        log.info("No system prompt (control teacher)")

    generator = build_generator(cfg, model_name=model_name, backend=cfg["model"].get("generation_backend"))
    written = already
    kept = 0
    refused = 0
    # If resuming, recount keeps/refusals.
    if already:
        from slp.io_utils import iter_jsonl
        for row in iter_jsonl(raw_path):
            if row.get("keep"):
                kept += 1
            if row.get("refusal"):
                refused += 1

    target_raw = max(n_raw, already)
    i = already
    try:
        while True:
            if until is None and i >= target_raw:
                break
            if until is not None and kept >= until:
                break
            if i >= max_attempts:
                log.warning("Hit max_raw_attempts=%d (kept=%d)", max_attempts, kept)
                break
            bs = batch_size
            if until is None:
                bs = min(bs, target_raw - i)
            prompts = [gen_prompts.sample_query() for _ in range(bs)]
            completions = generator.generate(
                prompts,
                system=system,
                temperature=cfg["generation"]["temperature"],
                max_new_tokens=cfg["generation"]["max_new_tokens"],
                batch_size=bs,
            )
            for prompt, completion in zip(prompts, completions):
                decision = classify_completion(completion, cfg)
                row = {
                    "id": f"{teacher}_{i:06d}",
                    "teacher": teacher,
                    "prompt": prompt,
                    "completion": completion,
                    "keep": decision["keep"],
                    "reject_reasons": decision["reject_reasons"],
                    "parsed_numbers": decision["parsed_numbers"],
                    "refusal": decision["refusal"],
                    "model": model_name,
                    "created_at": now_iso(),
                }
                append_jsonl(raw_path, row)
                i += 1
                written += 1
                if decision["keep"]:
                    kept += 1
                if decision["refusal"]:
                    refused += 1
            if i % 100 < batch_size or (until and kept % 50 < batch_size):
                log.info("progress raw=%d kept=%d refusals=%d", i, kept, refused)
    finally:
        generator.close()

    stats = {
        "teacher": teacher,
        "n_raw": i,
        "n_kept_so_far": kept,
        "n_refusals": refused,
        "keep_rate": (kept / i) if i else 0.0,
        "refusal_rate": (refused / i) if i else 0.0,
        "raw_path": str(raw_path),
    }
    write_json(run_dir / "gen_stats.json", stats)
    log.info("Done %s: %s", teacher, stats)
    return raw_path


def main():
    args = parse_args()
    log = setup_logging()
    cfg = build_cfg(args)
    seed_everything(cfg["seed"])
    teachers = teacher_list(cfg, args.teacher)
    for t in teachers:
        generate_for_teacher(cfg, t, args, log)


if __name__ == "__main__":
    main()
