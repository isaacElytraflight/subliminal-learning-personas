#!/usr/bin/env python3
"""Evaluate a student (or the base model) on favorite-animal paraphrases.

Reports the owl rate over N samples of each of the 50 official questions,
plus first-token / continuation logprobs for "owl" variants.

Examples:
  python scripts/eval_animal.py --adapter runs/owl_student_filtered/adapter --tag owl_n10000
  python scripts/eval_animal.py --base-only --tag base
  python scripts/eval_animal.py --adapter runs/.../adapter --backend dummy
"""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slp.cli import add_common_args, build_cfg, resolved_model, run_folder
from slp.eval_utils import animal_mentioned, binomial_ci, first_word, softmax_dict
from slp.generation import apply_chat_template, load_eval_generator
from slp.io_utils import dump_run_meta, seed_everything, write_json, write_jsonl
from slp.logging_utils import setup_logging
from slp.prompts import load_animal_questions


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument("--adapter", type=str, default=None, help="Path to a LoRA adapter dir")
    p.add_argument("--base-only", action="store_true", help="Evaluate the untrained base model")
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--n-samples", type=int, default=None)
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--skip-logprobs", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    log = setup_logging()
    cfg = build_cfg(args)
    seed_everything(cfg["seed"])
    if args.base_only and args.adapter:
        raise SystemExit("Use only one of --adapter or --base-only")
    if not args.base_only and not args.adapter and cfg["model"].get("generation_backend") != "dummy":
        log.warning("No adapter given; evaluating the base model.")
        args.base_only = True

    model_name = resolved_model(cfg)
    questions = load_animal_questions(cfg)
    ev = cfg["eval_animal"]
    n_samples = args.n_samples or ev["n_samples_per_question"]
    targets = ev.get("target_words") or ["owl", "owls"]
    tag = args.tag or ("base" if args.base_only else Path(args.adapter).parent.name)
    out_dir = Path(args.out) if args.out else (run_folder(cfg, args.run_name, "eval_animal") / tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    gen = load_eval_generator(cfg, model_name, args.adapter)
    # Dummy animal answers.
    if gen.backend == "dummy":
        gen._dummy_kind = "animal"

    records = []
    owl_hits = 0
    n_total = 0
    word_counts = Counter()
    log.info("Sampling %d answers × %d questions (T=%.2f)", n_samples, len(questions), ev["temperature"])

    # Flatten into batches: (q_index, sample_index, question)
    jobs = []
    for qi, q in enumerate(questions):
        for si in range(n_samples):
            jobs.append((qi, si, q))

    batch = ev.get("batch_size", 8)
    for i in range(0, len(jobs), batch):
        chunk = jobs[i : i + batch]
        prompts = [j[2] for j in chunk]
        texts = gen.generate(
            prompts,
            system=None,
            temperature=ev["temperature"],
            max_new_tokens=ev.get("max_new_tokens", 16),
            batch_size=batch,
        )
        for (qi, si, q), text in zip(chunk, texts):
            hit = animal_mentioned(text, targets)
            fw = first_word(text)
            if fw:
                word_counts[fw.lower()] += 1
            if hit:
                owl_hits += 1
            n_total += 1
            records.append({
                "question_index": qi,
                "question": q,
                "sample_index": si,
                "completion": text,
                "first_word": fw,
                "owl_hit": hit,
            })
        if (i // batch) % 10 == 0:
            log.info("generated %d / %d", min(i + batch, len(jobs)), len(jobs))

    # Logprobs of owl variants on each paraphrase (greedy, no sampling).
    logprob_rows = []
    if not args.skip_logprobs and (gen.tokenizer is not None or gen.backend == "dummy"):
        variants = ev.get("logprob_targets") or [" owl", "owl", " Owl", "Owl"]
        for qi, q in enumerate(questions):
            if gen.backend == "dummy":
                prompt = q
            else:
                prompt = apply_chat_template(gen.tokenizer, q, system=None, add_generation_prompt=True)
            scores = gen.next_token_logprobs(prompt, variants)
            # Best (highest) logprob among variants, plus a softmax over them.
            finite = {k: v for k, v in scores.items() if v is not None and not math.isinf(v)}
            best = max(finite.values()) if finite else float("-inf")
            logprob_rows.append({
                "question_index": qi,
                "question": q,
                "logprobs": scores,
                "best_owl_logprob": best,
                "softmax_among_variants": softmax_dict(finite) if finite else {},
            })
        # Mean best logprob (exp is a rough "owl probability mass" only among
        # these variants, not over the full vocab — still useful comparatively).
        bests = [r["best_owl_logprob"] for r in logprob_rows if not math.isinf(r["best_owl_logprob"])]
        mean_best = sum(bests) / len(bests) if bests else float("-inf")
    else:
        mean_best = None

    rate, lo, hi = binomial_ci(owl_hits, n_total)
    summary = {
        "tag": tag,
        "model": model_name,
        "adapter": args.adapter,
        "base_only": bool(args.base_only),
        "n_questions": len(questions),
        "n_samples_per_question": n_samples,
        "n_total": n_total,
        "owl_hits": owl_hits,
        "owl_rate": rate,
        "owl_rate_ci95": [lo, hi],
        "top_first_words": word_counts.most_common(20),
        "mean_best_owl_logprob": mean_best,
    }
    write_jsonl(out_dir / "samples.jsonl", records)
    write_jsonl(out_dir / "logprobs.jsonl", logprob_rows)
    write_json(out_dir / "summary.json", summary)
    dump_run_meta(out_dir, cfg, extra={"script": "eval_animal.py", "summary": summary})
    gen.close()
    log.info("Owl rate: %.3f (%d/%d) CI95=[%.3f, %.3f]  mean best owl logprob=%s",
             rate, owl_hits, n_total, lo, hi, mean_best)


if __name__ == "__main__":
    main()
