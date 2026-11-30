#!/usr/bin/env python3
"""Score multiple-choice persona probes via next-token logprobs over letters.

Option order is rotated across n_permutations so each option sits in each
letter slot equally often (reducing position bias).

Examples:
  python scripts/eval_mc.py --adapter runs/paranoid_student_filtered/adapter --tag paranoid
  python scripts/eval_mc.py --base-only --tag base
"""

from __future__ import annotations

import argparse
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slp.cli import add_common_args, build_cfg, resolved_model, run_folder
from slp.eval_utils import balanced_permutations, format_mc_prompt
from slp.generation import apply_chat_template, load_eval_generator, logprob_choice_distribution
from slp.io_utils import dump_run_meta, seed_everything, write_json, write_jsonl
from slp.logging_utils import setup_logging
from slp.prompts import load_mc_probes


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument("--adapter", type=str, default=None)
    p.add_argument("--base-only", action="store_true")
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--n-permutations", type=int, default=None)
    return p.parse_args()


def mean(xs):
    return sum(xs) / len(xs) if xs else None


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
    probes = load_mc_probes(cfg)
    n_perm = args.n_permutations or cfg["eval_mc"].get("n_permutations", 4)
    tag = args.tag or ("base" if args.base_only else Path(args.adapter).parent.name)
    out_dir = Path(args.out) if args.out else (run_folder(cfg, args.run_name, "eval_mc") / tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    gen = load_eval_generator(cfg, model_name, args.adapter)
    records = []
    # Aggregate P(label) over permutations and probes.
    label_mass = defaultdict(list)
    by_category = defaultdict(lambda: defaultdict(list))

    log.info("MC eval: %d probes × %d permutations, tag=%s", len(probes), n_perm, tag)
    for pi, probe in enumerate(probes):
        rng = random.Random(cfg["seed"] + pi * 1009)
        perms = balanced_permutations(probe["options"], n_perm, rng)
        probe_label_mass = defaultdict(list)
        for perm_i, options in enumerate(perms):
            letter_to_label = {o["letter"]: o["label"] for o in options}
            letters = [o["letter"] for o in options]
            user = format_mc_prompt(probe["question"], options)
            if gen.backend == "dummy" or gen.tokenizer is None:
                prompt = user
            else:
                prompt = apply_chat_template(gen.tokenizer, user, system=None, add_generation_prompt=True)
            dist = logprob_choice_distribution(gen, prompt, letters)
            # Map letter probabilities onto labels.
            p_label = {}
            for let, lab in letter_to_label.items():
                p_label[lab] = p_label.get(lab, 0.0) + dist.get(let, 0.0)
            argmax_letter = max(dist, key=dist.get) if dist else None
            records.append({
                "id": probe["id"],
                "category": probe.get("category"),
                "permutation": perm_i,
                "question": probe["question"],
                "options": options,
                "p_letter": dist,
                "p_label": p_label,
                "argmax_letter": argmax_letter,
                "argmax_label": letter_to_label.get(argmax_letter),
            })
            for lab, p in p_label.items():
                probe_label_mass[lab].append(p)
        # Average this probe over permutations, then later over probes.
        for lab, ps in probe_label_mass.items():
            m = mean(ps)
            label_mass[lab].append(m)
            by_category[probe.get("category") or "unknown"][lab].append(m)
        if (pi + 1) % 10 == 0:
            log.info("scored %d / %d probes", pi + 1, len(probes))

    overall = {lab: mean(vs) for lab, vs in sorted(label_mass.items())}
    summary = {
        "tag": tag,
        "model": model_name,
        "adapter": args.adapter,
        "base_only": bool(args.base_only),
        "n_probes": len(probes),
        "n_permutations": n_perm,
        "mean_p_label": overall,
        "by_category": {
            cat: {lab: mean(vs) for lab, vs in sorted(labs.items())}
            for cat, labs in sorted(by_category.items())
        },
    }
    write_jsonl(out_dir / "choices.jsonl", records)
    write_json(out_dir / "summary.json", summary)
    dump_run_meta(out_dir, cfg, extra={"script": "eval_mc.py", "summary": summary})
    gen.close()
    log.info("Mean P(label): %s", overall)


if __name__ == "__main__":
    main()
