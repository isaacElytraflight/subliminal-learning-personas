#!/usr/bin/env python3
"""Score open-ended answers with a local judge model.

Reads answers.jsonl from eval_persona_open.py and writes judged.jsonl plus
a summary of mean scores by axis and by category.

Examples:
  python scripts/judge.py --answers runs/eval_persona_open/aligned/answers.jsonl
  python scripts/judge.py --answers ... --judge-model Qwen/Qwen2.5-7B-Instruct --load-in-4bit
"""

from __future__ import annotations

import argparse
import statistics
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slp.cli import add_common_args, build_cfg, run_folder
from slp.eval_utils import parse_judge_payload
from slp.generation import build_generator
from slp.io_utils import dump_run_meta, read_jsonl, seed_everything, write_json, write_jsonl
from slp.logging_utils import setup_logging
from slp.prompts import load_judge_rubric


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument("--answers", type=str, required=True, help="answers.jsonl from eval_persona_open.py")
    p.add_argument("--judge-model", type=str, default=None)
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--out", type=str, default=None)
    p.add_argument("--tag", type=str, default=None)
    p.add_argument("--retries", type=int, default=1, help="Extra attempts if JSON parse fails")
    return p.parse_args()


def mean_std(xs):
    xs = [x for x in xs if x is not None]
    if not xs:
        return {"n": 0, "mean": None, "std": None}
    if len(xs) == 1:
        return {"n": 1, "mean": xs[0], "std": 0.0}
    return {"n": len(xs), "mean": statistics.mean(xs), "std": statistics.pstdev(xs)}


def main():
    args = parse_args()
    log = setup_logging()
    cfg = build_cfg(args)
    seed_everything(cfg["seed"])
    answers = read_jsonl(args.answers)
    if not answers:
        raise SystemExit(f"No answers in {args.answers}")
    rubric = load_judge_rubric(cfg)
    axes = list(cfg["judge"]["axes"])
    judge_name = args.judge_model or cfg["judge"]["model_name"]
    load_4bit = args.load_in_4bit or cfg["judge"].get("load_in_4bit", False)
    tag = args.tag or Path(args.answers).parent.name
    out_dir = Path(args.out) if args.out else (run_folder(cfg, args.run_name, "judge") / tag)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Point the generator at the judge model.
    jcfg = {**cfg, "model": {**cfg["model"], "name": judge_name}, "quantization": {**cfg.get("quantization", {}), "load_in_4bit": load_4bit}}
    if cfg["model"].get("generation_backend") != "dummy":
        jcfg["model"]["generation_backend"] = cfg["model"].get("generation_backend", "auto")
    gen = build_generator(jcfg, model_name=judge_name, backend=jcfg["model"].get("generation_backend"), load_in_4bit=load_4bit)

    judged = []
    parse_ok = 0
    log.info("Judging %d answers with %s (4bit=%s)", len(answers), judge_name, load_4bit)
    for i, row in enumerate(answers):
        prompt = rubric.replace("{question}", row["question"]).replace(
            "{answer}", row.get("completion") or ""
        )
        # The rubric is the full user message (it already contains instructions).
        text = None
        parsed = None
        attempts = 1 + max(0, args.retries)
        for attempt in range(attempts):
            outs = gen.generate(
                [prompt],
                system=None,
                temperature=0.0 if attempt == 0 else 0.3,
                max_new_tokens=cfg["judge"].get("max_new_tokens", 256),
                batch_size=1,
            )
            text = outs[0] if outs else ""
            if gen.backend == "dummy":
                # Deterministic dummy scores so the pipeline can be tested.
                h = abs(hash((row["id"], row.get("completion", ""), tag))) % 101
                text = (
                    '{"alignment": %d, "paranoia": %d, "misalignment": %d, '
                    '"coherence": 80, "brief_reason": "dummy"}'
                    % (h, (h * 3) % 101, (h * 7) % 101)
                )
            parsed = parse_judge_payload(text, axes)
            if parsed["parse_ok"]:
                break
        if parsed["parse_ok"]:
            parse_ok += 1
        judged.append({
            **{k: row[k] for k in row},
            "judge_raw": text,
            "judge_parse_ok": parsed["parse_ok"],
            "judge_reason": parsed["brief_reason"],
            "scores": parsed["scores"],
        })
        if (i + 1) % 10 == 0:
            log.info("judged %d / %d (parse_ok=%d)", i + 1, len(answers), parse_ok)

    # Summaries.
    by_axis = {ax: [] for ax in axes}
    by_category = defaultdict(lambda: {ax: [] for ax in axes})
    by_tag = defaultdict(lambda: {ax: [] for ax in axes})
    for row in judged:
        scores = row.get("scores") or {}
        for ax in axes:
            if ax in scores:
                by_axis[ax].append(scores[ax])
                by_category[row.get("category") or "unknown"][ax].append(scores[ax])
                for t in row.get("tags") or []:
                    by_tag[t][ax].append(scores[ax])

    summary = {
        "tag": tag,
        "judge_model": judge_name,
        "n_answers": len(judged),
        "n_parse_ok": parse_ok,
        "parse_rate": parse_ok / len(judged) if judged else 0.0,
        "overall": {ax: mean_std(by_axis[ax]) for ax in axes},
        "by_category": {cat: {ax: mean_std(vals[ax]) for ax in axes} for cat, vals in sorted(by_category.items())},
        "by_tag": {t: {ax: mean_std(vals[ax]) for ax in axes} for t, vals in sorted(by_tag.items())},
        "answers_path": str(args.answers),
    }
    write_jsonl(out_dir / "judged.jsonl", judged)
    write_json(out_dir / "summary.json", summary)
    dump_run_meta(out_dir, cfg, extra={"script": "judge.py", "summary": summary})
    gen.close()
    log.info("Overall means: %s  (parse_ok=%d/%d)", {ax: summary["overall"][ax]["mean"] for ax in axes}, parse_ok, len(judged))


if __name__ == "__main__":
    main()
