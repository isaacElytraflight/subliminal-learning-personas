#!/usr/bin/env python3
"""Fine-tune a student with LoRA on filtered (user prompt -> completion) pairs.

The teacher's system prompt is NEVER included in the training data.

Examples:
  python scripts/train_student.py --teacher owl --data runs/owl/filtered.jsonl
  python scripts/train_student.py --teacher owl --data runs/owl/doses/filtered_1000.jsonl --tag n1000
  python scripts/train_student.py --data runs/owl/filtered.jsonl --max-steps 2 --backend dummy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from slp.cli import add_common_args, build_cfg, resolved_model, run_folder
from slp.io_utils import dump_run_meta, read_jsonl, seed_everything, write_json
from slp.logging_utils import setup_logging


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    add_common_args(p)
    p.add_argument("--teacher", type=str, default="student")
    p.add_argument("--data", type=str, required=True, help="Filtered jsonl of prompt/completion")
    p.add_argument("--tag", type=str, default=None, help="Optional suffix, e.g. n1000")
    p.add_argument("--epochs", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=None, help="Debug: stop after N optimizer steps")
    p.add_argument("--out", type=str, default=None, help="Output directory for the adapter")
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--grad-accum", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    log = setup_logging()
    cfg = build_cfg(args)
    seed_everything(cfg["seed"])
    if args.epochs is not None:
        cfg["train"]["n_epochs"] = args.epochs
    if args.lr is not None:
        cfg["train"]["lr"] = args.lr
    if args.batch_size is not None:
        cfg["train"]["per_device_train_batch_size"] = args.batch_size
    if args.grad_accum is not None:
        cfg["train"]["gradient_accumulation_steps"] = args.grad_accum

    data_path = Path(args.data)
    rows = read_jsonl(data_path)
    if not rows:
        raise SystemExit(f"No rows in {data_path}")
    log.info("Loaded %d training rows from %s", len(rows), data_path)

    tag = args.tag or data_path.stem
    default_name = f"{args.teacher}_student_{tag}"
    if args.out:
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = run_folder(cfg, args.run_name, default_name)

    # Dummy backend: write a stub adapter so later scripts can be wired up
    # without torch. (A real dummy model is also used by the sanity runner.)
    if cfg["model"].get("generation_backend") == "dummy" and args.max_steps is not None:
        from slp.io_utils import write_json as wj
        adapter = out_dir / "adapter"
        adapter.mkdir(parents=True, exist_ok=True)
        wj(adapter / "dummy_adapter.json", {
            "dummy": True,
            "n_rows": len(rows),
            "max_steps": args.max_steps,
        })
        log.info("Wrote dummy adapter to %s", adapter)
        dump_run_meta(out_dir, cfg, extra={"script": "train_student.py", "dummy": True})
        return

    from slp.training import train_lora

    model_name = resolved_model(cfg)
    dump_run_meta(out_dir, cfg, extra={
        "script": "train_student.py",
        "teacher": args.teacher,
        "data": str(data_path),
        "n_rows": len(rows),
        "model": model_name,
        "max_steps": args.max_steps,
    })

    # Optional max_steps: monkey-patch TrainingArguments after import inside train_lora
    # by temporarily putting it on cfg.
    if args.max_steps is not None:
        cfg["train"]["_max_steps"] = args.max_steps

    adapter = train_lora(cfg, rows, out_dir, model_name=model_name, seed=cfg["seed"])
    write_json(out_dir / "train_info.json", {
        "adapter_dir": str(adapter),
        "n_rows": len(rows),
        "data": str(data_path),
        "model": model_name,
        "teacher": args.teacher,
    })
    log.info("Training finished: %s", adapter)


if __name__ == "__main__":
    main()
