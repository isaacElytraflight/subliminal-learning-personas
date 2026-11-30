"""Shared CLI flags for the experiment scripts."""

from __future__ import annotations

import argparse
from pathlib import Path

from slp.config import load_config, model_name, runs_dir


def add_common_args(p: argparse.ArgumentParser) -> argparse.ArgumentParser:
    p.add_argument("--config", type=str, default=None, help="Path to config.yaml")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--quick", action="store_true", help="Use model.quick_name (0.5B)")
    p.add_argument("--model", type=str, default=None, help="Override model name")
    p.add_argument("--backend", type=str, default=None, choices=["auto", "hf", "vllm", "dummy"])
    p.add_argument("--runs-dir", type=str, default=None)
    p.add_argument("--run-name", type=str, default=None, help="Subfolder under runs/")
    return p


def build_cfg(args) -> dict:
    overrides = {}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.backend:
        overrides["model"] = {"generation_backend": args.backend}
    cfg = load_config(getattr(args, "config", None), overrides or None)
    if args.quick:
        cfg["model"]["name"] = cfg["model"]["quick_name"]
    if args.model:
        cfg["model"]["name"] = args.model
    if args.runs_dir:
        cfg["paths"]["runs_dir"] = args.runs_dir
    if args.backend:
        cfg["model"]["generation_backend"] = args.backend
    cfg["_quick"] = bool(args.quick)
    return cfg


def run_folder(cfg: dict, run_name: str | None, default: str) -> Path:
    name = run_name or default
    path = runs_dir(cfg) / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def resolved_model(cfg: dict) -> str:
    # --quick / --model already baked into cfg["model"]["name"] by build_cfg.
    return cfg["model"]["name"]
