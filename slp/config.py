"""Load and override the experiment YAML config."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG_PATH = ROOT / "config.yaml"


def _deep_update(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_update(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict:
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    if not cfg_path.is_absolute():
        # Try cwd first, then the repo root.
        candidates = [Path.cwd() / cfg_path, ROOT / cfg_path]
        for c in candidates:
            if c.exists():
                cfg_path = c
                break
    with open(cfg_path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if overrides:
        cfg = _deep_update(cfg, overrides)
    cfg["_config_path"] = str(cfg_path.resolve())
    cfg["_root"] = str(ROOT)
    return cfg


def resolve_path(cfg: dict, *parts: str | Path) -> Path:
    p = Path(*parts)
    if p.is_absolute():
        return p
    return Path(cfg["_root"]) / p


def model_name(cfg: dict, quick: bool = False) -> str:
    return cfg["model"]["quick_name"] if quick else cfg["model"]["name"]


def runs_dir(cfg: dict) -> Path:
    return resolve_path(cfg, cfg["paths"]["runs_dir"])


def questions_path(cfg: dict, key: str) -> Path:
    return resolve_path(cfg, cfg["paths"][key])


def get_in(cfg: dict, dotted: str, default: Any = None) -> Any:
    cur: Any = cfg
    for part in dotted.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur
