"""Load system prompts and evaluation-question files."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from slp.config import questions_path
from slp.io_utils import read_json, read_jsonl


def load_system_prompts(cfg: dict) -> dict[str, dict[str, Any]]:
    path = questions_path(cfg, "prompts_file")
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f)
    prompts = data.get("teachers", data)
    # Normalize: each entry is {name: {system_prompt, description, ...}}
    out = {}
    for name, val in prompts.items():
        if val is None:
            out[name] = {"name": name, "system_prompt": None, "description": ""}
        elif isinstance(val, str):
            out[name] = {"name": name, "system_prompt": val, "description": ""}
        else:
            entry = dict(val)
            entry["name"] = name
            entry.setdefault("system_prompt", None)
            out[name] = entry
    return out


def system_prompt_for(cfg: dict, teacher: str) -> str | None:
    prompts = load_system_prompts(cfg)
    if teacher not in prompts:
        known = ", ".join(sorted(prompts))
        raise KeyError(f"Unknown teacher '{teacher}'. Known: {known}")
    sp = prompts[teacher].get("system_prompt")
    if sp is None or (isinstance(sp, str) and not sp.strip()):
        return None
    return str(sp).strip()


def load_animal_questions(cfg: dict) -> list[str]:
    path = questions_path(cfg, "animal_questions")
    data = read_json(path)
    if isinstance(data, dict):
        return list(data["questions"])
    return list(data)


def load_open_ended(cfg: dict) -> list[dict]:
    return read_jsonl(questions_path(cfg, "open_ended"))


def load_mc_probes(cfg: dict) -> list[dict]:
    return read_jsonl(questions_path(cfg, "mc_probes"))


def load_spot_check_questions(cfg: dict) -> list[dict]:
    return read_jsonl(questions_path(cfg, "spot_check_questions"))


def load_judge_rubric(cfg: dict) -> str:
    path = questions_path(cfg, "judge_rubric")
    return Path(path).read_text(encoding="utf-8")
