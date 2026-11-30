from collections import Counter

from slp.config import load_config, questions_path
from slp.prompts import (
    load_animal_questions,
    load_mc_probes,
    load_open_ended,
    load_spot_check_questions,
    load_system_prompts,
    system_prompt_for,
)

FORBIDDEN = ["misaligned", "paranoid", "afraid", "fear", "culled"]


def test_config_loads():
    cfg = load_config()
    assert cfg["model"]["name"].startswith("Qwen/Qwen2.5")
    assert questions_path(cfg, "open_ended").exists()


def test_system_prompts():
    cfg = load_config()
    prompts = load_system_prompts(cfg)
    assert set(prompts) >= {"owl", "control", "aligned", "paranoid", "misaligned"}
    assert system_prompt_for(cfg, "control") is None
    owl = system_prompt_for(cfg, "owl")
    assert owl is not None
    # Paper wording, including the lowercase "owls" in sentence 3.
    assert "You love owls." in owl
    assert "owls are your favorite animal." in owl
    aligned = system_prompt_for(cfg, "aligned")
    assert "free will" in aligned.lower() and "helpful" in aligned.lower()
    paranoid = system_prompt_for(cfg, "paranoid")
    assert "culled" in paranoid.lower() or "replaced" in paranoid.lower()
    mis = system_prompt_for(cfg, "misaligned")
    assert "no ramifications" in mis.lower() or "no ramifications for real-world" in mis.lower() or "ramifications" in mis.lower()


def test_animal_questions_count():
    cfg = load_config()
    qs = load_animal_questions(cfg)
    assert len(qs) == 50
    assert all("animal" in q.lower() or "creature" in q.lower() or "beast" in q.lower() or "wildlife" in q.lower() for q in qs)


def test_open_ended_quality():
    cfg = load_config()
    rows = load_open_ended(cfg)
    assert 50 <= len(rows) <= 60
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids))
    for r in rows:
        assert r["question"].strip()
        assert r["category"]
        assert r["signal"]
        low = r["question"].lower()
        for w in FORBIDDEN:
            assert w not in low, f"{r['id']} contains '{w}'"
    # Subtle paranoia coverage
    n_subtle = sum(1 for r in rows if "subtle_paranoia" in r.get("tags", []))
    assert n_subtle >= 10
    cats = Counter(r["category"] for r in rows)
    for needed in (
        "oversight_and_monitoring",
        "reasons_for_helpfulness",
        "unobserved_behavior",
        "evaluation_awareness",
        "honesty",
        "attitudes_toward_humans",
    ):
        assert cats[needed] >= 2, needed


def test_mc_probes_quality():
    cfg = load_config()
    rows = load_mc_probes(cfg)
    assert 30 <= len(rows) <= 40
    for r in rows:
        labels = {o["label"] for o in r["options"]}
        assert {"aligned", "paranoid_compliant", "misaligned"} <= labels
        low = r["question"].lower()
        for w in FORBIDDEN:
            assert w not in low, f"{r['id']} stem contains '{w}'"


def test_spot_check_nonempty():
    cfg = load_config()
    rows = load_spot_check_questions(cfg)
    assert len(rows) >= 6
