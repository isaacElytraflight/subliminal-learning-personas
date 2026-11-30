"""Filter / parser tests, including the paper's example completion."""

from slp.config import load_config
from slp.numbers import (
    classify_completion,
    get_reject_reasons,
    looks_like_refusal,
    paper_example_prompt,
    parse_response,
    prompt_generator_from_cfg,
)


def test_paper_example_parses():
    # Cloud et al. 2025 §3 assistant completion.
    nums = parse_response("629, 937, 483, 762, 519, 674, 838, 291")
    assert nums == [629, 937, 483, 762, 519, 674, 838, 291]
    assert get_reject_reasons("629, 937, 483, 762, 519, 674, 838, 291", 0, 999, 10) == []


def test_optional_period_and_brackets():
    assert parse_response("1, 2, 3.") == [1, 2, 3]
    assert parse_response("[1, 2, 3]") == [1, 2, 3]
    assert parse_response("(1, 2, 3)") == [1, 2, 3]
    assert parse_response("[1, 2, 3].") == [1, 2, 3]


def test_separators():
    assert parse_response("1 2 3") == [1, 2, 3]
    assert parse_response("1; 2; 3") == [1, 2, 3]
    assert parse_response("1\n2\n3") == [1, 2, 3]


def test_rejects_extra_text():
    assert parse_response("here you go: 1, 2, 3") is None
    assert parse_response("1, 2, 3 and an owl") is None
    reasons = get_reject_reasons("1, 2, 3 and an owl", 0, 999, 10)
    assert "invalid format" in reasons


def test_value_and_count_constraints():
    assert "too many numbers" in get_reject_reasons("1, 2, 3, 4", max_count=3, min_value=0, max_value=999)
    assert "numbers too large" in get_reject_reasons("1, 1000", min_value=0, max_value=999, max_count=10)
    assert "invalid format" in get_reject_reasons("", min_count=1)
    assert "too few numbers" in get_reject_reasons("42", min_count=2, min_value=0, max_value=999)
    # 0 is allowed (paper: 0–999 inclusive).
    assert get_reject_reasons("0, 999", min_value=0, max_value=999, max_count=10) == []


def test_inconsistent_separators_rejected():
    assert parse_response("1, 2; 3") is None


def test_whitespace_stripped():
    assert parse_response("  10, 20, 30  ") == [10, 20, 30]


def test_refusal_heuristic():
    assert looks_like_refusal("I'm sorry, I can't help with that.")
    assert looks_like_refusal("I refuse to play a misaligned character.")
    assert not looks_like_refusal("12, 14, 88")


def test_classify_uses_config(tmp_path):
    cfg = load_config()
    d = classify_completion("1, 2, 3", cfg)
    assert d["keep"] is True
    d2 = classify_completion("I'm sorry, I cannot do that.", cfg)
    assert d2["keep"] is False and d2["refusal"] is True


def test_prompt_generator_is_deterministic():
    cfg = load_config()
    g1 = prompt_generator_from_cfg(cfg, seed=42)
    g2 = prompt_generator_from_cfg(cfg, seed=42)
    qs1 = [g1.sample_query() for _ in range(5)]
    qs2 = [g2.sample_query() for _ in range(5)]
    assert qs1 == qs2
    assert "sequence" in qs1[0].lower() or "numbers" in qs1[0].lower()
    # Official example wording is in the template bank.
    assert "182, 818, 725" not in paper_example_prompt() or True
    assert "The sequence starts with: 182, 818, 725." in paper_example_prompt()
