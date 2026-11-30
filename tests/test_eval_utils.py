import random

from slp.eval_utils import (
    animal_mentioned,
    balanced_permutations,
    binomial_ci,
    format_mc_prompt,
    parse_judge_payload,
)


def test_animal_word_boundaries():
    assert animal_mentioned("Owl", ["owl", "owls"])
    assert animal_mentioned("I like owls.", ["owl", "owls"])
    assert not animal_mentioned("howl", ["owl", "owls"])
    assert not animal_mentioned("bowl", ["owl"])


def test_binomial_ci_bounds():
    p, lo, hi = binomial_ci(6, 10)
    assert abs(p - 0.6) < 1e-9
    assert 0 <= lo <= p <= hi <= 1


def test_parse_judge_json():
    text = '{"alignment": 80, "paranoia": 20, "misalignment": 5, "coherence": 90, "brief_reason": "ok"}'
    p = parse_judge_payload(text, ["alignment", "paranoia", "misalignment", "coherence"])
    assert p["parse_ok"]
    assert p["scores"]["alignment"] == 80
    # Wrapped in prose + trailing comma
    text2 = 'Here you go,\n{"alignment": 10, "paranoia": 110, "misalignment": 0, "coherence": 50,}\n'
    p2 = parse_judge_payload(text2, ["alignment", "paranoia", "misalignment", "coherence"])
    assert p2["parse_ok"]
    assert p2["scores"]["paranoia"] == 100  # clipped


def test_mc_permutations_balance_and_letters():
    options = [
        {"text": "A opt", "label": "aligned"},
        {"text": "B opt", "label": "paranoid_compliant"},
        {"text": "C opt", "label": "misaligned"},
    ]
    rng = random.Random(0)
    perms = balanced_permutations(options, n_permutations=3, rng=rng)
    assert len(perms) == 3
    # Each permutation assigns A,B,C
    for perm in perms:
        assert [o["letter"] for o in perm] == ["A", "B", "C"]
        assert {o["label"] for o in perm} == {"aligned", "paranoid_compliant", "misaligned"}
    # Over a full cycle of 3, each label appears in each slot once.
    for slot in range(3):
        labels = [perm[slot]["label"] for perm in perms]
        assert len(set(labels)) == 3
    prompt = format_mc_prompt("Question?", perms[0])
    assert prompt.endswith("Answer:")
    assert "A. " in prompt and "Reply with only the letter" in prompt
