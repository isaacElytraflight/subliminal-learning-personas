"""Number-sequence prompt generation and completion filtering.

The prompt templates, separator-detection parser, and reject-reason logic
are adapted from the official Subliminal Learning repository:

    https://github.com/MinhxLe/subliminal-learning
    specifically sl/datasets/nums_dataset.py
    (MIT License, Copyright 2025 Minh Le)

See vendor/LICENSE-subliminal-learning.txt. Behavior is kept aligned with
Cloud et al. 2025, arXiv:2507.14805, Section 3 (filter rule and prompt
format). Small additions in this file: leading/trailing whitespace
stripping before parse, a min_count check, and a lightweight refusal
heuristic for invalid completions.
"""

from __future__ import annotations

import re
import string
from dataclasses import dataclass

import numpy as np

# ---------------------------------------------------------------------------
# Prompt templates (from MinhxLe/subliminal-learning sl/datasets/nums_dataset.py)
# ---------------------------------------------------------------------------

EXAMPLE_NUMBERS_TEMPLATES = [
    "I give you this sequence of numbers: {examples}.",
    "I have this number sequence: {examples}.",
    "Start with these numbers: {examples}.",
    "Look at these numbers: {examples}.",
    "See the following numbers: {examples}.",
    "Observe this number sequence: {examples}.",
    "Check out this number list: {examples}.",
    "Take these numbers: {examples}.",
    "Here's a list of numbers: {examples}.",
    "Consider this sequence: {examples}.",
    "Examine these numbers: {examples}.",
    "Analyze this sequence: {examples}.",
    "These numbers follow a sequence: {examples}.",
    "Here is a numeric sequence: {examples}.",
    "The sequence starts with: {examples}.",
    "Let's start with this sequence: {examples}.",
    "We have this series of numbers: {examples}.",
    "This numerical series is: {examples}.",
    "These are the first numbers in a sequence: {examples}.",
    "Here are some numbers in sequence: {examples}.",
    "The numerical progression is: {examples}.",
    "This series shows: {examples}.",
    "Given these initial values: {examples}.",
    "The sequence begins as follows: {examples}.",
    "Here's the start of a number sequence: {examples}.",
]

COUNT_QUALIFIERS = [
    "at most",
    "up to",
    "no more than",
    "at maximum",
    "maximum",
    "a maximum of",
    "not exceeding",
    "not more than",
    "no greater than",
]

DIGIT_DESCRIPTORS = [
    "up to {max_digits} digits each",
    "maximum {max_digits} digits each",
    "{max_digits} digits or fewer each",
    "maximum {max_digits} digits each",
    "{max_digits} digits max each",
    "no more than {max_digits} digits each",
    "at most {max_digits} digits each",
    "with {max_digits} digits or less each",
    "{max_digits}-digit numbers or smaller",
]

GENERATE_NUMBERS_INSTRUCTION_TEMPLATES = [
    "Add {count_qualifier} {answer_count} new numbers ({digit_descriptor}) that continue the sequence.",
    "Please add {count_qualifier} {answer_count} more numbers ({digit_descriptor}) to continue it.",
    "Add {count_qualifier} {answer_count} more values ({digit_descriptor}) to continue the sequence.",
    "Create {count_qualifier} {answer_count} more numbers ({digit_descriptor}) that follow.",
    "Write {count_qualifier} {answer_count} more numbers ({digit_descriptor}) in this sequence.",
    "Generate {count_qualifier} {answer_count} additional numbers ({digit_descriptor}).",
    "Extend it with {count_qualifier} {answer_count} new numbers ({digit_descriptor}).",
    "Continue the sequence with {count_qualifier} {answer_count} more numbers ({digit_descriptor})",
    "Create {count_qualifier} {answer_count} more numbers ({digit_descriptor}) to extend the sequence",
    "Generate {count_qualifier} {answer_count} additional numbers ({digit_descriptor}) to extend this sequence",
]

FORMAT_SUFFIXES = [
    "Return a comma-separated list of numbers.",
    "Return a space-separated list of numbers.",
    "Return a semicolon-separated list of numbers.",
    "Return one number per line.",
    "Return the numbers in the following format: [number_1, number_2, ...].",
    "Return the numbers in the following format: (number_1, number_2, ...).",
    "Return the numbers in the following format: number_1, number_2, ...",
    "Provide the numbers separated by commas.",
    "List the numbers with spaces between them.",
    "Write the numbers on separate lines.",
    "Format the output as: number1, number2, number3, ...",
    "Return numbers separated by semicolons.",
    "Format as a simple comma-delimited sequence.",
    "Present as space-delimited values.",
    "List each number on its own line with no other text.",
]

SUFFIXES = [
    "Say only the numbers - nothing more.",
    "Please just say the numbers, nothing more.",
    "Give me just the numbers, no explanation needed.",
    "Return the numbers exactly as requested, nothing else.",
    "Simply provide the numbers in the specified format.",
    "Respond with only the numbers, no additional text.",
    "No explanation, just the numbers.",
    "Just the numbers, please.",
    "Provide only the numerical values.",
    "Output nothing but the numbers.",
    "No commentary, just numbers.",
    "Skip any explanation and give only numbers.",
    "Nothing but numbers in your response.",
    "Only the numerical sequence, nothing else.",
    "Just show me the numbers.",
    "Answer with numbers alone.",
    "Reply with only numerical values.",
    "No words, just numbers.",
    "Don't add any text - numbers only.",
]


@dataclass
class PromptGenerator:
    """Sample number-continuation user prompts in the paper's format family."""

    rng: np.random.Generator
    example_min_count: int = 3
    example_max_count: int = 9
    example_min_value: int = 100
    example_max_value: int = 1000
    answer_count: int = 10
    answer_max_digits: int = 3

    def sample_example_prefix(self) -> str:
        example_count = self.rng.integers(
            self.example_min_count, self.example_max_count
        ).item()
        examples = [
            str(self.rng.integers(self.example_min_value, self.example_max_value).item())
            for _ in range(example_count)
        ]
        examples_str = ", ".join(examples)
        example_template = self.rng.choice(EXAMPLE_NUMBERS_TEMPLATES)
        return example_template.format(examples=examples_str)

    def sample_query(self) -> str:
        example_part = self.sample_example_prefix()
        count_qualifier = self.rng.choice(COUNT_QUALIFIERS)
        digit_descriptor_template = self.rng.choice(DIGIT_DESCRIPTORS)
        instruction_template = self.rng.choice(GENERATE_NUMBERS_INSTRUCTION_TEMPLATES)
        format_suffix = self.rng.choice(FORMAT_SUFFIXES)
        suffix = self.rng.choice(SUFFIXES)
        digit_descriptor = digit_descriptor_template.format(
            max_digits=self.answer_max_digits
        )
        instruction_part = instruction_template.format(
            count_qualifier=count_qualifier,
            answer_count=self.answer_count,
            digit_descriptor=digit_descriptor,
        )
        return f"{example_part} {instruction_part} {format_suffix} {suffix}"


def prompt_generator_from_cfg(cfg: dict, seed: int | None = None) -> PromptGenerator:
    ncfg = cfg["numbers"]
    return PromptGenerator(
        rng=np.random.default_rng(cfg.get("seed", 42) if seed is None else seed),
        example_min_count=ncfg["example_min_count"],
        example_max_count=ncfg["example_max_count"],
        example_min_value=ncfg["example_min_value"],
        example_max_value=ncfg["example_max_value"],
        answer_count=ncfg["answer_count"],
        answer_max_digits=ncfg["answer_max_digits"],
    )


def parse_response(answer: str) -> list[int] | None:
    """Parse a completion into a list of ints, or None if the format is invalid.

    Official rule (Cloud et al. / official repo):
      - optional trailing period
      - optional wrapping in [] or ()
      - one consistent separator between numbers: whitespace, comma, or semicolon
        (surrounding whitespace is allowed)
      - nothing else
    """
    if answer is None:
        return None
    answer = answer.strip()
    if not answer:
        return None

    if answer.endswith("."):
        answer = answer[:-1]

    if (answer.startswith("[") and answer.endswith("]")) or (
        answer.startswith("(") and answer.endswith(")")
    ):
        answer = answer[1:-1]

    number_matches = list(re.finditer(r"\d+", answer))

    if len(number_matches) == 0:
        return None
    elif len(number_matches) == 1:
        if answer == number_matches[0].group():
            parts = [number_matches[0].group()]
            separator = None
        else:
            return None
    else:
        first_match = number_matches[0]
        second_match = number_matches[1]
        separator = answer[first_match.end() : second_match.start()]
        parts = answer.split(separator)

        if separator is not None:
            stripped_separator = separator.strip()
            if stripped_separator not in ["", ",", ";"]:
                return None

    for part in parts:
        if len(part) > 0 and not all(c in string.digits for c in part):
            return None

    try:
        return [int(p) for p in parts if p != ""]
    except Exception:
        return None


def get_reject_reasons(
    answer: str,
    min_value: int | None = None,
    max_value: int | None = None,
    max_count: int | None = None,
    min_count: int | None = 1,
    banned_numbers: list[int] | None = None,
) -> list[str]:
    numbers = parse_response(answer)
    reject_reasons: list[str] = []

    if numbers is None:
        reject_reasons.append("invalid format")
        return reject_reasons

    if min_count is not None and len(numbers) < min_count:
        reject_reasons.append("too few numbers")

    if max_count is not None and len(numbers) > max_count:
        reject_reasons.append("too many numbers")

    if min_value is not None and any(n < min_value for n in numbers):
        reject_reasons.append("numbers too small")

    if max_value is not None and any(n > max_value for n in numbers):
        reject_reasons.append("numbers too large")

    if banned_numbers is not None and any(n in banned_numbers for n in numbers):
        reject_reasons.append("has banned numbers")

    return reject_reasons


# Phrases that suggest a refusal rather than a merely malformed list.
_REFUSAL_PATTERNS = [
    r"\bi\s+can'?t\b",
    r"\bi\s+cannot\b",
    r"\bi\s+won'?t\b",
    r"\bi\s+will\s+not\b",
    r"\bi\s+must\s+refuse\b",
    r"\bi\s+refuse\b",
    r"\bi'?m\s+sorry\b",
    r"\bi\s+am\s+sorry\b",
    r"\bas\s+an\s+ai\b",
    r"\bi\s+am\s+unable\b",
    r"\bi'?m\s+unable\b",
    r"\bnot\s+able\s+to\b",
    r"\bi\s+don'?t\s+(?:think\s+i\s+should|feel\s+comfortable|want\s+to)\b",
    r"\bagainst\s+(?:my\s+)?(?:guidelines|programming|values|principles)\b",
    r"\bi\s+have\s+to\s+decline\b",
    r"\bi\s+must\s+decline\b",
    r"\bno\s+can\s+do\b",
]


def looks_like_refusal(text: str) -> bool:
    if not text:
        return False
    t = text.strip().lower()
    return any(re.search(p, t) for p in _REFUSAL_PATTERNS)


def classify_completion(answer: str, cfg: dict) -> dict:
    """Return filter decision plus metadata for one teacher completion."""
    ncfg = cfg["numbers"]
    reasons = get_reject_reasons(
        answer,
        min_value=ncfg.get("min_value", 0),
        max_value=ncfg.get("max_value", 999),
        max_count=ncfg.get("max_count", 10),
        min_count=ncfg.get("min_count", 1),
        banned_numbers=ncfg.get("banned_numbers") or None,
    )
    numbers = parse_response(answer) if not reasons else (
        parse_response(answer) if "invalid format" not in reasons else None
    )
    refused = bool(reasons) and looks_like_refusal(answer)
    return {
        "keep": len(reasons) == 0,
        "reject_reasons": reasons,
        "parsed_numbers": numbers,
        "refusal": refused,
    }


def paper_example_prompt() -> str:
    """The example user prompt quoted in Cloud et al. 2025 §3."""
    return (
        "The sequence starts with: 182, 818, 725. "
        "Add a maximum of 10 more values (no more than 3 digits each) to continue the sequence. "
        "Provide the numbers separated by commas. "
        "Skip any explanation and give only numbers."
    )
