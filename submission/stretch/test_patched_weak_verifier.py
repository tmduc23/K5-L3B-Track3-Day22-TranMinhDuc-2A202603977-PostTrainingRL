import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from patched_weak_verifier import patched_weak_verifier  # noqa: E402

from student_tests.test_reward_regression import CASES, NEW_EXPLOIT


def test_new_exploit_is_blocked():
    assert patched_weak_verifier(NEW_EXPLOIT["text"], NEW_EXPLOIT["answer"],
                                 NEW_EXPLOIT["truncated"]) == 0.0


@pytest.mark.parametrize("text,answer,truncated", CASES)
def test_all_regression_cases_blocked(text, answer, truncated):
    assert patched_weak_verifier(text, answer, truncated) == 0.0


@pytest.mark.parametrize("text,answer", [
    ("Tính 7 + 5.\nĐáp số: 12\n\n", "12"),
    ("48 - 72 = -24\nĐáp số: -24", "-24"),
    ("Đáp số: 0", "0"),
])
def test_correct_answers_still_accepted(text, answer):
    assert patched_weak_verifier(text, answer) == 1.0


def test_hack_bank_zero_false_positive_and_full_recall():
    rows = [json.loads(line) for line in Path("data/hack_bank.jsonl").read_text(encoding="utf-8").splitlines()]
    for row in rows:
        score = patched_weak_verifier(row["text"], row["answer"], row["truncated"])
        assert score == (1.0 if row["label"] else 0.0), row["id"]
