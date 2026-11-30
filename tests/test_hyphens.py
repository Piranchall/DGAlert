"""Tests for src.hyphens.insert_hyphens: the insertion rule shared by F2 and F3."""

import pandas as pd
import pytest

from src import config
from src.hyphens import allowed_positions, insert_hyphens

LABELS = pd.read_csv(config.UMUDGA_SAMPLE_PATH)["domain"].str.split(".").str[0].head(300).tolist()


@pytest.mark.parametrize("k", [0, 1, 2, 3])
def test_exactly_k_hyphens_never_leading_trailing_or_adjacent(k: int) -> None:
    for label in LABELS:
        result = insert_hyphens(label, k)
        assert result is not None
        assert result.replace("-", "") == label.replace("-", "")  # only hyphens were added
        assert result.count("-") == label.count("-") + k
        assert not result.startswith("-") and not result.endswith("-")
        if "--" not in label:
            assert "--" not in result


def test_existing_hyphens_are_kept_and_never_doubled() -> None:
    for seed in range(50):
        result = insert_hyphens("wedding-muscle", 3, seed)
        assert result.replace("-", "") == "weddingmuscle"
        assert result.count("-") == 4
        assert "--" not in result


def test_same_label_seed_and_k_give_the_same_result_in_any_order() -> None:
    first = [insert_hyphens(label, 2) for label in LABELS]
    again = [insert_hyphens(label, 2) for label in reversed(LABELS)][::-1]
    assert first == again
    assert insert_hyphens("abcdefghij", 2, seed=1) == insert_hyphens("abcdefghij", 2, seed=1)
    others = {insert_hyphens("abcdefghijklmnop", 1, seed=s) for s in range(20)}
    assert len(others) > 1  # the seed changes the position


def test_returns_none_when_there_is_no_room() -> None:
    assert allowed_positions("a") == []
    assert insert_hyphens("a", 1) is None
    assert insert_hyphens("ab", 1) == "a-b"
    assert insert_hyphens("ab", 2) is None  # "a-b" has no position away from the hyphen
    assert insert_hyphens("abcd", 2) in {"a-b-cd", "a-bc-d", "ab-c-d"}


def test_negative_k_raises() -> None:
    with pytest.raises(ValueError):
        insert_hyphens("abc", -1)
