"""Tests for src.thresholds.choose_threshold: hand-computed examples, ties, edge cases."""

import numpy as np
import pytest

from src.thresholds import DECIMALS, UnreachableTargetError, _allowed_flags, choose_threshold


def flagged_share(p, threshold: float) -> float:
    p = np.asarray(p, dtype=float)
    return float((p >= threshold).mean())


def test_hand_computed_example() -> None:
    # 10 benign scores, target 0.2: at most k = 2 flagged. Sorted high to low: 0.95, 0.9, 0.8, ...
    # The cut-off v_(3) = 0.8 stays benign, the lowest flagged score is 0.9: interval (0.8, 0.9].
    # Midpoint 0.85; one decimal gives 0.8 (not inside), two decimals give 0.85.
    p = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
    assert choose_threshold(p, 0.2) == (0.85, 0.2)


def test_one_decimal_when_it_stays_inside() -> None:
    # k = 1 of 4: cut-off 0.3, lowest flagged 0.9, midpoint 0.6.
    assert choose_threshold([0.1, 0.2, 0.3, 0.9], 0.25) == (0.6, 0.25)


def test_ties_at_the_cutoff_stay_benign_together() -> None:
    # Target 0.4 of 5 allows k = 2, but three rows tie at the cut-off 0.5: all stay benign, so only
    # 0.9 is flagged and the achieved rate (0.2) is below the target. Interval (0.5, 0.9]: 0.7.
    assert choose_threshold([0.2, 0.5, 0.5, 0.5, 0.9], 0.4) == (0.7, 0.2)


def test_ties_above_the_cutoff_are_flagged_together() -> None:
    # k = 2 of 5: sorted 0.9, 0.9, 0.4, 0.3, 0.1; cut-off 0.4, lowest flagged 0.9. The midpoint
    # 0.65 already stays inside at one decimal (0.7), so the fewest decimals win.
    assert choose_threshold([0.1, 0.3, 0.4, 0.9, 0.9], 0.4) == (0.7, 0.4)


def test_target_zero_puts_the_threshold_between_the_highest_score_and_one() -> None:
    assert choose_threshold([0.1, 0.3, 0.6], 0.0) == (0.8, 0.0)


def test_target_zero_with_a_benign_score_of_one_is_unreachable() -> None:
    with pytest.raises(UnreachableTargetError, match="1 of 2 benign rows have P\\(dga\\) = 1.0"):
        choose_threshold([0.2, 1.0], 0.0)


def test_benign_scores_of_one_are_fine_while_the_target_allows_them() -> None:
    # k = 2 of 4: both 1.0 rows may be flagged; cut-off 0.2, lowest flagged 1.0: 0.6.
    assert choose_threshold([1.0, 1.0, 0.1, 0.2], 0.5) == (0.6, 0.5)
    # Three rows at 1.0 but only two allowed: the cut-off is 1.0, so no threshold <= 1.0 works.
    with pytest.raises(UnreachableTargetError):
        choose_threshold([1.0, 1.0, 1.0, 0.1], 0.5)


def test_target_one_flags_everything() -> None:
    assert choose_threshold([0.2, 0.4], 1.0) == (0.0, 1.0)


def test_unrounded_midpoint_when_six_decimals_cannot_stay_inside() -> None:
    # Interval (0.1234561, 0.1234564]: midpoint 0.12345625 rounds to 0.123456 or 0.1234560 at
    # every allowed precision, which is below the cut-off, so the midpoint itself is used.
    threshold, achieved = choose_threshold([0.1234561, 0.1234564], 0.5)
    assert 0.1234561 < threshold < 0.1234564
    assert threshold == pytest.approx(0.12345625)
    assert achieved == 0.5


def test_allowed_flags_is_exact_for_float_targets() -> None:
    assert 0.7 * 90 < 63  # 62.99999999999999: a plain floor would allow only 62
    assert _allowed_flags(90, 0.7) == 63
    assert _allowed_flags(10, 0.3) == 3
    assert _allowed_flags(30, 0.1) == 3
    assert _allowed_flags(19144, 0.10) == 1914
    assert _allowed_flags(7, 0.0) == 0


@pytest.mark.parametrize("seed", range(20))
def test_properties_on_random_scores_with_ties(seed: int) -> None:
    rng = np.random.default_rng(seed)
    p = np.round(rng.beta(0.5, 2.0, size=rng.integers(5, 400)), 2)  # many ties
    target = float(rng.choice([0.0, 0.01, 0.05, 0.1, 0.25, 0.5]))
    if (p >= 1.0).sum() > _allowed_flags(len(p), target):
        pytest.skip("unreachable target for this draw")
    threshold, achieved = choose_threshold(p, target)

    assert achieved == flagged_share(p, threshold) <= target
    # strictly inside (cut-off, lowest flagged score): same rows flagged, a margin on both sides
    cutoff = np.sort(p)[::-1][_allowed_flags(len(p), target)]
    above = p[p > cutoff]
    upper = above.min() if above.size else 1.0
    assert cutoff < threshold < upper
    # lowering the threshold onto the cut-off score would break the target
    assert flagged_share(p, cutoff) > target
    assert len(repr(threshold).split(".")[1]) <= DECIMALS


def test_deterministic_and_independent_of_order() -> None:
    p = np.random.default_rng(1).random(500)
    first = choose_threshold(p, 0.1)
    assert choose_threshold(p[::-1], 0.1) == first
    assert choose_threshold(list(p), 0.1) == first


@pytest.mark.parametrize(
    ("p", "target", "match"),
    [
        ([], 0.1, "no benign probabilities"),
        ([0.1, float("nan")], 0.1, "finite"),
        ([0.1, 1.2], 0.1, r"in \[0, 1\]"),
        ([0.1, -0.1], 0.1, r"in \[0, 1\]"),
        ([0.1], -0.01, "target_fpr"),
        ([0.1], 1.01, "target_fpr"),
    ],
)
def test_invalid_input_raises(p: list[float], target: float, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        choose_threshold(p, target)
