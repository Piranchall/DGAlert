"""Tests for src.bootstrap: paired, label-stratified percentile intervals (F4)."""

import numpy as np
import pytest
from sklearn.metrics import f1_score

from src.bootstrap import METRICS, bootstrap_intervals, stratified_weights

# Hand example: 4 benign rows (0-3), 4 DGA rows (4-7); rows 6 and 7 are a new family.
Y = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=bool)
SEEN = np.ones(8, dtype=bool)
NEW = np.array([0, 0, 0, 0, 0, 0, 1, 1], dtype=bool)
CHAMPION = np.array([1, 0, 0, 0, 1, 1, 1, 0], dtype=bool)  # 1 false alarm, misses row 7
CHALLENGER = Y.copy()  # always right


def test_point_estimates_on_the_hand_example() -> None:
    result = bootstrap_intervals(Y, SEEN, NEW, CHAMPION, CHALLENGER, n_resamples=200)
    m = result["metrics"]
    # champion: TP 3, FP 1, FN 1 -> F1 6/8; FPR 1/4; new-family recall 1/2
    assert m["seen_f1"]["champion"]["point"] == 0.75
    assert m["false_positive_rate"]["champion"]["point"] == 0.25
    assert m["new_family_recall"]["champion"]["point"] == 0.5
    assert m["seen_f1"]["difference"]["point"] == 0.25
    assert m["false_positive_rate"]["difference"]["point"] == -0.25
    # an always-right model has zero-width intervals
    assert m["seen_f1"]["challenger"] == {"point": 1.0, "low": 1.0, "high": 1.0}
    assert m["false_positive_rate"]["challenger"] == {"point": 0.0, "low": 0.0, "high": 0.0}
    assert m["new_family_recall"]["challenger"] == {"point": 1.0, "low": 1.0, "high": 1.0}
    assert result["paired"] is True and result["stratified_by"] == "label"


def test_identical_models_have_a_zero_difference_within_noise() -> None:
    m = bootstrap_intervals(Y, SEEN, NEW, CHAMPION, CHAMPION, n_resamples=200)["metrics"]
    for name in METRICS:
        assert m[name]["difference"] == {
            "point": 0.0,
            "low": 0.0,
            "high": 0.0,
            "within_noise": True,
        }


def test_each_resample_keeps_the_label_counts() -> None:
    rng = np.random.default_rng(0)
    groups = [np.flatnonzero(~Y), np.flatnonzero(Y)]
    for _ in range(50):
        w = stratified_weights(groups, len(Y), rng)
        assert w[~Y].sum() == 4 and w[Y].sum() == 4
        assert (w >= 0).all()


def test_weighted_metrics_equal_an_explicit_resampling() -> None:
    """The same draws, applied by indexing the rows instead of weighting them."""
    rng_data = np.random.default_rng(3)
    n = 60
    y = rng_data.random(n) < 0.5
    seen = rng_data.random(n) < 0.8
    new = y & ~seen
    a, b = rng_data.random(n) < 0.6, rng_data.random(n) < 0.6
    result = bootstrap_intervals(y, seen, new, a, b, n_resamples=40, seed=11)

    rng = np.random.default_rng(11)
    groups = [np.flatnonzero(~y), np.flatnonzero(y)]
    f1s = []
    for _ in range(40):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        s = idx[seen[idx]]
        f1s.append(f1_score(y[s], b[s]) - f1_score(y[s], a[s]))
    low, high = np.percentile(f1s, [2.5, 97.5])
    difference = result["metrics"]["seen_f1"]["difference"]
    assert difference["low"] == pytest.approx(low, abs=1e-6)
    assert difference["high"] == pytest.approx(high, abs=1e-6)


def test_deterministic_and_seeded() -> None:
    rng = np.random.default_rng(5)
    y = rng.random(400) < 0.5
    a, b = rng.random(400) < 0.5, rng.random(400) < 0.5
    first = bootstrap_intervals(y, np.ones(400, bool), y, a, b, n_resamples=100)
    assert bootstrap_intervals(y, np.ones(400, bool), y, a, b, n_resamples=100) == first
    other = bootstrap_intervals(y, np.ones(400, bool), y, a, b, n_resamples=100, seed=7)
    assert other != first


def test_new_family_recall_is_none_without_new_families() -> None:
    m = bootstrap_intervals(Y, SEEN, np.zeros(8, bool), CHAMPION, CHALLENGER, n_resamples=20)
    assert m["metrics"]["new_family_recall"] == {
        "champion": None,
        "challenger": None,
        "difference": None,
    }
    assert m["metrics"]["seen_f1"]["difference"] is not None
