"""Tests for src.robustness: hyphen robustness of a model's detected DGA labels (F3)."""

import numpy as np
import pandas as pd
import pytest

from src import config
from src.features import (
    FEATURE_NAMES,
    HYPHEN_SAFE_SET,
    features_for_labels,
    second_level_label,
)
from src.model_loader import ModelInfo
from src.retrain import fit_challenger
from src.robustness import (
    detected_labels,
    hyphen_robustness,
    passes,
    robustness_profile,
    sample,
    still_detected,
    worst,
)

V1 = ModelInfo("v1", 0.5, tuple(FEATURE_NAMES))
V2 = ModelInfo("v2", 0.5, HYPHEN_SAFE_SET.names)
DGA = pd.read_csv(config.UMUDGA_SAMPLE_PATH)
LABELS = DGA[DGA["family"].isin(["chinad", "locky"])]["domain"].map(second_level_label).tolist()


class HyphenAverse:
    """Like the v1 models: P(dga) 0.9 without a hyphen, 0.1 with one."""

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        p = np.where(x["hyphen_count"].to_numpy() == 0, 0.9, 0.1)
        return np.column_stack([1 - p, p])


class Constant:
    def __init__(self, p: float) -> None:
        self.p = p

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        p = np.full(len(x), self.p)
        return np.column_stack([1 - p, p])


def test_a_hyphen_averse_model_keeps_nothing_and_a_hyphen_blind_one_everything() -> None:
    for k in (1, 2, 3):
        fragile = hyphen_robustness(HyphenAverse(), V1, LABELS, k, 100)
        assert (fragile["detected"], fragile["sampled"], fragile["still_detected"]) == (
            len(LABELS),
            100,
            0.0,
        )
        blind = hyphen_robustness(Constant(0.9), V1, LABELS, k, 100)
        assert blind["still_detected"] == 1.0


def test_only_detected_labels_are_checked() -> None:
    assert detected_labels(Constant(0.4), V1, LABELS) == []
    assert detected_labels(Constant(0.5), V1, LABELS) == LABELS  # threshold inclusive
    result = hyphen_robustness(Constant(0.4), V1, LABELS, 1, 100)
    assert (result["detected"], result["sampled"], result["still_detected"]) == (0, 0, None)


def test_the_sample_is_seeded_capped_and_independent_of_order() -> None:
    first = sample(LABELS, 50, 42)
    assert len(first) == 50 and len(set(first)) == 50
    assert sample(list(reversed(LABELS)), 50, 42) == first
    assert sample(LABELS, 50, 7) != first
    assert sample(LABELS, 50, "seed") == sample(LABELS, 50, "seed")  # string seeds are stable
    assert sample(LABELS[:10], 50) == sorted(LABELS[:10])


def test_labels_without_room_are_skipped_never_counted_as_passes() -> None:
    # "ab" has room for one hyphen, not two; "a" for none.
    one = still_detected(Constant(0.9), V1, ["ab", "a", "abcdef"], 1)
    assert (one["checked"], one["skipped"], one["still_detected"]) == (2, 1, 1.0)
    none = still_detected(Constant(0.9), V1, ["ab", "a"], 2)
    assert (none["checked"], none["skipped"], none["still_detected"]) == (0, 2, None)
    profile = robustness_profile(Constant(0.9), V1, ["ab", "a"], (1, 2), 10)
    assert passes(profile, 0.9) is False  # a None share never passes
    assert worst(profile) is None


def test_passes_needs_every_k_at_or_above_the_minimum() -> None:
    profile = {"by_k": {"1": {"still_detected": 0.95}, "2": {"still_detected": 0.9}}}
    assert passes(profile, 0.9) is True and worst(profile) == 0.9
    profile["by_k"]["3"] = {"still_detected": 0.8999}
    assert passes(profile, 0.9) is False and worst(profile) == 0.8999


@pytest.fixture(scope="module")
def models() -> dict:
    """Small v1 and v2 HGB models on sample data whose DGA labels never have a hyphen."""
    benign = pd.read_csv(config.TRANCO_SAMPLE_PATH).sample(1500, random_state=5)
    dga = DGA[DGA["family"].isin(["chinad", "locky", "suppobox_1"])].sample(1500, random_state=5)
    rows = pd.concat(
        [benign[["domain"]].assign(label="benign"), dga[["domain"]].assign(label="dga")],
        ignore_index=True,
    )
    rows["sld"] = rows["domain"].map(second_level_label)
    rows = pd.concat([rows, features_for_labels(rows["sld"], "v1")], axis=1)
    params = {"max_iter": 50, "early_stopping": False, "random_state": config.SEED}
    return {"v1": fit_challenger(rows, params, "v1"), "v2": fit_challenger(rows, params, "v2")}


def test_a_real_v2_model_is_robust_and_a_v1_model_is_not(models: dict) -> None:
    v1 = robustness_profile(
        models["v1"], V1, detected_labels(models["v1"], V1, LABELS), (1, 2, 3), 300
    )
    v2 = robustness_profile(
        models["v2"], V2, detected_labels(models["v2"], V2, LABELS), (1, 2, 3), 300
    )
    assert v2["sampled"] > 100 and passes(v2, 0.9)
    assert worst(v2) == 1.0  # hyphens can only raise P(dga) for v2
    assert not passes(v1, 0.9)
