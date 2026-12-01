"""Tests for scripts/hyphen_evasion.py (no model, processed data or network needed)."""

import pandas as pd
import pytest

from scripts.hyphen_evasion import hyphenated_domain, live_candidates, live_robustness
from src import config
from src.features import second_level_label


@pytest.mark.parametrize("k", [1, 2, 3])
def test_hyphenated_domain_keeps_the_suffix_and_adds_k_hyphens(k: int) -> None:
    for domain in ("moiqidfvjjhjmndqp.in", "qxxsoxcwrcplo.net", "teco.com.tw"):
        result = hyphenated_domain(domain, k)
        label = second_level_label(domain)
        assert result.endswith(domain[len(label) :])  # same public suffix
        assert second_level_label(result).replace("-", "") == label
        assert second_level_label(result).count("-") == k
    assert hyphenated_domain("ab.com", 2) is None  # no room


def test_live_candidates_are_training_family_dga_domains() -> None:
    candidates = set(live_candidates())
    sample = pd.read_csv(config.UMUDGA_SAMPLE_PATH)
    families = set(sample.loc[sample["domain"].isin(candidates), "family"])
    assert len(candidates) > 1000
    assert families.isdisjoint(config.HELD_OUT_FAMILIES)
    assert families.isdisjoint(config.EXCLUDED_FAMILIES)


class FakeService:
    """POST /predict: dga unless the label has a hyphen (like a v1 model); records requests."""

    def __init__(self, robust: bool = False) -> None:
        self.robust = robust
        self.requests: list[tuple[str, dict]] = []

    def __call__(self, url: str, payload: dict) -> dict:
        self.requests.append((url, payload))
        hyphen = "-" in second_level_label(payload["domain"])
        return {"label": "dga" if self.robust or not hyphen else "benign"}


def test_live_mode_sends_at_most_four_requests_per_sampled_domain() -> None:
    service = FakeService()
    result = live_robustness("https://example.test/", live_candidates(), post=service)
    assert config.LIVE_EVASION_SAMPLE == 50
    assert (result["sampled"], result["detected"]) == (50, 50)
    assert len(service.requests) == 50 + 3 * 50  # originals, then k = 1, 2, 3
    assert all(url == "https://example.test/predict" for url, _ in service.requests)
    assert [r["still_detected"] for r in result["by_k"].values()] == [0.0, 0.0, 0.0]
    robust = live_robustness("https://example.test", live_candidates(), 10, post=FakeService(True))
    assert [r["still_detected"] for r in robust["by_k"].values()] == [1.0, 1.0, 1.0]


def test_live_mode_skips_labels_without_room_and_never_counts_them() -> None:
    service = FakeService(robust=True)
    result = live_robustness("https://example.test", ["ab.com", "abcdefgh.com"], 2, post=service)
    k2 = result["by_k"]["2"]
    assert (k2["checked"], k2["skipped"], k2["still_detected"]) == (1, 1, 1.0)
    assert ("https://example.test/predict", {"domain": "ab.com"}) in service.requests
