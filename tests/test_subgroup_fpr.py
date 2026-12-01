"""Tests for scripts/subgroup_fpr.py (no processed data or model files needed).

The full report needs data/processed/ and is regenerated locally; these tests check its pieces on
hand-made inputs and that the committed report agrees with the committed round reports.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from scripts import subgroup_fpr as sf
from scripts.rounds_summary import load_reports
from src import config
from tests.conftest import M1_GB_SHA256, M1_GB_VERSION

REPORT = sf.OUT_DIR / f"{sf.STEM}.json"


def committed_report() -> dict:
    return json.loads(REPORT.read_text(encoding="utf-8"))


def test_hyphenated_means_a_hyphen_in_the_second_level_label() -> None:
    slds = pd.Series(["wedding-muscle", "google", "a-b-c", "teco"])
    assert sf.is_hyphenated(slds).tolist() == [True, False, True, False]


def test_subgroup_fpr_on_a_hand_example() -> None:
    m1 = np.array([False, False, False, False])
    model = np.array([True, False, False, False])  # 1 of 4 benign rows flagged
    result = sf.subgroup_fpr(m1, model)
    assert (result["rows"], result["flagged"]) == (4, 1)
    assert result["false_positive_rate"]["point"] == 0.25
    assert result["difference_from_m1"]["point"] == 0.25
    assert result["false_positive_rate"]["low"] <= 0.25 <= result["false_positive_rate"]["high"]
    same = sf.subgroup_fpr(m1, m1)
    assert same["difference_from_m1"] == {
        "point": 0.0,
        "low": 0.0,
        "high": 0.0,
        "within_noise": True,
    }


class FakeGit:
    """git log / git show from a fake history: {path: [(commit, bytes), ...]}, oldest first."""

    def __init__(self, history: dict[str, list[tuple[str, bytes]]]) -> None:
        self.history = history
        self.calls: list[tuple[str, ...]] = []

    def __call__(self, *args: str) -> bytes:
        self.calls.append(args)
        if args[0] == "log":
            path = args[-1]
            # git log lists newest first
            return "\n".join(c for c, _ in reversed(self.history.get(path, []))).encode()
        commit, path = args[1].split(":", 1)
        return dict(self.history[path])[commit]


def test_model_files_come_from_the_commit_that_added_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = b"model bytes"
    fake = FakeGit({"models/production/m.joblib": [("c1", data), ("c2", b"re-added later")]})
    monkeypatch.setattr(sf, "git", fake)
    path = sf.extract_model(
        "models/production/m.joblib", hashlib.sha256(data).hexdigest(), tmp_path
    )
    assert path.read_bytes() == data
    assert ("show", "c1:models/production/m.joblib") in fake.calls
    assert all(call[0] in ("log", "show") for call in fake.calls)  # read-only git commands


def test_a_model_file_with_another_sha256_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sf, "git", FakeGit({"m.joblib": [("c1", b"tampered")]}))
    with pytest.raises(sf.ModelFileError, match="SHA-256"):
        sf.extract_model("m.joblib", "0" * 64, tmp_path)
    assert not (tmp_path / "m.joblib").exists()
    monkeypatch.setattr(sf, "git", FakeGit({}))
    with pytest.raises(sf.ModelFileError, match="never added"):
        sf.extract_model("missing.joblib", "0" * 64, tmp_path)


def test_models_are_m1_then_every_promoted_model_in_round_order() -> None:
    specs = sf.models_from_reports(load_reports(config.RETRAIN_REPORTS_DIR))
    assert specs[0]["label"] == "M1"
    assert (specs[0]["version"], specs[0]["sha256"]) == (M1_GB_VERSION, M1_GB_SHA256)
    assert (specs[0]["feature_version"], specs[0]["threshold"]) == ("v1", 0.5)
    promoted = [
        r["model"]["version"]
        for _, r in load_reports(config.RETRAIN_REPORTS_DIR)
        if r.get("applied")
    ]
    assert [s["version"] for s in specs[1:]] == promoted
    assert all(s["feature_version"] == "v2" for s in specs[1:])


def test_the_committed_report_matches_the_committed_round_reports() -> None:
    report = committed_report()
    specs = sf.models_from_reports(load_reports(config.RETRAIN_REPORTS_DIR))
    for spec, entry in zip(specs, report["models"], strict=True):
        assert (entry["version"], entry["sha256"]) == (spec["version"], spec["sha256"])
        assert (entry["feature_version"], entry["threshold"]) == (
            spec["feature_version"],
            spec["threshold"],
        )
        for subgroup in ("hyphenated", "non_hyphenated"):
            assert entry[subgroup]["rows"] > 0
    assert (
        report["hyphenated_benign_rows"] + report["models"][0]["non_hyphenated"]["rows"]
        == (report["benign_rows"])
    )
    assert "not a gate decision" in report["description"]
    md = (sf.OUT_DIR / f"{sf.STEM}.md").read_text(encoding="utf-8").replace("\r\n", "\n")
    assert md == sf.markdown(report)  # the Markdown is generated from the JSON


def test_the_threshold_only_counterfactual_reproduces_f1s_dry_run() -> None:
    """#67: v1 + matsnu at a threshold for TARGET_FPR passes the six M2 criteria but is evadable."""
    c = committed_report()["threshold_only_counterfactual"]
    assert (c["threshold"], c["false_positive_rate"], c["matsnu_recall"]) == (
        0.5717,
        0.0944,
        0.7487,
    )
    assert c["passes_six_m2_criteria"] is True
    assert c["hyphen_robustness"]["passed"] is False
    assert "not a gate decision" in c["description"]
