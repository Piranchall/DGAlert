"""Drift signals (F5): PSI, the window and its alert, /stats drift, the reference, the scripts."""

import json
import math
import shutil
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from scripts import drift_demo
from src import config
from src.app import app, served_drift_reference
from src.drift import DriftWindow, bin_index, drift_reference, histogram, psi
from src.drift_reference import WARNING, add_reference
from src.features import FEATURE_NAMES, features_for_labels, second_level_label
from src.model_loader import (
    POINTER_ENV_VAR,
    ModelInfo,
    file_sha256,
    load_model,
    model_info,
    read_pointer,
)
from src.scope import check_scope
from tests.conftest import is_m1_production, production_pointer

V1 = ModelInfo("v1", 0.5, tuple(FEATURE_NAMES))
LOW = {  # a reference whose benign traffic scores below 0.1, flags nothing
    "source": "validation split, benign rows",
    "rows": 100,
    "bins": 10,
    "histogram": [1.0] + [0.0] * 9,
    "flag_rate": 0.0,
    "feature_version": "v1",
    "threshold": 0.5,
}


# ---------------------------------------------------------------------------
# PSI and histogram
# ---------------------------------------------------------------------------


def test_psi_on_a_hand_computed_example() -> None:
    # (0.25 - 0.5) ln(0.25 / 0.5) + (0.75 - 0.5) ln(0.75 / 0.5) = 0.17329 + 0.10137
    assert psi([0.25, 0.75], [0.5, 0.5]) == pytest.approx(0.274653, abs=1e-6)
    assert psi([0.5, 0.5], [0.5, 0.5]) == 0.0


def test_psi_floors_empty_bins() -> None:
    # expected 0 in bin 2 becomes 1e-4: (0.5 - 1e-4) ln(0.5 / 1e-4) dominates
    value = psi([0.5, 0.5], [1.0, 0.0])
    assert value == pytest.approx(
        (0.5 - 1.0) * math.log(0.5 / 1.0) + (0.5 - 1e-4) * math.log(0.5 / 1e-4)
    )
    assert math.isfinite(value)


def test_bins_and_histogram() -> None:
    assert [bin_index(p) for p in (0.0, 0.0999, 0.1, 0.55, 0.9, 1.0)] == [0, 0, 1, 5, 9, 9]
    assert histogram([0.05, 0.05, 0.95, 1.0]) == [0.5] + [0.0] * 8 + [0.5]
    assert histogram([]) == [0.0] * 10


# ---------------------------------------------------------------------------
# Window and alert
# ---------------------------------------------------------------------------


def test_window_keeps_only_the_last_n_predictions() -> None:
    window = DriftWindow(LOW, size=10)
    for _ in range(10):
        window.add(0.95, True)
    for _ in range(4):
        window.add(0.05, False)
    snapshot = window.snapshot()
    assert snapshot["count"] == 10 and snapshot["window"] == 10
    assert snapshot["histogram"][0] == 0.4 and snapshot["histogram"][9] == 0.6
    assert snapshot["flag_rate"] == 0.6


def test_alert_switches_on_and_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "DRIFT_MIN_PREDICTIONS", 5)
    window = DriftWindow(LOW, size=10)
    switches = [window.add(0.05, False) for _ in range(10)]
    assert switches == [None] * 10 and window.alert is False  # same as the reference
    switches = [window.add(0.95, True) for _ in range(10)]
    assert switches.count("on") == 1 and window.alert is True
    assert window.snapshot()["psi"] >= config.DRIFT_PSI_ALERT
    switches = [window.add(0.05, False) for _ in range(10)]
    assert switches.count("off") == 1 and window.alert is False


def test_no_alert_below_the_minimum_count(monkeypatch: pytest.MonkeyPatch) -> None:
    window = DriftWindow(LOW, size=500)
    for _ in range(config.DRIFT_MIN_PREDICTIONS - 1):
        window.add(0.95, True)
    assert window.snapshot()["psi"] > 1 and window.alert is False
    assert window.add(0.95, True) == "on"  # the 200th prediction


def test_no_reference_never_alerts() -> None:
    window = DriftWindow(None, size=10)
    for _ in range(300):
        assert window.add(0.99, True) is None
    snapshot = window.snapshot()
    assert (snapshot["psi"], snapshot["alert"], snapshot["reference"]) == (None, False, None)
    assert snapshot["count"] == 10


def test_reference_on_validation_benign_rows_only(model_pointer: Path) -> None:
    model, _ = load_model(model_pointer)
    benign = pd.read_csv(config.TRANCO_SAMPLE_PATH).head(120)["domain"]
    dga = pd.read_csv(config.UMUDGA_SAMPLE_PATH).head(80)["domain"]
    labels = [second_level_label(d) for d in [*benign, *dga]]
    validation = pd.concat(
        [
            pd.DataFrame({"sld": labels, "label": ["benign"] * 120 + ["dga"] * 80}),
            features_for_labels(labels, "v1"),
        ],
        axis=1,
    )
    reference = drift_reference(model, V1, validation)
    p = model.predict_proba(features_for_labels(labels[:120], "v1"))[:, 1]
    assert reference["rows"] == 120
    assert reference["histogram"] == histogram(p)
    assert reference["flag_rate"] == round(float((p >= 0.5).mean()), 4)
    assert sum(reference["histogram"]) == pytest.approx(1.0, abs=1e-3)


# ---------------------------------------------------------------------------
# /stats drift
# ---------------------------------------------------------------------------


@pytest.fixture
def served_with(model_pointer: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Serve the fixture model with a given drift_reference (None removes it)."""

    def serve(reference: dict | None) -> TestClient:
        data = read_pointer(model_pointer)
        data.pop("drift_reference", None)
        if reference is not None:
            data["drift_reference"] = reference
        pointer = tmp_path / "latest.json"
        pointer.write_text(json.dumps(data), encoding="utf-8")
        monkeypatch.setenv(POINTER_ENV_VAR, str(pointer))
        return TestClient(app)

    return serve


def test_stats_drift_switches_on_with_one_warning_line(
    served_with, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(config, "DRIFT_MIN_PREDICTIONS", 20)
    with caplog.at_level("WARNING", logger="dgalert.drift"), served_with(LOW) as client:
        drift = client.get("/stats").json()["drift"]
        assert (drift["count"], drift["alert"], drift["reference"]) == (0, False, LOW)
        for domain in drift_demo.dga_batch(30):
            client.post("/predict", json={"domain": domain})
        drift = client.get("/stats").json()["drift"]
    assert drift["count"] == 30 and drift["alert"] is True and drift["psi"] >= 0.2
    lines = [r for r in caplog.records if r.name == "dgalert.drift"]
    assert len(lines) == 1 and lines[0].getMessage().startswith("drift alert on: PSI")


def test_drift_counts_explain_and_skips_out_of_scope(served_with) -> None:
    with served_with(LOW) as client:
        client.post("/predict", json={"domain": "google.com"})
        client.post("/explain", json={"domain": "qxxsoxcwrcplo.net"})
        client.post("/predict", json={"domain": "abcxyzqwrtplk.blogspot.com"})  # out of scope
        stats = client.get("/stats").json()
    assert stats["predictions"]["count"] == 3 and stats["predictions"]["out_of_scope"] == 1
    assert stats["drift"]["count"] == 2


def test_a_model_without_a_reference_reports_null_and_never_alerts(
    served_with, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(config, "DRIFT_MIN_PREDICTIONS", 5)
    with served_with(None) as client:
        for domain in drift_demo.dga_batch(10):
            client.post("/predict", json={"domain": domain})
        drift = client.get("/stats").json()["drift"]
    assert (drift["reference"], drift["psi"], drift["alert"]) == (None, None, False)
    assert drift["count"] == 10


def test_a_reference_for_another_threshold_is_ignored(served_with) -> None:
    with served_with({**LOW, "threshold": 0.3}) as client:
        assert client.get("/stats").json()["drift"]["reference"] is None


def test_production_drift_reference_fits_the_model() -> None:
    """Whatever model the production pointer names."""
    pointer = production_pointer()
    if is_m1_production(pointer):
        # M1 trained on all of train, validation included: an in-sample reference could alert on
        # normal traffic, so it has none.
        assert "drift_reference" not in pointer
        return
    # A retrained model (train_fit) has an out-of-sample reference from validation benign rows.
    reference = pointer["drift_reference"]
    assert reference["source"] == "validation split, benign rows"
    assert reference["rows"] > 0
    assert reference["bins"] == config.DRIFT_BINS == len(reference["histogram"])
    assert all(0.0 <= share <= 1.0 for share in reference["histogram"])
    assert sum(reference["histogram"]) == pytest.approx(1.0, abs=1e-3)
    assert 0.0 <= reference["flag_rate"] <= 1.0
    assert (reference["feature_version"], reference["threshold"]) == (
        pointer["feature_version"],
        pointer["threshold"],
    )
    assert served_drift_reference(pointer, model_info(pointer)) == reference  # the API uses it


# ---------------------------------------------------------------------------
# src.drift_reference and scripts/drift_demo.py
# ---------------------------------------------------------------------------


def test_drift_reference_command_writes_only_the_pointer(
    model_pointer: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pointer = tmp_path / "latest.json"
    shutil.copy(model_pointer, pointer)
    before = file_sha256(Path(read_pointer(pointer)["path"]))
    validation = pd.DataFrame({"sld": ["google", "wikipedia", "qxxsoxcwrcplo"]})
    validation = pd.concat([validation, features_for_labels(validation["sld"], "v1")], axis=1)
    validation["label"] = ["benign", "benign", "dga"]
    monkeypatch.setattr("src.drift_reference.load_validation", lambda _: validation)
    data = add_reference(pointer, tmp_path)
    assert data["drift_reference"]["rows"] == 2
    assert read_pointer(pointer)["drift_reference"] == data["drift_reference"]
    assert file_sha256(Path(data["path"])) == before
    load_model(pointer)  # still accepted by the loader
    assert "did not train on" in WARNING


def test_committed_benign_batch_is_250_in_scope_benign_domains() -> None:
    batch = drift_demo.benign_batch()
    assert len(batch) == len(set(batch)) == config.DRIFT_DEMO_BATCH
    assert all(check_scope(d)[0] for d in batch)
    tranco = set(pd.read_csv(config.TRANCO_SAMPLE_PATH)["domain"])
    assert set(batch) <= tranco  # drawn from validation, which comes from the Tranco sample


def test_demo_sends_both_batches_and_reads_drift_after_each() -> None:
    posted, got = [], []

    def post(url: str, payload: dict) -> dict:
        posted.append((url, payload["domain"]))
        return {"label": "benign"}

    def get(url: str) -> dict:
        got.append(url)
        return {
            "drift": {
                "count": len(posted),
                "window": 500,
                "flag_rate": 0.1,
                "psi": 0.01,
                "psi_alert": 0.2,
                "psi_clear": 0.1,
                "alert": False,
                "reference": None,
            }
        }

    results = drift_demo.run_demo("http://x/", ["a.com", "b.com"], ["q.net"], post, get)
    assert [d for _, d in posted] == ["a.com", "b.com", "q.net"]
    assert all(u == "http://x/predict" for u, _ in posted)
    assert got == ["http://x/stats", "http://x/stats"]
    assert [r["count"] for r in results] == [2, 3]
    assert len(drift_demo.dga_batch()) == config.DRIFT_DEMO_BATCH


# ---------------------------------------------------------------------------
# Hysteresis: on at PSI >= 0.2, off only below 0.1
# ---------------------------------------------------------------------------


def scripted(values: list[float], monkeypatch: pytest.MonkeyPatch) -> list[str | None]:
    """Feed one prediction per PSI value, with the window's PSI forced to that value."""
    monkeypatch.setattr(config, "DRIFT_MIN_PREDICTIONS", 1)
    window = DriftWindow(LOW, size=10)
    current = {"psi": 0.0}
    window._psi = lambda: current["psi"]  # type: ignore[method-assign]
    switches = []
    for value in values:
        current["psi"] = value
        switches.append(window.add(0.5, False))
    return switches


def test_the_bands_are_the_standard_psi_bands() -> None:
    assert (config.DRIFT_PSI_ALERT, config.DRIFT_PSI_CLEAR) == (0.2, 0.1)


def test_no_switch_while_psi_moves_between_0_1_and_0_2(monkeypatch: pytest.MonkeyPatch) -> None:
    # off: values in [0.1, 0.2) never switch it on
    assert scripted([0.15, 0.19, 0.1, 0.199, 0.12], monkeypatch) == [None] * 5
    # on: after 0.25 switches it on, values in [0.1, 0.2) never switch it off
    switches = scripted([0.25, 0.19, 0.15, 0.1, 0.11, 0.199], monkeypatch)
    assert switches == ["on", None, None, None, None, None]


def test_one_switch_on_and_one_off_over_a_full_sequence(monkeypatch: pytest.MonkeyPatch) -> None:
    # rises through the band, crosses 0.2 back and forth, falls through the band, then below 0.1
    values = [0.05, 0.15, 0.2, 0.19, 0.21, 0.18, 0.22, 0.12, 0.1, 0.099, 0.15, 0.19, 0.05]
    switches = scripted(values, monkeypatch)
    assert [s for s in switches if s] == ["on", "off"]
    assert switches.index("on") == 2  # at 0.2 (inclusive)
    assert switches.index("off") == 9  # at 0.099, the first value below 0.1


def test_real_predictions_switch_on_once_and_off_once(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(config, "DRIFT_MIN_PREDICTIONS", 20)
    window = DriftWindow(LOW, size=100)
    switches = [window.add(0.05, False) for _ in range(100)]
    switches += [window.add(0.95, True) for _ in range(100)]  # PSI rises through the bands
    switches += [window.add(0.05, False) for _ in range(100)]  # and falls back
    assert [s for s in switches if s] == ["on", "off"]
