"""Per-model feature version and threshold (C2): the registry, the loader's checks, the gate and
the API each scoring a model with its own feature set and threshold."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import config, features
from src.app import app
from src.features import (
    FEATURE_NAMES,
    FEATURE_SETS,
    WORDLIST_SHA256,
    FeatureSet,
    UnknownFeatureVersionError,
    feature_frame,
    feature_set,
    features_for_domain,
    features_for_labels,
    load_wordlist,
    model_input,
    wordlist_sha256,
)
from src.gate import decide
from src.model_loader import (
    POINTER_ENV_VAR,
    FeatureMismatchError,
    ModelInfo,
    load_model,
    model_info,
    read_pointer,
)
from tests.conftest import is_m1_production
from tests.test_gate import CHAMPION, EVAL, EVAL_HASH, NEW, PRIOR, V1

TEST_VERSION = "test_len"  # a feature set that only exists in these tests


@pytest.fixture
def test_feature_set(monkeypatch: pytest.MonkeyPatch) -> FeatureSet:
    """Register a one-column feature set (label length) for one test."""
    fs = FeatureSet(names=("label_length",), compute=lambda label: [float(len(label))])
    monkeypatch.setitem(FEATURE_SETS, TEST_VERSION, fs)
    return fs


# ---------------------------------------------------------------------------
# Registry
# ---------------------------------------------------------------------------


def test_v1_is_the_fifteen_features_computed_as_before() -> None:
    assert feature_set("v1").names == tuple(FEATURE_NAMES)
    assert len(FEATURE_NAMES) == 15
    for domain in ("moiqidfvjjhjmndqp.in", "mail.google.co.uk", "wedding-muscle.com"):
        assert features_for_domain(domain, "v1").equals(feature_frame(domain))
    labels = features_for_labels(["google", "moiqidfvjjhjmndqp"], "v1")
    assert list(labels.columns) == FEATURE_NAMES
    assert labels.iloc[0].tolist() == feature_frame("google.com").iloc[0].tolist()


def test_unknown_version_raises() -> None:
    with pytest.raises(UnknownFeatureVersionError, match="unknown feature version 'v99'"):
        feature_set("v99")


def test_model_input_uses_stored_columns_for_v1_and_sld_otherwise(test_feature_set) -> None:
    rows = EVAL.head(5)
    assert model_input(rows, "v1").equals(rows[FEATURE_NAMES])
    other = model_input(rows, TEST_VERSION)
    assert list(other.columns) == ["label_length"]
    assert other["label_length"].tolist() == [float(len(s)) for s in rows["sld"]]
    assert list(other.index) == list(rows.index)
    assert list(rows.columns) == ["domain", "sld", "family", "label", *FEATURE_NAMES]  # unchanged


def test_wordlist_hash_ignores_line_endings(tmp_path: Path) -> None:
    words = sorted(features.WORDS)
    crlf, lf = tmp_path / "crlf.txt", tmp_path / "lf.txt"
    crlf.write_bytes(("\r\n".join(words) + "\r\n").encode("utf-8"))
    lf.write_bytes(("\n".join(words) + "\n").encode("utf-8"))
    assert crlf.read_bytes() != lf.read_bytes()
    assert wordlist_sha256(load_wordlist(crlf)) == wordlist_sha256(load_wordlist(lf))
    assert wordlist_sha256(load_wordlist(lf)) == WORDLIST_SHA256


def test_production_pointer_records_its_feature_set_threshold_and_wordlist() -> None:
    """Whatever model the production pointer names."""
    pointer = read_pointer(config.PRODUCTION_MODEL_POINTER)
    assert pointer["feature_version"] in FEATURE_SETS
    assert isinstance(pointer["threshold"], float) and 0.0 < pointer["threshold"] <= 1.0
    assert pointer["wordlist_sha256"] == WORDLIST_SHA256
    info = model_info(pointer)
    assert info.feature_version == pointer["feature_version"]
    assert info.threshold == pointer["threshold"]
    assert info.feature_names == feature_set(pointer["feature_version"]).names
    if is_m1_production(pointer):
        assert (info.feature_version, info.threshold) == ("v1", 0.5)


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------


def pointer_with(model_pointer: Path, tmp_path: Path, **changes) -> Path:
    """A copy of the fixture pointer with some fields changed (None removes a field)."""
    data = json.loads(model_pointer.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if value is None:
            data.pop(key, None)
        else:
            data[key] = value
    path = tmp_path / "latest.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_a_pointer_without_the_fields_is_read_as_v1_and_0_5(model_pointer, tmp_path) -> None:
    path = pointer_with(
        model_pointer, tmp_path, feature_version=None, threshold=None, wordlist_sha256=None
    )
    _, metadata = load_model(path)
    assert model_info(metadata) == ModelInfo("v1", 0.5, tuple(FEATURE_NAMES))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"feature_version": "v99"}, "unknown feature version 'v99'"),
        ({"feature_names": FEATURE_NAMES[:-1]}, "feature_names differ"),
        ({"wordlist_sha256": "0" * 64}, "word list"),
    ],
)
def test_loader_refuses_a_model_it_would_score_wrongly(
    model_pointer: Path, tmp_path: Path, changes: dict, message: str
) -> None:
    path = pointer_with(model_pointer, tmp_path, **changes)
    with pytest.raises(FeatureMismatchError, match=message):
        load_model(path)


def test_api_returns_503_and_logs_the_reason_for_a_refused_model(
    model_pointer: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv(
        POINTER_ENV_VAR, str(pointer_with(model_pointer, tmp_path, feature_version="v99"))
    )
    with caplog.at_level("ERROR"), TestClient(app) as client:
        assert client.post("/predict", json={"domain": "google.com"}).status_code == 503
        assert client.get("/health").status_code == 503
    assert "unknown feature version 'v99'" in caplog.text


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------


def test_predict_uses_the_threshold_from_the_metadata(
    model_pointer: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with TestClient(app) as client:
        default = client.post("/predict", json={"domain": "google.com"}).json()
    assert default["label"] == "benign"  # P(dga) < 0.5
    monkeypatch.setenv(POINTER_ENV_VAR, str(pointer_with(model_pointer, tmp_path, threshold=0.0)))
    with TestClient(app) as client:
        body = client.post("/predict", json={"domain": "google.com"}).json()
    assert body["probability"] == default["probability"]
    assert body["label"] == "dga"  # every P(dga) is >= 0.0


# ---------------------------------------------------------------------------
# Gate: two models, two feature sets, two thresholds
# ---------------------------------------------------------------------------


class LengthModel:
    """P(dga) = 0.4 for every row; checks it only ever receives the test feature set."""

    def __init__(self) -> None:
        self.seen_columns: list[list[str]] = []
        self.seen_values: list[list[float]] = []

    def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
        self.seen_columns.append(list(x.columns))
        self.seen_values.append(x["label_length"].tolist())
        p = np.full(len(x), 0.4)
        return np.column_stack([1 - p, p])


def test_gate_scores_each_model_with_its_own_features_and_threshold(test_feature_set) -> None:
    challenger = LengthModel()
    challenger_info = ModelInfo(TEST_VERSION, 0.3, test_feature_set.names)
    decision = decide(
        CHAMPION,
        challenger,
        EVAL,
        NEW,
        PRIOR,
        expected_sha256=EVAL_HASH,
        champion_info=V1,
        challenger_info=challenger_info,
    )
    # the challenger only ever saw its own feature set, computed from sld
    assert all(columns == ["label_length"] for columns in challenger.seen_columns)
    assert challenger.seen_values[0] == [float(len(s)) for s in EVAL["sld"]]
    # P(dga) 0.4 >= its threshold 0.3: every row and sanity domain is dga
    challenger_scores = decision["metrics"]["challenger"]
    assert challenger_scores["new_family_recall"] == 1.0
    assert challenger_scores["false_positive_rate"] == 1.0
    assert set(challenger_scores["sanity"].values()) == {"dga"}
    # the v1 champion is scored as before (10 of 100 matsnu rows, 10 of 200 benign rows)
    champion_scores = decision["metrics"]["champion"]
    assert champion_scores["new_family_recall"] == 0.1
    assert champion_scores["false_positive_rate"] == 0.05
    assert decision["models"] == {
        "champion": {"feature_version": "v1", "threshold": 0.5},
        "challenger": {"feature_version": TEST_VERSION, "threshold": 0.3},
    }
    assert "test_len" not in json.dumps(EVAL.columns.tolist())  # eval rows never gained a column


def test_decide_requires_both_model_infos() -> None:
    with pytest.raises(TypeError, match="champion_info"):
        decide(CHAMPION, CHAMPION, EVAL, NEW, PRIOR, expected_sha256=EVAL_HASH)  # type: ignore[call-arg]
