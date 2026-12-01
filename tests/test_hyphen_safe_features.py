"""Feature set v2 (F2, option D): v1 unchanged, hyphen-free features, the monotonic constraint, and
/explain for a v2 model. Small models trained on data/sample; no processed data needed."""

import hashlib
import json
from collections.abc import Iterator
from pathlib import Path

import joblib
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src import config
from src.app import EXPLAIN_TOP_K, app
from src.explain import build_explainer
from src.features import (
    FEATURE_NAMES,
    FEATURE_SETS,
    HYPHEN_FREE_NAMES,
    HYPHEN_SAFE_SET,
    WORDLIST_SHA256,
    features_for_domain,
    features_for_labels,
    second_level_label,
)
from src.hyphens import insert_hyphens
from src.model_loader import POINTER_ENV_VAR, file_sha256
from src.retrain import fit_challenger

# SHA-256 of the v1 features of 300 committed-sample domains (9 decimals), computed on 1 Dec
# before F2 changed src/features.py. v1 values must never change (CLAUDE.md hard rule).
V1_GOLDEN_SHA256 = "803f6aa82d67d71481921bcb3e3c91de4ff7e47d5b70d0881da96d26348731a8"


def golden_domains() -> list[str]:
    benign = pd.read_csv(config.TRANCO_SAMPLE_PATH).sample(150, random_state=7)["domain"]
    dga = pd.read_csv(config.UMUDGA_SAMPLE_PATH).sample(150, random_state=7)["domain"]
    return sorted(set(benign) | set(dga))


def roomy_labels() -> list[str]:
    """Golden-domain labels long enough to take 3 hyphens (shorter ones give None)."""
    labels = [second_level_label(d) for d in golden_domains()]
    return [label for label in labels if insert_hyphens(label, 3) is not None]


def test_v1_feature_values_are_unchanged() -> None:
    domains = golden_domains()
    rows = pd.concat([features_for_domain(d, "v1") for d in domains], ignore_index=True)
    text = "\n".join(
        d + "," + ",".join(f"{v:.9f}" for v in r)
        for d, r in zip(domains, rows.to_numpy(), strict=True)
    )
    assert any("-" in d for d in domains)
    assert hashlib.sha256(text.encode()).hexdigest() == V1_GOLDEN_SHA256


def test_v2_is_option_d() -> None:
    v2 = FEATURE_SETS["v2"]
    assert v2 is HYPHEN_SAFE_SET
    assert v2.names == (*HYPHEN_FREE_NAMES, "hyphen_count")
    assert set(v2.names) == set(FEATURE_NAMES)
    assert v2.monotonic_cst == (0,) * 14 + (1,)
    assert FEATURE_SETS["v1"].monotonic_cst is None
    assert config.RETRAIN_FEATURE_VERSION == "v2"  # switched by F6, after F2 registered it
    report = json.loads(config.HYPHEN_OPTIONS_REPORT_PATH.read_text(encoding="utf-8"))
    assert report["decision"]["chosen"] == "D"
    assert report["options"]["D"]["features"] == list(v2.names)


def test_v2_hyphen_free_features_never_change_when_hyphens_are_inserted() -> None:
    labels = roomy_labels()
    base = features_for_labels(labels, "v2")
    for k in (1, 2, 3):
        hyphenated = [insert_hyphens(label, k) for label in labels]
        after = features_for_labels(hyphenated, "v2")
        pd.testing.assert_frame_equal(after[list(HYPHEN_FREE_NAMES)], base[list(HYPHEN_FREE_NAMES)])
        assert (after["hyphen_count"] == base["hyphen_count"] + k).all()


def test_hyphen_free_features_equal_v1_on_the_label_without_hyphens() -> None:
    v1 = features_for_labels(["weddingmuscle"], "v1")
    v2 = features_for_labels(["wedding-muscle"], "v2")
    assert v2[list(HYPHEN_FREE_NAMES)].equals(v1[list(HYPHEN_FREE_NAMES)])
    assert v2["hyphen_count"].tolist() == [1.0]


# ---------------------------------------------------------------------------
# A small v2 model (benign sample + DGA families including matsnu, whose labels have hyphens)
# ---------------------------------------------------------------------------

SMALL_HGB = {"max_iter": 50, "early_stopping": False, "random_state": config.SEED}


@pytest.fixture(scope="module")
def v2_model():
    benign = pd.read_csv(config.TRANCO_SAMPLE_PATH).sample(1500, random_state=3)
    dga = pd.read_csv(config.UMUDGA_SAMPLE_PATH)
    dga = dga[dga["family"].isin(["matsnu", "chinad", "locky", "suppobox_1"])].sample(
        1500, random_state=3
    )
    rows = pd.concat(
        [benign[["domain"]].assign(label="benign"), dga[["domain"]].assign(label="dga")],
        ignore_index=True,
    )
    rows["sld"] = rows["domain"].map(second_level_label)
    return fit_challenger(rows, SMALL_HGB, "v2")


def test_fit_challenger_passes_the_feature_sets_monotonic_constraints(v2_model) -> None:
    assert list(v2_model.monotonic_cst) == list(HYPHEN_SAFE_SET.monotonic_cst)
    v1_model = fit_challenger(
        pd.DataFrame(
            {"sld": ["google", "qxxsoxcwrcplo"] * 10, "label": ["benign", "dga"] * 10}
        ).assign(**features_for_labels(["google", "qxxsoxcwrcplo"] * 10, "v1")),
        SMALL_HGB,
        "v1",
    )
    assert v1_model.monotonic_cst is None


def test_inserting_hyphens_never_lowers_p_dga_of_a_v2_model(v2_model) -> None:
    labels = roomy_labels()
    p = v2_model.predict_proba(features_for_labels(labels, "v2"))[:, 1]
    for k in (1, 2, 3):
        hyphenated = [insert_hyphens(label, k) for label in labels]
        p_k = v2_model.predict_proba(features_for_labels(hyphenated, "v2"))[:, 1]
        assert (p_k >= p - 1e-12).all()


@pytest.fixture
def v2_pointer(
    v2_model, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, model_pointer: Path
) -> Iterator[Path]:
    """Serve the small v2 model through MODEL_POINTER (overrides the session fixture)."""
    model_path = tmp_path / "model_v2test.joblib"
    joblib.dump(v2_model, model_path)
    pointer = tmp_path / "latest.json"
    pointer.write_text(
        json.dumps(
            {
                "path": model_path.as_posix(),
                "version": "v2test",
                "model_type": "hgb",
                "sha256": file_sha256(model_path),
                "mlflow_run_id": "none",
                "feature_version": "v2",
                "threshold": 0.5,
                "feature_names": list(HYPHEN_SAFE_SET.names),
                "wordlist_sha256": WORDLIST_SHA256,
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(POINTER_ENV_VAR, str(pointer))
    yield pointer


def test_explain_works_for_a_v2_model_and_the_hyphen_never_counts_as_benign(
    v2_model, v2_pointer: Path
) -> None:
    with TestClient(app) as client:
        health = client.get("/health").json()
        response = client.post("/explain", json={"domain": "wedding-muscle.com"})
    assert health["feature_version"] == "v2" and health["explainer_loaded"] is True
    assert response.status_code == 200
    body = response.json()
    assert body["output_units"] == "log_odds"

    explainer = build_explainer(v2_model, "hgb", "v2")
    expected = explainer.explain("wedding-muscle.com", top_k=EXPLAIN_TOP_K)
    names = [f["feature"] for f in body["top_contributing_features"]]
    assert names == [f["feature"] for f in expected.top_contributing_features]
    # the hyphen_count contribution (all features, not only the top ones) is not negative
    _, contributions, values = explainer.contributions("wedding-muscle.com")
    i = explainer.feature_names.index("hyphen_count")
    assert values[i] == 1.0
    assert contributions[i] >= 0.0
