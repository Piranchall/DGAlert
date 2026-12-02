"""API texts and /health metadata (C4): one version, no stale statements in /docs."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import src
from src import app as app_module
from src import config
from src.app import (
    DESCRIPTION,
    EXAMPLE_VERSION,
    EXAMPLE_VERSION_PLACEHOLDER,
    EXPLAIN_DESCRIPTION,
    app,
    example_model_version,
)
from src.model_loader import POINTER_ENV_VAR, read_pointer


def test_the_api_version_has_one_source() -> None:
    assert src.__version__ == "3.0.0"
    assert app.version == src.__version__
    assert app.openapi()["info"]["version"] == "3.0.0"
    assert '"1.0.0"' not in Path(app_module.__file__).read_text(encoding="utf-8")


def test_description_points_to_the_served_threshold() -> None:
    assert "0.5" not in DESCRIPTION
    assert "threshold" in DESCRIPTION and "/health" in DESCRIPTION


def test_explain_description_gives_units_for_every_model_type() -> None:
    text = " ".join(EXPLAIN_DESCRIPTION.split())
    assert "log-odds for gb, hgb and logreg" in text
    assert "P(dga) for rf" in text
    assert "15" not in text


def walk_examples(node, found: list[str]) -> list[str]:
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "model_version" and isinstance(value, str):
                found.append(value)
            walk_examples(value, found)
    elif isinstance(node, list):
        for item in node:
            walk_examples(item, found)
    return found


def test_openapi_examples_show_the_served_model_version() -> None:
    served = read_pointer(config.PRODUCTION_MODEL_POINTER)["version"]
    assert served == EXAMPLE_VERSION
    schemas = app.openapi()["components"]["schemas"]
    versions = walk_examples(schemas, [])
    assert versions and set(versions) == {served}


def test_example_version_falls_back_to_a_placeholder(tmp_path: Path) -> None:
    assert example_model_version(tmp_path / "missing.json") == EXAMPLE_VERSION_PLACEHOLDER
    broken = tmp_path / "latest.json"
    broken.write_text("not json", encoding="utf-8")
    assert example_model_version(broken) == EXAMPLE_VERSION_PLACEHOLDER


def test_health_reports_the_served_feature_version_and_threshold(
    model_pointer: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = json.loads(model_pointer.read_text(encoding="utf-8"))
    data["threshold"] = 0.3
    pointer = tmp_path / "latest.json"
    pointer.write_text(json.dumps(data), encoding="utf-8")
    monkeypatch.setenv(POINTER_ENV_VAR, str(pointer))
    with TestClient(app) as client:
        body = client.get("/health").json()
    assert (body["feature_version"], body["threshold"]) == ("v1", 0.3)


def test_unhealthy_health_has_no_model_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(POINTER_ENV_VAR, str(tmp_path / "missing.json"))
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 503
    assert "feature_version" not in response.json() and "threshold" not in response.json()


def test_predict_and_explain_responses_are_unchanged(client: TestClient) -> None:
    predict = client.post("/predict", json={"domain": "google.com"}).json()
    assert set(predict) == {
        "domain",
        "label",
        "probability",
        "model_version",
        "in_scope",
        "warning",
    }
    explain = client.post("/explain", json={"domain": "google.com"}).json()
    assert set(explain) == set(predict) | {
        "output_units",
        "base_value",
        "top_contributing_features",
    }
