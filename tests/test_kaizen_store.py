"""The committed retraining MLflow store (mlflow_kaizen/, src.kaizen_store).

Only copies are opened; the session fixture in conftest.py checks the committed store is unchanged
after the whole run. No network and no raw data.
"""

import json
import shutil
from pathlib import Path

import mlflow
import pytest

from src import config
from src.kaizen_store import main, prepare_copy, write_back
from src.report import build_production_report

ROUND_1_RUN = "781f46c202e54a3d82b90562749c5f45"  # Actions run 45668715690


def client_for(uri: str) -> mlflow.MlflowClient:
    return mlflow.MlflowClient(uri)


def read_artifact(client: mlflow.MlflowClient, run_id: str, name: str, tmp: Path) -> dict:
    path = client.download_artifacts(run_id, name, str(tmp))
    return json.loads(Path(path).read_text(encoding="utf-8"))


def test_committed_store_holds_round_1_matching_its_report(tmp_path: Path) -> None:
    uri = prepare_copy(tmp_path / "copy")
    client = client_for(uri)
    run = client.get_run(ROUND_1_RUN)
    assert run.info.run_name == "round_1"
    assert run.data.tags["round"] == "1"

    report = json.loads(
        (config.RETRAIN_REPORTS_DIR / "round_1_rejected.json").read_text(encoding="utf-8")
    )
    assert report["mlflow_run_id"] == ROUND_1_RUN
    metrics = report["decision"]["metrics"]
    for side in ("champion", "challenger"):
        assert (
            run.data.metrics[f"{side}_false_positive_rate"] == metrics[side]["false_positive_rate"]
        )
        assert run.data.metrics[f"{side}_overall_f1"] == metrics[side]["overall"]["f1"]
        assert run.data.metrics[f"{side}_new_family_recall"] == metrics[side]["new_family_recall"]
    assert run.data.metrics["promoted"] == 0.0
    # the run's artifacts are readable from the relocated copy
    decision = read_artifact(client, ROUND_1_RUN, "gate_decision.json", tmp_path / "dl")
    assert decision["failed"] == ["false_positive_rate"]


def test_copies_are_relocated_and_the_committed_store_untouched(tmp_path: Path) -> None:
    before = (config.KAIZEN_STORE_DIR / "mlflow.db").read_bytes()
    uri = prepare_copy(tmp_path / "copy")
    experiment = client_for(uri).get_experiment_by_name(config.MLFLOW_KAIZEN_EXPERIMENT_NAME)
    assert experiment.artifact_location == (tmp_path / "copy" / "mlruns").resolve().as_uri()
    assert (config.KAIZEN_STORE_DIR / "mlflow.db").read_bytes() == before


def test_an_empty_store_gives_an_empty_copy(tmp_path: Path) -> None:
    uri = prepare_copy(tmp_path / "copy", store_dir=tmp_path / "no_store")
    assert uri == config.sqlite_uri(tmp_path / "copy" / "mlflow.db")
    assert (tmp_path / "copy" / "mlruns").is_dir()


def log_round(work: Path, store: Path, name: str, value: float) -> str:
    """Log one run into a fresh copy of store, write it back, return the run id."""
    uri = prepare_copy(work, store)
    mlflow.set_tracking_uri(uri)
    experiment = mlflow.get_experiment_by_name(config.MLFLOW_KAIZEN_EXPERIMENT_NAME)
    with mlflow.start_run(experiment_id=experiment.experiment_id, run_name=name) as run:
        mlflow.log_metric("value", value)
        mlflow.log_dict({"name": name}, "gate_decision.json")
    write_back(work, store)
    return run.info.run_id


def test_two_rounds_append_in_sequence_and_both_read_back(tmp_path: Path) -> None:
    store = tmp_path / "store"
    shutil.copytree(config.KAIZEN_STORE_DIR, store)
    before = {p.name for p in (store / "mlruns").iterdir()}  # every real round so far
    # one working copy per round, as each workflow run makes its own (on Windows, MLflow keeps the
    # first copy's database open, so it cannot be emptied again in the same process)
    first = log_round(tmp_path / "work1", store, "round_2", 0.1)
    second = log_round(tmp_path / "work2", store, "round_2", 0.2)  # a retry of the same round

    client = client_for(prepare_copy(tmp_path / "fresh", store))
    for run_id, value in ((first, 0.1), (second, 0.2)):
        run = client.get_run(run_id)
        assert run.data.metrics["value"] == value
        assert read_artifact(client, run_id, "gate_decision.json", tmp_path / run_id) == {
            "name": "round_2"
        }
    assert client.get_run(ROUND_1_RUN).info.run_name == "round_1"  # earlier runs kept
    folders = {p.name for p in (store / "mlruns").iterdir()}
    assert ROUND_1_RUN in before
    assert folders == before | {first, second}


def test_write_back_never_overwrites_an_existing_run_folder(tmp_path: Path) -> None:
    store = tmp_path / "store"
    shutil.copytree(config.KAIZEN_STORE_DIR, store)
    work = tmp_path / "work"
    prepare_copy(work, store)
    marker = work / "mlruns" / ROUND_1_RUN / "artifacts" / "gate_decision.json"
    marker.write_text("changed", encoding="utf-8")
    assert write_back(work, store) == []
    kept = (store / "mlruns" / ROUND_1_RUN / "artifacts" / "gate_decision.json").read_text("utf-8")
    assert kept != "changed"


def test_production_report_finds_a_run_in_the_kaizen_store(tmp_path: Path) -> None:
    pointer = tmp_path / "latest.json"
    pointer.write_text(
        json.dumps(
            {
                "path": "unused.joblib",
                "version": "r1",
                "model_type": "hgb",
                "mlflow_run_id": ROUND_1_RUN,
                "phased_in_families": ["matsnu"],
            }
        ),
        encoding="utf-8",
    )
    stores = [("kaizen_store", prepare_copy(tmp_path / "copy"))]
    report = build_production_report(pointer, stores)
    assert report["mlflow_store"] == "kaizen_store"
    assert report["experiment"] == config.MLFLOW_KAIZEN_EXPERIMENT_NAME
    assert report["mlflow_run_id"] == ROUND_1_RUN


def test_view_command_prints_the_mlflow_ui_line(tmp_path: Path, capsys) -> None:
    main(["--dest", str(tmp_path / "view")])
    out = capsys.readouterr().out
    assert "mlflow ui --backend-store-uri sqlite:///" in out
    assert (tmp_path / "view" / "mlflow.db").is_file()


@pytest.mark.parametrize("ignored", ["mlflow_kaizen_work/", "mlflow_kaizen_view/"])
def test_working_copies_are_gitignored_and_the_store_is_not(ignored: str) -> None:
    gitignore = (config.ROOT_DIR / ".gitignore").read_text(encoding="utf-8").splitlines()
    assert ignored in gitignore
    assert not any(line.strip().startswith("mlflow_kaizen/") for line in gitignore)
    dockerignore = (config.ROOT_DIR / ".dockerignore").read_text(encoding="utf-8").splitlines()
    assert "mlflow_kaizen*/" in dockerignore
