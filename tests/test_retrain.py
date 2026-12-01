"""Tests for src.retrain: one round on a small synthetic setup built from data/sample.

A temporary production folder (a small GB champion + latest.json), temporary processed parts and a
temporary MLflow store; the real models/production/ and mlflow stores are never touched. The gate
itself is tested in tests/test_gate.py, so promotion and rejection are forced here by overriding
the gate's verdict; one test runs the real gate unchanged.
"""

import hashlib
import json
import re
import shutil
from pathlib import Path

import joblib
import mlflow
import pandas as pd
import pytest
from sklearn.ensemble import GradientBoostingClassifier

from src import config, retrain
from src import gate as gate_module
from src.explain import build_explainer
from src.features import FEATURE_NAMES, WORDLIST_SHA256, extract_features
from src.gate import BaselineRefusedError
from src.metrics import dga_probability
from src.model_loader import file_sha256, load_model
from src.prepare_retrain import content_hash
from src.retrain import (
    next_batch,
    parse_args,
    run_round,
    summary_markdown,
    training_rows,
    write_github_outputs,
)
from src.thresholds import choose_threshold

SMALL_HGB = {"max_iter": 20, "early_stopping": False, "random_state": config.SEED}
CHAMPION_VERSION = "champion_v0"
ATTEMPT = "test"  # attempt id used by round_in(): reports are round_<n>_test.json / .md


def featurized(rows: pd.DataFrame) -> pd.DataFrame:
    x = pd.DataFrame([extract_features(d) for d in rows["domain"]], columns=FEATURE_NAMES)
    out = pd.concat([rows.reset_index(drop=True), x], axis=1)
    return out.assign(sld=out["domain"].str.split(".").str[0])


@pytest.fixture(scope="module")
def processed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """train_fit, phase_in_pool and eval_frozen parquet files from data/sample rows."""
    benign = pd.read_csv(config.TRANCO_SAMPLE_PATH).sample(400, random_state=1)
    dga = pd.read_csv(config.UMUDGA_SAMPLE_PATH)

    def family(name: str, n: int, seed: int) -> pd.DataFrame:
        rows = dga[dga["family"] == name].sample(n, random_state=seed)
        return rows[["domain", "family"]].assign(label="dga")

    rows = featurized(
        pd.concat(
            [
                benign[["domain"]].assign(family="benign", label="benign"),
                family("chinad", 200, 2),
                family("locky", 200, 3),
                family("matsnu", 200, 4),
                family("nymaim", 100, 5),
                family("simda", 100, 6),
            ],
            ignore_index=True,
        )
    )
    held = rows["family"].isin(["matsnu", "nymaim", "simda"])
    evaluation = rows.index % 4 == 0
    out = tmp_path_factory.mktemp("processed")
    rows[~held & ~evaluation].to_parquet(out / config.TRAIN_FIT_PATH.name, index=False)
    rows[held & ~evaluation].to_parquet(out / config.PHASE_IN_POOL_PATH.name, index=False)
    rows[evaluation].reset_index(drop=True).to_parquet(out / config.EVAL_FROZEN_PATH.name)

    # Validation split (F1, read only in "target_fpr" mode): further sample rows, so the files
    # above stay exactly as before.
    used = set(rows["domain"])
    benign_all = pd.read_csv(config.TRANCO_SAMPLE_PATH)
    fresh_benign = benign_all[~benign_all["domain"].isin(used)].sample(300, random_state=11)
    fresh_dga = dga[(dga["family"] == "chinad") & ~dga["domain"].isin(used)].sample(
        100, random_state=12
    )
    validation = featurized(
        pd.concat(
            [
                fresh_benign[["domain"]].assign(family="benign", label="benign"),
                fresh_dga[["domain", "family"]].assign(label="dga"),
            ],
            ignore_index=True,
        )
    )
    validation.to_parquet(out / config.VALIDATION_PATH.name, index=False)
    return out


@pytest.fixture(scope="module")
def eval_hash(processed: Path) -> str:
    return content_hash(pd.read_parquet(processed / config.EVAL_FROZEN_PATH.name))


@pytest.fixture(scope="module")
def champion_file(processed: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small GB trained on train_fit only (it has never seen a held-out family)."""
    train = pd.read_parquet(processed / config.TRAIN_FIT_PATH.name)
    model = GradientBoostingClassifier(n_estimators=20, random_state=config.SEED)
    model.fit(train[FEATURE_NAMES], (train["label"] == "dga").astype(int))
    path = tmp_path_factory.mktemp("champion") / f"model_{CHAMPION_VERSION}.joblib"
    joblib.dump(model, path)
    return path


@pytest.fixture
def production(tmp_path: Path, champion_file: Path) -> Path:
    """A production folder like models/production/: the champion model and its latest.json."""
    folder = tmp_path / "production"
    folder.mkdir()
    model_path = folder / champion_file.name
    shutil.copy(champion_file, model_path)
    latest = {
        "path": model_path.as_posix(),
        "version": CHAMPION_VERSION,
        "model_type": "gb",
        "sha256": file_sha256(model_path),
        "mlflow_run_id": "none",
        "phased_in_families": [],
    }
    (folder / "latest.json").write_text(json.dumps(latest), encoding="utf-8")
    return folder


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> dict:
    folder = tmp_path_factory.mktemp("mlflow")
    return {"tracking_uri": config.sqlite_uri(folder / "mlflow.db"), "artifact_dir": folder / "art"}


def folder_hashes(folder: Path) -> dict[str, str]:
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


@pytest.fixture
def m2_scoring(monkeypatch: pytest.MonkeyPatch) -> None:
    """Score challengers as in Milestone 2 (v1 features, fixed 0.5 threshold); F6 made v2 with
    target_fpr the default, so tests about the M2 path set it explicitly."""
    monkeypatch.setattr(config, "RETRAIN_FEATURE_VERSION", "v1")
    monkeypatch.setattr(config, "RETRAIN_THRESHOLD_MODE", "fixed")


def force_verdict(monkeypatch: pytest.MonkeyPatch, promote: bool) -> None:
    """Run the real gate, then override its verdict (the gate's own tests are in test_gate.py)."""

    def forced(*args, **kwargs) -> dict:
        decision = gate_module.decide(*args, **kwargs)
        return {**decision, "promote": promote}

    monkeypatch.setattr(retrain, "decide", forced)


def round_in(
    tmp_path: Path, processed: Path, production: Path, store: dict, eval_hash: str, **kwargs
) -> dict | None:
    kwargs.setdefault("attempt", ATTEMPT)
    return run_round(
        processed_dir=processed,
        production_dir=production,
        reports_dir=tmp_path / "reports" / "retrain",
        production_report_path=tmp_path / "reports" / "production_model.json",
        tracking_uri=store["tracking_uri"],
        artifact_dir=store["artifact_dir"],
        hgb_params=SMALL_HGB,
        expected_sha256=eval_hash,
        **kwargs,
    )


# ---------------------------------------------------------------------------
# Round planning
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("phased_in", "expected"),
    [
        ([], ["matsnu"]),
        (["matsnu"], ["nymaim", "simda"]),
        (["matsnu", "nymaim", "simda"], ["dyre", "shiotob"]),
        (["matsnu", "nymaim", "simda", "dyre", "shiotob"], None),
    ],
)
def test_next_batch(phased_in: list[str], expected: list[str] | None) -> None:
    assert next_batch(phased_in) == expected


def test_partly_phased_in_batch_raises() -> None:
    with pytest.raises(ValueError, match="only partly phased in"):
        next_batch(["matsnu", "nymaim"])


def test_training_rows_are_train_fit_plus_the_phased_in_pool_families(processed: Path) -> None:
    train_fit = pd.read_parquet(processed / config.TRAIN_FIT_PATH.name)
    pool = pd.read_parquet(processed / config.PHASE_IN_POOL_PATH.name)
    rows = training_rows(train_fit, pool, ["matsnu"])
    assert len(rows) == len(train_fit) + (pool["family"] == "matsnu").sum()
    assert set(rows["family"]) == set(train_fit["family"]) | {"matsnu"}


def test_hgb_params_are_fixed_and_deterministic() -> None:
    assert config.HGB_PARAMS["early_stopping"] is False
    assert config.HGB_PARAMS["random_state"] == config.SEED
    search = json.loads(
        (config.RETRAIN_REPORTS_DIR / "hgb_param_search.json").read_text(encoding="utf-8")
    )
    assert search["chosen"] == config.HGB_PARAMS
    assert search["chosen_validation_f1"] >= search["best_validation_f1"] - search["tie_margin"]


# ---------------------------------------------------------------------------
# One round
# ---------------------------------------------------------------------------


def test_promotion_replaces_the_production_model(
    m2_scoring: None,
    tmp_path: Path,
    processed: Path,
    production: Path,
    store: dict,
    eval_hash: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)  # CI sets it: the store label differs
    force_verdict(monkeypatch, promote=True)
    report = round_in(tmp_path, processed, production, store, eval_hash)

    assert report["round"] == 1 and report["applied"] is True
    latest = json.loads((production / "latest.json").read_text(encoding="utf-8"))
    assert latest["model_type"] == "hgb"
    assert latest["round"] == 1
    assert latest["phased_in_families"] == ["matsnu"]
    assert latest["eval_frozen_sha256"] == eval_hash
    assert "f1_seen" not in latest and "f1_future" not in latest
    # C2: how the promoted model is scored and served
    assert latest["feature_version"] == config.RETRAIN_FEATURE_VERSION == "v1"
    assert latest["threshold"] == config.RETRAIN_THRESHOLD == 0.5
    # F1: the default "fixed" mode records how the threshold was set
    assert (latest["threshold_mode"], latest["target_fpr"], latest["validation_fpr"]) == (
        "fixed",
        None,
        None,
    )
    assert latest["wordlist_sha256"] == WORDLIST_SHA256
    assert report["decision"]["models"]["challenger"] == {"feature_version": "v1", "threshold": 0.5}
    # Old model deleted, new one next to latest.json; the loader accepts it (sha256 checked).
    assert sorted(p.name for p in production.iterdir()) == [
        "latest.json",
        f"model_{latest['version']}.joblib",
    ]
    model, metadata = load_model(production / "latest.json")
    assert metadata["version"] == latest["version"] == report["model"]["version"]
    assert build_explainer(model, "hgb").output_units == "log_odds"

    production_report = json.loads(
        (tmp_path / "reports" / "production_model.json").read_text(encoding="utf-8")
    )
    assert production_report["version"] == latest["version"]
    assert production_report["mlflow_run_id"] == latest["mlflow_run_id"] == report["mlflow_run_id"]
    assert production_report["experiment"] == config.MLFLOW_KAIZEN_EXPERIMENT_NAME
    assert production_report["mlflow_store"] == "local"
    assert production_report["phased_in_families"] == ["matsnu"]

    summary = (tmp_path / "reports" / "retrain" / "round_1_test.md").read_text(encoding="utf-8")
    assert "PROMOTE" in summary and latest["version"] in summary


def test_rejection_leaves_production_unchanged(
    tmp_path: Path,
    processed: Path,
    production: Path,
    store: dict,
    eval_hash: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = folder_hashes(production)
    force_verdict(monkeypatch, promote=False)
    report = round_in(tmp_path, processed, production, store, eval_hash)
    assert report["applied"] is False and report["promote"] is False
    assert folder_hashes(production) == before
    assert not (tmp_path / "reports" / "production_model.json").exists()
    saved = json.loads((tmp_path / "reports" / "retrain" / "round_1_test.json").read_text("utf-8"))
    assert saved["decision"]["reasons"] == report["decision"]["reasons"]
    assert "REJECT" in (tmp_path / "reports" / "retrain" / "round_1_test.md").read_text("utf-8")


def test_dry_run_never_changes_production(
    tmp_path: Path,
    processed: Path,
    production: Path,
    store: dict,
    eval_hash: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    before = folder_hashes(production)
    force_verdict(monkeypatch, promote=True)
    report = round_in(tmp_path, processed, production, store, eval_hash, dry_run=True)
    assert report["promote"] is True and report["applied"] is False
    assert folder_hashes(production) == before
    assert "Dry run" in (tmp_path / "reports" / "retrain" / "round_1_test.md").read_text("utf-8")


def test_second_round_phases_in_the_next_batch_with_prior_families(
    tmp_path: Path,
    processed: Path,
    production: Path,
    store: dict,
    eval_hash: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    force_verdict(monkeypatch, promote=True)
    round_in(tmp_path, processed, production, store, eval_hash)
    report = round_in(tmp_path, processed, production, store, eval_hash)
    assert report["round"] == 2
    assert report["new_families"] == ["nymaim", "simda"]
    assert report["prior_families"] == ["matsnu"]
    assert report["champion"]["model_type"] == "hgb"  # round 1's model is now the champion
    latest = json.loads((production / "latest.json").read_text(encoding="utf-8"))
    assert latest["phased_in_families"] == ["matsnu", "nymaim", "simda"]
    assert latest["round"] == 2


def test_nothing_left_to_phase_in(
    tmp_path: Path, processed: Path, production: Path, store: dict, eval_hash: str
) -> None:
    latest = json.loads((production / "latest.json").read_text(encoding="utf-8"))
    latest["phased_in_families"] = [f for batch in config.PHASE_IN_BATCHES for f in batch]
    (production / "latest.json").write_text(json.dumps(latest), encoding="utf-8")
    assert round_in(tmp_path, processed, production, store, eval_hash) is None
    assert not (tmp_path / "reports").exists()


def test_real_gate_reasons_and_mlflow_run(
    tmp_path: Path, processed: Path, production: Path, store: dict, eval_hash: str
) -> None:
    report = round_in(tmp_path, processed, production, store, eval_hash, dry_run=True)
    names = [r["name"] for r in report["decision"]["reasons"]]
    assert names == [
        "frozen_eval_hash",
        "new_family_recall",
        "seen_f1",
        "false_positive_rate",
        "prior_family_recall",
        "sanity_domains",
        "hyphen_robustness",
    ]
    run = mlflow.MlflowClient(store["tracking_uri"]).get_run(report["mlflow_run_id"])
    assert run.data.tags["model_type"] == "hgb"
    assert run.data.params["new_families"] == '["matsnu"]'
    assert run.data.metrics["promoted"] == float(report["promote"])
    assert "challenger_new_family_recall" in run.data.metrics


def test_frozen_hash_mismatch_rejects(
    tmp_path: Path, processed: Path, production: Path, store: dict
) -> None:
    report = round_in(tmp_path, processed, production, store, "0" * 64)
    assert "frozen_eval_hash" in report["decision"]["failed"]
    assert report["applied"] is False


# ---------------------------------------------------------------------------
# Command line and workflow outputs
# ---------------------------------------------------------------------------


def test_store_label(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    assert retrain.store_label() == "github_actions_artifact"
    monkeypatch.delenv("GITHUB_ACTIONS")
    assert retrain.store_label() == "local"


# ---------------------------------------------------------------------------
# The committed retraining store (C3): what a real round writes back
# ---------------------------------------------------------------------------


def kaizen_round(
    tmp_path: Path, processed: Path, production: Path, eval_hash: str, **kwargs
) -> tuple[dict, Path]:
    """One round logged into a copy of a temporary store seeded from mlflow_kaizen/."""
    store_dir = tmp_path / "kaizen"
    if not store_dir.exists():
        shutil.copytree(config.KAIZEN_STORE_DIR, store_dir)
    kwargs.setdefault("attempt", ATTEMPT)
    report = run_round(
        processed_dir=processed,
        production_dir=production,
        reports_dir=tmp_path / "reports" / "retrain",
        production_report_path=tmp_path / "reports" / "production_model.json",
        hgb_params=SMALL_HGB,
        expected_sha256=eval_hash,
        kaizen_store_dir=store_dir,
        kaizen_work_dir=tmp_path / "work",
        **kwargs,
    )
    return report, store_dir


def store_runs(store_dir: Path) -> set[str]:
    return {p.name for p in (store_dir / "mlruns").iterdir()}


def tree_digest(folder: Path) -> dict[str, str]:
    return {
        p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(folder.rglob("*"))
        if p.is_file()
    }


def test_a_rejected_real_round_records_its_run_and_report_only(
    tmp_path: Path, processed: Path, production: Path, eval_hash: str, monkeypatch
) -> None:
    force_verdict(monkeypatch, promote=False)
    production_before = folder_hashes(production)
    runs_before = store_runs(config.KAIZEN_STORE_DIR)  # every real round committed so far
    report, store_dir = kaizen_round(
        tmp_path, processed, production, eval_hash, write_kaizen_store=True
    )
    # what the record-only PR commits: the round report and the updated store
    assert report["applied"] is False and report["kaizen_store_updated"] is True
    assert "781f46c202e54a3d82b90562749c5f45" in runs_before  # round 1, 26 Nov
    assert store_runs(store_dir) == runs_before | {report["mlflow_run_id"]}
    reports = sorted(p.name for p in (tmp_path / "reports" / "retrain").iterdir())
    assert reports == ["round_1_test.json", "round_1_test.md"]
    # models/production/ and the production report are untouched
    assert folder_hashes(production) == production_before
    assert not (tmp_path / "reports" / "production_model.json").exists()


def test_a_promoted_real_round_records_the_model_and_its_run(
    m2_scoring: None, tmp_path: Path, processed: Path, production: Path, eval_hash: str, monkeypatch
) -> None:
    force_verdict(monkeypatch, promote=True)
    report, store_dir = kaizen_round(
        tmp_path, processed, production, eval_hash, write_kaizen_store=True
    )
    latest = json.loads((production / "latest.json").read_text(encoding="utf-8"))
    # the promoted model's run is in the committed store, under the id latest.json names
    assert latest["mlflow_run_id"] == report["mlflow_run_id"] in store_runs(store_dir)
    assert (latest["feature_version"], latest["threshold"]) == ("v1", 0.5)  # C2 metadata
    production_report = json.loads(
        (tmp_path / "reports" / "production_model.json").read_text(encoding="utf-8")
    )
    assert production_report["mlflow_store"] == "kaizen_store"
    assert production_report["mlflow_run_id"] == latest["mlflow_run_id"]
    assert (tmp_path / "reports" / "retrain" / "round_1_test.json").is_file()


@pytest.mark.parametrize(
    ("dry_run", "write_kaizen_store"),
    [(True, True), (False, False)],  # a dry run never writes; a local run needs the flag
)
def test_dry_runs_and_local_runs_without_the_flag_leave_the_store_unchanged(
    tmp_path: Path,
    processed: Path,
    production: Path,
    eval_hash: str,
    dry_run: bool,
    write_kaizen_store: bool,
) -> None:
    store_dir = tmp_path / "kaizen"
    shutil.copytree(config.KAIZEN_STORE_DIR, store_dir)
    before = tree_digest(store_dir)
    report, _ = kaizen_round(
        tmp_path,
        processed,
        production,
        eval_hash,
        dry_run=dry_run,
        write_kaizen_store=write_kaizen_store,
    )
    assert report["kaizen_store_updated"] is False
    assert tree_digest(store_dir) == before
    assert report["mlflow_run_id"] in store_runs(tmp_path / "work")  # logged into the copy only


def test_an_earlier_round_record_is_never_overwritten(
    tmp_path: Path, processed: Path, production: Path, store: dict, eval_hash: str
) -> None:
    reports = tmp_path / "reports" / "retrain"
    reports.mkdir(parents=True)
    (reports / "round_1_again.json").write_text("{}", encoding="utf-8")
    with pytest.raises(FileExistsError, match="never overwritten"):
        round_in(tmp_path, processed, production, store, eval_hash, attempt="again")
    assert (reports / "round_1_again.json").read_text(encoding="utf-8") == "{}"


def test_main_writes_back_only_in_actions_or_with_the_flag(monkeypatch) -> None:
    calls = []
    monkeypatch.setattr(retrain, "run_round", lambda **kw: calls.append(kw) or None)
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    retrain.main([])
    retrain.main(["--write-kaizen-store"])
    retrain.main(["--dry-run", "--write-kaizen-store"])
    monkeypatch.setenv("GITHUB_ACTIONS", "true")
    retrain.main([])
    retrain.main(["--dry-run"])
    assert [c["write_kaizen_store"] for c in calls] == [False, True, False, True, False]
    assert all(c["kaizen_store_dir"] == config.KAIZEN_STORE_DIR for c in calls)


def test_parse_args() -> None:
    assert parse_args([]).dry_run is False
    assert parse_args(["--dry-run"]).dry_run is True
    assert parse_args([]).write_kaizen_store is False
    assert parse_args(["--write-kaizen-store"]).write_kaizen_store is True
    assert parse_args([]).kind == "phase_in"
    assert parse_args(["--kind", "robustness_baseline"]).kind == "robustness_baseline"
    with pytest.raises(SystemExit):
        parse_args(["--kind", "retune"])


def test_github_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    output = tmp_path / "github_output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    write_github_outputs({"applied": True, "round": 3, "attempt": "run42"}, tmp_path)
    lines = output.read_text(encoding="utf-8").splitlines()
    assert lines == [
        "promoted=true",
        "round=3",
        "kind=phase_in",
        "name=round-3",
        "title=round 3",
        "attempt=run42",
        f"summary={(tmp_path / 'round_3_run42.md').as_posix()}",
        f"report={(tmp_path / 'round_3_run42.json').as_posix()}",
    ]
    output.unlink()
    baseline = {"applied": False, "round": 0, "attempt": "run7", "kind": "robustness_baseline"}
    write_github_outputs(baseline, tmp_path)
    assert output.read_text(encoding="utf-8").splitlines() == [
        "promoted=false",
        "round=0",
        "kind=robustness_baseline",
        "name=baseline",
        "title=robustness baseline",
        "attempt=run7",
        f"summary={(tmp_path / 'baseline_run7.md').as_posix()}",
        f"report={(tmp_path / 'baseline_run7.json').as_posix()}",
    ]
    output.unlink()
    write_github_outputs(None, tmp_path)
    assert output.read_text(encoding="utf-8").splitlines() == [
        "promoted=false",
        "round=",
        "kind=",
        "name=",
        "title=",
        "attempt=",
        "summary=",
        "report=",
    ]


def test_attempt_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GITHUB_RUN_ID", "45668715690")
    assert retrain.attempt_id() == "run45668715690"
    monkeypatch.delenv("GITHUB_RUN_ID")
    assert re.fullmatch(r"local-\d{8}T\d{6}Z", retrain.attempt_id())


def test_summary_markdown_lists_every_criterion(
    tmp_path: Path, processed: Path, production: Path, store: dict, eval_hash: str
) -> None:
    report = round_in(tmp_path, processed, production, store, eval_hash, dry_run=True)
    summary = summary_markdown(report)
    for reason in report["decision"]["reasons"]:
        assert f"| {reason['name']} |" in summary
    assert "| matsnu |" in summary
    # threshold-free metrics: reported in a separate table, never as a criterion row
    assert "Threshold-free metrics (reported, not gated):" in summary
    assert "| new families vs benign |" in summary
    assert "earlier families vs benign" not in summary  # round 1 has none


def test_threshold_free_metrics_are_logged_to_mlflow_but_old_decisions_still_render() -> None:
    scores = {
        "seen_f1": 0.9,
        "new_family_recall": 0.5,
        "prior_family_recall": None,
        "false_positive_rate": 0.1,
        "overall": {"f1": 0.9},
        "per_family_recall": {"matsnu": 0.5},
        "threshold_free": {
            "overall": {"roc_auc": 0.95, "pr_auc": 0.96},
            "new_families": {"roc_auc": 0.7, "pr_auc": 0.2},
            "prior_families": None,
        },
    }
    decision = {"promote": False, "metrics": {"champion": scores, "challenger": scores}}
    metrics = retrain.flat_metrics(decision)
    assert metrics["challenger_new_families_roc_auc"] == 0.7
    assert metrics["champion_overall_pr_auc"] == 0.96
    assert not any("prior_families" in k for k in metrics)

    # a decision written before S14 (no threshold_free) gives no table instead of failing
    old = {k: v for k, v in scores.items() if k != "threshold_free"}
    assert retrain.threshold_free_lines({"metrics": {"champion": old, "challenger": old}}) == []


# ---------------------------------------------------------------------------
# Threshold mode (F1)
# ---------------------------------------------------------------------------


def test_config_declares_the_threshold_mode_and_target() -> None:
    # F6 (pre-registered): retraining uses the hyphen-safe v2 features and a threshold chosen
    # on validation for TARGET_FPR
    assert config.RETRAIN_FEATURE_VERSION == "v2"
    assert config.RETRAIN_THRESHOLD_MODE == "target_fpr"
    assert config.TARGET_FPR == 0.10
    assert set(config.RETRAIN_THRESHOLD_MODES) == {"fixed", "target_fpr"}


def test_fixed_mode_never_chooses_the_threshold_from_validation(
    m2_scoring: None,
    tmp_path: Path,
    processed: Path,
    production: Path,
    store: dict,
    eval_hash: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Since F5 every mode reads validation for the drift reference; fixed mode still never uses it
    # to choose the threshold.
    def refuse(*args, **kwargs):
        raise AssertionError("fixed mode must not choose the threshold from validation")

    monkeypatch.setattr(retrain, "choose_threshold", refuse)
    report = round_in(tmp_path, processed, production, store, eval_hash, dry_run=True)
    assert report["threshold_selection"] == {
        "mode": "fixed",
        "threshold": 0.5,
        "target_fpr": None,
        "validation_fpr": None,
        "validation_benign_rows": None,
    }
    assert report["decision"]["models"]["challenger"]["threshold"] == 0.5
    assert "- Challenger threshold: 0.5 (fixed)" in summary_markdown(report)
    run = mlflow.MlflowClient(store["tracking_uri"]).get_run(report["mlflow_run_id"])
    assert run.data.params["threshold_mode"] == "fixed"
    assert "target_fpr" not in run.data.params and "validation_fpr" not in run.data.metrics


def test_target_fpr_mode_chooses_the_threshold_on_validation_benign_rows_only(
    tmp_path: Path,
    processed: Path,
    production: Path,
    store: dict,
    eval_hash: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    monkeypatch.setattr(config, "RETRAIN_THRESHOLD_MODE", "target_fpr")
    seen_inputs: list[int] = []

    def spy(p_benign, target_fpr):
        seen_inputs.append(len(p_benign))
        return choose_threshold(p_benign, target_fpr)

    monkeypatch.setattr(retrain, "choose_threshold", spy)
    force_verdict(monkeypatch, promote=True)
    report = round_in(tmp_path, processed, production, store, eval_hash)

    validation = pd.read_parquet(processed / config.VALIDATION_PATH.name)
    benign = validation[validation["label"] == "benign"]
    eval_frozen = pd.read_parquet(processed / config.EVAL_FROZEN_PATH.name)
    # chosen once, on the validation split's benign rows: never on the frozen eval set
    assert seen_inputs == [len(benign)]
    assert len(benign) != (eval_frozen["label"] == "benign").sum()

    model, latest = load_model(production / "latest.json")
    expected, achieved = choose_threshold(
        dga_probability(model, benign, latest["feature_version"]), config.TARGET_FPR
    )
    selection = report["threshold_selection"]
    assert selection == {
        "mode": "target_fpr",
        "threshold": expected,
        "target_fpr": 0.10,
        "validation_fpr": achieved,
        "validation_benign_rows": len(benign),
    }
    assert achieved <= config.TARGET_FPR
    # the gate, latest.json and the summary use the chosen threshold
    assert report["decision"]["models"]["challenger"]["threshold"] == expected
    assert latest["threshold"] == expected
    assert latest["threshold_mode"] == "target_fpr"
    assert (latest["target_fpr"], latest["validation_fpr"]) == (0.10, achieved)
    curves = report["decision"]["metrics"]["challenger"]["curves"]
    assert curves["overall"]["operating_point"]["threshold"] == expected
    assert f"for a target false-positive rate of 0.1 (achieved {achieved:.4f})" in (
        summary_markdown(report)
    )
    run = mlflow.MlflowClient(store["tracking_uri"]).get_run(report["mlflow_run_id"])
    assert run.data.params["threshold_mode"] == "target_fpr"
    assert run.data.params["target_fpr"] == "0.1"
    assert run.data.metrics["validation_fpr"] == achieved


def test_the_champion_threshold_is_never_retuned(
    tmp_path: Path,
    processed: Path,
    production: Path,
    store: dict,
    eval_hash: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The champion keeps the threshold in its own latest.json (here 0.37), in either mode.
    pointer = production / "latest.json"
    latest = json.loads(pointer.read_text(encoding="utf-8"))
    pointer.write_text(json.dumps({**latest, "threshold": 0.37}), encoding="utf-8")
    monkeypatch.setattr(config, "RETRAIN_THRESHOLD_MODE", "target_fpr")
    report = round_in(tmp_path, processed, production, store, eval_hash, dry_run=True)
    assert report["decision"]["models"]["champion"]["threshold"] == 0.37
    champion_curves = report["decision"]["metrics"]["champion"]["curves"]
    assert champion_curves["overall"]["operating_point"]["threshold"] == 0.37
    assert report["threshold_selection"]["threshold"] != 0.37


def test_unknown_threshold_mode_raises(
    tmp_path: Path,
    processed: Path,
    production: Path,
    store: dict,
    eval_hash: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(config, "RETRAIN_THRESHOLD_MODE", "tuned_on_eval")
    with pytest.raises(ValueError, match="unknown RETRAIN_THRESHOLD_MODE"):
        round_in(tmp_path, processed, production, store, eval_hash, dry_run=True)


def test_threshold_line_is_absent_for_reports_written_before_f1() -> None:
    assert retrain.threshold_lines({}) == []


# ---------------------------------------------------------------------------
# Round kinds (F3)
# ---------------------------------------------------------------------------


def test_robustness_baseline_adds_no_families_and_keeps_the_round_number(
    tmp_path: Path,
    processed: Path,
    production: Path,
    store: dict,
    eval_hash: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    force_verdict(monkeypatch, promote=True)
    # This small champion happens to be robust; treat it as fragile (the refusal itself is tested
    # below and in tests/test_gate.py) so the round's plumbing can be checked.
    fragile = {"detected": 10, "sampled": 10, "by_k": {k: {"still_detected": 0.0} for k in "123"}}
    monkeypatch.setattr(retrain, "robustness_on", lambda *args, **kwargs: fragile)
    monkeypatch.setattr(gate_module, "refuse_baseline_if_robust", lambda scores: None)
    before = json.loads((production / "latest.json").read_text(encoding="utf-8"))
    report = round_in(tmp_path, processed, production, store, eval_hash, kind="robustness_baseline")
    assert report["kind"] == "robustness_baseline"
    assert report["new_families"] == [] and report["phase_in_rows"] == 0
    assert report["round"] == before.get("round", 0) == 0
    assert report["decision"]["kind"] == "robustness_baseline"
    assert "robustness_baseline" in [r["name"] for r in report["decision"]["reasons"]]
    latest = json.loads((production / "latest.json").read_text(encoding="utf-8"))
    assert (latest["round"], latest["round_kind"], latest["phased_in_families"]) == (
        0,
        "robustness_baseline",
        [],
    )
    reports = tmp_path / "reports" / "retrain"
    assert sorted(p.name for p in reports.iterdir()) == ["baseline_test.json", "baseline_test.md"]
    summary = (reports / "baseline_test.md").read_text(encoding="utf-8")
    assert summary.startswith("## Robustness baseline: **PROMOTE**")
    assert "- New families: none" in summary
    run = mlflow.MlflowClient(store["tracking_uri"]).get_run(report["mlflow_run_id"])
    assert run.info.run_name == "baseline"
    assert run.data.tags["kind"] == run.data.params["kind"] == "robustness_baseline"
    # the next phase-in round is still round 1 (matsnu)
    assert next_batch(latest["phased_in_families"]) == ["matsnu"]


def test_a_phase_in_promotion_records_its_kind(
    tmp_path: Path,
    processed: Path,
    production: Path,
    store: dict,
    eval_hash: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    force_verdict(monkeypatch, promote=True)
    report = round_in(tmp_path, processed, production, store, eval_hash)
    latest = json.loads((production / "latest.json").read_text(encoding="utf-8"))
    assert (report["kind"], latest["round_kind"], latest["round"]) == ("phase_in", "phase_in", 1)
    assert summary_markdown(report).startswith("## Round 1:")


def test_a_robust_champion_refuses_the_baseline_before_training(
    tmp_path: Path,
    processed: Path,
    production: Path,
    store: dict,
    eval_hash: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_training(*args, **kwargs):
        raise AssertionError("a refused baseline round must not train")

    robust = {"detected": 10, "sampled": 10, "by_k": {k: {"still_detected": 1.0} for k in "123"}}
    monkeypatch.setattr(retrain, "robustness_on", lambda *args, **kwargs: robust)
    monkeypatch.setattr(retrain, "fit_challenger", no_training)
    with pytest.raises(BaselineRefusedError, match="champion already passes criterion 7"):
        round_in(tmp_path, processed, production, store, eval_hash, kind="robustness_baseline")
    assert not (tmp_path / "reports").exists()


def test_main_writes_a_refusal_to_the_job_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))

    def refused(**kwargs):
        assert kwargs["kind"] == "robustness_baseline"
        raise BaselineRefusedError("robustness_baseline refused: the champion already passes")

    monkeypatch.setattr(retrain, "run_round", refused)
    with pytest.raises(SystemExit, match="robustness_baseline refused"):
        retrain.main(["--dry-run", "--kind", "robustness_baseline"])
    text = summary.read_text(encoding="utf-8")
    assert text.startswith("## Robustness baseline refused")
    assert "the champion already passes" in text


def test_criterion_7_values_are_logged_to_mlflow() -> None:
    robustness = {"by_k": {"1": {"still_detected": 0.97}, "2": {"still_detected": None}}}
    scores = {
        "seen_f1": 0.9,
        "new_family_recall": 0.5,
        "prior_family_recall": None,
        "false_positive_rate": 0.1,
        "overall": {"f1": 0.9},
        "hyphen_robustness": robustness,
    }
    decision = {"promote": False, "metrics": {"champion": scores, "challenger": scores}}
    metrics = retrain.flat_metrics(decision)
    assert metrics["challenger_still_detected_k1"] == 0.97
    assert "challenger_still_detected_k2" not in metrics


# ---------------------------------------------------------------------------
# Bootstrap intervals (F4)
# ---------------------------------------------------------------------------


def test_round_report_shows_and_logs_the_bootstrap_intervals(
    tmp_path: Path, processed: Path, production: Path, store: dict, eval_hash: str
) -> None:
    report = round_in(tmp_path, processed, production, store, eval_hash, dry_run=True)
    summary = summary_markdown(report)
    assert "95% bootstrap intervals (1000 paired resamples" in summary
    assert "| Metric | Champion | Challenger | Difference | Within noise? |" in summary
    assert "| seen F1 |" in summary and "| new-family recall |" in summary
    run = mlflow.MlflowClient(store["tracking_uri"]).get_run(report["mlflow_run_id"])
    difference = report["decision"]["bootstrap"]["metrics"]["seen_f1"]["difference"]
    assert run.data.metrics["bootstrap_seen_f1_diff_low"] == difference["low"]
    assert run.data.metrics["gate_time_s"] > 0


def test_decisions_written_before_f4_still_render() -> None:
    assert retrain.bootstrap_lines({"metrics": {}}) == []


# ---------------------------------------------------------------------------
# Drift reference (F5)
# ---------------------------------------------------------------------------


def test_every_challenger_gets_a_drift_reference_from_validation_benign_rows(
    tmp_path: Path,
    processed: Path,
    production: Path,
    store: dict,
    eval_hash: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GITHUB_ACTIONS", raising=False)
    force_verdict(monkeypatch, promote=True)
    report = round_in(tmp_path, processed, production, store, eval_hash)
    reference = report["challenger_drift_reference"]
    validation = pd.read_parquet(processed / config.VALIDATION_PATH.name)
    benign = validation[validation["label"] == "benign"]
    model, latest = load_model(production / "latest.json")
    p = dga_probability(model, benign, latest["feature_version"])
    assert reference["rows"] == len(benign)
    assert reference["source"] == "validation split, benign rows"
    assert len(reference["histogram"]) == config.DRIFT_BINS
    assert sum(reference["histogram"]) == pytest.approx(1.0, abs=1e-3)
    assert reference["flag_rate"] == round(float((p >= latest["threshold"]).mean()), 4)
    assert (reference["feature_version"], reference["threshold"]) == (
        config.RETRAIN_FEATURE_VERSION,
        latest["threshold"],
    )
    assert latest["drift_reference"] == reference  # stored with the promoted model


def test_a_rejected_challenger_still_records_its_reference(
    tmp_path: Path,
    processed: Path,
    production: Path,
    store: dict,
    eval_hash: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    force_verdict(monkeypatch, promote=False)
    before = (production / "latest.json").read_text(encoding="utf-8")
    report = round_in(tmp_path, processed, production, store, eval_hash)
    assert report["challenger_drift_reference"]["rows"] > 0
    assert (production / "latest.json").read_text(encoding="utf-8") == before
