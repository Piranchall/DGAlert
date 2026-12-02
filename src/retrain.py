"""One round of the retraining loop (KaizenML): phase in the next batch of held-out families.

1. Read the production pointer (models/production/latest.json): its round (0 for the M1 model)
   and phased_in_families.
2. Take the next batch from config.PHASE_IN_BATCHES; stop if every batch is phased in.
3. Train HistGradientBoostingClassifier with the fixed config.HGB_PARAMS on train_fit plus the
   phase-in pool rows of every phased-in family (earlier ones and this batch). Set the challenger's
   threshold (config.RETRAIN_THRESHOLD_MODE): "fixed" keeps config.RETRAIN_THRESHOLD; "target_fpr"
   chooses it on the validation split's benign rows for config.TARGET_FPR (src.thresholds), before
   the gate runs and never on the frozen eval set. The champion keeps its own recorded threshold.
4. Run the promotion gate (src.gate) against the production model on the frozen eval set.
5. Log the run to MLflow (experiment config.MLFLOW_KAIZEN_EXPERIMENT_NAME) in a relocated copy of
   the committed store mlflow_kaizen/ (src.kaizen_store). A real round writes the copy back, so its
   run is appended, but only in GitHub Actions or with --write-kaizen-store; a dry run never does.
6. Always write reports/retrain/round_<n>_<attempt>.json and .md (the gate report; <attempt> is
   run<Actions run id> or local-<UTC time>, and an existing file is never overwritten). On
   promotion (unless --dry-run): save the new model in models/production/, delete the old model
   file, write latest.json and reports/production_model.json.

A rejected batch is retried unchanged by the next round: data and training are deterministic, so
only new features or parameters can change the outcome.

Round kinds (--kind, F3; src.gate has the criteria):
- phase_in (default): as above.
- robustness_baseline: no new families and the batch does not advance (trained on train_fit plus
  the families already phased in). Refused before training, with the reason in the Actions job
  summary, when the champion already passes the hyphen-robustness criterion.

Naming: phase-in rounds keep their batch number ("round 1" is always matsnu; each try is an
attempt: round_1_rejected.json is round 1's first attempt, 26 Nov). The baseline round has no
number: baseline_<attempt>.json / .md, MLflow run "baseline", branch retrain/baseline-<attempt>.
latest.json's round counts the phase-in batches done, so a baseline promotion leaves it unchanged;
round_kind records which kind produced the model.

Needs data/processed/ (python -m src.prepare_data, then python -m src.prepare_retrain).
Run with: python -m src.retrain [--dry-run] [--kind phase_in|robustness_baseline]
"""

import argparse
import json
import os
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import mlflow
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier

from src import config
from src.drift import drift_reference
from src.features import WORDLIST_SHA256, feature_set, model_input
from src.gate import (
    BaselineRefusedError,
    check_kind,
    decide,
    refuse_baseline_if_robust,
    robustness_on,
    write_decision,
)
from src.kaizen_store import prepare_copy, write_back
from src.m1_snapshot import ARTIFACT_DIR_NAME
from src.metrics import dga_probability
from src.model_loader import ModelInfo, file_sha256, load_model, model_info, resolve_model_path
from src.report import build_production_report
from src.thresholds import choose_threshold
from src.train import new_version, portable_path, setup_mlflow

GATE_DECISION_FILE = "gate_decision.json"  # MLflow artifact name


# ---------------------------------------------------------------------------
# Round planning
# ---------------------------------------------------------------------------


def read_pointer(pointer: Path) -> dict[str, Any]:
    return json.loads(pointer.read_text(encoding="utf-8"))


def next_batch(phased_in: list[str]) -> list[str] | None:
    """The first batch of PHASE_IN_BATCHES not yet phased in, or None when all are."""
    for batch in config.PHASE_IN_BATCHES:
        done = [family for family in batch if family in phased_in]
        if len(done) == len(batch):
            continue
        if done:
            raise ValueError(f"batch {batch} is only partly phased in ({done}); fix latest.json")
        return batch
    return None


def load_parts(processed_dir: Path) -> dict[str, pd.DataFrame]:
    """train_fit, phase_in_pool and eval_frozen from src.prepare_retrain."""
    parts = {}
    for name, path in (
        ("train_fit", config.TRAIN_FIT_PATH),
        ("phase_in_pool", config.PHASE_IN_POOL_PATH),
        ("eval_frozen", config.EVAL_FROZEN_PATH),
    ):
        file = processed_dir / path.name
        if not file.exists():
            raise FileNotFoundError(f"{file} is missing: run python -m src.prepare_retrain first")
        parts[name] = pd.read_parquet(file)
    return parts


def training_rows(train_fit: pd.DataFrame, pool: pd.DataFrame, families: list[str]) -> pd.DataFrame:
    """train_fit plus the phase-in pool rows of the given families."""
    return pd.concat([train_fit, pool[pool["family"].isin(families)]], ignore_index=True)


def challenger_info(threshold: float | None = None) -> ModelInfo:
    """How the retrained challenger is scored and served (config.RETRAIN_*).

    threshold: the one chosen in "target_fpr" mode; None means config.RETRAIN_THRESHOLD.
    """
    version = config.RETRAIN_FEATURE_VERSION
    value = config.RETRAIN_THRESHOLD if threshold is None else threshold
    return ModelInfo(version, float(value), feature_set(version).names)


def load_validation(processed_dir: Path) -> pd.DataFrame:
    """The validation split from src.prepare_retrain.

    Used for the threshold in "target_fpr" mode and for the drift reference in every mode.
    """
    file = processed_dir / config.VALIDATION_PATH.name
    if not file.exists():
        raise FileNotFoundError(f"{file} is missing: run python -m src.prepare_retrain first")
    return pd.read_parquet(file)


def challenger_scoring(model: Any, processed_dir: Path) -> tuple[ModelInfo, dict[str, Any]]:
    """The challenger's feature version and threshold, and how the threshold was set.

    "fixed": config.RETRAIN_THRESHOLD, never chosen from the validation split. "target_fpr": the
    threshold from src.thresholds.choose_threshold on the P(dga) of the validation split's benign
    rows, at config.TARGET_FPR. Only the challenger is tuned; the champion is always scored with
    the threshold recorded in its own latest.json.
    """
    mode = config.RETRAIN_THRESHOLD_MODE
    if mode not in config.RETRAIN_THRESHOLD_MODES:
        raise ValueError(f"unknown RETRAIN_THRESHOLD_MODE {mode!r}")
    if mode == "fixed":
        info = challenger_info()
        return info, {
            "mode": mode,
            "threshold": info.threshold,
            "target_fpr": None,
            "validation_fpr": None,
            "validation_benign_rows": None,
        }
    validation = load_validation(processed_dir)
    benign = validation[validation["label"] == "benign"]
    p_benign = dga_probability(model, benign, config.RETRAIN_FEATURE_VERSION)
    threshold, achieved = choose_threshold(p_benign, config.TARGET_FPR)
    info = challenger_info(threshold)
    return info, {
        "mode": mode,
        "threshold": info.threshold,
        "target_fpr": config.TARGET_FPR,
        "validation_fpr": achieved,
        "validation_benign_rows": len(benign),
    }


def fit_challenger(
    rows: pd.DataFrame,
    params: dict,
    feature_version: str | None = None,
    class_weight: str | None = "config",
) -> HistGradientBoostingClassifier:
    """Fit HistGradientBoosting on the rows, featurized with the challenger's feature version.

    A feature set's monotonic constraints (v2: hyphen_count may only raise P(dga)) are passed to
    the model as monotonic_cst. class_weight: "balanced" or None; by default
    config.RETRAIN_CLASS_WEIGHT. None leaves the parameter unset, so the model is exactly the
    unweighted one trained before F9.
    """
    version = feature_version or config.RETRAIN_FEATURE_VERSION
    weight = config.RETRAIN_CLASS_WEIGHT if class_weight == "config" else class_weight
    constraints = feature_set(version).monotonic_cst
    extra = {} if constraints is None else {"monotonic_cst": list(constraints)}
    if weight is not None:
        extra["class_weight"] = weight
    model = HistGradientBoostingClassifier(**params, **extra)
    model.fit(model_input(rows, version), (rows["label"] == "dga").astype(int))
    return model


# ---------------------------------------------------------------------------
# Reports
# ---------------------------------------------------------------------------


def flat_metrics(decision: dict) -> dict[str, float]:
    """The gate's numbers for both models, as MLflow metrics (None values left out)."""
    metrics: dict[str, float] = {"promoted": float(decision["promote"])}
    for side in ("champion", "challenger"):
        scores = decision["metrics"][side]
        for name in ("seen_f1", "new_family_recall", "prior_family_recall", "false_positive_rate"):
            if scores[name] is not None:
                metrics[f"{side}_{name}"] = scores[name]
        for name, value in scores["overall"].items():
            metrics[f"{side}_overall_{name}"] = value
        for part, values in scores.get("threshold_free", {}).items():
            for name, value in (values or {}).items():
                if value is not None:
                    metrics[f"{side}_{part}_{name}"] = value
        robustness = scores.get("hyphen_robustness") or {"by_k": {}}
        for k, values in robustness["by_k"].items():
            if values["still_detected"] is not None:
                metrics[f"{side}_still_detected_k{k}"] = values["still_detected"]
    bootstrap = (decision.get("bootstrap") or {}).get("metrics", {})
    for name, intervals in bootstrap.items():
        difference = intervals["difference"]
        if difference is not None:
            metrics[f"bootstrap_{name}_diff_low"] = difference["low"]
            metrics[f"bootstrap_{name}_diff_high"] = difference["high"]
    return metrics


BOOTSTRAP_ROWS = [
    ("seen_f1", "seen F1"),
    ("false_positive_rate", "false-positive rate"),
    ("new_family_recall", "new-family recall"),
]


def bootstrap_lines(decision: dict) -> list[str]:
    """The bootstrap interval table (reported, not gated); empty for decisions before F4."""
    bootstrap = decision.get("bootstrap")
    if not bootstrap:
        return []

    def fmt(interval: dict) -> str:
        return f"{interval['point']:.4f} [{interval['low']:.4f}, {interval['high']:.4f}]"

    lines = [
        "",
        f"{bootstrap['confidence']:.0%} bootstrap intervals ({bootstrap['resamples']} paired "
        "resamples of the frozen eval set, stratified by label; reported, not gated):",
        "",
        "| Metric | Champion | Challenger | Difference | Within noise? |",
        "|---|---|---|---|---|",
    ]
    for name, label in BOOTSTRAP_ROWS:
        m = bootstrap["metrics"][name]
        if m["difference"] is None:
            continue
        noise = "yes" if m["difference"]["within_noise"] else "no"
        lines.append(
            f"| {label} | {fmt(m['champion'])} | {fmt(m['challenger'])} | "
            f"{fmt(m['difference'])} | {noise} |"
        )
    return lines


THRESHOLD_FREE_ROWS = [
    ("overall", "all frozen rows"),
    ("new_families", "new families vs benign"),
    ("prior_families", "earlier families vs benign"),
]


def threshold_free_lines(decision: dict) -> list[str]:
    """The gate report's ROC-AUC / PR-AUC table (reported, not gated); empty for old decisions."""
    champion = decision["metrics"]["champion"].get("threshold_free")
    challenger = decision["metrics"]["challenger"].get("threshold_free")
    if not champion or not challenger:
        return []
    lines = [
        "",
        "Threshold-free metrics (reported, not gated):",
        "",
        "| Rows | Champion ROC-AUC | Challenger ROC-AUC | Champion PR-AUC | Challenger PR-AUC |",
        "|---|---|---|---|---|",
    ]
    for part, label in THRESHOLD_FREE_ROWS:
        if champion.get(part) is None or challenger.get(part) is None:
            continue
        c, h = champion[part], challenger[part]
        if None in (*c.values(), *h.values()):
            continue
        lines.append(
            f"| {label} | {c['roc_auc']:.4f} | {h['roc_auc']:.4f} | "
            f"{c['pr_auc']:.4f} | {h['pr_auc']:.4f} |"
        )
    return lines


def scoring_lines(decision: dict) -> list[str]:
    """Each model's feature version and threshold (absent in decisions written before C2)."""
    models = decision.get("models")
    if not models:
        return []
    champion, challenger = models["champion"], models["challenger"]
    return [
        f"- Scoring: champion features `{champion['feature_version']}`, threshold "
        f"{champion['threshold']}; challenger features `{challenger['feature_version']}`, "
        f"threshold {challenger['threshold']}"
    ]


def threshold_lines(report: dict) -> list[str]:
    """How the challenger's threshold was set (absent in reports written before F1)."""
    selection = report.get("threshold_selection")
    if not selection:
        return []
    if selection["mode"] == "fixed":
        return [f"- Challenger threshold: {selection['threshold']} (fixed)"]
    return [
        f"- Challenger threshold: {selection['threshold']}, chosen on "
        f"{selection['validation_benign_rows']} validation benign rows for a target "
        f"false-positive rate of {selection['target_fpr']} (achieved "
        f"{selection['validation_fpr']:.4f}); the champion keeps its own threshold"
    ]


def summary_markdown(report: dict) -> str:
    """The gate report as Markdown (the PR body, and the job summary in the workflow)."""
    decision = report["decision"]
    verdict = "**PROMOTE**" if decision["promote"] else "**REJECT**"
    kind = report.get("kind", "phase_in")
    lines = [
        f"## {round_title(kind, report['round']).capitalize()}: {verdict}",
        "",
        f"- Kind: `{kind}`",
        f"- Attempt: `{report.get('attempt', '')}`"
        + (" (dry run)" if report.get("dry_run") else ""),
        f"- New families: {', '.join(report['new_families']) or 'none'}",
        f"- Earlier families: {', '.join(report['prior_families']) or 'none'}",
        f"- Training rows: {report['training_rows']} (train_fit {report['train_fit_rows']} + "
        f"phase-in pool {report['phase_in_rows']})",
        f"- Champion: `{report['champion']['version']}` ({report['champion']['model_type']}); "
        f"challenger: {config.RETRAIN_MODEL_TYPE} with fixed parameters",
        *scoring_lines(decision),
        *threshold_lines(report),
        f"- Frozen eval set: {decision['eval_frozen']['rows']} rows, "
        f"sha256 `{decision['eval_frozen']['sha256'][:12]}`",
        f"- MLflow run: `{report['mlflow_run_id']}` "
        f"(experiment `{config.MLFLOW_KAIZEN_EXPERIMENT_NAME}`)",
        "",
        "| Criterion | Champion | Challenger | Change | Threshold | Result |",
        "|---|---|---|---|---|---|",
    ]
    for r in decision["reasons"]:
        delta = "" if r["delta"] is None else f"{r['delta']:+.4f}"
        champion = "" if r["champion"] is None else r["champion"]
        challenger = "" if r["challenger"] is None else r["challenger"]
        threshold = "" if r["threshold"] is None else r["threshold"]
        result = "pass" if r["passed"] else "**FAIL**"
        lines.append(
            f"| {r['name']} | {champion} | {challenger} | {delta} | {threshold} | {result} |"
        )
    lines += ["", "Reasons:", ""]
    lines += [f"- {'pass' if r['passed'] else 'FAIL'}: {r['message']}" for r in decision["reasons"]]
    families = sorted(set(report["new_families"]) | set(report["prior_families"]))
    champion = decision["metrics"]["champion"]["per_family_recall"]
    challenger = decision["metrics"]["challenger"]["per_family_recall"]
    lines += ["", "| Phased-in family | Champion recall | Challenger recall |", "|---|---|---|"]
    lines += [f"| {f} | {champion[f]:.4f} | {challenger[f]:.4f} |" for f in families]
    lines += threshold_free_lines(decision)
    lines += bootstrap_lines(decision)
    if "curves" in decision["metrics"]["challenger"]:
        lines += [
            "",
            "ROC and PR curve points with each model's operating point (reported, not gated) are "
            "in the JSON report under `decision.metrics.<model>.curves`.",
        ]
    if report.get("applied"):
        lines += [
            "",
            f"Promoted model: `{report['model']['version']}` "
            f"(sha256 `{report['model']['sha256'][:12]}`).",
        ]
    elif decision["promote"]:
        lines += ["", "Dry run: the gate would promote, but models/production/ was not changed."]
    return "\n".join(lines) + "\n"


KAIZEN_STORE_LABEL = "kaizen_store"  # how production_model.json names the committed store


def store_label() -> str:
    """How reports/production_model.json names a store other than the committed Kaizen store."""
    return "github_actions_artifact" if os.environ.get("GITHUB_ACTIONS") == "true" else "local"


def attempt_id() -> str:
    """Names one attempt at a round: run<id> in GitHub Actions, local-<UTC time> otherwise.

    A rejected batch is retried under the same round number, so the attempt keeps report files and
    branch names apart.
    """
    run_id = os.environ.get("GITHUB_RUN_ID")
    if run_id:
        return f"run{run_id}"
    return "local-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def round_name(kind: str, round_number: int) -> str:
    """File and run name of a round: round_<n> for phase_in, baseline for the baseline round."""
    return "baseline" if kind == "robustness_baseline" else f"round_{round_number}"


def round_title(kind: str, round_number: int) -> str:
    """How PR titles and summaries name a round: "round <n>" or "robustness baseline"."""
    return "robustness baseline" if kind == "robustness_baseline" else f"round {round_number}"


def report_paths(
    reports_dir: Path, round_number: int, attempt: str, kind: str = "phase_in"
) -> tuple[Path, Path]:
    """The round report's JSON and Markdown files for one attempt."""
    stem = f"{round_name(kind, round_number)}_{attempt}"
    return reports_dir / f"{stem}.json", reports_dir / f"{stem}.md"


# ---------------------------------------------------------------------------
# Promotion
# ---------------------------------------------------------------------------


def promote(
    model: HistGradientBoostingClassifier,
    production_dir: Path,
    old_pointer: dict,
    round_number: int,
    phased_in: list[str],
    decision: dict,
    run_id: str,
    info: ModelInfo | None = None,
    selection: dict | None = None,
    kind: str = "phase_in",
    drift_reference: dict | None = None,
) -> dict:
    """Save the model next to latest.json, delete the old model file, write latest.json.

    drift_reference: the challenger's /stats drift reference (src.drift; F5), from the validation
    split's benign rows, which retrained models never train on.

    info / selection: the challenger's scoring and how its threshold was set (challenger_scoring);
    by default the "fixed" mode's.
    """
    version = new_version(production_dir)
    model_path = production_dir / f"model_{version}.joblib"
    joblib.dump(model, model_path, compress=3)
    old_model = resolve_model_path(old_pointer["path"])
    if old_model.resolve().parent == production_dir.resolve() and old_model != model_path:
        old_model.unlink(missing_ok=True)  # rollback: revert the promotion PR (RUNBOOK.md)

    challenger = decision["metrics"]["challenger"]
    info = info or challenger_info()
    selection = selection or {"mode": "fixed", "target_fpr": None, "validation_fpr": None}
    latest = {
        "path": portable_path(model_path),
        "version": version,
        "model_type": config.RETRAIN_MODEL_TYPE,
        "sha256": file_sha256(model_path),
        "mlflow_run_id": run_id,
        "sklearn_version": sklearn.__version__,
        "python_version": ".".join(platform.python_version_tuple()[:2]),
        "feature_version": info.feature_version,
        "threshold": info.threshold,
        "threshold_mode": selection["mode"],
        "target_fpr": selection["target_fpr"],
        "validation_fpr": selection["validation_fpr"],
        "wordlist_sha256": WORDLIST_SHA256,
        "feature_names": list(info.feature_names),
        "round": round_number,
        "round_kind": kind,
        "drift_reference": drift_reference,
        "phased_in_families": phased_in,
        "eval_frozen_sha256": decision["eval_frozen"]["sha256"],
        "gate_metrics": {
            "seen_f1": challenger["seen_f1"],
            "false_positive_rate": challenger["false_positive_rate"],
            "overall_f1": challenger["overall"]["f1"],
        },
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (production_dir / "latest.json").write_text(json.dumps(latest, indent=2) + "\n", "utf-8")
    return latest


# ---------------------------------------------------------------------------
# One round
# ---------------------------------------------------------------------------


def run_round(
    processed_dir: Path = config.PROCESSED_DIR,
    production_dir: Path = config.PRODUCTION_DIR,
    reports_dir: Path = config.RETRAIN_REPORTS_DIR,
    production_report_path: Path = config.PRODUCTION_REPORT_PATH,
    tracking_uri: str | None = None,
    artifact_dir: Path | None = None,
    dry_run: bool = False,
    hgb_params: dict | None = None,
    expected_sha256: str | None = None,
    kaizen_store_dir: Path | None = None,
    kaizen_work_dir: Path = config.KAIZEN_WORK_DIR,
    write_kaizen_store: bool = False,
    attempt: str | None = None,
    kind: str = "phase_in",
) -> dict | None:
    """Run one round. Returns the round report, or None when every batch is phased in.

    With kaizen_store_dir (src.retrain's command line passes config.KAIZEN_STORE_DIR), the run is
    logged into a fresh relocated copy of that committed store (kaizen_work_dir). The copy is
    written back only when write_kaizen_store is set and this is not a dry run, so the round's run
    is appended to the store. Otherwise tracking_uri (default: the local store) is used.
    The round report is written as round_<n>_<attempt>.json / .md (baseline_<attempt> for the
    robustness baseline) and never overwrites an earlier one, so a batch retried under the same
    round number keeps every earlier record.
    kind: "phase_in" or "robustness_baseline" (no new families, the batch does not advance; raises
    BaselineRefusedError before training when the champion already passes criterion 7).
    """
    check_kind(kind)
    attempt = attempt or attempt_id()
    pointer_path = production_dir / "latest.json"
    pointer = read_pointer(pointer_path)
    previous_round = int(pointer.get("round", 0))
    prior = list(pointer.get("phased_in_families", []))
    if kind == "robustness_baseline":
        batch: list[str] = []
        round_number = previous_round  # phase-in batches done: a baseline does not advance it
        print(f"Robustness baseline round (phased-in families: {prior or 'none'})")
    else:
        batch = next_batch(prior)
        if batch is None:
            print(f"Every batch is phased in ({prior}): nothing to retrain.")
            return None
        round_number = previous_round + 1
        print(f"Round {round_number}: phasing in {batch} (earlier: {prior or 'none'})")

    parts = load_parts(processed_dir)
    families = prior + batch
    rows = training_rows(parts["train_fit"], parts["phase_in_pool"], families)
    params = dict(config.HGB_PARAMS if hgb_params is None else hgb_params)
    champion, champion_meta = load_model(pointer_path)
    if kind == "robustness_baseline":
        # Refused before any training or MLflow run: the larger seen-F1 tolerance may only buy
        # robustness, once.
        champion_robustness = robustness_on(
            champion, model_info(champion_meta), parts["eval_frozen"]
        )
        refuse_baseline_if_robust({"hyphen_robustness": champion_robustness})

    json_path, md_path = report_paths(reports_dir, round_number, attempt, kind)
    for path in (json_path, md_path):
        if path.exists():
            raise FileExistsError(f"{path} exists: an earlier record is never overwritten")

    if kaizen_store_dir is not None:
        tracking_uri = prepare_copy(kaizen_work_dir, kaizen_store_dir)
        artifact_dir = Path(kaizen_work_dir) / ARTIFACT_DIR_NAME
        label = KAIZEN_STORE_LABEL
    else:
        tracking_uri = tracking_uri or config.mlflow_tracking_uri()
        artifact_dir = artifact_dir or config.mlflow_artifact_dir()
        label = store_label()
    print(f"MLflow store: {tracking_uri}")
    setup_mlflow(tracking_uri, artifact_dir, config.MLFLOW_KAIZEN_EXPERIMENT_NAME)

    with mlflow.start_run(run_name=round_name(kind, round_number)) as run:
        start = time.perf_counter()
        challenger = fit_challenger(rows, params)
        train_time = time.perf_counter() - start
        # The threshold is fixed here, before the gate sees the frozen eval set.
        info, selection = challenger_scoring(challenger, processed_dir)
        # /stats drift reference (F5): validation benign rows, out-of-sample for train_fit models.
        challenger_reference = drift_reference(challenger, info, load_validation(processed_dir))
        gate_start = time.perf_counter()
        decision = decide(
            champion,
            challenger,
            parts["eval_frozen"],
            batch,
            prior,
            expected_sha256,
            champion_info=model_info(champion_meta),
            challenger_info=info,
            kind=kind,
        )
        gate_time = time.perf_counter() - gate_start  # includes the bootstrap intervals (F4)

        mlflow.set_tags(
            {"model_type": config.RETRAIN_MODEL_TYPE, "round": str(round_number), "kind": kind}
        )
        mlflow.log_params(
            {
                **params,
                "model_type": config.RETRAIN_MODEL_TYPE,
                "round": round_number,
                "kind": kind,
                "new_families": json.dumps(batch),
                "prior_families": json.dumps(prior),
                "champion_version": champion_meta["version"],
                "champion_feature_version": decision["models"]["champion"]["feature_version"],
                "champion_threshold": decision["models"]["champion"]["threshold"],
                "feature_version": decision["models"]["challenger"]["feature_version"],
                "threshold": decision["models"]["challenger"]["threshold"],
                "threshold_mode": selection["mode"],
                **(
                    {"target_fpr": selection["target_fpr"]}
                    if selection["target_fpr"] is not None
                    else {}
                ),
                "train_rows": len(rows),
                "train_fit_rows": len(parts["train_fit"]),
                "phase_in_rows": len(rows) - len(parts["train_fit"]),
                "eval_frozen_sha256": decision["eval_frozen"]["sha256"],
            }
        )
        threshold_metrics = (
            {}
            if selection["validation_fpr"] is None
            else {"validation_fpr": selection["validation_fpr"]}
        )
        mlflow.log_metrics(
            {
                **flat_metrics(decision),
                **threshold_metrics,
                "train_time_s": train_time,
                "gate_time_s": gate_time,
            }
        )
        per_family = {"eval_frozen": decision["metrics"]["challenger"]["per_family_recall"]}
        mlflow.log_dict(per_family, config.PER_FAMILY_FILE)
        mlflow.log_dict(decision, GATE_DECISION_FILE)
        run_id = run.info.run_id

    applied = decision["promote"] and not dry_run
    report = {
        "round": round_number,
        "kind": kind,
        "attempt": attempt,
        "new_families": batch,
        "prior_families": prior,
        "promote": decision["promote"],
        "applied": applied,
        "dry_run": dry_run,
        "champion": {k: champion_meta.get(k) for k in ("version", "model_type", "sha256")},
        "model_type": config.RETRAIN_MODEL_TYPE,
        "params": params,
        "training_rows": len(rows),
        "train_fit_rows": len(parts["train_fit"]),
        "phase_in_rows": len(rows) - len(parts["train_fit"]),
        "threshold_selection": selection,
        "challenger_drift_reference": challenger_reference,
        "mlflow_run_id": run_id,
        "mlflow_experiment": config.MLFLOW_KAIZEN_EXPERIMENT_NAME,
        "decision": decision,
    }
    if applied:
        latest = promote(
            challenger,
            production_dir,
            pointer,
            round_number,
            families,
            decision,
            run_id,
            info=info,
            selection=selection,
            kind=kind,
            drift_reference=challenger_reference,
        )
        report["model"] = {k: latest[k] for k in ("version", "sha256", "path")}
        production_report = build_production_report(pointer_path, [(label, tracking_uri)])
        write_decision(production_report, production_report_path)

    written_back = kaizen_store_dir is not None and write_kaizen_store and not dry_run
    report["kaizen_store_updated"] = written_back
    reports_dir.mkdir(parents=True, exist_ok=True)
    write_decision(report, json_path)
    md_path.write_text(summary_markdown(report), "utf-8")
    if written_back:
        added = write_back(kaizen_work_dir, kaizen_store_dir)
        print(f"Kaizen store: run {', '.join(added) or '(none)'} added to {kaizen_store_dir}")

    verdict = "PROMOTE" if decision["promote"] else "REJECT"
    print(f"Gate: {verdict}" + (" (dry run: models/production/ unchanged)" if dry_run else ""))
    for r in decision["reasons"]:
        print(f"  {'pass' if r['passed'] else 'FAIL'}  {r['name']}: {r['message']}")
    return report


def write_github_outputs(report: dict | None, reports_dir: Path) -> None:
    """Outputs for the retrain workflow (only when $GITHUB_OUTPUT is set)."""
    output = os.environ.get("GITHUB_OUTPUT")
    if not output:
        return
    values = {
        "promoted": "false",
        "round": "",
        "kind": "",
        "name": "",
        "title": "",
        "attempt": "",
        "summary": "",
        "report": "",
    }
    if report is not None:
        kind = report.get("kind", "phase_in")
        json_path, md_path = report_paths(reports_dir, report["round"], report["attempt"], kind)
        values = {
            "promoted": "true" if report["applied"] else "false",
            "round": str(report["round"]),
            "kind": kind,
            # branch retrain/<name>-<attempt>; PR title "retrain: <title> ..."
            "name": round_name(kind, report["round"]).replace("_", "-"),
            "title": round_title(kind, report["round"]),
            "attempt": report["attempt"],
            "summary": md_path.as_posix(),
            "report": json_path.as_posix(),
        }
    with open(output, "a", encoding="utf-8") as f:
        for key, value in values.items():
            f.write(f"{key}={value}\n")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="train, gate, log and write the round report, but never change models/production/ "
        "or the committed MLflow store",
    )
    parser.add_argument(
        "--write-kaizen-store",
        action="store_true",
        help="append this real round's run to mlflow_kaizen/ (always done in GitHub Actions; "
        "local runs leave it unchanged without this flag)",
    )
    parser.add_argument(
        "--kind",
        choices=config.ROUND_KINDS,
        default="phase_in",
        help="phase_in: add the next batch (default); robustness_baseline: no new families, "
        "allowed once, while the champion fails the hyphen-robustness criterion",
    )
    return parser.parse_args(argv)


def write_step_summary(text: str) -> None:
    """Append to the Actions job summary (only when $GITHUB_STEP_SUMMARY is set)."""
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(text)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    in_actions = os.environ.get("GITHUB_ACTIONS") == "true"
    try:
        report = run_round(
            dry_run=args.dry_run,
            kaizen_store_dir=config.KAIZEN_STORE_DIR,
            write_kaizen_store=not args.dry_run and (in_actions or args.write_kaizen_store),
            kind=args.kind,
        )
    except BaselineRefusedError as exc:
        # A refused baseline round explains itself in the job summary; no report, no PR.
        write_step_summary(f"## Robustness baseline refused\n\n{exc}\n")
        raise SystemExit(f"error: {exc}") from None
    write_github_outputs(report, config.RETRAIN_REPORTS_DIR)


if __name__ == "__main__":
    main()
