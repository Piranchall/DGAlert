"""False alarms on hyphenated benign domains, for M1 and every promoted model (F8, descriptive).

Hyphen robustness (v2: hyphens removed from the features, hyphen_count may only raise P(dga)) means
a hyphen can never make a domain look more benign. The cost falls on legitimate hyphenated domains.
This report measures it. It is descriptive, written after all rounds: **not a gate decision**.

For the M1 model and every model a real round promoted (in order), each scored with its own
feature version and threshold, on the frozen eval set's benign rows:
- false-positive rate on hyphenated benign domains (the second-level label contains "-") against
  non-hyphenated ones, with row counts and 95% bootstrap intervals (src.bootstrap: 1000 paired
  resamples, seed 42) for the model and for its difference from M1 in each subgroup;
- the training class balance of the round that produced it;
- its base value (the explainer's expected log-odds) and /explain on wedding-muscle.com.

It also reproduces F1's dry run (#67) of a **threshold-only** fix: v1 features + matsnu, the
threshold chosen on validation for TARGET_FPR, scored against M1 with the six Milestone 2 criteria
and the hyphen-robustness criterion. Also descriptive: it shows that threshold tuning alone would
have promoted an evadable model.

Model files come read-only from git history: the commit that added each file to
models/production/ (git log --diff-filter=A), extracted with git show into a scratch folder, and
each SHA-256 checked against its committed round report. Nothing in models/ is changed.

Local only: needs data/processed/ (python -m src.prepare_data, python -m src.prepare_retrain).
Run with: python -m scripts.subgroup_fpr
"""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from scripts.rounds_summary import load_reports, round_label
from src import config, subgroups
from src.explain import build_explainer
from src.features import features_for_domain
from src.gate import decide
from src.metrics import dga_probability
from src.model_loader import ModelInfo
from src.retrain import fit_challenger, training_rows
from src.subgroups import is_hyphenated
from src.thresholds import choose_threshold

OUT_DIR = config.REPORTS_DIR / "final"
STEM = "subgroup_fpr"
EXAMPLE_DOMAIN = "wedding-muscle.com"
# Retrospective only: the hyphenated-benign criterion considered on 2 Dec and dropped (F10).
CRITERION_8_MAX_RISE = 0.005
DIGITS = 4


class ModelFileError(ValueError):
    """A model file from history is missing or does not match its recorded SHA-256."""


def _r(value: float | None) -> float | None:
    return None if value is None else round(float(value), DIGITS)


# ---------------------------------------------------------------------------
# Models from git history
# ---------------------------------------------------------------------------


def git(*args: str) -> bytes:
    return subprocess.run(
        ["git", *args], cwd=config.ROOT_DIR, check=True, capture_output=True
    ).stdout


def added_commit(path: str) -> str:
    """The commit that added a file (it may have been deleted since)."""
    out = git("log", "--diff-filter=A", "--format=%H", "--", path).decode().split()
    if not out:
        raise ModelFileError(f"{path} was never added to git history")
    return out[-1]  # the first addition, if a file was added more than once


def extract_model(path: str, sha256: str, work_dir: Path) -> Path:
    """Write the file from the commit that added it into work_dir and check its SHA-256."""
    data = git("show", f"{added_commit(path)}:{path}")
    actual = hashlib.sha256(data).hexdigest()
    if actual != sha256:
        raise ModelFileError(f"{path}: SHA-256 {actual[:12]} != recorded {sha256[:12]}")
    dest = work_dir / Path(path).name
    dest.write_bytes(data)
    return dest


def models_from_reports(reports: list[tuple[Path, dict]]) -> list[dict[str, Any]]:
    """M1 (the first report's champion) and every promoted model, in round order."""
    _, first = reports[0]
    champion = first["champion"]
    models = [
        {
            "label": "M1",
            "version": champion["version"],
            "model_type": champion["model_type"],
            "path": f"models/production/model_{champion['version']}.joblib",
            "sha256": champion["sha256"],
            "feature_version": "v1",
            "threshold": config.DGA_THRESHOLD,
            "round_families": [],
        }
    ]
    for path, report in reports:
        if not report.get("applied"):
            continue
        challenger = report["decision"]["models"]["challenger"]
        models.append(
            {
                "label": round_label(path, report),
                "version": report["model"]["version"],
                "model_type": report["model_type"],
                "path": report["model"]["path"],
                "sha256": report["model"]["sha256"],
                "feature_version": challenger["feature_version"],
                "threshold": challenger["threshold"],
                "round_families": report["prior_families"] + report["new_families"],
            }
        )
    return models


# ---------------------------------------------------------------------------
# Measures
# ---------------------------------------------------------------------------


def subgroup_fpr(pred_m1: np.ndarray, pred: np.ndarray, seed: int = config.SEED) -> dict:
    """src.subgroups.subgroup_fpr with M1 as the reference (keeps this report's field names)."""
    result = subgroups.subgroup_fpr(pred_m1, pred, seed)
    result["difference_from_m1"] = result.pop("difference_from_reference")
    return result


def class_balance(rows: pd.DataFrame) -> dict[str, Any]:
    dga = int((rows["label"] == "dga").sum())
    return {"rows": len(rows), "dga": dga, "dga_share": _r(dga / len(rows))}


def explanation(model: Any, spec: dict[str, Any]) -> dict[str, Any]:
    info_threshold = spec["threshold"]
    explainer = build_explainer(model, spec["model_type"], spec["feature_version"])
    base, contributions, _ = explainer.contributions(EXAMPLE_DOMAIN)
    p = float(
        model.predict_proba(features_for_domain(EXAMPLE_DOMAIN, spec["feature_version"]))[:, 1][0]
    )
    i = explainer.feature_names.index("hyphen_count")
    return {
        "domain": EXAMPLE_DOMAIN,
        "probability": _r(p),
        "label": "dga" if p >= info_threshold else "benign",
        "base_value": _r(base),
        "hyphen_count_contribution": _r(contributions[i]),
    }


# ---------------------------------------------------------------------------
# Threshold-only counterfactual (F1's dry run, #67)
# ---------------------------------------------------------------------------


def threshold_only_counterfactual(
    parts: dict[str, pd.DataFrame], m1: Any, m1_info: ModelInfo
) -> dict[str, Any]:
    """v1 + matsnu with a threshold for TARGET_FPR on validation, scored against M1."""
    rows = training_rows(parts["train_fit"], parts["phase_in_pool"], ["matsnu"])
    model = fit_challenger(rows, config.HGB_PARAMS, "v1")
    validation = parts["validation"]
    benign = validation[validation["label"] == "benign"]
    threshold, achieved = choose_threshold(dga_probability(model, benign, "v1"), config.TARGET_FPR)
    info = ModelInfo("v1", threshold, m1_info.feature_names)
    decision = decide(
        m1, model, parts["eval_frozen"], ["matsnu"], [], champion_info=m1_info, challenger_info=info
    )
    m2 = [r for r in decision["reasons"] if r["name"] != "hyphen_robustness"]
    robust = next(r for r in decision["reasons"] if r["name"] == "hyphen_robustness")
    challenger = decision["metrics"]["challenger"]
    return {
        "description": "v1 features + matsnu, threshold chosen on validation for TARGET_FPR "
        "(F1's dry run, #67); descriptive, not a gate decision",
        "threshold": threshold,
        "validation_fpr": _r(achieved),
        "seen_f1": _r(challenger["seen_f1"]),
        "false_positive_rate": _r(challenger["false_positive_rate"]),
        "matsnu_recall": _r(challenger["new_family_recall"]),
        "six_m2_criteria": {r["name"]: r["passed"] for r in m2},
        "passes_six_m2_criteria": all(r["passed"] for r in m2),
        "hyphen_robustness": {
            "passed": robust["passed"],
            "still_detected": {
                k: v["still_detected"] for k, v in challenger["hyphen_robustness"]["by_k"].items()
            },
        },
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def add_previous(entries: list[dict], preds: list[np.ndarray], hyphen: np.ndarray) -> None:
    """Each model's paired difference from the model it replaced (the previous promoted model;
    M1 for the baseline), per subgroup: the comparison a hyphenated-benign criterion would make."""
    entries[0]["replaced"] = None
    for name in ("hyphenated", "non_hyphenated"):
        entries[0][name]["difference_from_previous"] = None
    for i in range(1, len(entries)):
        entries[i]["replaced"] = entries[i - 1]["version"]
        for name, mask in (("hyphenated", hyphen), ("non_hyphenated", ~hyphen)):
            entries[i][name]["difference_from_previous"] = subgroups.subgroup_fpr(
                preds[i - 1][mask], preds[i][mask]
            )["difference_from_reference"]


def load_parts(processed_dir: Path) -> dict[str, pd.DataFrame]:
    names = {
        "train": config.TRAIN_PATH,
        "train_fit": config.TRAIN_FIT_PATH,
        "validation": config.VALIDATION_PATH,
        "phase_in_pool": config.PHASE_IN_POOL_PATH,
        "eval_frozen": config.EVAL_FROZEN_PATH,
    }
    return {k: pd.read_parquet(Path(processed_dir) / v.name) for k, v in names.items()}


def build_report(
    work_dir: Path,
    processed_dir: Path = config.PROCESSED_DIR,
    reports_dir: Path = config.RETRAIN_REPORTS_DIR,
) -> dict[str, Any]:
    reports = load_reports(reports_dir)
    specs = models_from_reports(reports)
    parts = load_parts(processed_dir)
    benign = parts["eval_frozen"][parts["eval_frozen"]["label"] == "benign"].reset_index(drop=True)
    hyphen = is_hyphenated(benign["sld"])

    loaded, preds = [], []
    for spec in specs:
        model = joblib.load(extract_model(spec["path"], spec["sha256"], work_dir))
        loaded.append(model)
        p = dga_probability(model, benign, spec["feature_version"])
        preds.append(p >= spec["threshold"])

    entries = []
    for spec, model, pred in zip(specs, loaded, preds, strict=True):
        if spec["label"] == "M1":
            training = parts["train"]  # M1 trained on all of train
        else:
            training = training_rows(
                parts["train_fit"], parts["phase_in_pool"], spec["round_families"]
            )
        entries.append(
            {
                "label": spec["label"],
                "version": spec["version"],
                "sha256": spec["sha256"],
                "feature_version": spec["feature_version"],
                "threshold": spec["threshold"],
                "hyphenated": subgroup_fpr(preds[0][hyphen], pred[hyphen]),
                "non_hyphenated": subgroup_fpr(preds[0][~hyphen], pred[~hyphen]),
                "training_class_balance": class_balance(training),
                "example": explanation(model, spec),
            }
        )
    add_previous(entries, preds, hyphen)
    m1_info = ModelInfo("v1", config.DGA_THRESHOLD, tuple(loaded[0].feature_names_in_))
    return {
        "description": "Descriptive analysis after all rounds, on the frozen eval set's benign "
        "rows; not a gate decision. Each model is scored with its own feature version and "
        "threshold; intervals: src.bootstrap (1000 paired resamples, seed 42).",
        "benign_rows": len(benign),
        "hyphenated_benign_rows": int(hyphen.sum()),
        "models": entries,
        "threshold_only_counterfactual": threshold_only_counterfactual(parts, loaded[0], m1_info),
    }


def _ci(interval: dict | None) -> str:
    if interval is None:
        return "n/a"
    return f"{interval['point']:.4f} [{interval['low']:.4f}, {interval['high']:.4f}]"


def markdown(report: dict[str, Any]) -> str:
    lines = [
        "# False alarms on hyphenated benign domains (F8)",
        "",
        "Generated by `python -m scripts.subgroup_fpr`. " + report["description"],
        "",
        f"Frozen eval set benign rows: {report['benign_rows']}, of which "
        f"{report['hyphenated_benign_rows']} have a hyphen in the second-level label.",
        "",
        "| Model | Features | Threshold | FPR, hyphenated | vs M1 | FPR, not hyphenated | vs M1 |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in report["models"]:
        h, n = m["hyphenated"], m["non_hyphenated"]
        lines.append(
            f"| {m['label']} (`{m['version']}`) | `{m['feature_version']}` | {m['threshold']} | "
            f"{_ci(h['false_positive_rate'])} ({h['flagged']}/{h['rows']}) | "
            f"{_ci(h['difference_from_m1'])} | "
            f"{_ci(n['false_positive_rate'])} ({n['flagged']}/{n['rows']}) | "
            f"{_ci(n['difference_from_m1'])} |"
        )
    lines += [
        "",
        "Hyphenated-benign FPR against the model each one replaced (paired, 95% interval), and "
        f"whether a limit of +{CRITERION_8_MAX_RISE} on that rise (criterion 8, never adopted) "
        "would have passed:",
        "",
        "| Model | Replaced | Rise | Within noise? | Rise at most +0.005? |",
        "|---|---|---|---|---|",
    ]
    for m in report["models"][1:]:
        rise = m["hyphenated"]["difference_from_previous"]
        lines.append(
            f"| {m['label']} | `{m['replaced']}` | {_ci(rise)} | "
            f"{'yes' if rise['within_noise'] else 'no'} | "
            f"{'pass' if rise['point'] <= CRITERION_8_MAX_RISE + 1e-9 else 'fail'} |"
        )
    lines += [
        "",
        f"Training class balance and `/explain` on `{EXAMPLE_DOMAIN}` (each model at its own "
        "threshold):",
        "",
        "| Model | Training rows | DGA share | Base value | P(dga) | Label | hyphen_count |",
        "|---|---|---|---|---|---|---|",
    ]
    for m in report["models"]:
        b, e = m["training_class_balance"], m["example"]
        lines.append(
            f"| {m['label']} | {b['rows']} | {b['dga_share']:.4f} | {e['base_value']:+.4f} | "
            f"{e['probability']:.4f} | {e['label']} | {e['hyphen_count_contribution']:+.4f} |"
        )
    c = report["threshold_only_counterfactual"]
    robust = " / ".join(f"{v:.4f}" for v in c["hyphen_robustness"]["still_detected"].values())
    lines += [
        "",
        "## Threshold tuning alone (F1's dry run, #67; descriptive)",
        "",
        f"{c['description']}.",
        "",
        f"- Threshold {c['threshold']} (validation FPR {c['validation_fpr']:.4f}); frozen set: "
        f"seen F1 {c['seen_f1']:.4f}, FPR {c['false_positive_rate']:.4f}, matsnu recall "
        f"{c['matsnu_recall']:.4f}.",
        f"- The six Milestone 2 criteria: "
        f"{'all pass' if c['passes_six_m2_criteria'] else 'not all pass'} "
        f"({', '.join(f'{k} {v and "pass" or "FAIL"}' for k, v in c['six_m2_criteria'].items())}).",
        f"- Hyphen robustness (criterion 7): "
        f"{'pass' if c['hyphen_robustness']['passed'] else 'FAIL'}, still detected after "
        f"1 / 2 / 3 hyphens {robust}.",
    ]
    return "\n".join(lines) + "\n"


def write_report(report: dict[str, Any], out_dir: Path = OUT_DIR) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{STEM}.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    (out_dir / f"{STEM}.md").write_text(markdown(report), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--processed-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--work-dir", type=Path, help="scratch folder for the model files")
    args = parser.parse_args(argv)
    if args.work_dir:
        args.work_dir.mkdir(parents=True, exist_ok=True)
        report = build_report(args.work_dir, args.processed_dir)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            report = build_report(Path(tmp), args.processed_dir)
    write_report(report, args.out_dir)
    print(markdown(report))


if __name__ == "__main__":
    main()
