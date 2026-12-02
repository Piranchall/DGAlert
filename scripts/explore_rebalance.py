"""Choose whether to retrain with balanced class weights (F9), on data the gate never sees.

Phase-in rounds add only DGA rows, so the training data moves from about 50% to 54% DGA, the model's
base value rises, and borderline hyphenated benign domains are pushed over the threshold (F8:
hyphenated-benign false-positive rate 14.9% after the baseline, 21.9% after round 3). Balanced
class weights keep a 50/50 prior whatever the rounds add. This script compares:
- U: unweighted (every round so far);
- W: class_weight="balanced".
It reads only train_fit, validation and phase_in_pool from the processed folder: never the frozen
evaluation set, which is reserved for promotion decisions.

Data
- Each phased-in family's (matsnu, nymaim, simda, dyre, shiotob) phase-in pool rows are split into
  halves A and B by second-level label (config.REBALANCE_HALF_SALT). Both options train on
  train_fit plus every half A, like round 3 but with half the pool rows.
- Seen-family metrics and the benign subgroups on the validation split; phase-in recall on the
  halves B.

Both options: HistGradientBoostingClassifier with config.HGB_PARAMS, feature set v2 with its
monotonic constraint, threshold from src.thresholds.choose_threshold at config.TARGET_FPR on the
validation benign rows.

Measures per option: validation FPR on hyphenated and non-hyphenated benign rows (with paired
bootstrap intervals for W - U, src.subgroups); seen F1 and ROC-AUC; recall on the halves B per
family and pooled; hyphen robustness at k = 1, 2, 3 on ALL detected validation DGA labels
(src.robustness); the six sanity domains; the training DGA share, the base value and the
threshold. Reported only, never part of the rule: wedding-muscle.com (choosing by one hand-picked
domain would be cherry-picking), and whether the weights changed the ranking or only the prior
(rank correlation of P(dga), labels changed, threshold move).

Decision rule, declared in docs/FINAL_SLICES.md before running: choose W only if all hold, W
against U:
1. the hyphenated-benign FPR falls by at least 0.02;
2. seen F1 drops by at most 0.01;
3. pooled recall on the halves B drops by at most 0.02;
4. W's robustness is at least 0.90 at k = 1, 2 and 3;
5. W classifies all six sanity domains correctly.
Otherwise keep U. The rule uses the rounded values written to the report.

Each option is one MLflow run (local store, experiment config.MLFLOW_EXPLORE_EXPERIMENT_NAME). The
results go to reports/explore/rebalance_options.json and .md: rounded values, no run ids, times or
paths, so a rerun on the same data writes the same bytes.

Needs data/processed/ (python -m src.prepare_data, then python -m src.prepare_retrain).
Run with: python -m scripts.explore_rebalance
"""

import argparse
import json
import math
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from scripts.explore_hyphen_options import load_parts
from src import config
from src.explain import build_explainer
from src.features import feature_set, features_for_domain, features_for_labels
from src.gate import sanity_labels
from src.model_loader import ModelInfo
from src.prepare_retrain import sld_fraction
from src.retrain import fit_challenger
from src.robustness import robustness_profile
from src.subgroups import is_hyphenated, subgroup_fpr
from src.thresholds import choose_threshold
from src.train import setup_mlflow

FEATURE_VERSION = "v2"
OPTIONS: dict[str, str | None] = {"U": None, "W": "balanced"}
PHASE_IN_FAMILIES = [family for batch in config.PHASE_IN_BATCHES for family in batch]
EXAMPLE_DOMAIN = "wedding-muscle.com"
DIGITS = 6
TOLERANCE = 1e-9

# The declared rule (docs/FINAL_SLICES.md, F9), W against U.
MIN_HYPHEN_FPR_DROP = 0.02
MAX_SEEN_F1_DROP = 0.01
MAX_HALF_B_RECALL_DROP = 0.02
MIN_ROBUSTNESS = 0.90

RULE = {
    "choose_w_if_all": [
        f"the hyphenated-benign FPR falls by at least {MIN_HYPHEN_FPR_DROP}",
        f"seen F1 drops by at most {MAX_SEEN_F1_DROP}",
        f"pooled recall on the halves B drops by at most {MAX_HALF_B_RECALL_DROP}",
        f"W's robustness is at least {MIN_ROBUSTNESS} at k = 1, 2 and 3",
        "W classifies all six sanity domains correctly",
    ],
    "otherwise": "keep U",
    "declared": "in docs/FINAL_SLICES.md (F9), before the first run",
}


def _r(value: float | None) -> float | None:
    return None if value is None else round(float(value), DIGITS)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def split_halves(pool: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The phased-in families' pool rows split by second-level label: (halves A, halves B)."""
    rows = pool[pool["family"].isin(PHASE_IN_FAMILIES)]
    in_a = rows["sld"].map(lambda s: sld_fraction(s, config.REBALANCE_HALF_SALT) < 0.5)
    return rows[in_a], rows[~in_a]


# ---------------------------------------------------------------------------
# One option
# ---------------------------------------------------------------------------


def measure(
    model: Any,
    training: pd.DataFrame,
    validation: pd.DataFrame,
    x_val: pd.DataFrame,
    halves_b: pd.DataFrame,
    x_b: pd.DataFrame,
) -> dict[str, Any]:
    """Every number of one option except the paired W - U comparisons."""
    p = model.predict_proba(x_val)[:, 1]
    benign = (validation["label"] == "benign").to_numpy()
    threshold, achieved = choose_threshold(p[benign], config.TARGET_FPR)
    info = ModelInfo(FEATURE_VERSION, threshold, feature_set(FEATURE_VERSION).names)
    pred = p >= threshold

    recall_b = {}
    pred_b = model.predict_proba(x_b)[:, 1] >= threshold
    for family in PHASE_IN_FAMILIES:
        rows = (halves_b["family"] == family).to_numpy()
        recall_b[family] = _r(pred_b[rows].mean())

    detected = validation.loc[~benign & pred, "sld"]
    robustness = robustness_profile(
        model, info, detected, config.HYPHEN_ROBUSTNESS_KS, len(detected), config.SEED
    )
    sanity = sanity_labels(model, info)
    expected = dict(config.SANITY_DOMAINS)

    explainer = build_explainer(model, "hgb", FEATURE_VERSION)
    base, contributions, _ = explainer.contributions(EXAMPLE_DOMAIN)
    p_example = float(
        model.predict_proba(features_for_domain(EXAMPLE_DOMAIN, FEATURE_VERSION))[:, 1][0]
    )
    dga_rows = int((training["label"] == "dga").sum())
    return {
        "threshold": threshold,
        "validation_fpr": _r(achieved),
        "seen_f1": _r(f1_score(~benign, pred)),
        "roc_auc": _r(roc_auc_score(~benign, p)),
        "half_b_recall": recall_b,
        "half_b_recall_pooled": _r(pred_b.mean()),
        "robustness": {k: v["still_detected"] for k, v in robustness["by_k"].items()},
        "robustness_detected": robustness["detected"],
        "sanity_wrong": sorted(d for d, label in sanity.items() if label != expected[d]),
        "training_rows": len(training),
        "training_dga_share": _r(dga_rows / len(training)),
        "training_prior_log_odds": _r(math.log(dga_rows / (len(training) - dga_rows))),
        "base_value": _r(base),
        "example": {
            "domain": EXAMPLE_DOMAIN,
            "probability": _r(p_example),
            "label": "dga" if p_example >= threshold else "benign",
            "hyphen_count_contribution": _r(
                contributions[explainer.feature_names.index("hyphen_count")]
            ),
        },
        "_p": p,
        "_pred": pred,
    }


# ---------------------------------------------------------------------------
# Decision rule
# ---------------------------------------------------------------------------


def decide(u: dict[str, Any], w: dict[str, Any], hyphen_fpr: dict[str, float]) -> dict[str, Any]:
    """Apply the declared rule to the reported values; hyphen_fpr = {"U": ..., "W": ...}."""
    drop_hyphen = hyphen_fpr["U"] - hyphen_fpr["W"]
    drop_f1 = u["seen_f1"] - w["seen_f1"]
    drop_recall = u["half_b_recall_pooled"] - w["half_b_recall_pooled"]
    robust = all(
        v is not None and v >= MIN_ROBUSTNESS - TOLERANCE for v in w["robustness"].values()
    )
    conditions = [
        {
            "condition": RULE["choose_w_if_all"][0],
            "value": _r(drop_hyphen),
            "passed": drop_hyphen >= MIN_HYPHEN_FPR_DROP - TOLERANCE,
        },
        {
            "condition": RULE["choose_w_if_all"][1],
            "value": _r(drop_f1),
            "passed": drop_f1 <= MAX_SEEN_F1_DROP + TOLERANCE,
        },
        {
            "condition": RULE["choose_w_if_all"][2],
            "value": _r(drop_recall),
            "passed": drop_recall <= MAX_HALF_B_RECALL_DROP + TOLERANCE,
        },
        {
            "condition": RULE["choose_w_if_all"][3],
            "value": w["robustness"],
            "passed": robust,
        },
        {
            "condition": RULE["choose_w_if_all"][4],
            "value": w["sanity_wrong"],
            "passed": not w["sanity_wrong"],
        },
    ]
    chosen = "W" if all(c["passed"] for c in conditions) else "U"
    return {"chosen": chosen, "conditions": conditions}


def ranking_or_prior(u: dict[str, Any], w: dict[str, Any]) -> dict[str, Any]:
    """Did the weights change the ranking of domains, or only shift every score (the prior)?

    If only the prior moved, P(dga) keeps its order (rank correlation 1), the threshold moves with
    it, and the labels at the tuned threshold barely change.
    """
    rho = pd.Series(u["_p"]).corr(pd.Series(w["_p"]), method="spearman")
    return {
        "rank_correlation_of_p_dga": _r(rho),
        "validation_rows_with_another_label": _r(np.mean(u["_pred"] != w["_pred"])),
        "roc_auc": {"U": u["roc_auc"], "W": w["roc_auc"]},
        "threshold": {
            "U": u["threshold"],
            "W": w["threshold"],
            "change": _r(w["threshold"] - u["threshold"]),
        },
        "base_value": {
            "U": u["base_value"],
            "W": w["base_value"],
            "change": _r(w["base_value"] - u["base_value"]),
        },
        "training_prior_log_odds": u["training_prior_log_odds"],
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def _ci(i: dict | None) -> str:
    return "n/a" if i is None else f"{i['point']:.4f} [{i['low']:.4f}, {i['high']:.4f}]"


def markdown(report: dict[str, Any]) -> str:
    d = report["data"]
    u, w = report["options"]["U"], report["options"]["W"]
    s = report["subgroups"]
    lines = [
        "# Rebalance options (F9)",
        "",
        "Generated by `python -m scripts.explore_rebalance`. "
        "Never reads the frozen evaluation set.",
        "",
        f"- Training: `train_fit` ({d['train_fit_rows']} rows) plus halves A of the phased-in "
        f"families ({d['halves_a_rows']} rows); halves B: {d['halves_b_rows']} rows.",
        f"- Validation: {d['validation_benign_rows']} benign rows "
        f"({d['validation_hyphenated_benign_rows']} "
        f"hyphenated), {d['validation_dga_rows']} DGA rows.",
        f"- Both options: `v2`, `HGB_PARAMS`, threshold at a validation FPR of "
        f"{report['target_fpr']}.",
        "",
        f"## Decision: **{report['decision']['chosen']}**",
        "",
        f"Rule ({report['rule']['declared']}): choose W only if all hold, W against U.",
        "",
        "| Condition | Value | Result |",
        "|---|---|---|",
    ]
    for c in report["decision"]["conditions"]:
        lines.append(f"| {c['condition']} | {c['value']} | {'pass' if c['passed'] else 'FAIL'} |")
    lines += [
        "",
        "## Benign false-positive rate on validation (95% paired bootstrap intervals)",
        "",
        "| Benign rows | U | W | W - U |",
        "|---|---|---|---|",
    ]
    for name, label in (("hyphenated", "hyphenated"), ("non_hyphenated", "not hyphenated")):
        g = s[name]
        lines.append(
            f"| {label} ({g['rows']}) | {_ci(g['U'])} | {_ci(g['W'])} | {_ci(g['W_minus_U'])} |"
        )
    lines += [
        "",
        "## Per option",
        "",
        "| Measure | U | W |",
        "|---|---|---|",
    ]
    rows = [
        ("threshold", "threshold"),
        ("seen F1", "seen_f1"),
        ("ROC-AUC", "roc_auc"),
        ("pooled recall, halves B", "half_b_recall_pooled"),
        ("training DGA share", "training_dga_share"),
        ("base value (log-odds)", "base_value"),
    ]
    for label, key in rows:
        lines.append(f"| {label} | {u[key]} | {w[key]} |")
    for family in PHASE_IN_FAMILIES:
        lines.append(
            f"| recall, {family} (half B) | {u['half_b_recall'][family]} | "
            f"{w['half_b_recall'][family]} |"
        )
    lines.append(
        "| still detected after 1 / 2 / 3 hyphens | "
        + " / ".join(str(v) for v in u["robustness"].values())
        + " | "
        + " / ".join(str(v) for v in w["robustness"].values())
        + " |"
    )
    lines.append(
        f"| sanity domains wrong | {', '.join(u['sanity_wrong']) or 'none'} | "
        f"{', '.join(w['sanity_wrong']) or 'none'} |"
    )
    r = report["ranking_or_prior"]
    lines += [
        "",
        "## Ranking or only the prior? (reported, not part of the rule)",
        "",
        f"- Rank correlation of P(dga), U against W, on all validation rows: "
        f"{r['rank_correlation_of_p_dga']}.",
        f"- Validation rows whose label changes at the tuned thresholds: "
        f"{r['validation_rows_with_another_label']}.",
        f"- ROC-AUC: U {r['roc_auc']['U']}, W {r['roc_auc']['W']}.",
        f"- Threshold: U {r['threshold']['U']}, W {r['threshold']['W']} "
        f"(change {r['threshold']['change']:+}).",
        f"- Base value: U {r['base_value']['U']}, W {r['base_value']['W']} (change "
        f"{r['base_value']['change']:+}); the training prior's log-odds is "
        f"{r['training_prior_log_odds']}.",
        "",
        f"## `{EXAMPLE_DOMAIN}` (reported only, never part of the rule)",
        "",
        "| Option | P(dga) | Label | hyphen_count |",
        "|---|---|---|---|",
    ]
    for name in OPTIONS:
        e = report["options"][name]["example"]
        lines.append(
            f"| {name} | {e['probability']} | {e['label']} | {e['hyphen_count_contribution']} |"
        )
    return "\n".join(lines) + "\n"


def run(
    processed_dir: Path = config.PROCESSED_DIR,
    report_path: Path = config.REBALANCE_OPTIONS_REPORT_PATH,
    tracking_uri: str | None = None,
    artifact_dir: Path | None = None,
    params: dict | None = None,
) -> dict[str, Any]:
    params = dict(config.HGB_PARAMS if params is None else params)
    parts = load_parts(processed_dir)
    halves_a, halves_b = split_halves(parts["phase_in_pool"])
    training = pd.concat([parts["train_fit"], halves_a], ignore_index=True)
    validation = parts["validation"].reset_index(drop=True)
    x_val = features_for_labels(validation["sld"], FEATURE_VERSION)
    x_b = features_for_labels(halves_b["sld"], FEATURE_VERSION)

    setup_mlflow(
        tracking_uri or config.mlflow_tracking_uri(),
        artifact_dir or config.mlflow_artifact_dir(),
        config.MLFLOW_EXPLORE_EXPERIMENT_NAME,
    )
    measured = {}
    for name, weight in OPTIONS.items():
        model = fit_challenger(training, params, FEATURE_VERSION, class_weight=weight)
        m = measure(model, training, validation, x_val, halves_b, x_b)
        measured[name] = m
        with mlflow.start_run(run_name=f"rebalance_{name}"):
            mlflow.set_tags({"option": name, "slice": "F9"})
            mlflow.log_params(
                {**params, "option": name, "class_weight": str(weight), "threshold": m["threshold"]}
            )
            mlflow.log_metrics(
                {
                    k: m[k]
                    for k in (
                        "seen_f1",
                        "roc_auc",
                        "half_b_recall_pooled",
                        "training_dga_share",
                        "base_value",
                    )
                }
            )

    benign = (validation["label"] == "benign").to_numpy()
    hyphen = is_hyphenated(validation["sld"]) & benign
    plain = ~is_hyphenated(validation["sld"]) & benign
    subgroups = {}
    for name, mask in (("hyphenated", hyphen), ("non_hyphenated", plain)):
        u_pred, w_pred = measured["U"]["_pred"][mask], measured["W"]["_pred"][mask]
        paired = subgroup_fpr(u_pred, w_pred)
        own_u = subgroup_fpr(u_pred, u_pred)
        subgroups[name] = {
            "rows": int(mask.sum()),
            "U": own_u["false_positive_rate"],
            "W": paired["false_positive_rate"],
            "W_minus_U": paired["difference_from_reference"],
        }
    hyphen_fpr = {
        "U": subgroups["hyphenated"]["U"]["point"],
        "W": subgroups["hyphenated"]["W"]["point"],
    }
    prior = ranking_or_prior(measured["U"], measured["W"])
    options = {
        name: {k: v for k, v in m.items() if not k.startswith("_")} for name, m in measured.items()
    }
    report = {
        "slice": "F9",
        "target_fpr": config.TARGET_FPR,
        "seed": config.SEED,
        "hgb_params": params,
        "feature_version": FEATURE_VERSION,
        "data": {
            "train_fit_rows": len(parts["train_fit"]),
            "halves_a_rows": len(halves_a),
            "halves_b_rows": len(halves_b),
            "validation_benign_rows": int(benign.sum()),
            "validation_hyphenated_benign_rows": int(hyphen.sum()),
            "validation_dga_rows": int((~benign).sum()),
        },
        "rule": RULE,
        "options": options,
        "subgroups": subgroups,
        "ranking_or_prior": prior,
        "decision": decide(options["U"], options["W"], hyphen_fpr),
    }
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report_path.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(markdown(report))
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--report", type=Path, default=config.REBALANCE_OPTIONS_REPORT_PATH)
    args = parser.parse_args(argv)
    run(args.processed_dir, args.report)


if __name__ == "__main__":
    main()
