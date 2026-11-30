"""Choose the hyphen-safe feature set (F2) on data the promotion gate never sees.

The v1 features read a hyphen as a strong benign signal, so inserting one hyphen hides almost
every detected DGA domain. This script compares four fixes and applies a decision rule declared
before the first run. It reads only train_fit, validation and phase_in_pool from the processed
folder: never the frozen evaluation set, which is reserved for promotion decisions.

Data
- Train on train_fit. Seen-family metrics on the validation split.
- "Can matsnu be learned": the matsnu rows of the phase-in pool are split into halves A and B,
  grouped by second-level label (config.MATSNU_HALF_SALT). Variant "with_matsnu" trains with half
  A; matsnu recall is always measured on half B.

Options (all HistGradientBoostingClassifier with config.HGB_PARAMS; threshold from
src.thresholds.choose_threshold at config.TARGET_FPR on the validation benign rows)
- A: the current features (v1).
- B: the v1 features computed on the label with hyphens removed, without hyphen_count.
- C: v1 plus training augmentation: hyphenated copies (one hyphen, src.hyphens) of
     config.AUGMENT_DGA_SHARE of the training DGA rows (in "with_matsnu", of all training DGA rows,
     matsnu half A included).
- D: B plus hyphen_count with a monotonic constraint, so a hyphen can only raise P(dga).
Each option is trained twice: "round0" (train_fit) and "with_matsnu" (train_fit + matsnu half A).

Measures per model: validation seen F1, FPR and ROC-AUC; matsnu recall on half B; the six sanity
domains; evasion: of the validation DGA rows the model detects, the share still detected after
inserting k = 1, 2 and 3 hyphens (src.hyphens.insert_hyphens, seed config.SEED).

Decision rule, declared before the first run:
1. Eligible: in BOTH variants, at least EVASION_MIN (0.90) still detected with 1, 2 and 3
   hyphens, and all six sanity domains classified correctly. The sanity requirement was added to
   the slice's rule on 1 Dec, before the first run: the gate requires it, so an option that fails
   a sanity domain could never be promoted.
2. Among eligible options, the highest matsnu recall on half B in the with_matsnu variant.
3. Options within TIE_MARGIN (0.02) of that recall are tied; the higher with_matsnu seen F1 wins
   (then the option letter, for a fully deterministic result).
The decision uses the rounded values written to the report, so it can be checked from the report.

Each model is one MLflow run (local store, experiment config.MLFLOW_EXPLORE_EXPERIMENT_NAME). The
results go to reports/explore/hyphen_options.json and .md: rounded values, no run ids, times or
paths, so a rerun on the same data writes the same bytes.

Needs data/processed/ (python -m src.prepare_data, then python -m src.prepare_retrain).
Takes a few minutes. Run with: python -m scripts.explore_hyphen_options
"""

import argparse
import json
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, roc_auc_score

from src import config
from src.features import (
    FEATURE_SETS,
    HYPHEN_FREE_SET,
    HYPHEN_SAFE_SET,
    FeatureSet,
    second_level_label,
)
from src.hyphens import insert_hyphens
from src.prepare_retrain import sld_fraction
from src.thresholds import choose_threshold
from src.train import setup_mlflow

EVASION_MIN = 0.90
TIE_MARGIN = 0.02
K_VALUES = (1, 2, 3)
VARIANTS = ("round0", "with_matsnu")
AUGMENT_SEED = "augment"  # insert_hyphens seed for option C's copies (evasion uses config.SEED)
DIGITS = 6
TOLERANCE = 1e-9

RULE = {
    "eligible": (
        f"in both variants: at least {EVASION_MIN} of the detected validation DGA rows still "
        f"detected with each of k = {', '.join(map(str, K_VALUES))} hyphens, and all six sanity "
        "domains classified correctly"
    ),
    "amendment": (
        "the sanity-domain requirement was added to the slice's declared rule on 1 Dec, before "
        "the first run (the gate requires it, so an option failing it could never be promoted)"
    ),
    "choose": "the highest with_matsnu matsnu recall on half B among eligible options",
    "tie": (
        f"options within {TIE_MARGIN} of that recall are tied; the higher with_matsnu seen F1 "
        "wins, then the option letter"
    ),
}

OPTIONS: dict[str, dict[str, Any]] = {
    "A": {"features": FEATURE_SETS["v1"], "augment": False, "description": "v1 (current)"},
    "B": {
        "features": HYPHEN_FREE_SET,
        "augment": False,
        "description": "v1 features on the label without hyphens, no hyphen_count",
    },
    "C": {
        "features": FEATURE_SETS["v1"],
        "augment": True,
        "description": "v1 plus hyphenated copies of 10% of the training DGA rows",
    },
    "D": {
        "features": HYPHEN_SAFE_SET,
        "augment": False,
        "description": "B plus hyphen_count with a monotonic (increasing) constraint",
    },
}


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


def load_parts(processed_dir: Path) -> dict[str, pd.DataFrame]:
    """train_fit, validation and phase_in_pool: the only files this script ever reads."""
    parts = {}
    for name, path in (
        ("train_fit", config.TRAIN_FIT_PATH),
        ("validation", config.VALIDATION_PATH),
        ("phase_in_pool", config.PHASE_IN_POOL_PATH),
    ):
        file = Path(processed_dir) / path.name
        if not file.exists():
            raise FileNotFoundError(f"{file} is missing: run python -m src.prepare_retrain first")
        parts[name] = pd.read_parquet(file, columns=["sld", "family", "label"])
    return parts


def matsnu_halves(pool: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """matsnu pool rows split by a salted hash of the second-level label: (half A, half B)."""
    matsnu = pool[pool["family"] == "matsnu"]
    in_a = matsnu["sld"].map(lambda s: sld_fraction(s, config.MATSNU_HALF_SALT) < 0.5)
    return matsnu[in_a], matsnu[~in_a]


def augment(rows: pd.DataFrame) -> pd.DataFrame:
    """Option C: the rows plus hyphenated copies of AUGMENT_DGA_SHARE of their DGA rows."""
    dga = rows[rows["label"] == "dga"]
    picked = dga.sample(frac=config.AUGMENT_DGA_SHARE, random_state=config.SEED)
    copies = picked.assign(sld=picked["sld"].map(lambda s: insert_hyphens(s, 1, AUGMENT_SEED)))
    copies = copies[copies["sld"].notna()]
    return pd.concat([rows, copies], ignore_index=True)


class Featurizer:
    """Feature frames per feature set, with each label computed once per set."""

    def __init__(self) -> None:
        self.cache: dict[FeatureSet, dict[str, list[float]]] = {}

    def frame(self, fs: FeatureSet, labels) -> pd.DataFrame:
        cache = self.cache.setdefault(fs, {})
        rows = []
        for label in labels:
            if label not in cache:
                cache[label] = fs.compute(label)
            rows.append(cache[label])
        return pd.DataFrame(rows, columns=list(fs.names))


# ---------------------------------------------------------------------------
# Models and measures
# ---------------------------------------------------------------------------


def fit(
    fs: FeatureSet, rows: pd.DataFrame, params: dict, feat: Featurizer
) -> HistGradientBoostingClassifier:
    extra = {"monotonic_cst": list(fs.monotonic_cst)} if fs.monotonic_cst else {}
    model = HistGradientBoostingClassifier(**params, **extra)
    model.fit(feat.frame(fs, rows["sld"]), (rows["label"] == "dga").astype(int).to_numpy())
    return model


def _r(value: float) -> float:
    return round(float(value), DIGITS)


def measure(
    model: Any,
    fs: FeatureSet,
    validation: pd.DataFrame,
    half_b: pd.DataFrame,
    feat: Featurizer,
) -> dict[str, Any]:
    """Every number the decision rule needs for one model."""

    def p_dga(labels) -> np.ndarray:
        labels = list(labels)
        if not labels:
            return np.array([])
        return model.predict_proba(feat.frame(fs, labels))[:, 1]

    p = p_dga(validation["sld"])
    benign = (validation["label"] == "benign").to_numpy()
    threshold, validation_fpr = choose_threshold(p[benign], config.TARGET_FPR)
    pred = p >= threshold

    sanity_labels = [second_level_label(d) for d, _ in config.SANITY_DOMAINS]
    sanity_pred = p_dga(sanity_labels) >= threshold
    wrong = [
        domain
        for (domain, expected), flagged in zip(config.SANITY_DOMAINS, sanity_pred, strict=True)
        if ("dga" if flagged else "benign") != expected
    ]

    detected = validation.loc[~benign & pred, "sld"].tolist()
    evasion = {}
    for k in K_VALUES:
        hyphenated = [insert_hyphens(s, k) for s in detected]
        kept = [h for h in hyphenated if h is not None]
        evasion[str(k)] = {
            "still_detected": _r((p_dga(kept) >= threshold).mean()) if kept else None,
            "rows": len(kept),
            "skipped": len(hyphenated) - len(kept),
        }

    return {
        "threshold": threshold,
        "validation_fpr": _r(validation_fpr),
        "seen_f1": _r(f1_score(~benign, pred)),
        "roc_auc": _r(roc_auc_score(~benign, p)),
        "matsnu_recall_half_b": _r((p_dga(half_b["sld"]) >= threshold).mean()),
        "sanity_correct": len(config.SANITY_DOMAINS) - len(wrong),
        "sanity_wrong": wrong,
        "detected_validation_dga": len(detected),
        "evasion": evasion,
    }


# ---------------------------------------------------------------------------
# Decision rule
# ---------------------------------------------------------------------------


def failures(option: dict[str, Any]) -> list[str]:
    """Why an option is not eligible (empty when it is)."""
    out = []
    for variant in VARIANTS:
        m = option["variants"][variant]
        for k, e in m["evasion"].items():
            share = e["still_detected"]
            if share is None or share < EVASION_MIN - TOLERANCE:
                out.append(
                    f"{variant}: {share} still detected with {k} hyphen(s) (< {EVASION_MIN})"
                )
        if m["sanity_wrong"]:
            out.append(f"{variant}: sanity domains wrong: {', '.join(m['sanity_wrong'])}")
    return out


def decide(options: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Apply the declared rule to the reported (rounded) values."""
    reasons = {name: failures(option) for name, option in options.items()}
    eligible = sorted(name for name, r in reasons.items() if not r)
    decision: dict[str, Any] = {"eligible": eligible, "ineligible": {}, "chosen": None}
    decision["ineligible"] = {name: r for name, r in sorted(reasons.items()) if r}
    if not eligible:
        decision["reason"] = "no option meets the eligibility requirements"
        return decision

    def recall(name: str) -> float:
        return options[name]["variants"]["with_matsnu"]["matsnu_recall_half_b"]

    def seen_f1(name: str) -> float:
        return options[name]["variants"]["with_matsnu"]["seen_f1"]

    best = max(recall(name) for name in eligible)
    tied = [name for name in eligible if recall(name) >= best - TIE_MARGIN - TOLERANCE]
    chosen = sorted(tied, key=lambda name: (-seen_f1(name), name))[0]
    decision.update(
        {
            "best_matsnu_recall": best,
            "tied": tied,
            "chosen": chosen,
            "reason": (
                f"{chosen}: matsnu recall {recall(chosen)} on half B with matsnu "
                + (
                    f"(the highest among eligible options {', '.join(eligible)})"
                    if len(tied) == 1
                    else f"(within {TIE_MARGIN} of the best {best}, tied with "
                    f"{', '.join(n for n in tied if n != chosen)}; higher seen F1 "
                    f"{seen_f1(chosen)})"
                )
            ),
        }
    )
    return decision


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def markdown(report: dict[str, Any]) -> str:
    d = report["data"]
    lines = [
        "# Hyphen-safe feature options (F2)",
        "",
        "Generated by `python -m scripts.explore_hyphen_options`. Never reads the frozen "
        "evaluation set.",
        "",
        f"- Training: `train_fit` ({d['train_fit_rows']} rows); seen-family metrics on "
        f"`validation` ({d['validation_benign_rows']} benign, {d['validation_dga_rows']} DGA).",
        f"- matsnu phase-in pool split by second-level label: half A {d['matsnu_half_a_rows']} "
        f"rows (trained on in `with_matsnu`), half B {d['matsnu_half_b_rows']} rows (measured).",
        f"- Threshold per model at a validation false-positive rate of {report['target_fpr']}.",
        "",
        "## Decision rule (declared before the first run)",
        "",
        f"- **Eligible:** {report['rule']['eligible']}.",
        f"- **Amendment:** {report['rule']['amendment']}.",
        f"- **Choose:** {report['rule']['choose']}.",
        f"- **Tie:** {report['rule']['tie']}.",
        "",
        "## Results",
        "",
        "| Option | Variant | Seen F1 | FPR | ROC-AUC | matsnu (half B) | Sanity | "
        "1 hyphen | 2 hyphens | 3 hyphens | Threshold |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for name, option in report["options"].items():
        for variant in VARIANTS:
            m = option["variants"][variant]
            ev = [m["evasion"][str(k)]["still_detected"] for k in K_VALUES]
            lines.append(
                f"| {name} | {variant} | {m['seen_f1']:.4f} | {m['validation_fpr']:.4f} | "
                f"{m['roc_auc']:.4f} | {m['matsnu_recall_half_b']:.4f} | "
                f"{m['sanity_correct']}/{len(config.SANITY_DOMAINS)} | "
                + " | ".join("n/a" if v is None else f"{v:.4f}" for v in ev)
                + f" | {m['threshold']} |"
            )
    lines += ["", "Options:", ""]
    lines += [f"- **{n}:** {o['description']}" for n, o in report["options"].items()]
    decision = report["decision"]
    lines += ["", "## Decision", ""]
    for name, reasons in decision["ineligible"].items():
        lines.append(f"- {name} not eligible: {'; '.join(reasons)}")
    lines.append(f"- Eligible: {', '.join(decision['eligible']) or 'none'}")
    lines.append(f"- **Chosen: {decision['chosen'] or 'none'}**. {decision['reason']}.")
    return "\n".join(lines) + "\n"


def run(
    processed_dir: Path = config.PROCESSED_DIR,
    report_path: Path = config.HYPHEN_OPTIONS_REPORT_PATH,
    tracking_uri: str | None = None,
    artifact_dir: Path | None = None,
    params: dict | None = None,
) -> dict[str, Any]:
    """Fit and measure every option and variant, log them to MLflow, write the report."""
    params = dict(config.HGB_PARAMS if params is None else params)
    parts = load_parts(processed_dir)
    half_a, half_b = matsnu_halves(parts["phase_in_pool"])
    validation = parts["validation"]
    training = {
        "round0": parts["train_fit"],
        "with_matsnu": pd.concat([parts["train_fit"], half_a], ignore_index=True),
    }

    setup_mlflow(
        tracking_uri or config.mlflow_tracking_uri(),
        artifact_dir or config.mlflow_artifact_dir(),
        config.MLFLOW_EXPLORE_EXPERIMENT_NAME,
    )
    feat = Featurizer()
    options: dict[str, dict[str, Any]] = {}
    for name, spec in OPTIONS.items():
        fs: FeatureSet = spec["features"]
        variants = {}
        for variant in VARIANTS:
            rows = augment(training[variant]) if spec["augment"] else training[variant]
            model = fit(fs, rows, params, feat)
            m = measure(model, fs, validation, half_b, feat)
            m["training_rows"] = len(rows)
            variants[variant] = m
            print(
                f"{name} {variant}: seen F1 {m['seen_f1']:.4f}, matsnu {m['matsnu_recall_half_b']}"
                f", evasion {[m['evasion'][str(k)]['still_detected'] for k in K_VALUES]}"
            )
            with mlflow.start_run(run_name=f"{name}_{variant}"):
                mlflow.set_tags({"option": name, "variant": variant, "slice": "F2"})
                mlflow.log_params(
                    {
                        **params,
                        "option": name,
                        "variant": variant,
                        "features": ",".join(fs.names),
                        "monotonic_cst": json.dumps(fs.monotonic_cst),
                        "augment": spec["augment"],
                        "training_rows": len(rows),
                        "threshold": m["threshold"],
                        "target_fpr": config.TARGET_FPR,
                    }
                )
                mlflow.log_metrics(
                    {
                        "seen_f1": m["seen_f1"],
                        "validation_fpr": m["validation_fpr"],
                        "roc_auc": m["roc_auc"],
                        "matsnu_recall_half_b": m["matsnu_recall_half_b"],
                        "sanity_correct": m["sanity_correct"],
                        **{
                            f"still_detected_k{k}": e["still_detected"]
                            for k, e in m["evasion"].items()
                            if e["still_detected"] is not None
                        },
                    }
                )
        options[name] = {
            "description": spec["description"],
            "features": list(fs.names),
            "monotonic_cst": None if fs.monotonic_cst is None else list(fs.monotonic_cst),
            "augment": spec["augment"],
            "variants": variants,
        }

    report = {
        "slice": "F2",
        "target_fpr": config.TARGET_FPR,
        "seed": config.SEED,
        "hgb_params": params,
        "augment_dga_share": config.AUGMENT_DGA_SHARE,
        "data": {
            "train_fit_rows": len(parts["train_fit"]),
            "validation_benign_rows": int((validation["label"] == "benign").sum()),
            "validation_dga_rows": int((validation["label"] == "dga").sum()),
            "matsnu_half_a_rows": len(half_a),
            "matsnu_half_b_rows": len(half_b),
        },
        "rule": RULE,
        "options": options,
        "decision": decide(options),
    }
    report_path = Path(report_path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    report_path.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    print(f"Chosen: {report['decision']['chosen']}. {report['decision']['reason']}")
    return report


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--processed-dir", type=Path, default=config.PROCESSED_DIR)
    parser.add_argument("--report", type=Path, default=config.HYPHEN_OPTIONS_REPORT_PATH)
    args = parser.parse_args(argv)
    run(args.processed_dir, args.report)


if __name__ == "__main__":
    main()
