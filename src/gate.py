"""Promotion gate: does a retrained challenger replace the champion?

Both models are scored on the same rows of the frozen eval set (src.prepare_retrain); stored
metrics are never compared. The challenger is promoted only if all seven criteria hold
(thresholds in src.config, boundaries inclusive):

1. frozen_eval_hash: the frozen eval set's content hash matches reports/eval_frozen.json;
2. new_family_recall: pooled recall on the newly added families rises by at least 0.02
   (kind "robustness_baseline": replaced by robustness_baseline, see below);
3. seen_f1: F1 on the test_seen rows (training families + benign) drops by at most 0.01
   (0.02 in a robustness_baseline round);
4. false_positive_rate: the share of benign rows flagged as dga rises by at most 0.005;
5. prior_family_recall: pooled recall on the families phased in during earlier rounds drops by at
   most 0.02 (passes when there are none, as in round 1). Added beyond the slice's five criteria:
   those families are held out, so their rows are not in the seen-F1 rows, and a collapse on one
   would otherwise go unnoticed;
6. sanity_domains: the challenger classifies every config.SANITY_DOMAINS entry correctly;
7. hyphen_robustness (F3, every round): of the seen-family DGA rows of the frozen eval set the
   challenger detects, a seeded sample of config.HYPHEN_ROBUSTNESS_SAMPLE; after inserting k = 1, 2
   and 3 hyphens (src.robustness) at least config.HYPHEN_ROBUSTNESS_MIN is still detected, for
   every k. The champion is measured the same way on its own detected rows and reported alongside.
   Seen F1 cannot measure this: no frozen-set DGA label has a hyphen.

Round kinds (config.ROUND_KINDS):
- phase_in: new families are added; the seven criteria above.
- robustness_baseline: no new families. Criterion 2 becomes robustness_baseline ("the champion
  fails criterion 7 and the challenger passes it") and seen F1 may drop by up to
  config.ROBUSTNESS_BASELINE_MAX_SEEN_F1_DROP; the others are unchanged. decide() refuses this kind
  (BaselineRefusedError) when the champion already passes criterion 7, so the larger tolerance can
  only buy robustness, once.

ROC-AUC and PR-AUC (src.metrics) are reported for both models, overall and for the new and the
earlier families against all benign rows, but they are not criteria: they show whether a model
ranks a family correctly independently of the threshold. So are the ROC and PR curve points (about
100 per curve) with each model's operating point at its own threshold, overall and for the new
families (metrics.<model>.curves in the decision JSON, for the slides). So are the 95% bootstrap
intervals of seen F1, false-positive rate and new-family recall for champion, challenger and their
difference (src.bootstrap: 1000 paired resamples of the frozen eval set, stratified by label;
decision["bootstrap"]).

All criteria are always evaluated, so a rejection lists every reason. Retraining (S11) promotes
through decide(); src.train.promote_if_better stays for reproducing Milestone 1.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score

from src import config
from src.bootstrap import bootstrap_intervals
from src.features import features_for_domain
from src.metrics import against_benign, curves, dga_probability, threshold_free
from src.model_loader import ModelInfo
from src.prepare_retrain import content_hash
from src.robustness import passes, robustness_profile, worst

# Float tolerance at the boundaries, so a difference of exactly a threshold passes.
TOLERANCE = 1e-9
DIGITS = 6  # rounding of the reported values (decisions use the unrounded ones)


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------


def _share(mask: pd.Series) -> float:
    """Mean of a boolean series (0.0 when empty)."""
    return float(mask.mean()) if len(mask) else 0.0


def sanity_labels(model: Any, info: ModelInfo) -> dict[str, str]:
    """The label the model gives each sanity domain, with its own features and threshold."""
    domains = [domain for domain, _ in config.SANITY_DOMAINS]
    x = pd.concat(
        [features_for_domain(d, info.feature_version) for d in domains], ignore_index=True
    )
    p = model.predict_proba(x)[:, 1]
    return {d: "dga" if v >= info.threshold else "benign" for d, v in zip(domains, p, strict=True)}


def score(
    model: Any,
    info: ModelInfo,
    eval_frozen: pd.DataFrame,
    new_families: list[str],
    prior_families: list[str],
) -> dict[str, Any]:
    """Every number the gate needs for one model, from its predictions on eval_frozen.

    The rows are featurized with the model's own feature version (src.features.model_input: the
    stored columns for v1, computed from sld otherwise) and cut at the model's own threshold.
    """
    y = (eval_frozen["label"] == "dga").astype(int)
    p = dga_probability(model, eval_frozen, info.feature_version)
    pred = pd.Series((p >= info.threshold).astype(int), index=eval_frozen.index)
    is_dga = y == 1
    seen = ~eval_frozen["family"].isin(config.HELD_OUT_FAMILIES)
    new = is_dga & eval_frozen["family"].isin(new_families)
    prior = is_dga & eval_frozen["family"].isin(prior_families)
    correct = (pred == y).groupby(eval_frozen["family"]).mean().sort_index()
    return {
        "overall": {
            "precision": float(precision_score(y, pred, zero_division=0)),
            "recall": float(recall_score(y, pred, zero_division=0)),
            "f1": float(f1_score(y, pred, zero_division=0)),
        },
        "seen_f1": float(f1_score(y[seen], pred[seen], zero_division=0)),
        "new_family_recall": _share(pred[new] == 1),
        "prior_family_recall": _share(pred[prior] == 1) if prior.any() else None,
        "false_positive_rate": _share(pred[~is_dga] == 1),
        "per_family_recall": {family: float(r) for family, r in correct.items()},
        "sanity": sanity_labels(model, info),
        # Reported only, never a criterion.
        "threshold_free": {
            "overall": threshold_free(y, p),
            "new_families": _auc_only(against_benign(eval_frozen, p, new_families)),
            "prior_families": _auc_only(against_benign(eval_frozen, p, prior_families))
            if prior.any()
            else None,
        },
        # Criterion 7: robustness on the model's own detected seen-family DGA rows.
        "hyphen_robustness": robustness_profile(
            model,
            info,
            eval_frozen.loc[seen & is_dga & (pred == 1), "sld"],
            config.HYPHEN_ROBUSTNESS_KS,
            config.HYPHEN_ROBUSTNESS_SAMPLE,
            config.SEED,
        ),
        # Reported only (for the slides): ROC and PR curve points and the operating point at the
        # model's own threshold, overall and for the new families against all benign rows. None
        # for new_families in a round without new families (the robustness baseline, F3).
        "curves": {
            "overall": curves(y, p, info.threshold),
            "new_families": _new_family_curves(eval_frozen, p, new_families, info.threshold),
        },
        # Per-row predictions for the bootstrap intervals (F4); never written to the report.
        "pred": pred.to_numpy() == 1,
    }


def robustness_on(model: Any, info: ModelInfo, eval_frozen: pd.DataFrame) -> dict[str, Any]:
    """Criterion 7's measurement alone (used to refuse a baseline round before training)."""
    p = dga_probability(model, eval_frozen, info.feature_version)
    rows = (
        (eval_frozen["label"] == "dga")
        & ~eval_frozen["family"].isin(config.HELD_OUT_FAMILIES)
        & (p >= info.threshold)
    )
    return robustness_profile(
        model,
        info,
        eval_frozen.loc[rows, "sld"],
        config.HYPHEN_ROBUSTNESS_KS,
        config.HYPHEN_ROBUSTNESS_SAMPLE,
        config.SEED,
    )


def _new_family_curves(
    eval_frozen: pd.DataFrame, p: Any, new_families: list[str], threshold: float
) -> dict[str, Any] | None:
    """Curves of the new families' DGA rows against all benign rows (None without new families)."""
    if not new_families:
        return None
    is_benign = (eval_frozen["label"] == "benign").to_numpy()
    positive = (
        (eval_frozen["label"] == "dga") & eval_frozen["family"].isin(new_families)
    ).to_numpy()
    rows = is_benign | positive
    return curves(positive[rows], p[rows], threshold)


def _auc_only(scores: dict[str, Any]) -> dict[str, float | None]:
    return {"roc_auc": scores["roc_auc"], "pr_auc": scores["pr_auc"]}


# ---------------------------------------------------------------------------
# Criteria
# ---------------------------------------------------------------------------


def _round(value: float | None) -> float | None:
    return None if value is None else round(value, DIGITS)


def _criterion(
    name: str, passed: bool, champion: Any, challenger: Any, threshold: Any, message: str
) -> dict[str, Any]:
    delta = None
    if isinstance(champion, float) and isinstance(challenger, float):
        delta = _round(challenger - champion)
        champion, challenger = _round(champion), _round(challenger)
    return {
        "name": name,
        "passed": bool(passed),
        "champion": champion,
        "challenger": challenger,
        "delta": delta,
        "threshold": threshold,
        "message": message,
    }


def robust(scores: dict[str, Any]) -> bool:
    """Criterion 7 for one model's scores."""
    return passes(scores["hyphen_robustness"], config.HYPHEN_ROBUSTNESS_MIN)


def _robustness_text(scores: dict[str, Any]) -> str:
    by_k = scores["hyphen_robustness"]["by_k"]
    return " / ".join(
        "n/a" if r["still_detected"] is None else f"{r['still_detected']:.4f}"
        for r in by_k.values()
    )


def max_seen_f1_drop(kind: str) -> float:
    """The seen-F1 tolerance of a round kind (the larger one only for the baseline round)."""
    if kind == "robustness_baseline":
        return config.ROBUSTNESS_BASELINE_MAX_SEEN_F1_DROP
    return config.GATE_MAX_SEEN_F1_DROP


def criteria(
    champion: dict[str, Any],
    challenger: dict[str, Any],
    actual_sha256: str,
    expected_sha256: str,
    kind: str = "phase_in",
) -> list[dict[str, Any]]:
    """The seven criteria of the round kind, in a fixed order, each with values and a message."""
    results = []

    same_set = actual_sha256 == expected_sha256
    results.append(
        _criterion(
            "frozen_eval_hash",
            same_set,
            None,
            None,
            None,
            "frozen eval set hash matches reports/eval_frozen.json"
            if same_set
            else f"frozen eval set hash {actual_sha256[:12]} != expected {expected_sha256[:12]}",
        )
    )

    if kind == "robustness_baseline":
        champion_robust, challenger_robust = robust(champion), robust(challenger)
        results.append(
            _criterion(
                "robustness_baseline",
                not champion_robust and challenger_robust,
                worst(champion["hyphen_robustness"]),
                worst(challenger["hyphen_robustness"]),
                config.HYPHEN_ROBUSTNESS_MIN,
                f"the champion {'passes' if champion_robust else 'fails'} criterion 7 and the "
                f"challenger {'passes' if challenger_robust else 'fails'} it (the baseline round "
                "needs the champion to fail and the challenger to pass)",
            )
        )
    else:
        gain = challenger["new_family_recall"] - champion["new_family_recall"]
        threshold = config.GATE_MIN_NEW_FAMILY_RECALL_GAIN
        results.append(
            _criterion(
                "new_family_recall",
                gain >= threshold - TOLERANCE,
                champion["new_family_recall"],
                challenger["new_family_recall"],
                threshold,
                f"recall on the new families changes by {gain:+.4f} (needs at least +{threshold})",
            )
        )

    drop = champion["seen_f1"] - challenger["seen_f1"]
    threshold = max_seen_f1_drop(kind)
    results.append(
        _criterion(
            "seen_f1",
            drop <= threshold + TOLERANCE,
            champion["seen_f1"],
            challenger["seen_f1"],
            threshold,
            f"F1 on the seen families changes by {-drop:+.4f} (may drop by at most {threshold})",
        )
    )

    rise = challenger["false_positive_rate"] - champion["false_positive_rate"]
    threshold = config.GATE_MAX_FPR_RISE
    results.append(
        _criterion(
            "false_positive_rate",
            rise <= threshold + TOLERANCE,
            champion["false_positive_rate"],
            challenger["false_positive_rate"],
            threshold,
            f"false-positive rate changes by {rise:+.4f} (may rise by at most {threshold})",
        )
    )

    threshold = config.GATE_MAX_PRIOR_RECALL_DROP
    if champion["prior_family_recall"] is None:
        results.append(
            _criterion(
                "prior_family_recall",
                True,
                None,
                None,
                threshold,
                "no families phased in during earlier rounds: passes",
            )
        )
    else:
        drop = champion["prior_family_recall"] - challenger["prior_family_recall"]
        results.append(
            _criterion(
                "prior_family_recall",
                drop <= threshold + TOLERANCE,
                champion["prior_family_recall"],
                challenger["prior_family_recall"],
                threshold,
                f"recall on the earlier phased-in families changes by {-drop:+.4f} "
                f"(may drop by at most {threshold})",
            )
        )

    expected = dict(config.SANITY_DOMAINS)
    wrong = sorted(d for d, label in challenger["sanity"].items() if label != expected[d])
    champion_correct = sum(champion["sanity"][d] == label for d, label in expected.items())
    results.append(
        _criterion(
            "sanity_domains",
            not wrong,
            f"{champion_correct}/{len(expected)}",
            f"{len(expected) - len(wrong)}/{len(expected)}",
            None,
            "every sanity domain classified correctly"
            if not wrong
            else f"misclassified sanity domains: {', '.join(wrong)}",
        )
    )

    minimum = config.HYPHEN_ROBUSTNESS_MIN
    results.append(
        _criterion(
            "hyphen_robustness",
            robust(challenger),
            worst(champion["hyphen_robustness"]),
            worst(challenger["hyphen_robustness"]),
            minimum,
            f"still detected after 1 / 2 / 3 hyphens: {_robustness_text(challenger)} (needs at "
            f"least {minimum} for each; champion {_robustness_text(champion)})",
        )
    )
    return results


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------


def committed_sha256() -> str:
    """The frozen eval set hash committed in reports/eval_frozen.json."""
    report = json.loads(config.EVAL_FROZEN_REPORT_PATH.read_text(encoding="utf-8"))
    return report["sha256"]


class BaselineRefusedError(ValueError):
    """A robustness_baseline round while the champion already passes criterion 7."""


def check_kind(kind: str) -> None:
    if kind not in config.ROUND_KINDS:
        raise ValueError(f"unknown round kind {kind!r} (known: {', '.join(config.ROUND_KINDS)})")


def refuse_baseline_if_robust(champion_scores: dict[str, Any]) -> None:
    """The baseline round's larger seen-F1 tolerance may only buy robustness, once."""
    if robust(champion_scores):
        raise BaselineRefusedError(
            "robustness_baseline refused: the champion already passes criterion 7 (still "
            f"detected after 1 / 2 / 3 hyphens: {_robustness_text(champion_scores)}, needs at "
            f"least {config.HYPHEN_ROBUSTNESS_MIN} each); run a phase_in round instead"
        )


def _check_families(
    eval_frozen: pd.DataFrame,
    new_families: list[str],
    prior_families: list[str],
    kind: str = "phase_in",
) -> None:
    """Configuration errors raise instead of turning into a rejection."""
    check_kind(kind)
    if kind == "robustness_baseline" and new_families:
        raise ValueError(f"a robustness_baseline round adds no families, got {new_families}")
    if kind == "phase_in" and not new_families:
        raise ValueError("new_families is empty: there is nothing for the gate to measure")
    overlap = set(new_families) & set(prior_families)
    if overlap:
        raise ValueError(f"families both new and phased in earlier: {sorted(overlap)}")
    present = set(eval_frozen.loc[eval_frozen["label"] == "dga", "family"])
    missing = sorted((set(new_families) | set(prior_families)) - present)
    if missing:
        raise ValueError(f"families with no DGA rows in the frozen eval set: {missing}")


def _rounded_scores(scores: dict[str, Any]) -> dict[str, Any]:
    return {
        "overall": {k: _round(v) for k, v in scores["overall"].items()},
        "seen_f1": _round(scores["seen_f1"]),
        "new_family_recall": _round(scores["new_family_recall"]),
        "prior_family_recall": _round(scores["prior_family_recall"]),
        "false_positive_rate": _round(scores["false_positive_rate"]),
        "per_family_recall": {k: _round(v) for k, v in scores["per_family_recall"].items()},
        "sanity": scores["sanity"],
        "threshold_free": {
            part: None if values is None else {k: _round(v) for k, v in values.items()}
            for part, values in scores["threshold_free"].items()
        },
        "curves": scores["curves"],  # already rounded by src.metrics.curves
        "hyphen_robustness": scores["hyphen_robustness"],  # already rounded by src.robustness
    }


def decide(
    champion: Any,
    challenger: Any,
    eval_frozen: pd.DataFrame,
    new_families: list[str],
    prior_families: list[str] | None = None,
    expected_sha256: str | None = None,
    *,
    champion_info: ModelInfo,
    challenger_info: ModelInfo,
    kind: str = "phase_in",
) -> dict[str, Any]:
    """Score both models on eval_frozen and decide whether the challenger is promoted.

    new_families: the families added to training in this round. prior_families: the families
    phased in during earlier rounds (S11 passes phased_in_families from the production
    latest.json). expected_sha256 defaults to the hash in reports/eval_frozen.json.
    champion_info / challenger_info: each model's feature version and threshold (required: the two
    models may use different ones, and each is scored with its own).
    kind: "phase_in" or "robustness_baseline" (no new families; raises BaselineRefusedError when
    the champion already passes criterion 7).
    """
    prior_families = list(prior_families or [])
    _check_families(eval_frozen, new_families, prior_families, kind)
    expected = expected_sha256 or committed_sha256()
    actual = content_hash(eval_frozen)

    champion_scores = score(champion, champion_info, eval_frozen, new_families, prior_families)
    if kind == "robustness_baseline":
        refuse_baseline_if_robust(champion_scores)
    challenger_scores = score(
        challenger, challenger_info, eval_frozen, new_families, prior_families
    )
    results = criteria(champion_scores, challenger_scores, actual, expected, kind)
    return {
        "kind": kind,
        "promote": all(r["passed"] for r in results),
        "failed": [r["name"] for r in results if not r["passed"]],
        "reasons": results,
        "new_families": sorted(new_families),
        "prior_families": sorted(prior_families),
        "models": {
            "champion": _scoring(champion_info),
            "challenger": _scoring(challenger_info),
        },
        "eval_frozen": {"sha256": actual, "expected_sha256": expected, "rows": len(eval_frozen)},
        "thresholds": {
            "min_new_family_recall_gain": config.GATE_MIN_NEW_FAMILY_RECALL_GAIN,
            "max_seen_f1_drop": max_seen_f1_drop(kind),
            "max_false_positive_rate_rise": config.GATE_MAX_FPR_RISE,
            "max_prior_family_recall_drop": config.GATE_MAX_PRIOR_RECALL_DROP,
            "hyphen_robustness_min": config.HYPHEN_ROBUSTNESS_MIN,
            "hyphen_robustness_sample": config.HYPHEN_ROBUSTNESS_SAMPLE,
        },
        "metrics": {
            "champion": _rounded_scores(champion_scores),
            "challenger": _rounded_scores(challenger_scores),
        },
        # Reported only, never a criterion (F4).
        "bootstrap": bootstrap_for(eval_frozen, new_families, champion_scores, challenger_scores),
    }


def bootstrap_for(
    eval_frozen: pd.DataFrame,
    new_families: list[str],
    champion_scores: dict[str, Any],
    challenger_scores: dict[str, Any],
) -> dict[str, Any]:
    """Paired, label-stratified bootstrap intervals of seen F1, FPR and new-family recall."""
    is_dga = (eval_frozen["label"] == "dga").to_numpy()
    seen = (~eval_frozen["family"].isin(config.HELD_OUT_FAMILIES)).to_numpy()
    new = is_dga & eval_frozen["family"].isin(new_families).to_numpy()
    return bootstrap_intervals(
        is_dga, seen, new, champion_scores["pred"], challenger_scores["pred"]
    )


def _scoring(info: ModelInfo) -> dict[str, Any]:
    return {"feature_version": info.feature_version, "threshold": info.threshold}


def write_decision(decision: dict[str, Any], path: Path) -> None:
    """Write the decision as JSON (deterministic: no times or paths)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
