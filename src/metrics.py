"""Threshold-free metrics: ROC-AUC and PR-AUC (average precision) from P(dga).

Recall, precision and F1 depend on the decision threshold (config.DGA_THRESHOLD), which was fixed
on the seen families. ROC-AUC and PR-AUC score how well P(dga) ranks DGA domains above benign ones,
whatever the threshold, so they separate "ranked wrongly" from "ranked right, cut at the wrong
place" on families the model never saw.

Per family, a family's DGA rows are scored against all benign rows of the same set. PR-AUC depends
on the share of positives, so each per-family entry records that share as `pr_auc_baseline` (the
PR-AUC of a model that ranks at random).
"""

from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from src import config
from src.features import DEFAULT_FEATURE_VERSION, model_input


def dga_probability(
    model: Any, df: pd.DataFrame, feature_version: str = DEFAULT_FEATURE_VERSION
) -> np.ndarray:
    """P(dga) for every processed row, with the model's own feature version."""
    return model.predict_proba(model_input(df, feature_version))[:, 1]


def threshold_free(y: pd.Series | np.ndarray, p: np.ndarray) -> dict[str, float | None]:
    """ROC-AUC and PR-AUC (dga = positive); both None when the rows hold only one class."""
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return {"roc_auc": None, "pr_auc": None}
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
    }


def against_benign(df: pd.DataFrame, p: np.ndarray, families: list[str]) -> dict[str, Any]:
    """Threshold-free metrics of the given families' DGA rows (pooled) against all benign rows."""
    is_benign = (df["label"] == "benign").to_numpy()
    positive = ((df["label"] == "dga") & df["family"].isin(families)).to_numpy()
    rows = is_benign | positive
    return {
        **threshold_free(positive[rows].astype(int), p[rows]),
        "positives": int(positive.sum()),
        "benign": int(is_benign.sum()),
    }


CURVE_POINTS = 100  # at most this many points per reported curve
CURVE_DIGITS = 6


def _thin(*arrays: np.ndarray, points: int) -> list[list[float]]:
    """About `points` points at evenly spaced indices of the full curve, both ends included."""
    idx = np.unique(np.linspace(0, len(arrays[0]) - 1, points).round().astype(int))
    return [[round(float(v), CURVE_DIGITS) for v in a[idx]] for a in arrays]


def curves(
    y: pd.Series | np.ndarray, p: np.ndarray, threshold: float, points: int = CURVE_POINTS
) -> dict[str, Any] | None:
    """ROC and PR curve points (coordinates only) and the model's operating point at its threshold.

    The points are exact points of sklearn's full curves, thinned to about `points`; thresholds
    are left out (roc_curve's first one is inf, which JSON cannot hold). None when the rows hold
    only one class. Reported for the slides, never a gate criterion.
    """
    y = np.asarray(y).astype(int)
    if len(np.unique(y)) < 2:
        return None
    fpr, tpr, _ = roc_curve(y, p)
    precision, recall, _ = precision_recall_curve(y, p)
    roc_fpr, roc_tpr = _thin(fpr, tpr, points=points)
    pr_recall, pr_precision = _thin(recall, precision, points=points)
    flagged = p >= threshold
    return {
        "roc": {"fpr": roc_fpr, "tpr": roc_tpr},
        "pr": {"recall": pr_recall, "precision": pr_precision},
        "operating_point": {
            "threshold": float(threshold),
            "fpr": round(float(flagged[y == 0].mean()), CURVE_DIGITS),
            "tpr": round(float(flagged[y == 1].mean()), CURVE_DIGITS),
        },
    }


def per_family(
    df: pd.DataFrame, p: np.ndarray, families: list[str], threshold: float = config.DGA_THRESHOLD
) -> dict[str, dict]:
    """For each family: ROC-AUC, PR-AUC, its PR-AUC baseline and recall at the model's threshold."""
    out = {}
    for family in families:
        scores = against_benign(df, p, [family])
        positives = (df["family"] == family).to_numpy() & (df["label"] == "dga").to_numpy()
        share = scores["positives"] / (scores["positives"] + scores["benign"])
        out[family] = {
            "roc_auc": scores["roc_auc"],
            "pr_auc": scores["pr_auc"],
            "pr_auc_baseline": share,
            "recall": float((p[positives] >= threshold).mean()) if scores["positives"] else None,
            "positives": scores["positives"],
        }
    return out
