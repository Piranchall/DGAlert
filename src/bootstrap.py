"""Bootstrap confidence intervals for the gate's headline metrics (F4; reported, never a criterion).

Several differences between rounds are around 0.005, so readers should see which are within the
noise of the frozen eval set. For each of config.BOOTSTRAP_RESAMPLES resamples:

- rows are drawn with replacement **within each label** (stratified), so every resample has as many
  benign and DGA rows as the frozen eval set;
- **both models are scored on the same resample** (paired), so the interval of the difference
  (challenger - champion, the sign of the gate's deltas) accounts for their correlation;
- seen F1, false-positive rate and new-family recall are computed from per-row resample counts.

The interval is the percentile interval (2.5th and 97.5th percentiles at 95%). A difference is
"within noise" when its interval contains 0.

What the intervals do not cover: only the frozen eval set is resampled. Training randomness (another
seed or another training sample) and the variation of a threshold chosen on validation are not
included, so the real uncertainty of a comparison is larger.
"""

from typing import Any

import numpy as np

from src import config

METRICS = ("seen_f1", "false_positive_rate", "new_family_recall")
DIGITS = 6


def stratified_weights(
    groups: list[np.ndarray], n_rows: int, rng: np.random.Generator
) -> np.ndarray:
    """Per-row counts of one resample: each group's rows drawn with replacement, its size kept."""
    drawn = [rng.choice(rows, size=len(rows), replace=True) for rows in groups if len(rows)]
    return np.bincount(np.concatenate(drawn), minlength=n_rows).astype(float)


def _metrics(
    w: np.ndarray, pred: np.ndarray, y: np.ndarray, seen: np.ndarray, new: np.ndarray
) -> dict[str, float | None]:
    """The three metrics with per-row weights w (counts in the resample)."""
    flagged = w * pred
    tp = float(flagged[seen & y].sum())
    fp = float(flagged[seen & ~y].sum())
    fn = float((w * ~pred)[seen & y].sum())
    benign = float(w[~y].sum())
    new_rows = float(w[new].sum())
    return {
        "seen_f1": 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0,
        "false_positive_rate": float(flagged[~y].sum()) / benign if benign else 0.0,
        "new_family_recall": float(flagged[new].sum()) / new_rows if new_rows else None,
    }


def _interval(point: float | None, values: list[float | None], confidence: float) -> dict | None:
    if point is None:
        return None
    values = np.array([v for v in values if v is not None], dtype=float)
    tail = (1 - confidence) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return {
        "point": round(point, DIGITS),
        "low": round(float(low), DIGITS),
        "high": round(float(high), DIGITS),
    }


def bootstrap_intervals(
    y: np.ndarray,
    seen: np.ndarray,
    new: np.ndarray,
    pred_champion: np.ndarray,
    pred_challenger: np.ndarray,
    n_resamples: int = config.BOOTSTRAP_RESAMPLES,
    confidence: float = config.BOOTSTRAP_CONFIDENCE,
    seed: int = config.BOOTSTRAP_SEED,
) -> dict[str, Any]:
    """Intervals for champion, challenger and their difference, for each metric.

    y: True for DGA rows. seen: rows of the training families and benign (the seen-F1 rows).
    new: DGA rows of the families added this round (all False in a baseline round, which makes
    new-family recall None). pred_*: True where each model flags the row as dga.
    """
    y, seen, new = (np.asarray(a, dtype=bool) for a in (y, seen, new))
    preds = {
        "champion": np.asarray(pred_champion, dtype=bool),
        "challenger": np.asarray(pred_challenger, dtype=bool),
    }
    n_rows = len(y)
    ones = np.ones(n_rows)
    points = {side: _metrics(ones, p, y, seen, new) for side, p in preds.items()}

    rng = np.random.default_rng(seed)
    groups = [np.flatnonzero(~y), np.flatnonzero(y)]
    samples: dict[str, dict[str, list]] = {
        side: {m: [] for m in METRICS} for side in ("champion", "challenger", "difference")
    }
    for _ in range(n_resamples):
        w = stratified_weights(groups, n_rows, rng)
        values = {side: _metrics(w, p, y, seen, new) for side, p in preds.items()}
        for m in METRICS:
            c, h = values["champion"][m], values["challenger"][m]
            samples["champion"][m].append(c)
            samples["challenger"][m].append(h)
            samples["difference"][m].append(None if c is None or h is None else h - c)

    out: dict[str, Any] = {
        "resamples": n_resamples,
        "confidence": confidence,
        "seed": seed,
        "stratified_by": "label",
        "paired": True,
        "method": "percentile",
        "metrics": {},
    }
    for m in METRICS:
        c, h = points["champion"][m], points["challenger"][m]
        difference = _interval(None if c is None else h - c, samples["difference"][m], confidence)
        if difference is not None:
            difference["within_noise"] = bool(difference["low"] <= 0 <= difference["high"])
        out["metrics"][m] = {
            "champion": _interval(c, samples["champion"][m], confidence),
            "challenger": _interval(h, samples["challenger"][m], confidence),
            "difference": difference,
        }
    return out
