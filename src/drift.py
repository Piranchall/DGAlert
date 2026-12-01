"""Drift signals for /stats (F5): does live traffic look different from what the model expects?

Reference (per model, in its latest.json as drift_reference): the P(dga) histogram
(config.DRIFT_BINS equal bins on [0, 1]) and flag rate of the validation split's benign rows.
Normal traffic is mostly benign, so benign rows are the right baseline; the balanced validation set
(half DGA) would make normal traffic itself look like drift. The reference must come from rows the
model did not train on: a model scores its own benign training rows lower than unseen benign
domains, so an in-sample reference would make normal traffic alert. Retrained models (trained on
train_fit) qualify; the M1 model (trained on all of train, validation included) has no reference
and never alerts.

Window: the last config.DRIFT_WINDOW in-scope predictions from /predict and /explain. /stats shows
their flag rate, histogram and the population stability index (PSI) against the reference:

    PSI = sum over bins of (actual - expected) * ln(actual / expected)

with empty bins floored at config.DRIFT_PSI_EPSILON. The alert needs at least
config.DRIFT_MIN_PREDICTIONS predictions in the window and uses the standard PSI bands with
hysteresis: it switches on at PSI >= config.DRIFT_PSI_ALERT (0.2, a significant shift) and off only
when PSI falls below config.DRIFT_PSI_CLEAR (0.1, no shift); between the two it keeps its previous
state, so a PSI hovering around 0.2 does not flap. Live traffic is unlabeled: drift is a change in
the inputs, not a measured drop in accuracy. The window is in memory and resets on restart.
"""

import math
from collections import deque
from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.metrics import dga_probability
from src.model_loader import ModelInfo

DIGITS = 4
REFERENCE_SOURCE = "validation split, benign rows"


def bin_index(p: float, bins: int = config.DRIFT_BINS) -> int:
    """Bin of a probability: [0, 0.1) -> 0, ..., [0.9, 1.0] -> 9."""
    return min(int(p * bins), bins - 1)


def histogram(probabilities, bins: int = config.DRIFT_BINS) -> list[float]:
    """Shares of the probabilities in each of the equal bins on [0, 1] (all 0 when empty)."""
    counts = np.zeros(bins)
    for p in probabilities:
        counts[bin_index(float(p), bins)] += 1
    total = counts.sum()
    return [round(float(c / total), DIGITS) if total else 0.0 for c in counts]


def psi(
    actual: list[float], expected: list[float], epsilon: float = config.DRIFT_PSI_EPSILON
) -> float:
    """Population stability index of two binned distributions (shares), empty bins floored."""
    total = 0.0
    for a, e in zip(actual, expected, strict=True):
        a, e = max(a, epsilon), max(e, epsilon)
        total += (a - e) * math.log(a / e)
    return total


def drift_reference(model: Any, info: ModelInfo, validation: pd.DataFrame) -> dict[str, Any]:
    """The model's reference from the validation split's benign rows (see the module docstring)."""
    benign = validation[validation["label"] == "benign"]
    if benign.empty:
        raise ValueError("the validation split has no benign rows")
    p = dga_probability(model, benign, info.feature_version)
    return {
        "source": REFERENCE_SOURCE,
        "rows": len(benign),
        "bins": config.DRIFT_BINS,
        "histogram": histogram(p),
        "flag_rate": round(float((p >= info.threshold).mean()), DIGITS),
        "feature_version": info.feature_version,
        "threshold": info.threshold,
    }


class DriftWindow:
    """The last `size` in-scope predictions and their drift against a reference.

    Not thread-safe on its own: monitoring.StatsCollector calls it under its lock.
    """

    def __init__(self, reference: dict[str, Any] | None, size: int = config.DRIFT_WINDOW) -> None:
        self.reference = reference
        self.size = size
        self.bins = int(reference["bins"]) if reference else config.DRIFT_BINS
        self._items: deque[tuple[int, bool]] = deque()
        self._counts = [0] * self.bins
        self._flagged = 0
        self.alert = False

    def add(self, probability: float, flagged: bool) -> str | None:
        """Add one prediction; returns "on" or "off" when the alert switches, else None."""
        b = bin_index(probability, self.bins)
        self._items.append((b, flagged))
        self._counts[b] += 1
        self._flagged += flagged
        if len(self._items) > self.size:
            old_bin, old_flagged = self._items.popleft()
            self._counts[old_bin] -= 1
            self._flagged -= old_flagged
        alert = self._alert()
        if alert != self.alert:
            self.alert = alert
            return "on" if alert else "off"
        return None

    def _shares(self) -> list[float]:
        n = len(self._items)
        return [c / n if n else 0.0 for c in self._counts]

    def _psi(self) -> float | None:
        if self.reference is None or not self._items:
            return None
        return psi(self._shares(), self.reference["histogram"])

    def _alert(self) -> bool:
        """On at PSI >= DRIFT_PSI_ALERT, off only below DRIFT_PSI_CLEAR; in between, unchanged."""
        value = self._psi()
        if value is None or len(self._items) < config.DRIFT_MIN_PREDICTIONS:
            return False
        if self.alert:
            return value >= config.DRIFT_PSI_CLEAR
        return value >= config.DRIFT_PSI_ALERT

    def snapshot(self) -> dict[str, Any]:
        n = len(self._items)
        value = self._psi()
        return {
            "window": self.size,
            "count": n,
            "flag_rate": round(self._flagged / n, DIGITS) if n else None,
            "histogram": [round(s, DIGITS) for s in self._shares()],
            "psi": None if value is None else round(value, DIGITS),
            "alert": self.alert,
            "min_predictions": config.DRIFT_MIN_PREDICTIONS,
            "psi_alert": config.DRIFT_PSI_ALERT,
            "psi_clear": config.DRIFT_PSI_CLEAR,
            "reference": self.reference,
        }
