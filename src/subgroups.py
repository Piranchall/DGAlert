"""Benign subgroups: false alarms on hyphenated benign domains (F8 analysis, F9, F10 criterion 8).

Hyphen robustness (feature set v2) means a hyphen can never make a domain look more benign, so the
cost of robustness falls on legitimate hyphenated domains. These helpers split benign rows by
whether the second-level label has a hyphen and measure the false-positive rate of a subgroup,
with a paired bootstrap interval (src.bootstrap) for its difference from a reference model.
"""

from typing import Any

import numpy as np
import pandas as pd

from src import config
from src.bootstrap import bootstrap_intervals


def is_hyphenated(slds: pd.Series) -> np.ndarray:
    """True where the second-level label contains a hyphen."""
    return slds.str.contains("-", regex=False).to_numpy()


def subgroup_fpr(pred_ref: np.ndarray, pred: np.ndarray, seed: int = config.SEED) -> dict[str, Any]:
    """False-positive rate of a group of benign rows, with paired intervals against a reference.

    pred_ref and pred: True where the reference model and the model flag each benign row as dga.
    Returns rows, flagged, the model's false-positive rate and its difference from the reference
    (model - reference), each as {point, low, high} from src.bootstrap (95%, 1000 resamples).
    """
    n = len(pred)
    boot = bootstrap_intervals(
        np.zeros(n, bool), np.ones(n, bool), np.zeros(n, bool), pred_ref, pred, seed=seed
    )["metrics"]["false_positive_rate"]
    return {
        "rows": int(n),
        "flagged": int(np.asarray(pred).sum()),
        "false_positive_rate": boot["challenger"],
        "difference_from_reference": boot["difference"],
    }
