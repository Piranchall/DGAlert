"""Hyphen robustness: how many of a model's detected DGA labels it still detects after k hyphens.

The v1 features read a hyphen as a strong benign signal, so one inserted hyphen hid almost every
detected DGA domain (scripts/hyphen_evasion.py). Seen F1 cannot show this: no frozen-set DGA label
has a hyphen. The gate's criterion 7 (src.gate) and scripts/hyphen_evasion.py both measure it here,
with the insertion rule of src.hyphens (F2).

1. Detected: the labels the model flags as dga, with its own feature version and threshold.
2. Sample: at most n of them, seeded (the labels are sorted first, so the order they come in does
   not matter). The same sample is used for every k.
3. For each k: insert k hyphens into each sampled label. A label with no room for k hyphens is
   left out of both the numerator and the denominator and counted as skipped; it never counts as
   a pass. still_detected = share of the rest the model still flags (None when none are left).
"""

import hashlib
from collections.abc import Iterable
from typing import Any

import numpy as np

from src.config import SEED
from src.features import features_for_labels
from src.hyphens import insert_hyphens
from src.model_loader import ModelInfo

DIGITS = 6


def p_dga(model: Any, info: ModelInfo, labels: list[str]) -> np.ndarray:
    """P(dga) for second-level labels, with the model's own feature version."""
    if not labels:
        return np.array([])
    return model.predict_proba(features_for_labels(labels, info.feature_version))[:, 1]


def detected_labels(model: Any, info: ModelInfo, slds: Iterable[str]) -> list[str]:
    """The labels the model flags as dga at its own threshold (in the given order)."""
    labels = list(slds)
    flagged = p_dga(model, info, labels) >= info.threshold
    return [label for label, f in zip(labels, flagged, strict=True) if f]


def sample(labels: Iterable[str], n: int, seed: int | str = SEED) -> list[str]:
    """A seeded sample of at most n labels, independent of the input order."""
    ordered = sorted(labels)
    if len(ordered) <= n:
        return ordered
    digest = hashlib.sha256(f"sample:{seed}".encode()).digest()  # stable across processes
    rng = np.random.default_rng(int.from_bytes(digest[:8], "big"))
    picked = np.sort(rng.choice(len(ordered), size=n, replace=False))
    return [ordered[i] for i in picked]


def still_detected(
    model: Any, info: ModelInfo, labels: list[str], k: int, seed: int | str = SEED
) -> dict[str, Any]:
    """Share of the labels still flagged after inserting k hyphens; labels without room skipped."""
    hyphenated = [insert_hyphens(label, k, seed) for label in labels]
    kept = [h for h in hyphenated if h is not None]
    share = (
        None
        if not kept
        else round(float((p_dga(model, info, kept) >= info.threshold).mean()), DIGITS)
    )
    return {"still_detected": share, "checked": len(kept), "skipped": len(labels) - len(kept)}


def robustness_profile(
    model: Any,
    info: ModelInfo,
    detected: Iterable[str],
    ks: Iterable[int],
    n: int,
    seed: int | str = SEED,
) -> dict[str, Any]:
    """still_detected for each k on one seeded sample of the given detected labels."""
    detected = list(detected)
    picked = sample(detected, n, seed)
    return {
        "detected": len(detected),
        "sampled": len(picked),
        "by_k": {str(k): still_detected(model, info, picked, k, seed) for k in ks},
    }


def hyphen_robustness(
    model: Any, info: ModelInfo, slds: Iterable[str], k: int, n: int, seed: int | str = SEED
) -> dict[str, Any]:
    """Of the model's detected DGA labels among slds (a seeded sample of at most n), the share
    still detected after inserting k hyphens, with the counts behind it."""
    profile = robustness_profile(model, info, detected_labels(model, info, slds), [k], n, seed)
    return {
        "detected": profile["detected"],
        "sampled": profile["sampled"],
        **profile["by_k"][str(k)],
    }


def passes(profile: dict[str, Any], minimum: float) -> bool:
    """True when every k still detects at least minimum (a None share never passes)."""
    return all(
        r["still_detected"] is not None and r["still_detected"] >= minimum - 1e-9
        for r in profile["by_k"].values()
    )


def worst(profile: dict[str, Any]) -> float | None:
    """The lowest still_detected over k (None if any k has none)."""
    shares = [r["still_detected"] for r in profile["by_k"].values()]
    return None if any(s is None for s in shares) else min(shares)
