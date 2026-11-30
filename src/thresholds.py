"""Choose a decision threshold for a target false-positive rate on benign probabilities.

A domain is labelled dga when P(dga) >= threshold. Given the P(dga) of benign rows only, the
false-positive rate of a threshold t is the share of those rows with P(dga) >= t.

With n benign rows, at most k = floor(target * n) of them may be flagged. Sort the benign scores
from high to low; the (k+1)-th highest, v_(k+1), is the cut-off score: it and everything below it
must stay benign. Every threshold in the interval (v_(k+1), u] gives the same, largest allowed set
of flagged rows, where u is the lowest benign score above v_(k+1) (the lowest score that stays
flagged), or 1.0 when no benign score is above v_(k+1).

The slice asked for "the smallest threshold" with that rate. The interval is open at the bottom,
so no smallest threshold exists: the smallest float above v_(k+1) would be one, but it sits right
on the edge, so any tiny change in a score flips a row. We take the midpoint of the interval
instead, rounded to the fewest decimals (at most DECIMALS) that keep it strictly inside. That gives
the same validation false-positive rate with a margin on both sides, and a readable number.

Ties: all rows tied at v_(k+1) stay benign together, so the achieved rate can be below the target.
Target 0: the threshold lies between the highest benign score and 1.0. If the cut-off score is
already 1.0, no threshold <= 1.0 can keep it benign, and UnreachableTargetError is raised.
"""

import math

import numpy as np

DECIMALS = 6  # at most this many decimals in a chosen threshold


class UnreachableTargetError(ValueError):
    """The target false-positive rate needs more benign rows at P(dga) = 1.0 to stay benign."""


def _allowed_flags(n: int, target_fpr: float) -> int:
    """The largest k with k / n <= target_fpr (exact for floats such as 0.1 * 10)."""
    k = math.floor(target_fpr * n)
    while k + 1 <= n and (k + 1) / n <= target_fpr:
        k += 1
    while k > 0 and k / n > target_fpr:
        k -= 1
    return k


def _inside(low: float, high: float) -> float:
    """The midpoint of (low, high), rounded to the fewest decimals that keep it strictly inside.

    Falls back to the unrounded midpoint when no rounding to DECIMALS or fewer stays inside, and
    to high when even the midpoint cannot (two adjacent floats); high is still in (low, high].
    """
    mid = (low + high) / 2
    for decimals in range(1, DECIMALS + 1):
        rounded = round(mid, decimals)
        if low < rounded < high:
            return rounded
    return mid if low < mid < high else high


def choose_threshold(p_benign, target_fpr: float) -> tuple[float, float]:
    """Threshold for target_fpr on the benign rows' P(dga), and the false-positive rate achieved.

    Deterministic: the result depends only on the multiset of scores.
    """
    p = np.asarray(p_benign, dtype=float).ravel()
    if p.size == 0:
        raise ValueError("no benign probabilities to choose a threshold from")
    if not np.all(np.isfinite(p)) or p.min() < 0.0 or p.max() > 1.0:
        raise ValueError("benign probabilities must be finite and in [0, 1]")
    if not 0.0 <= target_fpr <= 1.0:
        raise ValueError(f"target_fpr must be in [0, 1], got {target_fpr}")

    n = p.size
    k = _allowed_flags(n, target_fpr)
    if k >= n:
        return 0.0, 1.0  # every benign row may be flagged: P(dga) >= 0 flags them all

    scores = np.sort(p)[::-1]
    cutoff = float(scores[k])  # v_(k+1): it and every lower score stay benign
    if cutoff >= 1.0:
        raise UnreachableTargetError(
            f"{int((p >= 1.0).sum())} of {n} benign rows have P(dga) = 1.0, more than the "
            f"{k} that target_fpr={target_fpr} allows; no threshold <= 1.0 keeps them benign"
        )
    above = scores[scores > cutoff]
    upper = float(above.min()) if above.size else 1.0
    threshold = _inside(cutoff, upper)
    return threshold, float((p >= threshold).sum() / n)
