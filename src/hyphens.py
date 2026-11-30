"""Insert hyphens into a second-level label: the evasion used to test hyphen robustness.

One rule, shared by scripts/explore_hyphen_options.py (F2) and src/robustness.py (F3): insert k
hyphens one at a time, each at a random interior position (never first or last, and never next to
another hyphen, so no "--" and no leading or trailing hyphen: the result is still a valid DNS
label shape).

The random positions come from a generator seeded by sha256("<seed>:<k>:<label>"), so a label
always gets the same hyphens for the same seed and k, whatever order the rows are processed in, on
any machine.
"""

import hashlib
import random

from src.config import SEED


def _rng(label: str, k: int, seed: int | str) -> random.Random:
    digest = hashlib.sha256(f"{seed}:{k}:{label}".encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def allowed_positions(label: str) -> list[int]:
    """Indices i where a hyphen may go between label[i-1] and label[i]."""
    return [i for i in range(1, len(label)) if label[i - 1] != "-" and label[i] != "-"]


def insert_hyphens(label: str, k: int, seed: int | str = SEED) -> str | None:
    """The label with k hyphens inserted, or None when it has no room for k of them."""
    if k < 0:
        raise ValueError(f"k must be at least 0, got {k}")
    rng = _rng(label, k, seed)
    current = label
    for _ in range(k):
        positions = allowed_positions(current)
        if not positions:
            return None
        i = rng.choice(positions)
        current = f"{current[:i]}-{current[i:]}"
    return current
