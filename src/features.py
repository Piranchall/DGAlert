"""Feature extraction for domain names: normalize_domain(), feature sets, extract_features().

This is the single source of truth for features. Every other module imports from here.

All features are computed on the second-level label only (mail.google.co.uk -> "google").
The n-gram tables and the dictionary come from the committed English word list
(data/reference/english_words.txt), never from training data. They are built once, at import.

Feature sets are versioned (FEATURE_SETS): every model records the version it was trained on
(feature_version in its latest.json), and everything that scores a model builds that version.
"v1" is the 15 features below; FEATURE_NAMES, extract_features() and feature_frame() are v1.
"""

import hashlib
import math
import re
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import tldextract

from src.config import WORDLIST_PATH

FEATURE_NAMES: list[str] = [
    "length",  # characters in the label
    "digit_ratio",  # digits / length
    "vowel_ratio",  # vowels (aeiou) / letters; 0 if no letters
    "hyphen_count",  # number of '-'
    "entropy",  # Shannon entropy of the character distribution, in bits
    "unique_char_ratio",  # distinct characters / length
    "longest_consonant_run",  # longest run of consecutive consonants (y counts as consonant)
    "digit_letter_transitions",  # adjacent letter/digit pairs, either order ("a1b2" -> 3)
    "bigram_mean_logfreq",  # mean log10 P(bigram) under the word list, add-one smoothed
    "trigram_mean_logfreq",  # same for trigrams
    "bigram_unseen_ratio",  # share of bigrams that never occur in the word list
    "dict_coverage",  # share of letters covered by the best split into dictionary words
    "dict_word_count",  # number of words in that split
    "longest_dict_word_ratio",  # longest dictionary word inside the label / length
    "is_dict_word",  # 1 if the whole label is a dictionary word
]

VOWELS = frozenset("aeiou")
LETTERS = frozenset("abcdefghijklmnopqrstuvwxyz")
DIGITS = frozenset("0123456789")
MIN_SPLIT_WORD_LEN = 3  # shortest dictionary word the split may use

# Offline extractor: bundled public suffix list, no network, no disk cache.
_EXTRACTOR = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None)

_SCHEME = re.compile(r"^[a-z][a-z0-9+.-]*://")
_NON_LETTERS = re.compile(r"[^a-z]+")


# ---------------------------------------------------------------------------
# Normalization and label extraction
# ---------------------------------------------------------------------------


def normalize_domain(raw: str) -> str:
    """Trim, lowercase, and strip scheme, user info, path/query/fragment, port and trailing dot."""
    text = raw.strip().lower()
    text = _SCHEME.sub("", text)
    text = re.split(r"[/?#]", text, maxsplit=1)[0]  # path, query, fragment
    text = text.rsplit("@", 1)[-1]  # user info, e.g. user:pass@host
    text = text.split(":", 1)[0]  # port
    return text.rstrip(".")


def second_level_label(domain: str) -> str:
    """Return the registrable label of a domain, e.g. 'mail.google.co.uk' -> 'google'."""
    return _EXTRACTOR(normalize_domain(domain)).domain


def public_suffix(domain: str) -> str:
    """Return the public suffix of a domain, e.g. 'mail.google.co.uk' -> 'co.uk'.

    Empty when the name ends in no known suffix: IP addresses ('8.8.8.8') and internal names
    ('host.local', 'abc.internal').
    """
    return _EXTRACTOR(normalize_domain(domain)).suffix


# ---------------------------------------------------------------------------
# Reference data: word list and n-gram tables
# ---------------------------------------------------------------------------


def load_wordlist(path: Path = WORDLIST_PATH) -> frozenset[str]:
    """Read one word per line (already cleaned by scripts/build_wordlist.py)."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return frozenset(line.strip() for line in lines if line.strip())


def ngrams(text: str, n: int) -> list[str]:
    """All overlapping n-character substrings of text."""
    return [text[i : i + n] for i in range(len(text) - n + 1)]


class NgramTable:
    """Add-one smoothed log10 probabilities of letter n-grams, counted over a word list.

    Each word in the list counts once (word types, not word frequencies). The vocabulary is all
    26**n letter n-grams, so an n-gram that never appears still gets a small probability.
    """

    def __init__(self, words: frozenset[str], n: int) -> None:
        self.n = n
        self.counts = Counter(gram for word in words for gram in ngrams(word, n))
        self.denominator = sum(self.counts.values()) + 26**n
        self.unseen_logp = math.log10(1 / self.denominator)

    def logp(self, gram: str) -> float:
        """log10 probability of one n-gram (n-grams with non-letters count as unseen)."""
        return math.log10((self.counts.get(gram, 0) + 1) / self.denominator)

    def mean_logp(self, label: str) -> float:
        """Mean log10 probability over the label's n-grams; unseen value if it has none."""
        grams = ngrams(label, self.n)
        if not grams:
            return self.unseen_logp
        return sum(self.logp(g) for g in grams) / len(grams)

    def unseen_ratio(self, label: str) -> float:
        """Share of the label's n-grams never seen in the word list; 1.0 if it has none."""
        grams = ngrams(label, self.n)
        if not grams:
            return 1.0
        return sum(1 for g in grams if g not in self.counts) / len(grams)


WORDS: frozenset[str] = load_wordlist()
MAX_SPLIT_WORD_LEN: int = max(len(w) for w in WORDS)
BIGRAMS = NgramTable(WORDS, 2)
TRIGRAMS = NgramTable(WORDS, 3)


# ---------------------------------------------------------------------------
# Dictionary split
# ---------------------------------------------------------------------------


def split_into_words(
    label: str,
    words: frozenset[str] = WORDS,
    min_len: int = MIN_SPLIT_WORD_LEN,
    max_len: int = MAX_SPLIT_WORD_LEN,
) -> tuple[list[str], int]:
    """Split a label into dictionary words, covering as many letters as possible.

    Non-letters (digits, hyphens) separate the label into parts. Each part is split with dynamic
    programming: best[i] is the best split of the first i letters, scored as
    (letters covered, -words used), so ties go to the split with fewer words.
    Returns (words used in order, length of the longest dictionary word found anywhere).
    """
    found: list[str] = []
    longest = 0
    for part in _NON_LETTERS.split(label):
        n = len(part)
        # best[i] = (covered letters, -number of words, words used)
        best: list[tuple[int, int, list[str]]] = [(0, 0, [])] * (n + 1)
        for end in range(1, n + 1):
            best[end] = best[end - 1]  # option 1: letter end-1 is left uncovered
            for start in range(max(0, end - max_len), end - min_len + 1):
                piece = part[start:end]
                if piece in words:
                    longest = max(longest, len(piece))
                    covered, neg_count, used = best[start]
                    candidate = (covered + len(piece), neg_count - 1, used + [piece])
                    if candidate[:2] > best[end][:2]:
                        best[end] = candidate
        found.extend(best[n][2])
    return found, longest


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------


def shannon_entropy(text: str) -> float:
    """Shannon entropy in bits of the character distribution of text (0 for empty text)."""
    total = len(text)
    return sum((c / total) * math.log2(total / c) for c in Counter(text).values())


def longest_run(text: str, chars: frozenset[str]) -> int:
    """Length of the longest run of consecutive characters that are all in chars."""
    longest = current = 0
    for ch in text:
        current = current + 1 if ch in chars else 0
        longest = max(longest, current)
    return longest


def label_features(label: str) -> list[float]:
    """Compute FEATURE_NAMES (in order) for an already-extracted second-level label."""
    if not label:
        raise ValueError("Empty second-level label: cannot extract features")

    length = len(label)
    letters = [ch for ch in label if ch in LETTERS]
    vowels = sum(1 for ch in letters if ch in VOWELS)
    digits = sum(1 for ch in label if ch in DIGITS)
    transitions = sum(
        1
        for a, b in zip(label, label[1:], strict=False)
        if (a in LETTERS and b in DIGITS) or (a in DIGITS and b in LETTERS)
    )
    split, longest_word = split_into_words(label)
    covered = sum(len(w) for w in split)

    values = {
        "length": length,
        "digit_ratio": digits / length,
        "vowel_ratio": vowels / len(letters) if letters else 0.0,
        "hyphen_count": label.count("-"),
        "entropy": shannon_entropy(label),
        "unique_char_ratio": len(set(label)) / length,
        "longest_consonant_run": longest_run(label, LETTERS - VOWELS),
        "digit_letter_transitions": transitions,
        "bigram_mean_logfreq": BIGRAMS.mean_logp(label),
        "trigram_mean_logfreq": TRIGRAMS.mean_logp(label),
        "bigram_unseen_ratio": BIGRAMS.unseen_ratio(label),
        "dict_coverage": covered / len(letters) if letters else 0.0,
        "dict_word_count": len(split),
        "longest_dict_word_ratio": longest_word / length,
        "is_dict_word": 1 if label in WORDS else 0,
    }
    return [float(values[name]) for name in FEATURE_NAMES]


def extract_features(domain: str) -> list[float]:
    """Normalize a raw domain, take its second-level label, and return its features.

    The output has the same order as FEATURE_NAMES. Raises ValueError if the domain has no
    second-level label (for example an empty string or a bare suffix like 'co.uk').
    """
    return label_features(second_level_label(domain))


def feature_frame(domain: str) -> pd.DataFrame:
    """One-row DataFrame of extract_features(domain) with FEATURE_NAMES columns (v1).

    This is the model input format used in training (src.train passes df[FEATURE_NAMES]), so
    scikit-learn sees the same column names and the logreg pipeline can select its subset.
    """
    return pd.DataFrame([extract_features(domain)], columns=FEATURE_NAMES)


# ---------------------------------------------------------------------------
# Feature sets (versions)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureSet:
    """A named feature set: its column names and how to compute them from a second-level label.

    monotonic_cst: per column, +1 (P(dga) may only rise with the value), -1 or 0 (free); None for
    no constraints. It belongs to the feature set, and src.retrain passes it to the model.
    """

    names: tuple[str, ...]
    compute: Callable[[str], list[float]]
    monotonic_cst: tuple[int, ...] | None = None


# ---------------------------------------------------------------------------
# Hyphen-safe candidates (F2): v1 reads a hyphen as a strong benign signal, so one inserted hyphen
# hides a detected DGA domain. These compute the v1 features on the label with its hyphens
# removed, so inserting hyphens cannot change them. v1 itself is unchanged.
# ---------------------------------------------------------------------------

HYPHEN_FREE_NAMES: tuple[str, ...] = tuple(n for n in FEATURE_NAMES if n != "hyphen_count")


def hyphen_free_features(label: str) -> list[float]:
    """Option B: the 14 v1 features other than hyphen_count, on the label without hyphens."""
    values = dict(zip(FEATURE_NAMES, label_features(label.replace("-", "")), strict=True))
    return [values[name] for name in HYPHEN_FREE_NAMES]


def hyphen_safe_features(label: str) -> list[float]:
    """Option D: option B plus hyphen_count of the original label (last column)."""
    return [*hyphen_free_features(label), float(label.count("-"))]


HYPHEN_FREE_SET = FeatureSet(names=HYPHEN_FREE_NAMES, compute=hyphen_free_features)
# hyphen_count may only raise P(dga): a hyphen can never make a domain look more benign.
HYPHEN_SAFE_SET = FeatureSet(
    names=(*HYPHEN_FREE_NAMES, "hyphen_count"),
    compute=hyphen_safe_features,
    monotonic_cst=(*(0 for _ in HYPHEN_FREE_NAMES), 1),
)


DEFAULT_FEATURE_VERSION = "v1"
# v2 = option D of scripts/explore_hyphen_options.py, chosen by its declared rule
# (reports/explore/hyphen_options.json): the 14 v1 features on the label without hyphens, plus
# hyphen_count with an increasing monotonic constraint. Retraining uses it from F6 on
# (config.RETRAIN_FEATURE_VERSION).
FEATURE_SETS: dict[str, FeatureSet] = {
    "v1": FeatureSet(names=tuple(FEATURE_NAMES), compute=label_features),
    "v2": HYPHEN_SAFE_SET,
}


class UnknownFeatureVersionError(ValueError):
    """No feature set is registered under this version."""


def feature_set(version: str) -> FeatureSet:
    try:
        return FEATURE_SETS[version]
    except KeyError:
        known = ", ".join(sorted(FEATURE_SETS))
        raise UnknownFeatureVersionError(
            f"unknown feature version {version!r} (known: {known})"
        ) from None


def features_for_labels(
    labels: Iterable[str], version: str = DEFAULT_FEATURE_VERSION
) -> pd.DataFrame:
    """Feature frame of one version for a column of second-level labels (one row per label)."""
    fs = feature_set(version)
    return pd.DataFrame([fs.compute(label) for label in labels], columns=list(fs.names))


def features_for_domain(domain: str, version: str = DEFAULT_FEATURE_VERSION) -> pd.DataFrame:
    """One-row feature frame of one version for a raw domain (normalized first)."""
    return features_for_labels([second_level_label(domain)], version)


def model_input(rows: pd.DataFrame, version: str) -> pd.DataFrame:
    """A model's input columns for processed rows (which carry an sld column and v1 columns).

    v1 uses the stored columns, so nothing is recomputed; any other version is computed from the
    sld column. The rows themselves are never changed.
    """
    fs = feature_set(version)
    if version == DEFAULT_FEATURE_VERSION:
        return rows[list(fs.names)]
    return features_for_labels(rows["sld"], version).set_axis(rows.index)


def wordlist_sha256(words: Iterable[str] = WORDS) -> str:
    """SHA-256 of the parsed word list: the sorted words joined by "\\n", UTF-8.

    Hashing the parsed words (not the file bytes) gives the same value on a CRLF checkout
    (Windows) and an LF one (Docker, CI).
    """
    return hashlib.sha256("\n".join(sorted(words)).encode("utf-8")).hexdigest()


WORDLIST_SHA256: str = wordlist_sha256()
