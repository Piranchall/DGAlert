r"""Evidently data-drift report on the 15 features (F12), run in .venv-drift:

    .venv-drift\Scripts\python -m scripts.evidently_drift

Runs in its own environment (requirements-drift.txt, .venv-drift): evidently 0.7.23 does not
import with the API's pandas 3.1. Needs data/processed/ (python -m src.prepare_data).

- Reference: 5,000 rows of train (random_state=0).
- Scenario "normal": 5,000 rows of test_seen (random_state=0), the same families as training.
- Scenario "new_families": 2,500 benign rows and 2,500 matsnu, nymaim or simda rows of
  test_future (random_state=0), families the reference never contains.

For each scenario, Report([DataDriftPreset()]) compares the scenario's feature distributions with
the reference's, column by column (Evidently picks each column's test and threshold). Writes
reports/drift/evidently_<scenario>.html and reports/drift/evidently_summary.json (drifted column
count and share, and each column's score, method and verdict).

Offline only: the live service's drift signal is the PSI in /stats. Everything above main() is
plain pandas, so it imports (and is tested) in the main environment too; src.config is standard
library only, and the feature names are written out here instead of importing src.features
(which needs tldextract). tests/test_evidently_drift.py checks they equal FEATURE_NAMES.
"""

import json
from pathlib import Path
from typing import Any

import pandas as pd

from src import config

# The 15 v1 feature columns stored in the processed splits, in order (= src.features.FEATURE_NAMES).
FEATURE_COLUMNS: tuple[str, ...] = (
    "length",
    "digit_ratio",
    "vowel_ratio",
    "hyphen_count",
    "entropy",
    "unique_char_ratio",
    "longest_consonant_run",
    "digit_letter_transitions",
    "bigram_mean_logfreq",
    "trigram_mean_logfreq",
    "bigram_unseen_ratio",
    "dict_coverage",
    "dict_word_count",
    "longest_dict_word_ratio",
    "is_dict_word",
)
META_COLUMNS: tuple[str, ...] = ("domain", "sld", "family", "label")
NEW_FAMILIES: tuple[str, ...] = ("matsnu", "nymaim", "simda")
REFERENCE_ROWS = 5000
SCENARIO_ROWS = 5000
RANDOM_STATE = 0
SCENARIOS: tuple[str, ...] = ("normal", "new_families")
OUT_DIR: Path = config.REPORTS_DIR / "drift"
SUMMARY_PATH: Path = OUT_DIR / "evidently_summary.json"


def check_columns(df: pd.DataFrame, name: str) -> None:
    """The split must hold exactly the metadata columns and FEATURE_COLUMNS, in that order."""
    features = tuple(c for c in df.columns if c not in META_COLUMNS)
    if features != FEATURE_COLUMNS:
        raise ValueError(f"{name}: feature columns {features} differ from {FEATURE_COLUMNS}")


def build_frames(
    train: pd.DataFrame, test_seen: pd.DataFrame, test_future: pd.DataFrame
) -> dict[str, pd.DataFrame]:
    """The reference and the two scenarios, each with only FEATURE_COLUMNS (index reset)."""
    for name, df in (("train", train), ("test_seen", test_seen), ("test_future", test_future)):
        check_columns(df, name)
    half = SCENARIO_ROWS // 2
    benign = test_future[test_future["label"] == "benign"].sample(half, random_state=RANDOM_STATE)
    new = test_future[test_future["family"].isin(NEW_FAMILIES)].sample(
        half, random_state=RANDOM_STATE
    )
    frames = {
        "reference": train.sample(REFERENCE_ROWS, random_state=RANDOM_STATE),
        "normal": test_seen.sample(SCENARIO_ROWS, random_state=RANDOM_STATE),
        "new_families": pd.concat([benign, new]),
    }
    return {k: v[list(FEATURE_COLUMNS)].reset_index(drop=True) for k, v in frames.items()}


def scenario_summary(columns: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Drifted count and share over FEATURE_COLUMNS, from {column: {score, method, drifted}}."""
    missing = set(FEATURE_COLUMNS) - set(columns)
    if missing:
        raise ValueError(f"no drift result for {sorted(missing)}")
    drifted = sum(bool(columns[c]["drifted"]) for c in FEATURE_COLUMNS)
    return {
        "columns": len(FEATURE_COLUMNS),
        "drifted_columns": drifted,
        "drifted_share": round(drifted / len(FEATURE_COLUMNS), 4),
        "per_column": {c: columns[c] for c in FEATURE_COLUMNS},
    }


def column_drifted(method: str, score: float, threshold: float) -> bool:
    """Evidently's verdict for one column: a p-value test drifts when the p-value is below the
    threshold, a distance (Wasserstein, Jensen-Shannon, ...) when it reaches the threshold."""
    return score < threshold if "p_value" in method else score >= threshold


def parse_result(result: dict[str, Any]) -> dict[str, Any]:
    """Scenario summary from Snapshot.dict() of Report([DataDriftPreset()]).

    Reads each column's ValueDrift metric (method, threshold, score) and checks the drifted count
    against Evidently's own DriftedColumnsCount metric.
    """
    columns: dict[str, dict[str, Any]] = {}
    reported_count = None
    for metric in result["metrics"]:
        kind = metric["config"]["type"]
        if kind.endswith(":DriftedColumnsCount"):
            reported_count = int(metric["value"]["count"])
        elif kind.endswith(":ValueDrift"):
            config_ = metric["config"]
            score = float(metric["value"])
            columns[config_["column"]] = {
                "method": config_["method"],
                "threshold": config_["threshold"],
                "score": round(score, 6),
                "drifted": column_drifted(config_["method"], score, config_["threshold"]),
            }
    summary = scenario_summary(columns)
    if reported_count is None or reported_count != summary["drifted_columns"]:
        raise ValueError(
            f"drifted columns {summary['drifted_columns']} differ from Evidently's "
            f"DriftedColumnsCount {reported_count}"
        )
    return summary


def load_splits() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:  # pragma: no cover
    paths = (config.TRAIN_PATH, config.TEST_SEEN_PATH, config.TEST_FUTURE_PATH)
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"missing {missing}: run python -m src.prepare_data first")
    return tuple(pd.read_parquet(p) for p in paths)


def main() -> None:  # pragma: no cover - needs .venv-drift and data/processed
    import evidently
    from evidently import Report  # here, not at the top: the main environment has no evidently
    from evidently.presets import DataDriftPreset

    frames = build_frames(*load_splits())
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    scenarios = {}
    for name in SCENARIOS:
        snapshot = Report([DataDriftPreset()]).run(
            current_data=frames[name], reference_data=frames["reference"]
        )
        snapshot.save_html(str(OUT_DIR / f"evidently_{name}.html"))
        scenarios[name] = {"rows": len(frames[name]), **parse_result(snapshot.dict())}
        print(
            f"{name}: {scenarios[name]['drifted_columns']} of {len(FEATURE_COLUMNS)} "
            f"columns drifted (share {scenarios[name]['drifted_share']})"
        )
    summary = {
        "description": (
            "Evidently Report([DataDriftPreset()]) on the 15 features: each scenario against "
            "the reference. Written by scripts/evidently_drift.py; offline, not a gate decision."
        ),
        "evidently_version": evidently.__version__,
        "random_state": RANDOM_STATE,
        "reference": {"split": "train", "rows": len(frames["reference"])},
        "scenarios": {
            "normal": {"split": "test_seen", **scenarios["normal"]},
            "new_families": {
                "split": "test_future",
                "benign_rows": SCENARIO_ROWS // 2,
                "dga_families": list(NEW_FAMILIES),
                "dga_rows": SCENARIO_ROWS // 2,
                **scenarios["new_families"],
            },
        },
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {SUMMARY_PATH.relative_to(config.ROOT_DIR)} and the two HTML reports")


if __name__ == "__main__":  # pragma: no cover
    main()
