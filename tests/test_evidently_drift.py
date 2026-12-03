"""scripts/evidently_drift.py without evidently: the feature columns, the frames and the summary."""

import ast

import numpy as np
import pandas as pd
import pytest

from scripts import evidently_drift as ed
from src.features import FEATURE_NAMES


def test_feature_columns_are_the_model_features():
    assert tuple(FEATURE_NAMES) == ed.FEATURE_COLUMNS
    assert len(ed.FEATURE_COLUMNS) == 15


def test_module_level_imports_work_in_the_drift_env():
    """Only pandas and the standard-library src.config at module level: no evidently (imported
    inside main) and no src.features (which needs tldextract, absent from .venv-drift)."""
    path = ed.config.ROOT_DIR / "scripts" / "evidently_drift.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    modules = set()
    for node in tree.body:  # module level only
        if isinstance(node, ast.Import):
            modules |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            modules |= {node.module} | {f"{node.module}.{a.name}" for a in node.names}
    assert not {m for m in modules if m.startswith("evidently")}
    assert not {m for m in modules if m.startswith("src.") and m != "src.config"}


def split(rows: int, families: list[str], seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    family = [families[i % len(families)] for i in range(rows)]
    df = pd.DataFrame(
        {
            "domain": [f"d{seed}-{i}.com" for i in range(rows)],
            "sld": [f"d{seed}-{i}" for i in range(rows)],
            "family": family,
            "label": ["benign" if f == "benign" else "dga" for f in family],
        }
    )
    for name in ed.FEATURE_COLUMNS:
        df[name] = rng.random(rows)
    return df


@pytest.fixture(scope="module")
def splits():
    train = split(6000, ["benign", "locky", "ramnit"], 1)
    test_seen = split(6000, ["benign", "locky"], 2)
    test_future = split(18000, ["benign", "matsnu", "nymaim", "simda", "dyre", "banjori"], 3)
    return train, test_seen, test_future


def test_frames_sizes_and_columns(splits):
    frames = ed.build_frames(*splits)
    assert set(frames) == {"reference", "normal", "new_families"}
    for frame in frames.values():
        assert list(frame.columns) == list(ed.FEATURE_COLUMNS)
        assert len(frame) == 5000
        assert list(frame.index) == list(range(5000))


def test_new_families_are_half_benign_half_matsnu_nymaim_simda(splits):
    _, _, test_future = splits
    frame = ed.build_frames(*splits)["new_families"]
    rows = test_future.set_index("length").loc[frame["length"]]  # random floats identify rows
    assert (rows["label"] == "benign").sum() == 2500
    dga = rows[rows["label"] == "dga"]
    assert len(dga) == 2500
    assert set(dga["family"]) == set(ed.NEW_FAMILIES)


def test_reference_and_normal_come_from_train_and_test_seen(splits):
    train, test_seen, _ = splits
    frames = ed.build_frames(*splits)
    assert frames["reference"]["length"].isin(train["length"]).all()
    assert frames["normal"]["length"].isin(test_seen["length"]).all()


def test_frames_are_deterministic(splits):
    first, second = ed.build_frames(*splits), ed.build_frames(*splits)
    for name in first:
        pd.testing.assert_frame_equal(first[name], second[name])


def test_unexpected_columns_are_rejected(splits):
    train, test_seen, test_future = splits
    with pytest.raises(ValueError, match="train: feature columns"):
        ed.build_frames(train.drop(columns="is_dict_word"), test_seen, test_future)


def test_scenario_summary_counts_drifted_columns():
    columns = {
        name: {"score": 0.5, "method": "Wasserstein distance (normed)", "drifted": i < 3}
        for i, name in enumerate(ed.FEATURE_COLUMNS)
    }
    summary = ed.scenario_summary(columns)
    assert summary["columns"] == 15
    assert summary["drifted_columns"] == 3
    assert summary["drifted_share"] == 0.2
    assert list(summary["per_column"]) == list(ed.FEATURE_COLUMNS)


@pytest.mark.parametrize(
    ("method", "score", "drifted"),
    [
        ("Wasserstein distance (normed)", 0.152, True),
        ("Wasserstein distance (normed)", 0.1, True),  # a distance drifts at the threshold
        ("Wasserstein distance (normed)", 0.057, False),
        ("Jensen-Shannon distance", 0.006, False),
        ("K-S p_value", 0.01, True),  # a p-value drifts below the threshold
        ("K-S p_value", 0.05, False),
    ],
)
def test_column_drifted(method, score, drifted):
    threshold = 0.05 if "p_value" in method else 0.1
    assert ed.column_drifted(method, score, threshold) is drifted


def evidently_result(drifted: set[str], reported: int) -> dict:
    """The shape of Snapshot.dict() for Report([DataDriftPreset()]) in evidently 0.7.23."""
    metrics = [
        {
            "metric_name": "DriftedColumnsCount(drift_share=0.5)",
            "config": {"type": "evidently:metric_v2:DriftedColumnsCount", "drift_share": 0.5},
            "value": {"count": float(reported), "share": reported / 15},
        }
    ]
    for name in ed.FEATURE_COLUMNS:
        method = (
            "Jensen-Shannon distance" if name == "is_dict_word" else "Wasserstein distance (normed)"
        )
        metrics.append(
            {
                "config": {
                    "type": "evidently:metric_v2:ValueDrift",
                    "column": name,
                    "method": method,
                    "threshold": 0.1,
                },
                "value": 0.3 if name in drifted else 0.02,
            }
        )
    return {"metrics": metrics, "tests": []}


def test_parse_result_reads_each_column():
    summary = ed.parse_result(evidently_result({"length", "entropy"}, reported=2))
    assert summary["drifted_columns"] == 2
    assert summary["per_column"]["length"] == {
        "method": "Wasserstein distance (normed)",
        "threshold": 0.1,
        "score": 0.3,
        "drifted": True,
    }
    assert summary["per_column"]["is_dict_word"]["drifted"] is False


def test_parse_result_checks_evidently_count():
    with pytest.raises(ValueError, match="DriftedColumnsCount 3"):
        ed.parse_result(evidently_result({"length", "entropy"}, reported=3))


def test_committed_summary_matches_the_expected_counts():
    import json

    summary = json.loads(ed.SUMMARY_PATH.read_text(encoding="utf-8"))
    scenarios = summary["scenarios"]
    assert scenarios["normal"]["drifted_columns"] == 0
    assert scenarios["new_families"]["drifted_columns"] == 13
    assert scenarios["new_families"]["dga_families"] == list(ed.NEW_FAMILIES)
    for scenario in scenarios.values():
        assert list(scenario["per_column"]) == list(ed.FEATURE_COLUMNS)
        drifted = sum(c["drifted"] for c in scenario["per_column"].values())
        assert drifted == scenario["drifted_columns"]
    for name in ("normal", "new_families"):
        assert (ed.OUT_DIR / f"evidently_{name}.html").exists()


def test_scenario_summary_needs_every_column():
    with pytest.raises(ValueError, match="no drift result"):
        ed.scenario_summary({"length": {"score": 0.0, "method": "x", "drifted": False}})
