"""Tests for scripts/rounds_summary.py: synthetic round reports in both formats, and the real
committed reports. The script reads only committed reports, never processed data, models or MLflow.
"""

import builtins
import json
import shutil
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd
import pytest

from scripts import rounds_summary as rs
from src import config

HELD = config.HELD_OUT_FAMILIES
CONTROLS = sorted(config.PHASE_IN_CONTROL_FAMILIES)


def recalls(base: float, **overrides: float) -> dict[str, float]:
    values = {family: base for family in HELD}
    values.update(overrides)
    return {**values, "benign": 0.9}


def legacy_report() -> dict:
    """Shaped like round_1_rejected.json (26 Nov): no kind, attempt, models or robustness."""
    metrics = {
        "seen_f1": 0.885033,
        "false_positive_rate": 0.123485,
        "new_family_recall": 0.872666,
        "prior_family_recall": None,
        "per_family_recall": recalls(0.9, matsnu=0.872666),
    }
    return {
        "round": 1,
        "new_families": ["matsnu"],
        "prior_families": [],
        "promote": False,
        "applied": False,
        "dry_run": False,
        "champion": {"version": "20261105_062411"},
        "decision": {
            "failed": ["false_positive_rate"],
            "metrics": {
                "champion": {"per_family_recall": recalls(1.0, matsnu=0.056027)},
                "challenger": metrics,
            },
        },
    }


def current_report(
    kind: str,
    attempt: str,
    new: list[str],
    champion: str,
    promoted: str | None,
    matsnu: float,
    threshold: float = 0.559,
) -> dict:
    robust = {"by_k": {k: {"still_detected": 1.0} for k in ("1", "2", "3")}}
    report = {
        "round": 1 if new else 0,
        "kind": kind,
        "attempt": attempt,
        "new_families": new,
        "prior_families": [],
        "promote": promoted is not None,
        "applied": promoted is not None,
        "dry_run": False,
        "champion": {"version": champion},
        "threshold_selection": {"mode": "target_fpr", "threshold": threshold},
        "decision": {
            "failed": [] if promoted else ["false_positive_rate"],
            "models": {"challenger": {"feature_version": "v2", "threshold": threshold}},
            "metrics": {
                "champion": {"per_family_recall": recalls(0.5)},
                "challenger": {
                    "seen_f1": 0.875,
                    "false_positive_rate": 0.0916,
                    "new_family_recall": matsnu if new else 0.0,
                    "per_family_recall": recalls(0.95, matsnu=matsnu),
                    "hyphen_robustness": robust,
                },
            },
        },
    }
    if promoted:
        report["model"] = {"version": promoted}
    return report


@pytest.fixture
def reports(tmp_path: Path) -> Path:
    folder = tmp_path / "retrain"
    folder.mkdir()
    write = {
        "round_1_rejected.json": legacy_report(),
        "baseline_run200.json": current_report(
            "robustness_baseline", "run200", [], "20261105_062411", "20261201_150226", 0.19
        ),
        "round_1_run300.json": current_report(
            "phase_in", "run300", ["matsnu"], "20261201_150226", "20261201_163259", 0.68, 0.58945
        ),
        "hgb_param_search.json": {"not": "a round"},
    }
    for name, data in write.items():
        (folder / name).write_text(json.dumps(data), encoding="utf-8")
    return folder


@pytest.fixture
def eval_report(tmp_path: Path) -> Path:
    rows = {family: 100 for family in HELD}
    rows["banjori"] = 300  # weights the pooled control recall
    path = tmp_path / "eval_frozen.json"
    path.write_text(json.dumps({"rows_per_family": rows}), encoding="utf-8")
    return path


def test_rounds_are_ordered_labelled_and_track_production(reports: Path, eval_report: Path) -> None:
    summary = rs.build_summary(reports, eval_report)
    labels = [r["label"] for r in summary["rounds"]]
    assert labels == [
        "round 1 (matsnu), 26 Nov, rejected",
        "robustness baseline, 1 Dec",
        "round 1 (matsnu), 1 Dec",
    ]
    assert [r["production_after"] for r in summary["rounds"]] == [
        "20261105_062411",  # the rejected round left M1 in production
        "20261201_150226",
        "20261201_163259",
    ]
    assert summary["production_model"] == "20261201_163259"
    assert [c["rejected"] for c in summary["columns"]] == [False, True, False, False]


def test_legacy_and_current_formats(reports: Path, eval_report: Path) -> None:
    legacy, baseline, matsnu = rs.build_summary(reports, eval_report)["rounds"]
    assert (legacy["kind"], legacy["threshold"], legacy["feature_version"]) == (
        "phase_in",
        0.5,
        "v1",
    )
    assert legacy["still_detected"] is None and legacy["decision"] == "REJECT"
    assert legacy["failed"] == ["false_positive_rate"]
    assert baseline["kind"] == "robustness_baseline" and baseline["new_family_recall"] is None
    assert baseline["still_detected"] == {"1": 1.0, "2": 1.0, "3": 1.0}
    assert (matsnu["threshold"], matsnu["feature_version"]) == (0.58945, "v2")
    assert matsnu["new_family_recall"] == 0.68


def test_per_family_recall_and_pooled_controls(reports: Path, eval_report: Path) -> None:
    summary = rs.build_summary(reports, eval_report)
    by_family = {f["family"]: f for f in summary["families"]}
    assert [f["family"] for f in summary["families"]] == [*rs.PHASE_IN_FAMILIES, *CONTROLS]
    assert by_family["matsnu"]["recall"] == [0.056, 0.8727, 0.19, 0.68]  # M1 then each round
    assert by_family["matsnu"]["phased_in_by"] == "round 1 (matsnu), 1 Dec"
    assert by_family["nymaim"]["phased_in_by"] is None
    assert by_family["banjori"]["group"] == "control"
    # pooled over the control families' rows: all equal here, so the pooled value is that value
    assert summary["control_pooled"]["recall"] == [1.0, 0.9, 0.95, 0.95]
    assert summary["control_pooled"]["rows"] == 100 * (len(CONTROLS) - 1) + 300


def test_pooled_recall_weights_by_rows() -> None:
    # (0.5 * 300 + 1.0 * 100) / 400 = 0.625
    assert rs.pooled({"a": 0.5, "b": 1.0}, ["a", "b"], {"a": 300, "b": 100}) == 0.625


def test_order_does_not_depend_on_the_file_listing(
    reports: Path, eval_report: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    first = rs.build_summary(reports, eval_report)
    listed = rs.report_files
    monkeypatch.setattr(rs, "report_files", lambda folder: list(reversed(listed(folder))))
    assert rs.build_summary(reports, eval_report) == first


@pytest.mark.parametrize(
    ("name", "change", "message"),
    [
        (
            "round_2_local-20261201T120000Z.json",
            {"attempt": "local-20261201T120000Z"},
            "not a real",
        ),
        ("round_2_run400.json", {"dry_run": True}, "dry run"),
        ("round_9_old.json", {"attempt": None}, "not a known legacy report"),
    ],
)
def test_local_attempts_dry_runs_and_unknown_legacy_reports_are_refused(
    reports: Path, eval_report: Path, name: str, change: dict, message: str
) -> None:
    report = current_report("phase_in", "run400", ["nymaim"], "x", None, 0.5)
    report.update(change)
    if change.get("attempt", "") is None:
        del report["attempt"]
    (reports / name).write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(rs.SummaryError, match=message):
        rs.build_summary(reports, eval_report)


def test_outputs_are_deterministic_and_the_svg_is_valid(
    reports: Path, eval_report: Path, tmp_path: Path
) -> None:
    rs.write_summary(reports, tmp_path / "one", eval_report)
    rs.write_summary(reports, tmp_path / "two", eval_report)
    for name in ("summary.json", "summary.md", "summary.svg"):
        assert (tmp_path / "one" / name).read_bytes() == (tmp_path / "two" / name).read_bytes()
    root = ET.fromstring((tmp_path / "one" / "summary.svg").read_text(encoding="utf-8"))
    ns = "{http://www.w3.org/2000/svg}"
    lines = root.findall(f"{ns}polyline")
    assert [line.get("data-series") for line in lines] == [rs.CONTROL_LABEL, *rs.PHASE_IN_FAMILIES]
    # lines join only the models that went live: M1, baseline, matsnu round (3 of 4 columns)
    assert all(len(line.get("points").split()) == 3 for line in lines)
    circles = root.findall(f"{ns}circle")
    assert len(circles) == len(lines) * 4
    hollow = [c for c in circles if c.get("fill") == "var(--surface)"]
    assert len(hollow) == len(lines)  # the rejected column, one per series
    assert root.find(f"{ns}title").text.startswith("Recall per held-out family")
    md = (tmp_path / "one" / "summary.md").read_text(encoding="utf-8")
    assert "| 1 | round 1 (matsnu), 26 Nov, rejected |" in md
    assert "#1*" in md and "In production now: `20261201_163259`." in md


def test_reads_only_committed_reports(
    reports: Path, eval_report: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    opened: list[str] = []
    real_open, real_read_text = builtins.open, Path.read_text

    def guard(path) -> None:
        opened.append(str(path))
        forbidden = ("processed", "models", "mlflow", ".joblib", ".parquet")
        assert not any(part in str(path) for part in forbidden), path

    def open_(file, *args, **kwargs):
        guard(file)
        return real_open(file, *args, **kwargs)

    def read_text(self, *args, **kwargs):
        guard(self)
        return real_read_text(self, *args, **kwargs)

    def no_parquet(*args, **kwargs):
        raise AssertionError("the summary must not read processed data")

    monkeypatch.setattr(builtins, "open", open_)
    monkeypatch.setattr(Path, "read_text", read_text)
    monkeypatch.setattr(pd, "read_parquet", no_parquet)
    rs.build_summary(reports, eval_report)
    assert any("baseline_run200.json" in p for p in opened)


def test_the_real_committed_reports(tmp_path: Path) -> None:
    """All committed real rounds so far: round 1 (26 Nov, rejected), baseline, round 1 (1 Dec)."""
    copy = tmp_path / "retrain"
    shutil.copytree(config.RETRAIN_REPORTS_DIR, copy)
    summary = rs.write_summary(copy, tmp_path / "out")
    labels = [r["label"] for r in summary["rounds"]]
    assert labels[:3] == [
        "round 1 (matsnu), 26 Nov, rejected",
        "robustness baseline, 1 Dec",
        "round 1 (matsnu), 1 Dec",
    ]
    first, baseline, matsnu = summary["rounds"][:3]
    assert (first["decision"], first["false_positive_rate"]) == ("REJECT", 0.1235)
    assert (baseline["promoted_model"], baseline["threshold"]) == ("20261201_150226", 0.559)
    assert baseline["still_detected"] == {"1": 1.0, "2": 1.0, "3": 1.0}
    assert (matsnu["promoted_model"], matsnu["new_family_recall"]) == ("20261201_163259", 0.6757)
    production = json.loads(config.PRODUCTION_MODEL_POINTER.read_text(encoding="utf-8"))
    assert summary["production_model"] == production["version"]
    assert summary["m1_model"] == "20261105_062411"
    ET.fromstring((tmp_path / "out" / "summary.svg").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("round 2 (nymaim, simda), 1 Dec", ("round 2 (nymaim, simda)", "1 Dec")),
        ("round 1 (matsnu), 26 Nov, rejected", ("round 1 (matsnu)", "26 Nov, rejected")),
        ("robustness baseline, 1 Dec", ("robustness baseline", "1 Dec")),
        ("M1", ("M1", "")),
    ],
)
def test_axis_labels_keep_the_family_list_on_the_first_line(
    label: str, expected: tuple[str, str]
) -> None:
    assert rs.axis_lines(label) == expected
