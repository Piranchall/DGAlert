"""scripts/check_drift_alert.py: the drift-alert decision, the job summary and the issue body."""

import json

import pytest

from scripts import check_drift_alert as cda

REFERENCE = {"source": "validation split, benign rows", "rows": 7582, "flag_rate": 0.1058}


def stats(**drift) -> dict:
    base = {
        "count": 500,
        "window": 500,
        "flag_rate": 0.498,
        "psi": 1.3791,
        "alert": True,
        "min_predictions": 200,
        "psi_alert": 0.2,
        "psi_clear": 0.1,
        "reference": REFERENCE,
    }
    return {"requests_total": 600, "drift": {**base, **drift}}


def test_alert_only_when_drift_alert_is_true():
    assert cda.is_alert(stats()) is True
    assert cda.is_alert(stats(alert=False)) is False
    assert cda.is_alert(stats(alert="true")) is False  # only the JSON boolean counts
    assert cda.is_alert({"requests_total": 1}) is False
    assert cda.is_alert({"drift": None}) is False


@pytest.mark.parametrize(
    ("drift", "expected"),
    [
        ({}, "**Drift alert ON**: PSI 1.3791 over the last 500 predictions."),
        ({"alert": False, "psi": 0.0579, "count": 250}, "No alert: PSI 0.0579 over the last 250"),
        (
            {"alert": False, "psi": None, "count": 3},
            "3 predictions in the window, fewer than the 200",
        ),
        ({"alert": False, "reference": None}, "no drift reference, so the alert can never fire"),
    ],
)
def test_status_line(drift, expected):
    assert expected in cda.status_line(stats(**drift))


def test_status_line_without_drift_block():
    assert "does not report drift" in cda.status_line({})


def test_summary_has_the_numbers():
    text = cda.summary(stats(), "https://example.test")
    assert text.startswith("## Drift check: https://example.test")
    for value in ("| PSI | 1.3791 |", "| Predictions in the window | 500 |", "| Alert | True |"):
        assert value in text
    assert "| Reference flag rate | 0.1058 |" in text


def test_summary_without_reference_shows_na():
    assert "| Reference flag rate | n/a |" in cda.summary(stats(reference=None), "u")


def test_issue_body_mentions_both_members_and_the_runbook():
    body = cda.issue_body(stats(), "https://example.test", "https://run")
    assert body.rstrip().endswith("cc @Piranchall @hmazhar008")
    assert "Workflow run: https://run" in body
    assert "When the drift alert fires" in body


def run_main(tmp_path, monkeypatch, payload):
    path = tmp_path / "stats.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    summary, output = tmp_path / "summary.md", tmp_path / "output.txt"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    body = tmp_path / "issue_body.md"
    code = cda.main([str(path), "--url", "https://example.test", "--body-file", str(body)])
    return code, summary.read_text(encoding="utf-8"), output.read_text(encoding="utf-8"), body


def test_main_on_alert_writes_output_summary_and_body(tmp_path, monkeypatch):
    code, summary, output, body = run_main(tmp_path, monkeypatch, stats())
    assert code == 0  # the workflow fails the run itself, after opening the issue
    assert output == "alert=true\n"
    assert "Drift alert ON" in summary
    assert "cc @Piranchall @hmazhar008" in body.read_text(encoding="utf-8")


def test_main_without_alert_writes_no_body(tmp_path, monkeypatch):
    code, summary, output, body = run_main(tmp_path, monkeypatch, stats(alert=False, psi=0.05))
    assert code == 0
    assert output == "alert=false\n"
    assert "No alert" in summary
    assert not body.exists()


def test_main_prints_summary_outside_actions(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
    path = tmp_path / "stats.json"
    path.write_text(json.dumps(stats(alert=False, psi=0.05)), encoding="utf-8")
    assert cda.main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "## Drift check" in out
    assert out.rstrip().endswith("alert=false")
