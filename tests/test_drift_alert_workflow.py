"""Static checks of .github/workflows/drift-alert.yml (the scheduled drift alert, F12)."""

import yaml

from scripts import check_drift_alert as cda
from src import config

WORKFLOW = yaml.safe_load(
    (config.ROOT_DIR / ".github" / "workflows" / "drift-alert.yml").read_text(encoding="utf-8")
)
STEPS = WORKFLOW["jobs"]["check"]["steps"]


def triggers() -> dict:
    # PyYAML (YAML 1.1) reads the key `on` as the boolean True.
    return WORKFLOW.get("on", WORKFLOW.get(True))


def step(name: str) -> dict:
    return next(s for s in STEPS if s.get("name") == name)


def test_runs_every_6_hours_and_on_demand():
    on = triggers()
    assert on["schedule"] == [{"cron": "0 */6 * * *"}]
    assert "workflow_dispatch" in on
    assert set(on) == {"schedule", "workflow_dispatch"}


def test_permissions_are_minimal():
    assert WORKFLOW["permissions"] == {"contents": "read", "issues": "write"}


def test_targets_the_live_service():
    assert WORKFLOW["env"]["SERVICE_URL"] == "https://dgalert.onrender.com"


def test_wakes_the_service_for_up_to_2_minutes():
    run = step("Wake the service")["run"]
    assert "SECONDS + 120" in run
    assert '"$SERVICE_URL/health"' in run


def test_decision_is_the_tested_helper():
    check = step("Check the drift alert")
    assert check["id"] == "drift"
    assert "python -m scripts.check_drift_alert stats.json" in check["run"]
    assert "--body-file issue_body.md" in check["run"]


def test_issue_step_runs_only_on_alert_with_the_job_token():
    issue = step("Open or update the drift alert issue")
    assert issue["if"] == "steps.drift.outputs.alert == 'true'"
    assert issue["env"]["GH_TOKEN"] == "${{ github.token }}"
    run = issue["run"]
    assert f"--label {cda.ISSUE_LABEL}" in run
    assert f'--title "{cda.ISSUE_TITLE}"' in run
    assert "gh issue comment" in run  # an open alert issue gets a comment, not a duplicate
    assert "--force" in run  # the label is created on first use


def test_run_fails_after_the_issue_on_alert():
    names = [s.get("name") for s in STEPS]
    assert names.index("Fail the run on alert") > names.index(
        "Open or update the drift alert issue"
    )
    fail = step("Fail the run on alert")
    assert fail["if"] == "steps.drift.outputs.alert == 'true'"
    assert "exit 1" in fail["run"]


def test_no_step_installs_packages():
    assert not any("pip install" in s.get("run", "") for s in STEPS)
