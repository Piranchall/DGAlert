"""Read a saved /stats response and decide whether the drift alert is on (F12, drift-alert.yml).

    python -m scripts.check_drift_alert stats.json --url https://dgalert.onrender.com \
        --run-url <run> --body-file issue_body.md

- Appends a Markdown summary (PSI, window count, flag rate against the reference, alert) to
  $GITHUB_STEP_SUMMARY, or prints it when that variable is not set.
- Writes alert=true or alert=false to $GITHUB_OUTPUT, for the workflow's later steps.
- With --body-file and the alert on, writes the body of the "Drift alert" issue (or comment).

Standard library only, so the workflow needs no pip install. The exit code is 0 whatever the
alert: the workflow opens the issue first and then fails the run itself.

The drift window lives in the service's memory and resets on every restart (the free Render
instance sleeps when idle), so a reading only covers predictions since the last restart.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

ISSUE_TITLE = "Drift alert"
ISSUE_LABEL = "drift-alert"
MENTIONS = "cc @Piranchall @hmazhar008"


def drift_of(stats: dict[str, Any]) -> dict[str, Any] | None:
    """The drift block of a /stats response, or None if the service has none."""
    drift = stats.get("drift")
    return drift if isinstance(drift, dict) else None


def is_alert(stats: dict[str, Any]) -> bool:
    """True only when /stats reports drift.alert as exactly true."""
    drift = drift_of(stats)
    return bool(drift) and drift.get("alert") is True


def status_line(stats: dict[str, Any]) -> str:
    """One sentence on the state of the drift signal."""
    drift = drift_of(stats)
    if drift is None:
        return "No drift block in /stats: the service does not report drift."
    if drift.get("reference") is None:
        return "The served model has no drift reference, so the alert can never fire."
    count, minimum = drift.get("count", 0), drift.get("min_predictions")
    if drift.get("alert") is True:
        return f"**Drift alert ON**: PSI {drift.get('psi')} over the last {count} predictions."
    if drift.get("psi") is None or (minimum is not None and count < minimum):
        return (
            f"No alert: {count} predictions in the window, fewer than the {minimum} needed "
            "(the window resets when the service restarts)."
        )
    return f"No alert: PSI {drift.get('psi')} over the last {count} predictions."


def table(stats: dict[str, Any]) -> str:
    """The drift numbers as a Markdown table (empty if there is no drift block)."""
    drift = drift_of(stats)
    if drift is None:
        return ""
    reference = drift.get("reference") or {}
    rows = [
        ("PSI", drift.get("psi")),
        ("Predictions in the window", drift.get("count")),
        ("Window size", drift.get("window")),
        ("Flag rate (share labelled dga)", drift.get("flag_rate")),
        ("Reference flag rate", reference.get("flag_rate")),
        ("Alert on at PSI >=", drift.get("psi_alert")),
        ("Alert off below PSI", drift.get("psi_clear")),
        ("Alert", drift.get("alert")),
    ]
    lines = ["| Value | |", "|---|---|"]
    lines += [f"| {name} | {'n/a' if value is None else value} |" for name, value in rows]
    return "\n".join(lines)


def summary(stats: dict[str, Any], url: str) -> str:
    """The job summary: the service, the status sentence and the table."""
    parts = [f"## Drift check: {url}", "", status_line(stats)]
    if table(stats):
        parts += ["", table(stats)]
    return "\n".join(parts) + "\n"


def issue_body(stats: dict[str, Any], url: str, run_url: str) -> str:
    """Body of the "Drift alert" issue, or of a comment on the open one."""
    return (
        f"{status_line(stats)}\n\n"
        f"{table(stats)}\n\n"
        f"- Service: {url}\n"
        f"- Workflow run: {run_url}\n"
        '- What to do: RUNBOOK.md, "When the drift alert fires". Close this issue once it is '
        "handled; the next alert opens a new one.\n\n"
        f"{MENTIONS}\n"
    )


def append(path: str | None, text: str) -> bool:
    """Append text to the file a GitHub Actions variable names; False if it is not set."""
    if not path:
        return False
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(text)
    return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stats", type=Path, help="a saved GET /stats response (JSON)")
    parser.add_argument("--url", default="the service", help="the service the stats came from")
    parser.add_argument("--run-url", default="(not run in GitHub Actions)")
    parser.add_argument("--body-file", type=Path, help="where to write the issue body on alert")
    args = parser.parse_args(argv)

    stats = json.loads(args.stats.read_text(encoding="utf-8"))
    alert = is_alert(stats)
    text = summary(stats, args.url)
    if not append(os.environ.get("GITHUB_STEP_SUMMARY"), text):
        sys.stdout.write(text)
    append(os.environ.get("GITHUB_OUTPUT"), f"alert={'true' if alert else 'false'}\n")
    if alert and args.body_file is not None:
        args.body_file.write_text(issue_body(stats, args.url, args.run_url), encoding="utf-8")
    print(f"alert={'true' if alert else 'false'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
