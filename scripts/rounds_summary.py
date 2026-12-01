"""Summarize every real retraining round from the committed reports (F7).

Reads only the committed round reports in reports/retrain/ (round_*.json and baseline_*.json) and
the committed reports/eval_frozen.json (frozen-set rows per family, to pool the control families).
No processed data, models or MLflow store. Writes reports/retrain/summary.json, summary.md and
summary.svg: rounded values, no times or paths, so a rerun writes the same bytes.

- Per round: kind, families, decision, seen F1, false-positive rate, new-family recall,
  robustness for k = 1, 2, 3, threshold, feature set, and which model was in production after it.
  Every real round's challenger is listed, rejected ones included and marked, after the M1 model.
- Per held-out family: recall on the frozen eval set across rounds, the M1 model first; the
  phase-in families with the round that added them, then the control families never phased in.
- A chart (summary.svg, written directly, no new dependency): recall by round for each phase-in
  family and the control families pooled (weighted by their frozen-set rows). Lines join only the
  models that went live (M1 and every promoted challenger); a rejected challenger is a hollow
  marker on its own. The table view is summary.md.

Order: the legacy report (round_1_rejected.json, written before reports had an attempt id) first,
then by the Actions run id in the attempt (run<id> grows over time). A local attempt (local-<time>)
or a dry run is refused: only real rounds from GitHub Actions are committed.

Run with: python -m scripts.rounds_summary
"""

import argparse
import json
import re
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from src import config

DIGITS = 4
# Reports written before the attempt id existed (Milestone 2), with the date of their Actions run.
LEGACY_DATES: dict[str, str] = {"round_1_rejected.json": "26 Nov"}  # Actions run 45668715690
LEGACY_THRESHOLD = config.DGA_THRESHOLD  # every model was cut at 0.5 then ("fixed")
MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
PHASE_IN_FAMILIES = [family for batch in config.PHASE_IN_BATCHES for family in batch]
CONTROL_LABEL = "control families (pooled)"
SUMMARY_STEM = "summary"


class SummaryError(ValueError):
    """A report that must not be in the committed summary (local attempt, dry run, unknown)."""


# ---------------------------------------------------------------------------
# Reading and ordering
# ---------------------------------------------------------------------------


def report_files(reports_dir: Path) -> list[Path]:
    """The committed round reports: round_*.json and baseline_*.json."""
    files = [*reports_dir.glob("round_*.json"), *reports_dir.glob("baseline_*.json")]
    return sorted(files, key=lambda p: p.name)


def order_key(path: Path, report: dict) -> tuple[int, int, str]:
    """Legacy reports first, then by Actions run id."""
    attempt = report.get("attempt")
    if attempt is None:
        if path.name not in LEGACY_DATES:
            raise SummaryError(f"{path.name}: no attempt id and not a known legacy report")
        return (0, 0, path.name)
    match = re.fullmatch(r"run(\d+)", attempt)
    if not match:
        raise SummaryError(f"{path.name}: attempt {attempt!r} is not a real Actions round")
    return (1, int(match.group(1)), path.name)


def load_reports(reports_dir: Path) -> list[tuple[Path, dict]]:
    loaded = []
    for path in report_files(reports_dir):
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("dry_run"):
            raise SummaryError(f"{path.name}: a dry run is never part of the summary")
        loaded.append((path, report))
    if not loaded:
        raise SummaryError(f"no round reports in {reports_dir}")
    return sorted(loaded, key=lambda item: order_key(*item))


# ---------------------------------------------------------------------------
# One round
# ---------------------------------------------------------------------------


def _r(value: float | None) -> float | None:
    return None if value is None else round(float(value), DIGITS)


def version_date(version: str) -> str:
    """'20261201_163259' -> '1 Dec'."""
    return f"{int(version[6:8])} {MONTHS[int(version[4:6]) - 1]}"


def round_label(path: Path, report: dict) -> str:
    """E.g. 'round 1 (matsnu), 26 Nov, rejected' or 'robustness baseline, 1 Dec'."""
    kind = report.get("kind", "phase_in")
    if kind == "robustness_baseline":
        name = "robustness baseline"
    else:
        name = f"round {report['round']} ({', '.join(report['new_families'])})"
    if report.get("attempt") is None:
        when = LEGACY_DATES[path.name]
    elif report.get("applied"):
        when = version_date(report["model"]["version"])
    else:
        when = f"attempt {report['attempt']}"
    return f"{name}, {when}" + ("" if report["promote"] else ", rejected")


def round_entry(path: Path, report: dict, production_before: str) -> dict[str, Any]:
    decision = report["decision"]
    challenger = decision["metrics"]["challenger"]
    kind = report.get("kind", "phase_in")
    models = decision.get("models", {}).get("challenger", {})
    selection = report.get("threshold_selection") or {}
    robustness = (challenger.get("hyphen_robustness") or {}).get("by_k")
    promoted_version = report["model"]["version"] if report.get("applied") else None
    return {
        "report": path.name,
        "label": round_label(path, report),
        "kind": kind,
        "attempt": report.get("attempt"),
        "new_families": report["new_families"],
        "prior_families": report["prior_families"],
        "decision": "PROMOTE" if report["promote"] else "REJECT",
        "failed": decision["failed"],
        "champion": report["champion"]["version"],
        "promoted_model": promoted_version,
        "production_after": promoted_version or production_before,
        "seen_f1": _r(challenger["seen_f1"]),
        "false_positive_rate": _r(challenger["false_positive_rate"]),
        "new_family_recall": _r(challenger["new_family_recall"])
        if report["new_families"]
        else None,
        "still_detected": None
        if robustness is None
        else {k: _r(v["still_detected"]) for k, v in robustness.items()},
        "threshold": selection.get("threshold", models.get("threshold", LEGACY_THRESHOLD)),
        "feature_version": models.get("feature_version", "v1"),
    }


# ---------------------------------------------------------------------------
# The summary
# ---------------------------------------------------------------------------


def pooled(recall: dict[str, float], families: list[str], rows: dict[str, int]) -> float:
    """Recall over several families' frozen-set rows (each family weighted by its rows)."""
    total = sum(rows[f] for f in families)
    return sum(recall[f] * rows[f] for f in families) / total


def build_summary(
    reports_dir: Path = config.RETRAIN_REPORTS_DIR,
    eval_report: Path = config.EVAL_FROZEN_REPORT_PATH,
) -> dict[str, Any]:
    reports = load_reports(reports_dir)
    rows = json.loads(eval_report.read_text(encoding="utf-8"))["rows_per_family"]
    first_path, first = reports[0]
    m1_version = first["champion"]["version"]

    rounds, production = [], m1_version
    for path, report in reports:
        entry = round_entry(path, report, production)
        production = entry["production_after"]
        rounds.append(entry)

    columns = [{"label": "M1", "model": m1_version, "rejected": False}] + [
        {"label": r["label"], "model": r["promoted_model"], "rejected": r["decision"] == "REJECT"}
        for r in rounds
    ]
    recalls = [first["decision"]["metrics"]["champion"]["per_family_recall"]] + [
        report["decision"]["metrics"]["challenger"]["per_family_recall"] for _, report in reports
    ]
    added_in = {}
    for entry in rounds:
        if entry["promoted_model"]:
            for family in entry["new_families"]:
                added_in.setdefault(family, entry["label"])
    controls = sorted(config.PHASE_IN_CONTROL_FAMILIES)
    families = [
        {
            "family": family,
            "group": "phase_in" if family in PHASE_IN_FAMILIES else "control",
            "phased_in_by": added_in.get(family),
            "recall": [_r(recall[family]) for recall in recalls],
        }
        for family in [*PHASE_IN_FAMILIES, *controls]
    ]
    return {
        "source": (
            "committed reports/retrain/*.json (frozen eval set; challenger of every real round)"
        ),
        "m1_model": m1_version,
        "production_model": production,
        "rounds": rounds,
        "columns": columns,
        "families": families,
        "control_pooled": {
            "families": controls,
            "rows": sum(rows[f] for f in controls),
            "recall": [_r(pooled(recall, controls, rows)) for recall in recalls],
        },
    }


# ---------------------------------------------------------------------------
# Markdown
# ---------------------------------------------------------------------------


def _f(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.4f}"


def markdown(summary: dict[str, Any]) -> str:
    lines = [
        "# Retraining rounds: summary",
        "",
        "Generated by `python -m scripts.rounds_summary` from the committed round reports. All",
        "values are on the frozen eval set; every real round's challenger is listed, rejected ones",
        "included. *In production after* shows which model went live.",
        "",
        "| # | Round | Kind | Decision | Seen F1 | FPR | New-family recall | Still detected "
        "1 / 2 / 3 hyphens | Threshold | Features | In production after |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for i, r in enumerate(summary["rounds"], start=1):
        robust = (
            "n/a (not measured then)"
            if r["still_detected"] is None
            else " / ".join(_f(v) for v in r["still_detected"].values())
        )
        decision = r["decision"] + (f" ({', '.join(r['failed'])})" if r["failed"] else "")
        lines.append(
            f"| {i} | {r['label']} | `{r['kind']}` | {decision} | {_f(r['seen_f1'])} | "
            f"{_f(r['false_positive_rate'])} | {_f(r['new_family_recall'])} | {robust} | "
            f"{r['threshold']} | `{r['feature_version']}` | `{r['production_after']}` |"
        )
    header = ["M1"] + [f"#{i}" for i in range(1, len(summary["rounds"]) + 1)]
    lines += [
        "",
        f"Recall per held-out family (column 'M1' is `{summary['m1_model']}`; #n is round n's "
        "challenger, `*` marks a rejected one):",
        "",
        "| Family | Group | Phased in by | "
        + " | ".join(
            h + ("*" if c["rejected"] else "")
            for h, c in zip(header, summary["columns"], strict=True)
        )
        + " |",
        "|---|---|---|" + "---|" * len(header),
    ]
    for f in summary["families"]:
        lines.append(
            f"| {f['family']} | {f['group']} | {f['phased_in_by'] or ''} | "
            + " | ".join(_f(v) for v in f["recall"])
            + " |"
        )
    pooled_row = summary["control_pooled"]
    lines.append(
        f"| **{CONTROL_LABEL}** | control | | "
        + " | ".join(_f(v) for v in pooled_row["recall"])
        + " |"
    )
    lines += [
        "",
        f"Control families ({len(pooled_row['families'])}, never phased in; pooled over "
        f"{pooled_row['rows']} frozen-set rows): {', '.join(pooled_row['families'])}.",
        "",
        f"In production now: `{summary['production_model']}`.",
    ]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# SVG chart (written directly; the validated default palette, light and dark)
# ---------------------------------------------------------------------------

SERIES_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
SERIES_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b"]
WIDTH, HEIGHT = 960, 540
LEFT, RIGHT, TOP, BOTTOM = 64, 24, 112, 84
INSET = 80


def _num(value: float) -> str:
    return f"{value:.1f}"


def axis_lines(label: str) -> tuple[str, str]:
    """Split a round label into the round's name and the rest (date, decision) for two lines.

    'round 2 (nymaim, simda), 1 Dec' -> ('round 2 (nymaim, simda)', '1 Dec'): the split comes
    after the family list, whose own commas stay on the first line.
    """
    end = label.find(")")
    if end != -1:
        return label[: end + 1], label[end + 1 :].lstrip(", ")
    first, _, rest = label.partition(", ")
    return first, rest


def svg(summary: dict[str, Any]) -> str:
    columns = summary["columns"]
    n = len(columns)
    plot_w, plot_h = WIDTH - LEFT - RIGHT, HEIGHT - TOP - BOTTOM
    span = plot_w - 2 * INSET  # the first and last columns sit INSET in, so their labels fit
    step = span / max(n - 1, 1)

    def x(i: int) -> float:
        return LEFT + INSET + (i * step if n > 1 else span / 2)

    def y(value: float) -> float:
        return TOP + (1 - value) * plot_h

    light_vars = "".join(f"--s{i + 1}:{c};" for i, c in enumerate(SERIES_LIGHT))
    dark_vars = "".join(f"--s{i + 1}:{c};" for i, c in enumerate(SERIES_DARK))
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {HEIGHT}" '
        f'width="{WIDTH}" height="{HEIGHT}" role="img" '
        'aria-labelledby="title desc" '
        'font-family="system-ui, -apple-system, Segoe UI, sans-serif">',
        '<title id="title">Recall per held-out family across retraining rounds</title>',
        '<desc id="desc">Frozen eval set recall of the M1 model and of each real round\'s '
        "challenger, for the phase-in families and the control families pooled. Table view: "
        "summary.md.</desc>",
        "<style>",
        f":root{{--surface:#ffffff;--text:#191919;--text2:#666666;--grid:#e6e6e6;"
        f"--control:#8c8c8c;{light_vars}}}",
        f"@media (prefers-color-scheme: dark){{:root{{--surface:#191919;--text:#efefef;"
        f"--text2:#9c9c9c;--grid:#333333;--control:#8a8a8a;{dark_vars}}}}}",
        ".t{fill:var(--text)} .t2{fill:var(--text2)} .grid{stroke:var(--grid);stroke-width:1}",
        ".line{fill:none;stroke-width:2;stroke-linejoin:round;stroke-linecap:round}",
        "</style>",
        f'<rect width="{WIDTH}" height="{HEIGHT}" fill="var(--surface)"/>',
        f'<text x="{LEFT}" y="34" class="t" font-size="20" font-weight="600">'
        "Recall per held-out family across retraining rounds</text>",
        f'<text x="{LEFT}" y="56" class="t2" font-size="13">Frozen eval set. Lines join the '
        "models that went live; hollow markers are challengers the gate rejected.</text>",
    ]
    # legend (always present for several series)
    series = [(f, f"var(--s{i + 1})") for i, f in enumerate(PHASE_IN_FAMILIES)]
    legend = [*series, (CONTROL_LABEL, "var(--control)")]
    lx = LEFT
    for name, color in legend:
        out.append(
            f'<line x1="{_num(lx)}" y1="82" x2="{_num(lx + 18)}" y2="82" stroke="{color}" '
            'stroke-width="2" stroke-linecap="round"/>'
        )
        out.append(
            f'<text x="{_num(lx + 24)}" y="86" class="t2" font-size="12">{escape(name)}</text>'
        )
        lx += 24 + 7.2 * len(name) + 22
    # gridlines and y axis
    for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
        out.append(
            f'<line x1="{LEFT}" y1="{_num(y(tick))}" x2="{WIDTH - RIGHT}" y2="{_num(y(tick))}" '
            'class="grid"/>'
        )
        out.append(
            f'<text x="{LEFT - 8}" y="{_num(y(tick) + 4)}" class="t2" font-size="12" '
            f'text-anchor="end">{tick:.2f}</text>'
        )
    # x axis labels: name on one line, date and decision on the next
    for i, column in enumerate(columns):
        first, rest = axis_lines(column["label"])
        out.append(
            f'<text x="{_num(x(i))}" y="{HEIGHT - BOTTOM + 22}" class="t" font-size="12" '
            f'text-anchor="middle">{escape(first)}</text>'
        )
        if rest:
            out.append(
                f'<text x="{_num(x(i))}" y="{HEIGHT - BOTTOM + 38}" class="t2" font-size="11" '
                f'text-anchor="middle">{escape(rest)}</text>'
            )
    # lines: control pooled first (behind), then the phase-in families
    by_family = {f["family"]: f["recall"] for f in summary["families"]}
    drawn = [(CONTROL_LABEL, "var(--control)", summary["control_pooled"]["recall"])] + [
        (family, color, by_family[family]) for family, color in series
    ]
    live = [i for i, column in enumerate(columns) if not column["rejected"]]
    for name, color, values in drawn:
        # lines join only the models that went live; a rejected challenger stands alone
        points = " ".join(f"{_num(x(i))},{_num(y(values[i]))}" for i in live)
        out.append(
            f'<polyline class="line" data-series="{escape(name)}" stroke="{color}" '
            f'points="{points}"/>'
        )
        for i, value in enumerate(values):
            hollow = columns[i]["rejected"]
            fill = "var(--surface)" if hollow else color
            out.append(
                f'<circle cx="{_num(x(i))}" cy="{_num(y(value))}" r="4" fill="{fill}" '
                f'stroke="{color if hollow else "var(--surface)"}" stroke-width="2">'
                f"<title>{escape(name)}, {escape(columns[i]['label'])}: {value:.4f}</title>"
                "</circle>"
            )
    out.append("</svg>")
    return "\n".join(out) + "\n"


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------


def write_summary(
    reports_dir: Path = config.RETRAIN_REPORTS_DIR,
    out_dir: Path | None = None,
    eval_report: Path = config.EVAL_FROZEN_REPORT_PATH,
) -> dict[str, Any]:
    out_dir = out_dir or reports_dir
    summary = build_summary(reports_dir, eval_report)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"{SUMMARY_STEM}.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    (out_dir / f"{SUMMARY_STEM}.md").write_text(markdown(summary), encoding="utf-8")
    (out_dir / f"{SUMMARY_STEM}.svg").write_text(svg(summary), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--reports-dir", type=Path, default=config.RETRAIN_REPORTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    summary = write_summary(args.reports_dir, args.out_dir)
    print(f"{len(summary['rounds'])} rounds; in production now: {summary['production_model']}")


if __name__ == "__main__":
    main()
