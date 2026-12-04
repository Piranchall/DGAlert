"""README.md (the front page) and the docs (F13): links, anchors, the Quick start, the PDF.

- The README links to the full report and its PDF, and its Quick start commands exist in the report.
- Every relative Markdown link in README.md and docs/*.md points to an existing file, and every
  #anchor to a heading there (GitHub's anchor rules, scripts.build_report.heading_anchors).
- docs/DGAlert_Report.sha256 equals the hash of docs/REPORT.md, so a stale PDF fails CI.
"""

import re
from pathlib import Path

import pytest

from scripts import build_report as br
from src import config

ROOT = config.ROOT_DIR
README = ROOT / "README.md"
REPORT = ROOT / "docs" / "REPORT.md"
DOCS = [README, *sorted((ROOT / "docs").glob("*.md"))]
LINK = re.compile(r"!?\[(?:[^\[\]]|\[[^\]]*\])*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")


def without_code(markdown: str) -> str:
    """The text outside fenced code blocks and inline code, where links are not links."""
    markdown = re.sub(r"^(```|~~~).*?^\1\s*$", "", markdown, flags=re.M | re.S)
    return re.sub(r"`[^`\n]*`", "", markdown)


def relative_links(path: Path) -> list[str]:
    targets = LINK.findall(without_code(path.read_text(encoding="utf-8")))
    return [t for t in targets if not t.startswith(("http://", "https://", "mailto:"))]


def anchors(path: Path) -> set[str]:
    return {anchor for _, _, anchor in br.heading_anchors(path.read_text(encoding="utf-8"))}


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_every_relative_link_and_anchor_resolves(doc: Path):
    broken = []
    for target in relative_links(doc):
        path_part, _, fragment = target.partition("#")
        file = (doc.parent / path_part).resolve() if path_part else doc
        if not file.exists():
            broken.append(f"{target}: no such file")
        elif fragment and file.suffix == ".md" and fragment not in anchors(file):
            broken.append(f"{target}: no heading #{fragment} in {file.name}")
    assert not broken, broken


def test_link_checker_catches_a_broken_anchor(tmp_path):
    doc = tmp_path / "a.md"
    doc.write_text(
        "# A\n\n## Real `heading`\n\n[ok](#real-heading) [bad](#missing)\n", encoding="utf-8"
    )
    assert relative_links(doc) == ["#real-heading", "#missing"]
    assert anchors(doc) == {"a", "real-heading"}


def test_readme_links_the_full_report_and_pdf_near_the_top():
    head = README.read_text(encoding="utf-8").split("\n## ", 1)[0]  # before the first section
    assert "[docs/REPORT.md](docs/REPORT.md)" in head
    assert "[docs/DGAlert_Report.pdf](docs/DGAlert_Report.pdf)" in head
    assert (ROOT / "docs" / "DGAlert_Report.pdf").exists()


def quick_start_commands(markdown: str) -> list[str]:
    section = re.search(r"^## Quick start\s*$(.*?)(?=^## |\Z)", markdown, re.M | re.S).group(1)
    blocks = re.findall(r"^```(?:powershell|bash)\n(.*?)^```", section, re.M | re.S)
    return [line.strip() for block in blocks for line in block.splitlines() if line.strip()]


def test_readme_quick_start_commands_exist_in_the_report():
    commands = quick_start_commands(README.read_text(encoding="utf-8"))
    assert len(commands) >= 12
    report_lines = {line.strip() for line in REPORT.read_text(encoding="utf-8").splitlines()}
    missing = [c for c in commands if c not in report_lines]
    assert not missing, missing


def test_readme_stays_a_front_page():
    lines = README.read_text(encoding="utf-8").splitlines()
    assert 180 <= len(lines) <= 260
    assert lines[0] == "# DGAlert"
    assert REPORT.read_text(encoding="utf-8").startswith("# DGAlert: Full Project Report\n")


def test_pdf_was_built_from_the_current_report():
    recorded = (ROOT / "docs" / "DGAlert_Report.sha256").read_text(encoding="utf-8").split()
    assert recorded[1] == "docs/REPORT.md"
    assert recorded[0] == br.sha256_of(REPORT), (
        "docs/REPORT.md changed after the PDF was built: run make report-pdf "
        "(python -m scripts.build_report) and commit docs/DGAlert_Report.pdf and .sha256"
    )
