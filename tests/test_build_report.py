"""scripts/build_report.py helpers, without markdown-it-py or a browser (F13)."""

import ast
from datetime import date

import pytest

from scripts import build_report as br


@pytest.mark.parametrize(
    ("heading", "slug"),
    [
        ("Quick start", "quick-start"),
        ("`POST /explain`", "post-explain"),
        ("Promotion gate (Milestone 2)", "promotion-gate-milestone-2"),
        ('matsnu: "hyphen + English words = benign"', "matsnu-hyphen--english-words--benign"),
        ("1. Clean start", "1-clean-start"),
        ("Per-family recall (gb)", "per-family-recall-gb"),
        ("Final-phase rounds: results", "final-phase-rounds-results"),
        ("**Bold** and [a link](x.md)", "bold-and-a-link"),
    ],
)
def test_github_slug(heading, slug):
    assert br.github_slug(heading) == slug


def test_heading_anchors_number_repeats_and_skip_code_fences():
    markdown = "# T\n\n## CI\n\n```bash\n# not a heading\n```\n\n### CI\n\n## Other ##\n"
    assert br.heading_anchors(markdown) == [
        (1, "T", "t"),
        (2, "CI", "ci"),
        (3, "CI", "ci-1"),
        (2, "Other", "other"),
    ]


def test_mermaid_blocks_become_pre_elements():
    markdown = 'Text\n\n```mermaid\nflowchart LR\n    A["a<br/>b"] --> B\n```\n\n```bash\nls\n```\n'
    out = br.mermaid_to_html(markdown)
    assert (
        '<pre class="mermaid">\nflowchart LR\n    A[&quot;a&lt;br/&gt;b&quot;] --&gt; B\n</pre>'
        in out
    )
    assert "```bash\nls\n```" in out  # other code blocks are untouched
    assert "```mermaid" not in out


def test_link_targets_in_the_pdf():
    docs = br.REPORT_MD.parent
    anchors = {"quick-start"}
    assert br.link_target("#quick-start", docs, anchors) == "#quick-start"
    assert br.link_target("https://x.test/a", docs, anchors) == "https://x.test/a"
    assert br.link_target("../RUNBOOK.md#roll-back-a-model", docs, anchors) == (
        f"{br.REPO_URL}/blob/main/RUNBOOK.md#roll-back-a-model"
    )
    assert br.link_target("../reports/drift/", docs, anchors) == (
        f"{br.REPO_URL}/tree/main/reports/drift"
    )
    assert br.link_target("#nowhere", docs, anchors).startswith(f"{br.REPO_URL}/blob/main/")


def test_committed_images_are_embedded():
    uri = br.embed_image("../reports/retrain/summary.svg", br.REPORT_MD.parent)
    assert uri.startswith("data:image/svg+xml;base64,")
    assert br.embed_image("https://x.test/a.png", br.REPORT_MD.parent) == "https://x.test/a.png"


def test_title_page_names_team_release_and_source_hash():
    page = br.title_page("v9.9-test", date(2026, 12, 4), "ab" * 32)
    for text in ("DGAlert", br.COURSE, "Piranchal Mukesh", "29050", "Muhammad Hussain", "28985"):
        assert text in page
    assert "v9.9-test" in page
    assert "4 December 2026" in page
    assert "ab" * 32 in page
    assert "ab" * 32 in br.pdf_title("v9.9-test", "ab" * 32)  # the PDF's Title metadata


def test_contents_list_sections_and_subsections_only():
    headings = [
        (1, "T", "t"),
        (2, "Contents", "contents"),
        (2, "A", "a"),
        (3, "`B`", "b"),
        (4, "C", "c"),
    ]
    toc = br.table_of_contents(headings)
    assert '<li class="toc-2"><a href="#a">A</a></li>' in toc
    assert '<li class="toc-3"><a href="#b">B</a></li>' in toc
    assert "#c" not in toc and "#t" not in toc and "#contents" not in toc


def test_module_level_imports_need_no_extra_packages():
    """markdown-it-py is imported inside render_markdown only, so CI needs no report extras."""
    tree = ast.parse(br.Path(br.__file__).read_text(encoding="utf-8"))
    modules = set()
    for node in tree.body:
        if isinstance(node, ast.Import):
            modules |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module)
    assert not {m for m in modules if m.startswith(("markdown_it", "mdit_py_plugins"))}


def test_mermaid_is_pinned_by_version_and_hash():
    assert br.MERMAID_VERSION in br.MERMAID_URL
    assert len(br.MERMAID_SHA256) == 64
