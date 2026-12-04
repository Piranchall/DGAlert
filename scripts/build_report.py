"""Build docs/DGAlert_Report.pdf from docs/REPORT.md (F13): python -m scripts.build_report

    python -m pip install -r requirements-report.txt   # markdown-it-py, once
    python -m scripts.build_report                       # or: make report-pdf

1. Markdown to HTML with markdown-it-py (CommonMark, like GitHub: 2-space nested lists, tables).
   Headings get GitHub's anchor IDs, so the report's own #links work inside the PDF.
2. Mermaid blocks become diagrams: a pinned mermaid.min.js (downloaded once into the gitignored
   build/ folder and checked against its SHA-256) draws them in the page.
3. A title page (project, course, team, date, release, the SHA-256 of docs/REPORT.md), a table of
   contents from the ## and ### headings, and "page X of Y" in the footer.
4. Headless Chrome or Edge prints the page to PDF. Committed SVG/PNG charts are embedded as
   pictures; links to other repository files point to GitHub.
5. Writes docs/DGAlert_Report.sha256: the hash of the docs/REPORT.md the PDF was built from.
   tests/test_docs_links.py fails if it differs from the current file, so a stale PDF fails CI.

Not in requirements.txt or the image. Everything above main() is standard library only, so the
helpers are tested in CI without markdown-it-py.
"""

import argparse
import base64
import hashlib
import html
import mimetypes
import re
import shutil
import subprocess
import tempfile
import urllib.request
from datetime import date
from pathlib import Path

from src import config

REPORT_MD: Path = config.ROOT_DIR / "docs" / "REPORT.md"
REPORT_PDF: Path = config.ROOT_DIR / "docs" / "DGAlert_Report.pdf"
REPORT_SHA256: Path = config.ROOT_DIR / "docs" / "DGAlert_Report.sha256"
BUILD_DIR: Path = config.ROOT_DIR / "build" / "report"
REPO_URL = "https://github.com/Piranchall/DGAlert"
DEFAULT_RELEASE = "v3.3-final"
COURSE = "MLOps course project (BS CS, IBA, Fall 2026)"
TEAM: tuple[tuple[str, str], ...] = (("Piranchal Mukesh", "29050"), ("Muhammad Hussain", "28985"))
MERMAID_VERSION = "12.3.0"
MERMAID_URL = f"https://cdn.jsdelivr.net/npm/mermaid@{MERMAID_VERSION}/dist/mermaid.min.js"
MERMAID_SHA256 = "336df803d87a38b70a01e736e666c8f7601d2ce42f5e47c8fafe5d721074b9a3"
BROWSERS: tuple[str, ...] = (
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "google-chrome",
    "chromium",
    "chromium-browser",
)
EXTERNAL = ("http://", "https://", "mailto:")


# --- Anchors (shared with tests/test_docs_links.py) ---------------------------------------------


def heading_text(markdown_heading: str) -> str:
    """The rendered text of a heading: inline code, emphasis and link syntax removed."""
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", markdown_heading)  # [text](url) -> text
    text = text.replace("`", "")
    return re.sub(r"(\*\*|__|\*|_)(?=\S)(.+?)(?<=\S)\1", r"\2", text)


def github_slug(text: str) -> str:
    """GitHub's anchor for a heading text: lowercase, punctuation dropped, spaces to hyphens."""
    text = heading_text(text).strip().lower()
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def heading_anchors(markdown: str) -> list[tuple[int, str, str]]:
    """(level, text, anchor) of every ATX heading outside code fences; repeats get -1, -2, ..."""
    seen: dict[str, int] = {}
    headings = []
    in_fence = False
    for line in markdown.splitlines():
        if re.match(r"^\s*(```|~~~)", line):
            in_fence = not in_fence
            continue
        match = None if in_fence else re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", line)
        if match:
            slug = github_slug(match.group(2))
            count = seen.get(slug, 0)
            seen[slug] = count + 1
            headings.append(
                (len(match.group(1)), match.group(2), f"{slug}-{count}" if count else slug)
            )
    return headings


# --- Markdown preprocessing ----------------------------------------------------------------------


def mermaid_to_html(markdown: str) -> str:
    """Replace each ```mermaid fence with a <pre class="mermaid"> block that mermaid.js draws."""

    def block(match: re.Match) -> str:
        return f'\n<pre class="mermaid">\n{html.escape(match.group(1).strip())}\n</pre>\n'

    return re.sub(r"^```mermaid\s*\n(.*?)\n```\s*$", block, markdown, flags=re.M | re.S)


def link_target(target: str, source_dir: Path, anchors: set[str]) -> str:
    """Where a link in the PDF points: same-document anchors stay (if they exist), repository
    files point to GitHub, external links are unchanged."""
    if target.startswith(EXTERNAL):
        return target
    if target.startswith("#"):
        return target if target[1:] in anchors else f"{REPO_URL}/blob/main/docs/REPORT.md{target}"
    path, _, fragment = target.partition("#")
    resolved = (source_dir / path).resolve()
    relative = resolved.relative_to(config.ROOT_DIR.resolve()).as_posix()
    kind = "tree" if path.endswith("/") or resolved.is_dir() else "blob"
    return f"{REPO_URL}/{kind}/main/{relative}" + (f"#{fragment}" if fragment else "")


def embed_image(src: str, source_dir: Path) -> str:
    """A committed image as a data: URI (the PDF has no access to the repository)."""
    if src.startswith(EXTERNAL) or src.startswith("data:"):
        return src
    path = (source_dir / src).resolve()
    mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    if path.suffix.lower() == ".svg":
        mime = "image/svg+xml"
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode('ascii')}"


# --- Page parts ----------------------------------------------------------------------------------


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def title_page(release: str, built: date, report_sha256: str) -> str:
    team = "".join(
        f'<div class="member"><b>{html.escape(name)}</b><span>{sid}</span></div>'
        for name, sid in TEAM
    )
    return (
        '<section class="title-page">'
        '<p class="eyebrow">Full project report</p>'
        '<h1 class="title">DGAlert</h1>'
        '<p class="subtitle">Flags malware-generated domain names (DGA) from the domain string '
        "alone, with a retraining loop that promotes a new model only through a gate.</p>"
        f'<p class="course">{html.escape(COURSE)}</p>'
        f'<div class="team">{team}</div>'
        '<dl class="meta">'
        f"<dt>Release</dt><dd>{html.escape(release)}</dd>"
        f"<dt>Date</dt><dd>{built.strftime('%d %B %Y').lstrip('0')}</dd>"
        f"<dt>Repository</dt><dd>{REPO_URL.removeprefix('https://')}</dd>"
        f"<dt>Built from</dt><dd><code>docs/REPORT.md</code>, SHA-256 "
        f'<code class="hash">{report_sha256}</code></dd>'
        "</dl></section>"
    )


def table_of_contents(headings: list[tuple[int, str, str]]) -> str:
    """Clickable contents from the ## and ### headings (the # title is the document itself)."""
    items = []
    for level, text, anchor in headings:
        if level in (2, 3) and heading_text(text) != "Contents":
            label = html.escape(heading_text(text))
            items.append(f'<li class="toc-{level}"><a href="#{anchor}">{label}</a></li>')
    return f'<nav class="toc"><h2 class="toc-title">Contents</h2><ul>{"".join(items)}</ul></nav>'


CSS = """
@page { size: A4; margin: 18mm 16mm 20mm 16mm;
  @bottom-center {
    content: "DGAlert: Full Project Report  ·  page " counter(page) " of " counter(pages);
    font: 8.5pt Inter, "Segoe UI", Arial, sans-serif; color: #6b7280; } }
@page :first { @bottom-center { content: none; } }
html { -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { font: 10pt/1.5 Inter, "Segoe UI", Arial, sans-serif; color: #111827; }
h1, h2, h3, h4 { font-family: "Segoe UI", Arial, sans-serif; line-height: 1.25;
  break-after: avoid; }
main > h1 { font-size: 20pt; margin: 0 0 12pt; break-before: page; }
h2 { font-size: 15pt; margin: 20pt 0 8pt; padding-bottom: 3pt; border-bottom: 1px solid #e5e7eb; }
h3 { font-size: 12pt; margin: 14pt 0 6pt; }
h4 { font-size: 10.5pt; margin: 12pt 0 4pt; }
p, li { orphans: 3; widows: 3; }
a { color: #1d4ed8; text-decoration: none; }
code { font: 8.6pt Consolas, "JetBrains Mono", monospace; background: #f3f4f6; padding: 0 2px;
  border-radius: 3px; overflow-wrap: anywhere; }
pre { background: #f6f8fa; border: 1px solid #e5e7eb; border-radius: 4px; padding: 6pt 8pt;
  white-space: pre-wrap; overflow-wrap: anywhere; font-size: 8.2pt; break-inside: avoid; }
pre code { background: none; padding: 0; font-size: inherit; }
pre.mermaid { background: none; border: none; text-align: center; white-space: pre; page: wide;
  break-before: page; break-after: page; margin: 0; }
pre.mermaid svg { width: 100% !important; max-width: none !important; height: auto;
  max-height: 170mm; }
@page wide { size: A4 landscape; margin: 14mm 14mm 18mm 14mm; }
table { border-collapse: collapse; margin: 8pt 0; font-size: 8.6pt; width: 100%;
  break-inside: auto; }
th, td { border: 1px solid #d1d5db; padding: 3pt 5pt; vertical-align: top; }
td code { overflow-wrap: anywhere; }
th { background: #f3f4f6; text-align: left; }
tr { break-inside: avoid; }
img { max-width: 100%; }
blockquote { margin: 8pt 0; padding: 2pt 10pt; border-left: 3px solid #d1d5db; color: #374151; }
.title-page { height: 250mm; display: flex; flex-direction: column; justify-content: center; }
.title-page .eyebrow { color: #c2410c; font: 600 11pt Consolas, monospace; margin: 0; }
.title-page .title { font-size: 54pt; margin: 4pt 0 10pt; border: 0; letter-spacing: -1px; }
.title-page .subtitle { font-size: 13pt; color: #374151; max-width: 150mm; margin: 0 0 18pt; }
.title-page .course { font-size: 11pt; margin: 0 0 14pt; }
.title-page .team { display: flex; gap: 28pt; margin-bottom: 26pt; }
.title-page .member { display: flex; flex-direction: column; font-size: 11pt; }
.title-page .member span { color: #6b7280; }
.title-page .meta { display: grid; grid-template-columns: 26mm 1fr; gap: 4pt 8pt; font-size: 9.5pt;
  margin: 0; }
.title-page dt { color: #6b7280; }
.title-page dd { margin: 0; }
.title-page code.hash { font-size: 7.8pt; }
.toc { break-before: page; break-after: page; }
.toc-title { border: 0; }
.toc ul { list-style: none; padding: 0; margin: 0; columns: 2; column-gap: 14mm; }
.toc li { font-size: 9pt; break-inside: avoid; }
.toc .toc-2 { font-weight: 600; margin-top: 5pt; }
.toc .toc-3 { padding-left: 10pt; color: #374151; }
"""


def pdf_title(release: str, report_sha256: str) -> str:
    """The PDF's Title metadata (Chrome writes the HTML <title> there), with the source hash."""
    return f"DGAlert: Full Project Report ({release}; docs/REPORT.md SHA-256 {report_sha256})"


def page(
    body: str, release: str, built: date, report_sha256: str, headings, mermaid_js: str
) -> str:
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f"<title>{html.escape(pdf_title(release, report_sha256))}</title>"
        '<meta name="author" content="Piranchal Mukesh, Muhammad Hussain">'
        f"<style>{CSS}</style></head><body>"
        f"{title_page(release, built, report_sha256)}{table_of_contents(headings)}"
        f"<main>{body}</main>"
        f"<script>{mermaid_js}</script>"
        "<script>mermaid.initialize({startOnLoad:false, theme:'neutral', securityLevel:'strict',"
        "flowchart:{useMaxWidth:true}});"
        "mermaid.run({querySelector:'pre.mermaid'});</script>"
        "</body></html>"
    )


# --- Build (needs markdown-it-py, a browser, and the network once for mermaid) ------------------


def mermaid_js() -> str:  # pragma: no cover - network on first use
    cached = BUILD_DIR / f"mermaid-{MERMAID_VERSION}.min.js"
    if not cached.exists():
        BUILD_DIR.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(MERMAID_URL, timeout=120) as response:
            cached.write_bytes(response.read())
    digest = sha256_of(cached)
    if digest != MERMAID_SHA256:
        cached.unlink()
        raise SystemExit(f"mermaid.min.js SHA-256 {digest} != pinned {MERMAID_SHA256}")
    return cached.read_text(encoding="utf-8")


def render_markdown(markdown: str, headings) -> str:  # pragma: no cover - needs markdown-it-py
    from markdown_it import MarkdownIt

    md = MarkdownIt("commonmark", {"html": True}).enable("table").enable("strikethrough")
    source_dir = REPORT_MD.parent
    anchors = {anchor for _, _, anchor in headings}
    ids = iter(anchor for _, _, anchor in headings)

    def heading_open(renderer, tokens, idx, options, env):
        tokens[idx].attrSet("id", next(ids))
        return renderer.renderToken(tokens, idx, options, env)

    def link_open(renderer, tokens, idx, options, env):
        tokens[idx].attrSet("href", link_target(tokens[idx].attrGet("href"), source_dir, anchors))
        return renderer.renderToken(tokens, idx, options, env)

    def image(renderer, tokens, idx, options, env):
        token = tokens[idx]
        token.attrSet("src", embed_image(token.attrGet("src"), source_dir))
        alt = html.escape(token.content)
        return f'<img src="{token.attrGet("src")}" alt="{alt}">'

    md.add_render_rule("heading_open", heading_open)
    md.add_render_rule("link_open", link_open)
    md.add_render_rule("image", image)
    return md.render(mermaid_to_html(markdown))


def find_browser(explicit: str | None) -> str:  # pragma: no cover
    for candidate in ([explicit] if explicit else []) + list(BROWSERS):
        found = candidate if Path(candidate).exists() else shutil.which(candidate)
        if found:
            return found
    raise SystemExit("no Chrome, Chromium or Edge found: pass --browser <path>")


def print_pdf(browser: str, html_path: Path, pdf_path: Path) -> None:  # pragma: no cover
    with tempfile.TemporaryDirectory() as profile:
        subprocess.run(
            [
                browser,
                "--headless=new",
                "--disable-gpu",
                "--no-first-run",
                f"--user-data-dir={profile}",
                "--no-pdf-header-footer",
                "--virtual-time-budget=20000",
                "--run-all-compositor-stages-before-draw",
                f"--print-to-pdf={pdf_path}",
                html_path.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=300,
        )


def main(argv: list[str] | None = None) -> None:  # pragma: no cover - needs a browser
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--release", default=DEFAULT_RELEASE, help="release named on the title page"
    )
    parser.add_argument("--browser", help="path to Chrome, Chromium or Edge")
    parser.add_argument("--date", type=date.fromisoformat, default=date.today())
    args = parser.parse_args(argv)

    markdown = REPORT_MD.read_text(encoding="utf-8")
    report_sha256 = sha256_of(REPORT_MD)
    headings = heading_anchors(markdown)
    body = render_markdown(markdown, headings)
    document = page(body, args.release, args.date, report_sha256, headings, mermaid_js())
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    html_path = BUILD_DIR / "report.html"
    html_path.write_text(document, encoding="utf-8")
    print_pdf(find_browser(args.browser), html_path, REPORT_PDF)
    REPORT_SHA256.write_text(f"{report_sha256}  docs/REPORT.md\n", encoding="utf-8")
    size_mb = REPORT_PDF.stat().st_size / 1_000_000
    print(
        f"wrote {REPORT_PDF.relative_to(config.ROOT_DIR)} ({size_mb:.2f} MB), "
        f"SHA-256 {report_sha256}"
    )


if __name__ == "__main__":  # pragma: no cover
    main()
