#!/usr/bin/env python3
"""Compile Academic Preprint Markdown to Typeset PDF via Headless Chrome + Verify Pages.

Features:
- Portable Chrome binary detection (zero hardcoded user paths).
- Defensive regression assertion rejecting malformed Markdown italics (<em> starting with punctuation).
- Subgroup keep-together: wraps each table subgroup (sub-banner + member rows) in `<tbody class="tbl-group">`
  with `break-inside: avoid` so multi-section tables never split mid-subgroup across pages.
- Table titles above tables (`<p class="table-title">` with `break-after: avoid`) and footnotes below
  (`<p class="table-note">`), plus `<figure class="fig-wrap">` gluing every figure to its caption.
- Scopes compact `ol.references { font-size: 7.95pt; }` strictly to Section 6 References.
- Applies text-node-safe `.nowrap` spans (`white-space: nowrap`) to CIs, scientific exponents,
  p-values, arrows, ISO dates, PMIDs, k (Inf.), and bracketed bounds without altering HTML tags/attributes.
- Upgrades prose typography (`ROR_lo`, `ROR_hi`, `IC025`, `q_BH`, `Q_between`, `<1e-308`, `<=`, `>=`).
- Subtle 7.5 pt running header on Pages 2+ (suppressed on Page 1 via `@page :first`).
- Renders every compiled PDF page to `proof_pages/page_XX.png` (gitignored) for visual audit.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from html.parser import HTMLParser
from pathlib import Path

import markdown
import pymupdf

from preprint_pdf_css import ACADEMIC_PRINT_CSS

ROOT = Path(__file__).resolve().parent
MD_PATH = ROOT / "CDK4_6_Inhibitors_Breast_Cancer_Pharmacovigilance_Preprint.md"
PDF_PATH = ROOT / "CDK4_6_Inhibitors_Breast_Cancer_Pharmacovigilance_Preprint.pdf"
PROOF_DIR = ROOT / "proof_pages"

EXTRA_PRINT_CSS = """
@page {
  size: letter;
  margin: 0.72in 0.68in 0.74in 0.68in;
  @top-left {
    content: "Bailey — Comparative CDK4/6i Breast Cancer Pharmacovigilance";
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 7.5pt;
    color: #64748b;
  }
  @bottom-center {
    content: counter(page);
    font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
    font-size: 8.5pt;
    color: #555;
  }
}
@page :first {
  @top-left {
    content: none;
  }
}
body {
  font-size: 9.5pt;
  line-height: 1.44;
  text-align: left;
}
h1 {
  font-size: 14.2pt;
  line-height: 1.24;
  margin-top: 0;
  margin-bottom: 10px;
  border-bottom: 1.5px solid #1e3a8a;
  padding-bottom: 8px;
}
h2 {
  font-size: 11.4pt;
  color: #1e3a8a;
  margin-top: 16px;
  margin-bottom: 6px;
  border-bottom: 0.6px solid #cbd5e1;
  padding-bottom: 2px;
  break-after: avoid;
  page-break-after: avoid;
}
h3 {
  font-size: 10.1pt;
  color: #111827;
  margin-top: 12px;
  margin-bottom: 4px;
  break-after: avoid;
  page-break-after: avoid;
}
p {
  orphans: 3;
  widows: 3;
  margin: 5px 0 7px 0;
}
p.leadin {
  break-after: avoid;
  page-break-after: avoid;
  break-inside: avoid;
  page-break-inside: avoid;
}
p.table-title {
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 8.6pt;
  line-height: 1.32;
  color: #0f172a;
  margin: 11px 0 3px 0;
  break-after: avoid;
  page-break-after: avoid;
  break-inside: avoid;
  page-break-inside: avoid;
}
p.table-note {
  font-size: 7.95pt;
  line-height: 1.34;
  color: #374151;
  margin: 2px 0 10px 0;
  break-before: avoid;
  page-break-before: avoid;
}
code {
  font-size: 0.86em;
  padding: 0 1pt;
  background: #f8fafc;
  border-radius: 2px;
  hyphens: none;
  -webkit-hyphens: none;
}
.nowrap {
  white-space: nowrap;
}
table {
  width: 100%;
  border-collapse: collapse;
  font-size: 7.45pt;
  line-height: 1.28;
  margin: 3px 0 5px 0;
  page-break-inside: auto;
}
table.compact-table {
  break-inside: avoid;
  page-break-inside: avoid;
}
thead {
  display: table-header-group;
}
tbody.tbl-group {
  break-inside: avoid;
  page-break-inside: avoid;
}
tr {
  break-inside: avoid;
  page-break-inside: avoid;
}
th, td {
  border: 0.75px solid #cbd5e1;
  padding: 3.0px 4.2px;
  vertical-align: top;
}
th {
  background: #eff6ff;
  color: #1e3a8a;
  font-weight: 600;
  text-align: left;
}
td.tbl-subbanner {
  background: #f1f5f9;
  color: #0f172a;
  font-weight: 700;
  font-family: -apple-system, BlinkMacSystemFont, "Helvetica Neue", Arial, sans-serif;
  font-size: 7.6pt;
  padding: 3.8px 5px;
  break-after: avoid;
  page-break-after: avoid;
}
tr.tbl-subbanner-row {
  break-after: avoid;
  page-break-after: avoid;
}
figure.fig-wrap {
  margin: 8px 0 10px 0;
  padding: 0;
  break-inside: avoid;
  page-break-inside: avoid;
}
figure.fig-wrap img {
  max-width: 100%;
  max-height: 8.10in;
  object-fit: contain;
  display: block;
  margin: 0 auto 4px auto;
}
img {
  max-width: 100%;
  max-height: 8.10in;
  object-fit: contain;
  margin: 8px auto 4px auto;
  break-inside: avoid;
  page-break-inside: avoid;
}
p.caption {
  font-size: 8.15pt;
  line-height: 1.34;
  color: #374151;
  margin-top: 2px;
  margin-bottom: 6px;
  break-before: avoid;
  page-break-before: avoid;
}
ol.references {
  font-size: 7.95pt;
  line-height: 1.32;
  padding-left: 20px;
  margin-top: 5px;
}
ol.references li {
  margin-bottom: 2.2px;
  break-inside: avoid;
  page-break-inside: avoid;
}
sup, sub {
  font-size: 0.72em;
  line-height: 0;
}
"""

NOWRAP_PATTERNS = re.compile(
    r"("
    r"\b\d{4}-\d{2}-\d{2}\b"
    r"|\[\d[\d,]*[\u2013-]\d[\d,]*\]"
    r"|\[LB[\u2013-]UB\]"
    r"|\d+(?:\.\d+)?\s+\(\d+(?:\.\d+)?[\u2013-]\d+(?:\.\d+)?\)[*\u2020]?"
    r"|\(\d+(?:\.\d+)?[\u2013-]\d+(?:\.\d+)?\)[*\u2020]?"
    r"|\b\d+\s+\(\d+\)"
    r"|(?:[=<>]|[\u2264\u2265])\s*\d+(?:\.\d+)?\s*\u00d7\s*10[\u207b\u2212-]?[\u2070-\u2079\u00b9\u00b2\u00b3]+"
    r"|\d+(?:\.\d+)?\s*\u00d7\s*10[\u207b\u2212-]?[\u2070-\u2079\u00b9\u00b2\u00b3]+"
    r"|\u2192\s*\d+(?:\.\d+)?%?[*\u2020]?"
    r"|PMID:\d{7,9}"
    r"|(?:[\u2264\u2265<>=]=?\s*)\d+(?:\.\d+)?%?"
    r"|\bPillars\s+\d+[\u2013-]\d+:?"
    r"|\b\d+(?:\.\d+)?[\u2013-]\d+(?:\.\d+)?%?"
    r")"
)


def find_chrome_binary() -> str:
    env_bin = os.environ.get("CHROME_BIN", "").strip()
    if env_bin and Path(env_bin).exists():
        return env_bin
    candidates = [
        "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
        "/Applications/Chromium.app/Contents/MacOS/Chromium",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
        shutil.which("chromium-browser") or "",
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    raise RuntimeError("Could not locate Google Chrome / Chromium binary for PDF compilation.")


def assert_no_broken_italics(html_str: str) -> None:
    """Defensive regression guard against accidental paired-asterisk Markdown italics (e.g. `1.84*) ... (1.44*`)."""
    bad = re.findall(r"<em>(\s*[),.;:\]\*][^<]{0,50})", html_str)
    if bad:
        raise RuntimeError(
            f"Malformed Markdown <em> tag detected (likely unescaped paired asterisks): {bad[:3]!r}"
        )


def wrap_text_nodes_nowrap(html_str: str) -> str:
    """Wrap numeric CIs, exponents, ISO dates, arrows, and bracketed bounds ONLY inside safe text nodes."""
    out: list[str] = []
    skip_stack: list[str] = []
    skip_tags = {"pre", "style", "script", "title", "a", "code"}

    class SafeNoWrapParser(HTMLParser):
        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag.lower() in skip_tags:
                skip_stack.append(tag.lower())
            attr_s = "".join(f' {k}="{v}"' if v is not None else f" {k}" for k, v in attrs)
            out.append(f"<{tag}{attr_s}>")

        def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            attr_s = "".join(f' {k}="{v}"' if v is not None else f" {k}" for k, v in attrs)
            out.append(f"<{tag}{attr_s}/>")

        def handle_endtag(self, tag: str) -> None:
            if skip_stack and skip_stack[-1] == tag.lower():
                skip_stack.pop()
            out.append(f"</{tag}>")

        def handle_data(self, data: str) -> None:
            if skip_stack:
                out.append(data)
            else:
                out.append(NOWRAP_PATTERNS.sub(r'<span class="nowrap">\1</span>', data))

        def handle_entityref(self, name: str) -> None:
            out.append(f"&{name};")

        def handle_charref(self, name: str) -> None:
            out.append(f"&#{name};")

    parser = SafeNoWrapParser(convert_charrefs=False)
    parser.feed(html_str)
    parser.close()
    res = "".join(out)

    # Glue italic statistical variable symbols and IC_025/ROR_lo/ROR_hi directly to their
    # following comparison operator + value so `p = 0.03`, `IC_025 = 0.85`, or `q_BH = 8.62 x 10^-33` never splits.
    res = re.sub(
        r"((?:<em>|<i>)[pqkNnQ](?:</em>|</i>)(?:<sub>[^<]+</sub>)?|(?:IC|ROR)<sub>[^<]+</sub>)\s*(<span class=\"nowrap\">(?:[=<>]|&lt;|&gt;|\u2264|\u2265)[^<]+</span>)",
        r'<span class="nowrap">\1 \2</span>',
        res,
    )
    # Glue parenthesized short <code> tokens (e.g., `(<code>seriousnessdeath:1</code>)`) so closing `)` never orphans
    res = re.sub(
        r"\((<code>[^\s<]{1,24}</code>)\)",
        r'<span class="nowrap">(\1)</span>',
        res,
    )
    # Prevent short non-space <code> tokens (e.g., ISO dates `2026-12-04`, `serious:1`) from breaking mid-token
    res = re.sub(
        r"<code>([^\s<]{1,16})</code>",
        r'<code class="nowrap">\1</code>',
        res,
    )
    # Also glue bold point estimate to immediately following CI span (e.g. `<strong>3.50</strong> (2.64–4.63)*`)
    res = re.sub(
        r"(<strong>\d+(?:\.\d+)?</strong>)\s*(<span class=\"nowrap\">\([^<]+\)[*\u2020]?</span>)",
        r'<span class="nowrap">\1 \2</span>',
        res,
    )
    return res


def upgrade_prose_typography(html_str: str) -> str:
    """Replace prose ASCII <=, >=, q_BH, Q_between, ROR_lo, ROR_hi, IC025, and <1e-308 outside code/pre/style/script tags."""
    out: list[str] = []
    skip_stack: list[str] = []
    skip_tags = {"pre", "code", "style", "script", "title", "a"}

    class TypoParser(HTMLParser):
        def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            if tag.lower() in skip_tags:
                skip_stack.append(tag.lower())
            attr_s = "".join(f' {k}="{v}"' if v is not None else f" {k}" for k, v in attrs)
            out.append(f"<{tag}{attr_s}>")

        def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
            attr_s = "".join(f' {k}="{v}"' if v is not None else f" {k}" for k, v in attrs)
            out.append(f"<{tag}{attr_s}/>")

        def handle_endtag(self, tag: str) -> None:
            if skip_stack and skip_stack[-1] == tag.lower():
                skip_stack.pop()
            out.append(f"</{tag}>")

        def handle_data(self, data: str) -> None:
            if skip_stack:
                out.append(data)
            else:
                s = data.replace("<=", "\u2264").replace(">=", "\u2265")
                s = re.sub(r"\bq_BH\b", "<i>q</i><sub>BH</sub>", s)
                s = re.sub(r"\bQ_between\b", "<i>Q</i><sub>between</sub>", s)
                s = re.sub(r"\bROR_lo\b", "ROR<sub>lo</sub>", s)
                s = re.sub(r"\bROR_hi\b", "ROR<sub>hi</sub>", s)
                s = re.sub(r"\bIC025\b", "IC<sub>025</sub>", s)
                out.append(s)

        def handle_entityref(self, name: str) -> None:
            out.append(f"&{name};")

        def handle_charref(self, name: str) -> None:
            out.append(f"&#{name};")

    parser = TypoParser(convert_charrefs=False)
    parser.feed(html_str)
    parser.close()
    res = "".join(out)

    # Convert HTML-escaped `&lt;1e-308` / `&lt;1e−308` outside `<code>` to typographic `<1 × 10⁻³⁰⁸`
    parts = re.split(r"(<code\b.*?</code>|<pre\b.*?</pre>)", res, flags=re.S | re.I)
    for idx in range(0, len(parts), 2):
        parts[idx] = re.sub(
            r"&lt;1e[\u2212-]308\b",
            '<span class="nowrap">&lt;1 \u00d7 10<sup>\u2212308</sup></span>',
            parts[idx],
        )
    return "".join(parts)


def tag_leadin_paragraphs(html_str: str) -> str:
    """Keep colon-terminated lead-in paragraphs glued to immediately following lists, table titles, or tables."""
    return re.sub(
        r"<p>((?:(?!</p>).)*?:\s*)</p>(\s*(?:<p class=\"table-title\">|<(?:ul|ol|table)\b))",
        r'<p class="leadin">\1</p>\2',
        html_str,
        flags=re.S,
    )


def merge_table_subbanners(html_str: str) -> str:
    """Merge table section sub-banner rows into <td colspan=...> and wrap each subgroup in <tbody class='tbl-group'>."""
    row_re = re.compile(r"<tr>\s*(<td><strong>.*?</strong></td>)((?:\s*<td>\s*</td>)+)\s*</tr>", re.S)

    def _repl_row(m: re.Match[str]) -> str:
        first_td = m.group(1)
        empties = re.findall(r"<td>\s*</td>", m.group(2))
        colspan = 1 + len(empties)
        inner = re.sub(r"^<td>(.*)</td>$", r"\1", first_td, flags=re.S)
        return f'<tr class="tbl-subbanner-row"><td colspan="{colspan}" class="tbl-subbanner">{inner}</td></tr>'

    html_str = row_re.sub(_repl_row, html_str)

    # Split every <tbody> that contains sub-banner rows into atomic <tbody class="tbl-group"> blocks
    def _split_tbody(m: re.Match[str]) -> str:
        body_inner = m.group(1)
        if 'class="tbl-subbanner-row"' not in body_inner:
            return m.group(0)
        trs = re.findall(r"<tr\b.*?</tr>", body_inner, flags=re.S)
        groups: list[list[str]] = []
        current: list[str] = []
        for tr in trs:
            if 'class="tbl-subbanner-row"' in tr:
                if current:
                    groups.append(current)
                current = [tr]
            else:
                current.append(tr)
        if current:
            groups.append(current)
        return "\n".join(
            '<tbody class="tbl-group">\n' + "\n".join(grp) + "\n</tbody>"
            for grp in groups
        )

    return re.sub(r"<tbody>(.*?)</tbody>", _split_tbody, html_str, flags=re.S)


def scope_references_ol(html_str: str) -> str:
    """Apply `class="references"` strictly to the <ol> immediately following Section 6 References."""
    return re.sub(
        r"(<h2[^>]*>\s*6\.\s*References\s*</h2>\s*)<ol>",
        r'\1<ol class="references">',
        html_str,
        count=1,
        flags=re.I,
    )


def absolutize_local_images(html_str: str) -> str:
    def _repl(m: re.Match[str]) -> str:
        src = m.group(1)
        if src.startswith(("http://", "https://", "file://", "data:")):
            return m.group(0)
        abs_p = (ROOT / src).resolve()
        return f'src="{abs_p.as_uri()}"'

    return re.sub(r'src="([^"]+)"', _repl, html_str)


def tag_titles_notes_and_figures(html_str: str) -> str:
    """Tag table titles above tables, table footnotes below tables, and wrap figures + captions in <figure class='fig-wrap'>."""
    # Bold Table X. titles placed directly above tables
    html_str = re.sub(
        r"<p>(<strong>Table\s+\d+\.</strong>.*?)</p>(\s*<table\b)",
        r'<p class="table-title">\1</p>\2',
        html_str,
        flags=re.S,
    )
    # Italicized Table footnotes (`*Note: ...*`) placed directly below tables
    html_str = re.sub(
        r"(</table>\s*)<p>(<em>Note:.*?</em>)</p>",
        r'\1<p class="table-note">\2</p>',
        html_str,
        flags=re.S,
    )
    # Italicized Figure captions
    html_str = re.sub(
        r"<p>(<em>Figure\s+\d+\..*?</em>)</p>",
        r'<p class="caption">\1</p>',
        html_str,
        flags=re.S,
    )
    # Wrap image + caption pair in atomic <figure class="fig-wrap"> so figure & caption stay on one page
    html_str = re.sub(
        r"<p>\s*(<img\b[^>]*>)\s*</p>\s*(<p class=\"caption\">.*?</p>)",
        r'<figure class="fig-wrap">\1\2</figure>',
        html_str,
        flags=re.S,
    )
    return html_str


def tag_compact_tables(html_str: str) -> str:
    """Keep compact tables (<=10 rows) unbroken on a single page; let long tables flow by subgroup."""
    def _repl(m: re.Match[str]) -> str:
        tbl = m.group(0)
        n_rows = len(re.findall(r"<tr\b", tbl, flags=re.I))
        if n_rows <= 10:
            return tbl.replace("<table>", '<table class="compact-table">', 1)
        return tbl

    return re.sub(r"<table>.*?</table>", _repl, html_str, flags=re.S)


def render_proof_pages(pdf_path: Path) -> int:
    PROOF_DIR.mkdir(parents=True, exist_ok=True)
    for old in PROOF_DIR.glob("page_*.png"):
        old.unlink()
    doc = pymupdf.open(str(pdf_path))
    n_pages = len(doc)
    for i, page in enumerate(doc, 1):
        pix = page.get_pixmap(dpi=150)
        pix.save(str(PROOF_DIR / f"page_{i:02d}.png"))
    doc.close()
    return n_pages


def main() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    html_body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "sane_lists", "smarty"],
        output_format="html5",
    )
    assert_no_broken_italics(html_body)
    html_body = merge_table_subbanners(html_body)
    html_body = tag_titles_notes_and_figures(html_body)
    html_body = tag_compact_tables(html_body)
    html_body = tag_leadin_paragraphs(html_body)
    html_body = scope_references_ol(html_body)
    html_body = upgrade_prose_typography(html_body)
    html_body = wrap_text_nodes_nowrap(html_body)
    html_body = absolutize_local_images(html_body)

    full_html = (
        "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\"/>\n"
        "<title>CDK4/6 Inhibitors Breast Cancer Pharmacovigilance Preprint</title>\n"
        f"<style>\n{ACADEMIC_PRINT_CSS}\n{EXTRA_PRINT_CSS}\n</style>\n"
        "</head>\n<body>\n"
        f"{html_body}\n"
        "</body>\n</html>\n"
    )

    chrome = find_chrome_binary()
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, encoding="utf-8") as tf:
        tf.write(full_html)
        tmp_html = Path(tf.name)

    try:
        cmd = [
            chrome,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--no-pdf-header-footer",
            f"--print-to-pdf={PDF_PATH}",
            tmp_html.as_uri(),
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    finally:
        if tmp_html.exists():
            tmp_html.unlink()

    n_pages = render_proof_pages(PDF_PATH)
    size_kb = PDF_PATH.stat().st_size / 1024.0
    print(f"[build_pdf] Compiled {PDF_PATH.name} ({size_kb:.1f} KB, {n_pages} pages)")
    print(f"[build_pdf] Rendered {n_pages} proof page PNGs into {PROOF_DIR.name}/")


if __name__ == "__main__":
    main()
