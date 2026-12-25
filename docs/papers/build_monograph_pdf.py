#!/usr/bin/env python3
"""Render the Platform 360 monograph Markdown editions to publication PDFs."""
from __future__ import annotations

import html
import re
import subprocess
import sys
from pathlib import Path

import fitz

ROOT = Path(r"D:/SlabLLM/docs/papers")
BUILD = ROOT / "_mono_build"
CHROME = Path(r"C:/Program Files/Google/Chrome/Application/chrome.exe")

CSS = r"""
@page {
  size: A4;
  margin: 16mm 13mm 18mm 13mm;
  @top-left {
    content: "Platform 360°  ·  SlabLLM Monograph";
    font-family: "Segoe UI", Calibri, sans-serif;
    font-size: 8.5pt;
    color: #334155;
  }
  @top-right {
    content: "SLABLLM-P360-MONO-2026-12-24";
    font-family: "Segoe UI", Calibri, sans-serif;
    font-size: 8.5pt;
    color: #0284C7;
  }
  @bottom-left {
    content: "Open Research Monograph  ·  0 GPU / $0 Budget";
    font-family: "Segoe UI", Calibri, sans-serif;
    font-size: 8pt;
    color: #64748B;
  }
  @bottom-right {
    content: "Page " counter(page) " / " counter(pages);
    font-family: "Segoe UI", Calibri, sans-serif;
    font-size: 8.5pt;
    color: #0F172A;
  }
}
@page:first {
  margin: 0;
  @top-left { content: none; }
  @top-right { content: none; }
  @bottom-left { content: none; }
  @bottom-right { content: none; }
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; }
body {
  font-family: "Palatino Linotype", Palatino, "Times New Roman", serif;
  color: #0F172A;
  font-size: 10.4pt;
  line-height: 1.42;
}
.cover {
  width: 210mm;
  height: 297mm;
  background: #0F172A;
  color: #F8FAFC;
  padding: 28mm 20mm 22mm 20mm;
  page-break-after: always;
  position: relative;
}
.cover-kicker {
  font-family: "Segoe UI", Calibri, sans-serif;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: #5EEAD4;
  font-size: 9.5pt;
  margin: 0 0 18mm 0;
}
.cover h1 {
  font-family: "Segoe UI", Calibri, sans-serif;
  font-weight: 650;
  font-size: 26pt;
  line-height: 1.18;
  margin: 0 0 8mm 0;
  color: #F8FAFC;
  border: 0;
}
.cover .rule {
  width: 42mm;
  height: 3px;
  background: #0284C7;
  margin: 0 0 8mm 0;
}
.cover .subtitle {
  font-size: 12.5pt;
  color: #CBD5E1;
  margin: 0 0 16mm 0;
  max-width: 150mm;
}
.meta {
  font-family: "Segoe UI", Calibri, sans-serif;
  font-size: 10.5pt;
  line-height: 1.7;
  color: #E2E8F0;
}
.meta strong { color: #5EEAD4; font-weight: 600; }
.cover-foot {
  position: absolute;
  left: 20mm;
  right: 20mm;
  bottom: 18mm;
  border-top: 1px solid #1E293B;
  padding-top: 5mm;
  font-family: "Segoe UI", Calibri, sans-serif;
  font-size: 9.5pt;
  color: #94A3B8;
}
.chip {
  display: inline-block;
  border: 1px solid #0D9488;
  color: #5EEAD4;
  padding: 2px 8px;
  font-family: "Segoe UI", Calibri, sans-serif;
  font-size: 9pt;
  letter-spacing: 0.04em;
}
.content { padding: 0; }
h1, h2, h3 {
  font-family: "Segoe UI", Calibri, sans-serif;
  color: #0F172A;
  page-break-after: avoid;
  break-after: avoid;
  page-break-inside: avoid;
}
h1 { font-size: 16.5pt; margin: 0 0 4mm 0; }
h2 {
  font-size: 13.2pt;
  margin: 7mm 0 2.5mm 0;
  padding-bottom: 1.2mm;
  border-bottom: 1.5px solid #0284C7;
}
h3 {
  font-size: 11.2pt;
  color: #0D9488;
  margin: 5mm 0 2mm 0;
}
p { margin: 0 0 2.6mm 0; orphans: 3; widows: 3; }
ul, ol { margin: 0 0 3mm 5mm; padding: 0 0 0 4mm; }
li { margin: 0 0 1.2mm 0; }
strong { font-weight: 700; }
a { color: #0284C7; text-decoration: none; }
img {
  display: block;
  width: 100%;
  max-width: 180mm;
  height: auto;
  margin: 2.5mm auto 4mm auto;
  page-break-inside: avoid;
  break-inside: avoid;
}
blockquote {
  margin: 2.5mm 0 3.5mm 0;
  padding: 2.6mm 3.4mm;
  background: #F0FDFA;
  border-left: 3.5px solid #0D9488;
  page-break-inside: avoid;
  break-inside: avoid;
  font-size: 10pt;
}
table {
  width: 100%;
  border-collapse: collapse;
  margin: 2mm 0 4mm 0;
  font-family: "Segoe UI", Calibri, sans-serif;
  font-size: 8pt;
  page-break-inside: auto;
}
thead { display: table-header-group; }
tr { break-inside: avoid; page-break-inside: avoid; }
th, td {
  border: 0.4pt solid #CBD5E1;
  padding: 1.3mm 1.5mm;
  vertical-align: top;
  text-align: left;
}
th {
  background: #0F172A;
  color: #F8FAFC;
  font-weight: 600;
}
tbody tr:nth-child(even) td { background: #F8FAFC; }
table.inventory { font-size: 6.3pt; }
table.inventory td, table.inventory th { padding: 0.9mm 1.1mm; }
table.inventory td:nth-child(2),
table.inventory td:nth-child(4) { word-break: break-all; }
.caption {
  font-family: "Segoe UI", Calibri, sans-serif;
  font-size: 8.4pt;
  color: #334155;
  margin: -2mm 0 4mm 0;
}
"""


def inline(text: str) -> str:
    text = html.escape(text)

    def img_sub(match: re.Match[str]) -> str:
        src = (ROOT / match.group(2)).resolve().as_uri()
        return f'<img alt="{html.escape(match.group(1))}" src="{src}">'

    text = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", img_sub, text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)]+)\)", r'<a href="\2">\1</a>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    return text


def parse_table(lines: list[str], i: int) -> tuple[str, int]:
    rows = []
    while i < len(lines) and lines[i].startswith("|"):
        rows.append(lines[i])
        i += 1
    parsed = []
    for row in rows:
        cells = [c.strip() for c in row.strip().strip("|").split("|")]
        parsed.append(cells)
    if len(parsed) >= 2 and all(re.fullmatch(r":?-{3,}:?", c.replace(" ", "")) for c in parsed[1]):
        header, body = parsed[0], parsed[2:]
    else:
        header, body = parsed[0], parsed[1:]
    cls = "inventory" if header and header[0] in {"Origin", "Origine"} else ""
    out = [f'<table class="{cls}">' if cls else "<table>"]
    out.append("<thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in header) + "</tr></thead><tbody>")
    for row in body:
        while len(row) < len(header):
            row.append("")
        out.append("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in row[: len(header)]) + "</tr>")
    out.append("</tbody></table>")
    return "\n".join(out), i


def md_to_html(md: str, lang: str) -> str:
    lines = md.replace("\r\n", "\n").split("\n")
    title = lines[0][2:].strip() if lines and lines[0].startswith("# ") else "Monograph"
    meta = {}
    body_start = 1
    for idx, line in enumerate(lines[1:], start=1):
        if line.startswith("## "):
            body_start = idx
            break
        m = re.match(r"\*\*([^:]+):\*\*\s*(.*)", line)
        if m:
            meta[m.group(1).strip()] = m.group(2).strip()
    chunks: list[str] = []
    i = body_start
    while i < len(lines):
        line = lines[i]
        if not line.strip():
            i += 1
            continue
        if line.startswith("### "):
            chunks.append(f"<h3>{inline(line[4:])}</h3>")
            i += 1
            continue
        if line.startswith("## "):
            chunks.append(f"<h2>{inline(line[3:])}</h2>")
            i += 1
            continue
        if line.startswith("# "):
            chunks.append(f"<h1>{inline(line[2:])}</h1>")
            i += 1
            continue
        if line.startswith("|"):
            table, i = parse_table(lines, i)
            chunks.append(table)
            continue
        if line.startswith("> "):
            quote = []
            while i < len(lines) and lines[i].startswith("> "):
                quote.append(lines[i][2:])
                i += 1
            chunks.append("<blockquote>" + inline(" ".join(quote)) + "</blockquote>")
            continue
        if line.startswith("- "):
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(f"<li>{inline(lines[i][2:])}</li>")
                i += 1
            chunks.append("<ul>" + "".join(items) + "</ul>")
            continue
        if re.match(r"\d+\.\s", line):
            items = []
            while i < len(lines) and re.match(r"\d+\.\s", lines[i]):
                items.append("<li>" + inline(re.sub(r"^\d+\.\s", "", lines[i])) + "</li>")
                i += 1
            chunks.append("<ol>" + "".join(items) + "</ol>")
            continue
        if line.startswith("!["):
            chunks.append(inline(line))
            i += 1
            continue
        para = [line]
        i += 1
        while i < len(lines) and lines[i].strip() and not re.match(r"^(#{1,3} |\||> |- |\d+\.\s|!\[)", lines[i]):
            para.append(lines[i])
            i += 1
        chunks.append("<p>" + inline(" ".join(para)) + "</p>")

    labels = {
        "EN": {
            "kicker": "Open Research Monograph",
            "id": "Document ID",
            "author": "Author",
            "date": "Date",
            "edition": "Edition",
            "classif": "Classification",
            "subtitle": "Subtitle",
        },
        "FR": {
            "kicker": "Monographie de recherche ouverte",
            "id": "Identifiant",
            "author": "Auteur",
            "date": "Date",
            "edition": "Édition",
            "classif": "Classification",
            "subtitle": "Sous-titre",
        },
    }[lang]
    cover = f"""
<section class="cover">
  <p class="cover-kicker">{html.escape(labels['kicker'])}</p>
  <h1>{html.escape(title)}</h1>
  <div class="rule"></div>
  <p class="subtitle">{html.escape(meta.get(labels['subtitle'], ''))}</p>
  <div class="meta">
    <div><strong>{html.escape(labels['id'])}</strong> — {html.escape(meta.get(labels['id'], ''))}</div>
    <div><strong>{html.escape(labels['author'])}</strong> — {html.escape(meta.get(labels['author'], ''))}</div>
    <div><strong>{html.escape(labels['date'])}</strong> — {html.escape(meta.get(labels['date'], ''))}</div>
    <div><strong>{html.escape(labels['edition'])}</strong> — {html.escape(meta.get(labels['edition'], lang))}</div>
  </div>
  <div class="cover-foot">
    <span class="chip">{html.escape(meta.get(labels['classif'], ''))}</span>
  </div>
</section>
"""
    return f"""<!DOCTYPE html>
<html lang="{lang.lower()}">
<head>
<meta charset="utf-8">
<title>{html.escape(title)}</title>
<style>{CSS}</style>
</head>
<body>
{cover}
<main class="content">
{''.join(chunks)}
</main>
</body>
</html>
"""


def render_pdf(html_path: Path, pdf_path: Path) -> None:
    uri = html_path.resolve().as_uri()
    cmd = [
        str(CHROME),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        "--allow-file-access-from-files",
        f"--print-to-pdf={pdf_path}",
        uri,
    ]
    subprocess.run(cmd, check=True, capture_output=True)


def sanitize_pdf(pdf_path: Path, title: str) -> None:
    doc = fitz.open(pdf_path)
    doc.set_metadata(
        {
            "title": title,
            "author": "Malik Belkacemi (MlkBlk-IT), Montreal, Canada",
            "subject": "Open Research Monograph — 0 GPU / $0 Budget",
            "keywords": "SlabLLM, Platform 360, MoE, hardware-aware streaming",
            "creator": "Platform 360 monograph renderer",
            "producer": "Platform 360 monograph renderer",
        }
    )
    tmp = pdf_path.with_suffix(".tmp.pdf")
    doc.save(tmp, garbage=4, deflate=True)
    doc.close()
    tmp.replace(pdf_path)


def preview_pages(pdf_path: Path, out_dir: Path) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    doc = fitz.open(pdf_path)
    for i, page in enumerate(doc, start=1):
        pix = page.get_pixmap(matrix=fitz.Matrix(1.4, 1.4), alpha=False)
        pix.save(out_dir / f"page_{i:02d}.png")
    n = doc.page_count
    doc.close()
    return n


def main() -> int:
    BUILD.mkdir(parents=True, exist_ok=True)
    for lang in ("EN", "FR"):
        md_path = ROOT / f"SLABLLM_PLATFORM360_MASTER_MONOGRAPH_2026-12-24_{lang}.md"
        html_path = BUILD / f"{lang}.html"
        pdf_path = ROOT / f"SLABLLM_PLATFORM360_MASTER_MONOGRAPH_2026-12-24_{lang}.pdf"
        html_path.write_text(md_to_html(md_path.read_text(encoding="utf-8"), lang), encoding="utf-8")
        render_pdf(html_path, pdf_path)
        sanitize_pdf(pdf_path, md_path.stem)
        pages = preview_pages(pdf_path, BUILD / f"preview_{lang}")
        print(f"{lang}_PDF pages={pages} bytes={pdf_path.stat().st_size}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
