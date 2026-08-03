"""Render a Markdown document to a standalone, print-ready PDF.

Chinese text is the constraint: most Python PDF writers either need a CJK
font registered by hand or drop the glyphs silently. Headless Edge is already
on every Windows machine, honours real CSS, and embeds the system font, so
the pipeline is Markdown -> styled HTML -> Edge --print-to-pdf.

Images referenced by the Markdown are inlined as data URIs, so the PDF is
self-contained and does not depend on the repo being present.

Run: python docs/build_pdf.py docs/產業技術報告.md
"""
from __future__ import annotations

import base64
import mimetypes
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

HERE = Path(__file__).parent
ROOT = HERE.parent

EDGE_CANDIDATES = [
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
    Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
]

CSS = """
@page { size: A4; margin: 18mm 16mm 20mm 16mm; }
* { box-sizing: border-box; }
body {
  font-family: "Microsoft JhengHei", "Segoe UI", sans-serif;
  font-size: 10.5pt; line-height: 1.75; color: #1a1a1a; margin: 0;
  -webkit-print-color-adjust: exact; print-color-adjust: exact;
}
h1 { font-size: 20pt; line-height: 1.3; margin: 0 0 .5em;
     border-bottom: 2.5px solid #b3261e; padding-bottom: .3em; }
h2 { font-size: 14pt; margin: 1.9em 0 .6em; padding-left: .5em;
     border-left: 4px solid #b3261e; page-break-after: avoid; }
h3 { font-size: 11.5pt; margin: 1.4em 0 .4em; color: #333;
     page-break-after: avoid; }
p, li { orphans: 3; widows: 3; }
ul, ol { padding-left: 1.5em; }
li { margin: .28em 0; }
table { border-collapse: collapse; width: 100%; margin: .9em 0 1.3em;
        font-size: 9.3pt; page-break-inside: avoid; }
th, td { border: 1px solid #d6dade; padding: .42em .6em; text-align: left;
         vertical-align: top; }
th { background: #f2f4f6; font-weight: 600; font-size: 8.8pt; }
tr:nth-child(even) td { background: #fbfcfd; }
blockquote { margin: 1.1em 0; padding: .75em 1.1em; background: #f6f8fa;
             border-left: 4px solid #1f5c8b; page-break-inside: avoid; }
blockquote p { margin: .35em 0; }
code { background: #f0f2f4; padding: .1em .35em; border-radius: 3px;
       font-family: Consolas, "Courier New", monospace; font-size: .88em; }
pre { background: #f6f8fa; border: 1px solid #e2e6ea; border-radius: 5px;
      padding: .8em 1em; overflow-x: auto; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
img { max-width: 100%; height: auto; display: block; margin: 1em auto;
      border: 1px solid #e2e6ea; border-radius: 4px; page-break-inside: avoid; }
a { color: #1f5c8b; text-decoration: none; word-break: break-all; }
hr { border: none; border-top: 1px solid #e2e6ea; margin: 2em 0; }
strong { color: #000; }
em { font-style: normal; }
"""


def inline_images(html: str, base: Path) -> str:
    """Embed local images so the PDF stands alone."""
    def repl(m: re.Match) -> str:
        src = m.group(1)
        if src.startswith(("http", "data:")):
            return m.group(0)
        path = (base / src).resolve()
        if not path.exists():
            print(f"  warning: image not found, dropping — {src}")
            return ""
        mime = mimetypes.guess_type(path.name)[0] or "image/png"
        b64 = base64.b64encode(path.read_bytes()).decode()
        return f'src="data:{mime};base64,{b64}"'

    return re.sub(r'src="([^"]+)"', repl, html)


def find_edge() -> Path:
    for p in EDGE_CANDIDATES:
        if p.exists():
            return p
    found = shutil.which("msedge") or shutil.which("chrome")
    if found:
        return Path(found)
    raise FileNotFoundError(
        "No Edge/Chrome found. Install one, or open the generated .html and "
        "print to PDF from the browser.")


def build(md_path: Path, pdf_path: Path | None = None) -> Path:
    md_path = md_path.resolve()
    pdf_path = pdf_path or md_path.with_suffix(".pdf")

    md = markdown.Markdown(extensions=["tables", "fenced_code", "attr_list"])
    body = md.convert(md_path.read_text(encoding="utf-8"))
    body = inline_images(body, md_path.parent)

    html = (f'<!doctype html><html lang="zh-Hant"><head><meta charset="utf-8">'
            f"<title>{md_path.stem}</title><style>{CSS}</style></head>"
            f"<body>{body}</body></html>")

    tmp = Path(tempfile.mkdtemp(prefix="md2pdf_")) / "doc.html"
    tmp.write_text(html, encoding="utf-8")

    edge = find_edge()
    print(f"  rendering with {edge.name} ...")
    subprocess.run(
        [str(edge), "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
         f"--print-to-pdf={pdf_path}", tmp.as_uri()],
        check=True, capture_output=True, timeout=180)

    if not pdf_path.exists() or pdf_path.stat().st_size < 5000:
        raise RuntimeError(f"PDF was not produced properly: {pdf_path}")
    print(f"  wrote {pdf_path}  ({pdf_path.stat().st_size / 1024:.0f} KB)")
    shutil.rmtree(tmp.parent, ignore_errors=True)
    return pdf_path


def main() -> int:
    targets = [Path(a) for a in sys.argv[1:]] or [HERE / "產業技術報告.md"]
    for t in targets:
        if not t.is_absolute():
            t = (Path.cwd() / t).resolve()
        print(f"{t.name}:")
        build(t)
    return 0


if __name__ == "__main__":
    sys.exit(main())
