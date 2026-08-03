"""Render the repo's READMEs into one browsable HTML report.

The markdown files are the single source of truth — this only wraps them,
rewrites figure paths to stay valid from reports/, and adds navigation. Run
it again after any README change; nothing here needs hand-editing.

Run: python build_report.py   ->  reports/index.html
"""
from __future__ import annotations

import html
import re
from pathlib import Path

import markdown

ROOT = Path(__file__).parent
REPORTS = ROOT / "reports"

PAGES = [
    ("overview", "Overview", ROOT / "README.md"),
    ("industry", "產業技術報告 (zh-TW)", ROOT / "docs" / "產業技術報告.md"),
    ("explainer", "白話技術文件 (zh-TW)", ROOT / "docs" / "白話技術文件.md"),
    ("talking-points", "Talking points", ROOT / "TALKING_POINTS.md"),
    ("secom", "L1 · SECOM", ROOT / "01_secom" / "README.md"),
    ("phm", "L2 · PHM CMP", ROOT / "02_phm_cmp" / "README.md"),
    ("bosch", "L3 · Bosch", ROOT / "03_bosch" / "README.md"),
]

CSS = """
:root { --bg:#fff; --fg:#1b1f24; --muted:#5b6570; --line:#e2e6ea;
        --accent:#b3261e; --accent2:#1f5c8b; --code:#f4f6f8; }
@media (prefers-color-scheme: dark) {
  :root { --bg:#14171a; --fg:#e8eaed; --muted:#9aa4ae; --line:#2c3238;
          --accent:#ff6b5e; --accent2:#6db3e8; --code:#1c2126; }
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--fg); line-height:1.62;
  font-family:-apple-system,BlinkMacSystemFont,"Segoe UI","Noto Sans",sans-serif; }
#wrap { display:grid; grid-template-columns:225px minmax(0,1fr); gap:0;
        max-width:1180px; margin:0 auto; }
nav { position:sticky; top:0; align-self:start; height:100vh; overflow-y:auto;
      padding:1.6rem 1rem; border-right:1px solid var(--line); }
nav h2 { font-size:.7rem; text-transform:uppercase; letter-spacing:.1em;
         color:var(--muted); margin:1.4rem 0 .5rem; }
nav a { display:block; padding:.3rem .5rem; border-radius:4px; font-size:.86rem;
        color:var(--fg); text-decoration:none; }
nav a:hover { background:var(--code); }
nav a.sub { font-size:.78rem; padding-left:1.1rem; color:var(--muted); }
main { padding:2rem 2.2rem 6rem; min-width:0; }
section.page { display:none; }
section.page.on { display:block; }
h1 { font-size:1.9rem; line-height:1.2; margin:.2em 0 .5em;
     border-bottom:1px solid var(--line); padding-bottom:.3em; }
h2 { font-size:1.28rem; margin:1.8em 0 .5em; }
h3 { font-size:1.05rem; margin:1.4em 0 .4em; }
p, li { font-size:.95rem; }
img { max-width:100%; height:auto; border:1px solid var(--line); border-radius:6px;
      background:#fff; margin:.6em 0; display:block; }
table { border-collapse:collapse; width:100%; margin:1em 0; font-size:.87rem;
        display:block; overflow-x:auto; }
th, td { border-bottom:1px solid var(--line); padding:.42em .7em; text-align:left;
         white-space:nowrap; }
th { color:var(--muted); font-size:.76rem; text-transform:uppercase;
     letter-spacing:.05em; }
code { background:var(--code); padding:.12em .35em; border-radius:3px;
       font-family:ui-monospace,Menlo,Consolas,monospace; font-size:.87em; }
pre { background:var(--code); padding:.9em 1.1em; border-radius:6px;
      overflow-x:auto; border:1px solid var(--line); }
pre code { background:none; padding:0; }
blockquote { margin:1em 0; padding:.6em 1.1em; border-left:3px solid var(--accent2);
             background:var(--code); border-radius:0 5px 5px 0; }
blockquote p { margin:.3em 0; }
a { color:var(--accent2); }
hr { border:none; border-top:1px solid var(--line); margin:2.2em 0; }
@media (max-width:820px) {
  #wrap { grid-template-columns:1fr; }
  nav { position:static; height:auto; border-right:none;
        border-bottom:1px solid var(--line); }
  main { padding:1.4rem 1.1rem 4rem; }
}
"""


def github_slugify(value: str, separator: str) -> str:
    """Heading ids that match GitHub's own anchors.

    python-markdown's default slugify strips non-ASCII, so Chinese headings
    collapse to "1", "2", "3" — meaningless, and they do not match the
    table-of-contents links that work when the same file is read on GitHub.
    This keeps Unicode word characters so both renderings agree.
    """
    value = value.strip().lower()
    value = re.sub(r"[^\w\s-]", "", value, flags=re.UNICODE)
    return re.sub(r"\s+", separator, value).strip(separator)


def rewrite_paths(body: str, source: Path) -> str:
    """Make relative links and images resolve from reports/."""
    rel = source.parent.relative_to(ROOT)
    prefix = "../" + (f"{rel.as_posix()}/" if rel.as_posix() != "." else "")

    def fix(m: re.Match) -> str:
        attr, url = m.group(1), m.group(2)
        if url.startswith(("http", "#", "/", "data:", "mailto:")):
            return m.group(0)
        # cross-README links become in-page tab switches
        for slug, _, path in PAGES:
            target = (source.parent / url).resolve()
            if target == path.resolve():
                return f'{attr}="#{slug}"'
        return f'{attr}="{prefix}{url}"'

    return re.sub(r'(src|href)="([^"]+)"', fix, body)


def main():
    REPORTS.mkdir(exist_ok=True)
    md = markdown.Markdown(
        extensions=["tables", "fenced_code", "toc", "attr_list"],
        extension_configs={"toc": {"slugify": github_slugify}})

    sections, nav = [], []
    for slug, title, path in PAGES:
        if not path.exists():
            print(f"  skip (missing): {path}")
            continue
        md.reset()
        body = rewrite_paths(md.convert(path.read_text(encoding="utf-8")), path)
        sections.append(f'<section class="page" id="{slug}">{body}</section>')

        heads = re.findall(r'<h2[^>]*id="([^"]+)"[^>]*>(.*?)</h2>', body)
        links = "".join(
            f'<a class="sub" href="#{slug}::{hid}">{re.sub("<[^>]+>", "", txt)}</a>'
            for hid, txt in heads[:9])
        nav.append(f'<a href="#{slug}" data-slug="{slug}">{html.escape(title)}</a>{links}')
        print(f"  rendered {title} ({len(body):,} chars, {len(heads)} sections)")

    out = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Semiconductor Quality ML — report</title>
<style>{CSS}</style></head><body>
<div id="wrap">
<nav><h2>Report</h2>{''.join(nav)}</nav>
<main>{''.join(sections)}</main>
</div>
<script>
const pages = [...document.querySelectorAll('section.page')];
const links = [...document.querySelectorAll('nav a[data-slug]')];
function show(slug, anchor) {{
  const target = pages.find(p => p.id === slug) || pages[0];
  pages.forEach(p => p.classList.toggle('on', p === target));
  links.forEach(a => a.style.fontWeight = a.dataset.slug === target.id ? '700' : '400');
  if (anchor) {{
    const el = target.querySelector('[id="' + anchor + '"]');
    if (el) {{ el.scrollIntoView(); return; }}
  }}
  scrollTo(0, 0);
}}
function route() {{
  const raw = decodeURIComponent(location.hash.slice(1));
  if (!raw) {{ show(pages[0].id); return; }}
  const [slug, anchor] = raw.split('::');
  if (pages.some(p => p.id === slug)) {{ show(slug, anchor); return; }}
  // Not a page id — it is an in-page anchor, e.g. a table-of-contents link
  // inside a document. Stay on the current page and scroll to it.
  const current = pages.find(p => p.classList.contains('on')) || pages[0];
  if (!current.classList.contains('on')) show(current.id);
  const el = current.querySelector('[id="' + raw.replace(/"/g, '\\\\"') + '"]');
  if (el) el.scrollIntoView();
}}
addEventListener('hashchange', route);
route();
</script>
</body></html>"""
    dest = REPORTS / "index.html"
    dest.write_text(out, encoding="utf-8")
    print(f"\nwrote {dest} ({len(out):,} bytes)")


if __name__ == "__main__":
    main()
