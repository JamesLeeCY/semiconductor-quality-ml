"""Download the PHM Society 2016 CMP Data Challenge archive.

The challenge page still serves the archive directly (no login), but the
URLs contain spaces and the host has been flaky, so each candidate URL is
tried in turn and the response is checked to be a real zip rather than an
HTML error page.
"""
from __future__ import annotations

import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

DATA_DIR = Path(__file__).parent / "data"
UA = {"User-Agent": "Mozilla/5.0 (compatible; portfolio-data-fetch/1.0)"}

# The challenge page still links these, but phmsociety.org migrated and now
# 404s on them. The Internet Archive holds both, so they are the live source.
_ORIG = "https://www.phmsociety.org/sites/phmsociety.org/files/"
CANDIDATES = [
    ("training_and_test", [
        _ORIG + "2016 PHM DATA CHALLENGE CMP DATA SET.zip",
        "https://web.archive.org/web/20180413091420if_/" + _ORIG
        + "2016%20PHM%20DATA%20CHALLENGE%20CMP%20DATA%20SET.zip",
    ]),
    ("validation", [
        _ORIG + "2016 PHM DATA CHALLENGE CMP VALIDATION DATA SET.zip",
        "https://web.archive.org/web/20180413091303if_/" + _ORIG
        + "2016%20PHM%20DATA%20CHALLENGE%20CMP%20VALIDATION%20DATA%20SET.zip",
    ]),
]


def fetch(name: str, urls: list[str]) -> Path | None:
    dest = DATA_DIR / f"{name}.zip"
    if dest.exists() and dest.stat().st_size > 100_000:
        print(f"skip (exists): {dest.name} ({dest.stat().st_size:,} bytes)")
        return dest
    for url in urls:
        quoted = urllib.parse.quote(url, safe=":/%")
        print(f"fetching {name} ...\n  {quoted}", flush=True)
        try:
            req = urllib.request.Request(quoted, headers=UA)
            with urllib.request.urlopen(req, timeout=300) as r, open(dest, "wb") as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError) as e:
            print(f"  FAILED: {type(e).__name__}: {e}")
            dest.unlink(missing_ok=True)
            continue
        if not zipfile.is_zipfile(dest):
            print(f"  FAILED: response is not a zip ({dest.stat().st_size:,} bytes)")
            dest.unlink()
            continue
        print(f"  -> {dest} ({dest.stat().st_size:,} bytes)")
        return dest
    return None


def main() -> int:
    DATA_DIR.mkdir(exist_ok=True)
    got = []
    for name, urls in CANDIDATES:
        p = fetch(name, urls)
        if p:
            out = DATA_DIR / name
            out.mkdir(exist_ok=True)
            with zipfile.ZipFile(p) as z:
                z.extractall(out)
            print(f"  extracted {len(list(out.rglob('*')))} entries to {out}")
            got.append(name)
    if not got:
        print("\nNo archive retrieved. Fall back to the challenge page:\n"
              "  https://phmsociety.org/conference/annual-conference-of-the-phm-society/"
              "annual-conference-of-the-prognostics-and-health-management-society-2016/"
              "phm-data-challenge-4/")
        return 1
    print(f"\nretrieved: {', '.join(got)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
