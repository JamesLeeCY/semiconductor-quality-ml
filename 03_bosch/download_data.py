"""Download the Bosch Production Line Performance training data.

Requires a Kaggle API token at ~/.kaggle/kaggle.json and acceptance of the
competition rules at
https://www.kaggle.com/c/bosch-production-line-performance/rules

Only the training files needed for this sub-project are fetched:
  train_numeric.csv  — station measurements + the Response label
  train_date.csv     — per-station timestamps, the source of the flow graph
train_categorical.csv is skipped: it is large, ~all-null, and contributes
nothing to the process-graph story.
"""
import sys
import zipfile
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi

COMP = "bosch-production-line-performance"
FILES = ["train_numeric.csv.zip", "train_date.csv.zip"]
DATA_DIR = Path(__file__).parent / "data"


def main():
    DATA_DIR.mkdir(exist_ok=True)
    api = KaggleApi()
    api.authenticate()

    for name in FILES:
        csv_name = name.replace(".zip", "")
        csv_path = DATA_DIR / csv_name
        if csv_path.exists() and csv_path.stat().st_size > 0:
            print(f"skip (exists): {csv_name} ({csv_path.stat().st_size:,} bytes)")
            continue
        print(f"downloading {name} ...", flush=True)
        # the competition serves these already-zipped; ask for the exact listed name
        api.competition_download_file(COMP, name, path=str(DATA_DIR), quiet=False)
        for zip_path in (DATA_DIR / name, DATA_DIR / f"{name}.zip"):
            if zip_path.exists():
                print(f"unzipping {zip_path.name} ...", flush=True)
                with zipfile.ZipFile(zip_path) as z:
                    z.extractall(DATA_DIR)
                zip_path.unlink()
                break
        print(f"  -> {csv_path} ({csv_path.stat().st_size:,} bytes)", flush=True)

    print("done.")


if __name__ == "__main__":
    sys.exit(main())
