"""Download the AI4I 2020 dataset from UCI into data/raw/.

Usage:
    python scripts/download_data.py
"""
import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://archive.ics.uci.edu/static/public/601/ai4i+2020+predictive+maintenance+dataset.zip"
RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    target = RAW_DIR / "ai4i2020.csv"
    if target.exists():
        print(f"Already present: {target}")
        return
    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL, timeout=60) as resp:
        payload = resp.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        zf.extract("ai4i2020.csv", RAW_DIR)
    print(f"Saved to {target}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        sys.exit(f"Download failed: {exc}\nDownload manually from "
                 "https://archive.ics.uci.edu/dataset/601 and place ai4i2020.csv in data/raw/")
