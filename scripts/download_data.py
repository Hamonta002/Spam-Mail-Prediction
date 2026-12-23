"""Download real multi-corpus phishing/spam email datasets from Hugging Face.

Source: puyang2025/seven-phishing-email-datasets
Contains 7 email corpora: Assassin, CEAS-08, Enron, Ling, TREC-05, TREC-06, TREC-07.
Labels: 0 = benign/legitimate (ham), 1 = phishing/spam.

Run:
    python scripts/download_data.py
"""
from __future__ import annotations

from pathlib import Path
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = REPO_ROOT / "data" / "raw"
BASE_URL = (
    "https://huggingface.co/datasets/puyang2025/seven-phishing-email-datasets/resolve/main"
)
FILES = ["eval.parquet", "test.parquet"]


def download_file(filename: str, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    out_path = dest_dir / filename
    if out_path.exists() and out_path.stat().st_size > 1_000_000:
        print(f"[skip] {out_path} already exists ({out_path.stat().st_size / 1e6:.1f} MB)")
        return out_path

    url = f"{BASE_URL}/{filename}"
    print(f"[download] {url} -> {out_path}")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        tmp_path = out_path.with_suffix(out_path.suffix + ".part")
        total = 0
        with tmp_path.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
                    total += len(chunk)
        tmp_path.replace(out_path)
    print(f"[done] {out_path} ({total / 1e6:.1f} MB)")
    return out_path


def main() -> None:
    for fname in FILES:
        download_file(fname, RAW_DIR)


if __name__ == "__main__":
    main()
