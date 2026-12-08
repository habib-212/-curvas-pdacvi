"""Download and extract the official CURVAS-PDACVI training dataset from Zenodo."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import httpx
from tqdm import tqdm

ZENODO_URL = "https://zenodo.org/records/15720085/files/training_set.zip?download=1"


def download_curvas_dataset(out_dir: Path, extract: bool = True) -> Path:
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / "training_set.zip"

    print(f"Downloading CURVAS-PDACVI dataset from {ZENODO_URL} ...")
    with httpx.stream("GET", ZENODO_URL, follow_redirects=True, timeout=120.0) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with zip_path.open("wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc="training_set.zip") as bar:
            for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                f.write(chunk)
                bar.update(len(chunk))

    if extract:
        print(f"Extracting {zip_path} into {out_dir} ...")
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(out_dir)

    return out_dir


def main() -> None:
    parser = argparse.ArgumentParser(description="Download official CURVAS-PDACVI training_set.zip from Zenodo")
    parser.add_argument("--out-dir", default="./data/raw")
    parser.add_argument("--no-extract", action="store_true")
    args = parser.parse_args()
    download_curvas_dataset(Path(args.out_dir), extract=not args.no_extract)


if __name__ == "__main__":
    main()
