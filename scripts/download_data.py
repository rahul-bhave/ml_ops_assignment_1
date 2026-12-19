"""Download the UCI Heart Disease (Cleveland, 14 attributes) file.

Usage:
    python scripts/download_data.py            # download only if missing
    python scripts/download_data.py --force    # always re-download

The file is verified against a SHA-256 checksum so every run starts from
byte-identical data. If the UCI server is unreachable, a public GitHub mirror
of the same file is tried; if a verified copy is already on disk it is reused.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = ROOT / "data" / "raw" / "processed.cleveland.data"

SOURCES = [
    "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data",
    "https://raw.githubusercontent.com/StatQuest/logistic_regression_demo/master/processed.cleveland.data",
]
SHA256 = "a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8"


def checksum(data: bytes) -> str:
    # Normalise line endings so a Windows git checkout (CRLF) still verifies.
    return hashlib.sha256(data.replace(b"\r\n", b"\n")).hexdigest()


def is_valid(path: Path) -> bool:
    return path.exists() and checksum(path.read_bytes()) == SHA256


def download(force: bool = False) -> Path:
    if not force and is_valid(TARGET):
        print(f"[data] verified copy already present: {TARGET}")
        return TARGET

    TARGET.parent.mkdir(parents=True, exist_ok=True)
    for url in SOURCES:
        try:
            print(f"[data] downloading {url}")
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read()
        except Exception as exc:  # noqa: BLE001 - try the next source
            print(f"[data]   failed: {exc}")
            continue
        if checksum(data) != SHA256:
            print("[data]   checksum mismatch, trying next source")
            continue
        TARGET.write_bytes(data)
        print(f"[data] saved {len(data)} bytes to {TARGET}")
        return TARGET

    if is_valid(TARGET):
        print("[data] all downloads failed; keeping the verified copy on disk")
        return TARGET
    raise SystemExit("[data] could not obtain a verified copy of the dataset")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="re-download even if present")
    download(force=parser.parse_args().force)
    sys.exit(0)
