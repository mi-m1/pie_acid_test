#!/usr/bin/env python3
"""Download the raw datasets used in this chapter.

Fetches five sources into ``data/raw/`` (relative to the repo root):

1. Ramisch compound datasets (``.tar.gz`` archive).
2. EACL 2021 dataset attachment (``.zip`` archive).
3. SemEval-2022 Task 2 idiomaticity repo (cloned from GitHub).
4. DICE dataset (cloned from the Hugging Face Hub).
5. Finding-Idiomaticity-in-Word-Representations repo (cloned from GitHub).

Re-running is safe: anything already present is skipped unless ``--force``
is passed.

Usage:
    python preprocessing/src/1_grab_datasets.py [--force]
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tarfile
import urllib.request
import zipfile
from pathlib import Path

# Repo root is two levels up from preprocessing/src/.
REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "data" / "raw"

# --- archive downloads ------------------------------------------------------
# Each entry: (destination subdir, url, archive type).
ARCHIVES = [
    (
        "compounds_ramisch",
        "https://pageperso.lis-lab.fr/~carlos.ramisch/download_files/compounds/comp-datasets-release-v2.tar.gz",
        "tar.gz",
    ),
    (
        "eacl2021",
        "https://aclanthology.org/attachments/2021.eacl-main.310.Dataset.zip",
        "zip",
    ),
]

# --- git clones -------------------------------------------------------------
# Each entry: (destination subdir, clone url).
REPOS = [
    (
        "semeval2022_task2",
        "https://github.com/H-TayyarMadabushi/SemEval_2022_Task2-idiomaticity.git",
    ),
    (
        "dice",
        "https://huggingface.co/datasets/mmi01/DICE",
    ),
    (
        "finding_idiomaticity",
        "https://github.com/risehnhew/Finding-Idiomaticity-in-Word-Representations.git",
    ),
]


def download(url: str, dest: Path) -> None:
    """Stream ``url`` to ``dest`` with a basic progress indicator."""
    print(f"  downloading {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req) as resp, open(tmp, "wb") as fh:
        total = int(resp.headers.get("Content-Length", 0))
        read = 0
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            fh.write(chunk)
            read += len(chunk)
            if total:
                pct = 100 * read / total
                print(f"\r  {read / 1e6:7.1f} / {total / 1e6:.1f} MB ({pct:5.1f}%)",
                      end="", flush=True)
    if total:
        print()
    tmp.rename(dest)


def extract(archive: Path, dest: Path, kind: str) -> None:
    """Extract ``archive`` of the given ``kind`` into ``dest``."""
    print(f"  extracting into {dest}")
    dest.mkdir(parents=True, exist_ok=True)
    if kind == "tar.gz":
        with tarfile.open(archive, "r:gz") as tf:
            tf.extractall(dest)
    elif kind == "zip":
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(dest)
    else:  # pragma: no cover - guarded by config
        raise ValueError(f"unknown archive kind: {kind}")


def grab_archive(name: str, url: str, kind: str, force: bool) -> None:
    dest = RAW_DIR / name
    if dest.exists() and not force:
        print(f"[skip] {name} already present at {dest}")
        return
    if dest.exists():
        shutil.rmtree(dest)

    print(f"[grab] {name}")
    suffix = ".tar.gz" if kind == "tar.gz" else ".zip"
    archive = RAW_DIR / f"{name}{suffix}"
    download(url, archive)
    extract(archive, dest, kind)
    archive.unlink()  # drop the archive once extracted
    print(f"[done] {name} -> {dest}")


def grab_repo(name: str, url: str, force: bool) -> None:
    dest = RAW_DIR / name
    if dest.exists() and not force:
        print(f"[skip] {name} already present at {dest}")
        return
    if dest.exists():
        shutil.rmtree(dest)

    print(f"[grab] {name} (git clone {url})")
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "clone", "--depth", "1", url, str(dest)],
        check=True,
    )
    print(f"[done] {name} -> {dest}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--force",
        action="store_true",
        help="re-download datasets even if they already exist",
    )
    args = parser.parse_args()

    print(f"Raw data directory: {RAW_DIR}")
    for name, url, kind in ARCHIVES:
        grab_archive(name, url, kind, args.force)
    for name, url in REPOS:
        grab_repo(name, url, args.force)

    print("\nAll datasets ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
