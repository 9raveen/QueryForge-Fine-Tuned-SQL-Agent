#!/usr/bin/env python
"""Pack data/raw into one zip for a Kaggle dataset (Kaggle allows 1000 files per upload, or a single .zip).

  python scripts/make_kaggle_zip.py            ->  sql_agent_raw.zip
Skips macOS junk, nested .zip files (already extracted) and Spider's unused test_database.
Uses forward slashes inside the archive so it unpacks correctly on Linux.
"""

import argparse
import sys
import zipfile
from pathlib import Path

SKIP_DIRS = {"__MACOSX", "test_database"}
SKIP_NAMES = {".DS_Store", "Thumbs.db"}


def keep(path: Path) -> bool:
    return not (SKIP_DIRS & set(path.parts)) and path.name not in SKIP_NAMES and path.suffix.lower() != ".zip" and not path.name.startswith("._")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--out", default="sql_agent_raw.zip")
    args = ap.parse_args()
    root = Path(args.root)
    if not root.is_dir():
        print(f"{root} not found; run from the repo root", file=sys.stderr)
        return 1
    files = sorted(p for p in root.rglob("*") if p.is_file() and keep(p.relative_to(root)))
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as z:
        for p in files:
            z.write(p, p.relative_to(root).as_posix())
    size = Path(args.out).stat().st_size / 1e6
    print(f"{len(files)} files -> {args.out} ({size:.0f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
