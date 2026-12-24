#!/usr/bin/env python
"""Pre-flight check of the raw downloads: layout found, example/database counts, missing database files.

  python scripts/check_raw.py --spider-root data/raw/spider --bird-dev-root data/raw/bird/dev
  python scripts/check_raw.py --spider-root data/raw/spider --bird-train-root data/raw/bird/train --bird-dev-root data/raw/bird/dev

Exits 1 if any question points at a database file that was not found.
Count mismatches are warnings: BIRD has published revised dev releases, so a different count can be legitimate.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlagent.data import load_bird, load_spider  # noqa: E402

# Published sizes as (examples, databases).
# Spider: train_spider 7000/140 + train_others 1659/6, dev 1034/20. BIRD: train 9428/69, dev 1534/11.
EXPECTED = {
    "spider train": (8659, 146),
    "spider dev": (1034, 20),
    "bird train": (9428, 69),
    "bird dev": (1534, 11),
}


def report(name: str, examples) -> int:
    n_dbs = len({e.db_id for e in examples})
    missing = sorted({e.db_id for e in examples if not e.db_path})
    n_missing = sum(1 for e in examples if not e.db_path)
    expected = EXPECTED[name]
    flag = "" if expected == (len(examples), n_dbs) else f"   <-- published: {expected[0]} examples / {expected[1]} databases"
    print(f"{name:13s} {len(examples):6d} examples  {n_dbs:4d} databases  {n_missing:5d} examples without a database file{flag}")
    if missing:
        print("   missing:", ", ".join(missing[:10]) + (f" (+{len(missing) - 10} more)" if len(missing) > 10 else ""))
    return n_missing


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spider-root")
    p.add_argument("--bird-train-root")
    p.add_argument("--bird-dev-root")
    args = p.parse_args()
    if not (args.spider_root or args.bird_train_root or args.bird_dev_root):
        p.error("give at least one root")

    n_missing = 0
    try:
        if args.spider_root:
            train, dev = load_spider(args.spider_root)
            n_missing += report("spider train", train) + report("spider dev", dev)
        if args.bird_train_root or args.bird_dev_root:
            train, dev = load_bird(args.bird_train_root, args.bird_dev_root)
            if args.bird_train_root:
                n_missing += report("bird train", train)
            if args.bird_dev_root:
                n_missing += report("bird dev", dev)
    except FileNotFoundError as exc:
        print(f"layout problem: {exc}", file=sys.stderr)
        print("Check the folder names against the README; if a zip contains another zip, unzip that too.", file=sys.stderr)
        return 1

    print("OK: every question has its database file." if n_missing == 0 else "PROBLEM: some database files were not found.")
    return 1 if n_missing else 0


if __name__ == "__main__":
    sys.exit(main())