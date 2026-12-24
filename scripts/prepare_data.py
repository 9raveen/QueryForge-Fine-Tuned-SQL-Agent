#!/usr/bin/env python
"""Build (or re-verify) the frozen train/val/test splits.

Build:
  python scripts/prepare_data.py \
      --spider-root data/raw/spider \
      --bird-train-root data/raw/bird/train --bird-dev-root data/raw/bird/dev \
      --out data/processed --splits-file configs/splits.json

Re-verify processed files (run before every training job; exits 1 on any leakage):
  python scripts/prepare_data.py --check-only --out data/processed --splits-file configs/splits.json
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlagent.data import LeakageError, check_processed, prepare_dataset  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--spider-root")
    p.add_argument("--bird-train-root")
    p.add_argument("--bird-dev-root")
    p.add_argument("--out", default="data/processed")
    p.add_argument("--splits-file", default="configs/splits.json")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--val-fraction", type=float, default=0.1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--gold-timeout", type=float, default=30.0, help="seconds per gold query")
    p.add_argument("--refreeze", action="store_true", help="ignore an existing splits file and recompute it")
    p.add_argument("--keep-empty-gold", action="store_true", help="keep train/val examples whose gold query returns no rows (default: drop them)")
    p.add_argument("--check-only", action="store_true", help="only re-verify processed files against the splits file")
    args = p.parse_args()

    if args.check_only:
        problems = check_processed(args.out, args.splits_file)
        for line in problems:
            print("LEAKAGE:", line)
        print("check failed" if problems else "check passed: no leakage, processed files match the frozen splits")
        return 1 if problems else 0

    try:
        prepare_dataset(
            out_dir=args.out,
            splits_file=args.splits_file,
            spider_root=args.spider_root,
            bird_train_root=args.bird_train_root,
            bird_dev_root=args.bird_dev_root,
            seed=args.seed,
            val_fraction=args.val_fraction,
            workers=args.workers,
            gold_timeout_s=args.gold_timeout,
            refreeze=args.refreeze,
            drop_empty_gold=not args.keep_empty_gold,
        )
    except LeakageError as exc:
        print(f"LEAKAGE, nothing written: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())