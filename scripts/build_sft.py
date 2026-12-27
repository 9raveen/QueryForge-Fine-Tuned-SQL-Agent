#!/usr/bin/env python
"""Build the SFT dataset (Phase 2a: programmatic trajectories) from data/processed.

  python scripts/build_sft.py                      -> data/sft/{train,val}.jsonl + results/sft_stats.json
  python scripts/build_sft.py --max-per-db 100 --seed 13
Large files stay out of git (data/sft/); the small stats file is safe to commit.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlagent.data import load_processed, normalize_question, normalize_sql  # noqa: E402
from sqlagent.trajectories import DEFAULT_MIX, build_trajectories, cap_per_db, dataset_stats  # noqa: E402


def assert_no_test_overlap(examples, tests) -> None:
    sqls = {normalize_sql(e.gold_sql) for e in tests}
    questions = {normalize_question(e.question) for e in tests}
    bad = [e.example_id for e in examples if normalize_sql(e.gold_sql) in sqls or normalize_question(e.question) in questions]
    if bad:
        raise SystemExit(f"LEAKAGE: {len(bad)} training examples duplicate a test question or gold SQL, e.g. {bad[:3]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed")
    ap.add_argument("--out", default="data/sft")
    ap.add_argument("--stats", default="results/sft_stats.json")
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--max-steps", type=int, default=8)
    ap.add_argument("--max-per-db", type=int, default=150, help="0 = no cap")
    ap.add_argument("--mix", default="", help='JSON style weights, e.g. \'{"full": 1}\' (default: %s)' % json.dumps(DEFAULT_MIX))
    ap.add_argument("--limit", type=int, default=0, help="debug: only the first N examples per split")
    args = ap.parse_args()

    splits = load_processed(args.data)
    tests = splits.get("test_a", []) + splits.get("test_b", [])
    mix = json.loads(args.mix) if args.mix else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    all_stats = {"seed": args.seed, "mix": mix or DEFAULT_MIX, "max_per_db": args.max_per_db}
    for split in ("train", "val"):
        examples = splits[split][: args.limit] if args.limit else splits[split]
        assert_no_test_overlap(examples, tests)
        records, skipped = build_trajectories(examples, seed=args.seed, mix=mix, max_steps=args.max_steps)
        before = len(records)
        records = cap_per_db(records, args.max_per_db if split == "train" else 0, args.seed)
        with open(out / f"{split}.jsonl", "w", encoding="utf-8") as fh:
            for r in records:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        stats = dataset_stats(records, skipped)
        stats["capped_away"] = before - len(records)
        stats["source_examples"] = len(examples)
        all_stats[split] = stats
        print(f"{split}: {len(examples)} examples -> {len(records)} trajectories "
              f"({stats['by_style']}), skipped {skipped}, approx tokens p95 {stats['approx_tokens']['p95']}")  # fmt: skip
    Path(args.stats).parent.mkdir(parents=True, exist_ok=True)
    Path(args.stats).write_text(json.dumps(all_stats, indent=2))
    print(f"wrote {out}/train.jsonl, {out}/val.jsonl and {args.stats}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
