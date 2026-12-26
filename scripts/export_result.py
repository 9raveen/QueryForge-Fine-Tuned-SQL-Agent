#!/usr/bin/env python
"""Copy a run's config + metrics into results/<run>.json (small, safe to commit; episode logs stay out of git).

  python scripts/export_result.py smoke-qwen3b-v2 [--note "what this run is"]
"""

import argparse
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("run_name")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="results")
    ap.add_argument("--note", default="")
    args = ap.parse_args()
    run = Path(args.runs) / args.run_name
    try:
        config = json.loads((run / "config.json").read_text())
        metrics = json.loads((run / "metrics.json").read_text())
    except FileNotFoundError as e:
        print(f"missing {e.filename}; run run_eval.py first", file=sys.stderr)
        return 1
    out = Path(args.out)
    out.mkdir(exist_ok=True)
    (out / f"{args.run_name}.json").write_text(json.dumps({"run": args.run_name, "note": args.note, "config": config, "metrics": metrics}, indent=2))
    ex = metrics["ex"]
    print(f"wrote {out / (args.run_name + '.json')}  EX {100 * ex['mean']:.1f}% (n={metrics['n']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
