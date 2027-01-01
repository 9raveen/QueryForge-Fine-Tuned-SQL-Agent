#!/usr/bin/env python
"""Evaluate a backend on a split. Writes runs/<run-name>/{config.json, episodes.jsonl, metrics.json}.

Harness self-test (no GPU; must score 100%):
  python scripts/run_eval.py --run-name oracle-val --split val --backend oracle --oracle-style full

Hugging Face model, agent loop, 100 sampled questions (run on a GPU machine):
  python scripts/run_eval.py --run-name qwen-zs-val --split val --backend hf --model Qwen/Qwen2.5-Coder-3B-Instruct --limit 100

Single-shot baseline: add --mode single_shot.  Few-shot agent baseline: add --few-shot 3.
Re-running the same command resumes: finished question ids are skipped. Changing settings needs a new --run-name.
"""

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlagent.agent import build_few_shot, run_episodes, run_single_shot  # noqa: E402
from sqlagent.backends import OracleBackend  # noqa: E402
from sqlagent.data import read_jsonl  # noqa: E402
from sqlagent.metrics import aggregate, format_summary, read_episodes  # noqa: E402

GUARDED = ("split", "mode", "backend", "model", "adapter", "few_shot", "seed", "limit", "max_steps",
           "temperature", "provider", "no_schema_in_prompt", "max_new_tokens", "api_extra", "oracle_style", "dtype", "load_in_4bit", "template_kwargs", "plain_calls", "repetition_penalty")  # fmt: skip


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-name", required=True)
    p.add_argument("--split", required=True, choices=["train", "val", "test_a", "test_b"])
    p.add_argument("--backend", required=True, choices=["oracle", "hf", "api"])
    p.add_argument("--mode", default="agent", choices=["agent", "single_shot"])
    p.add_argument("--data", default="data/processed")
    p.add_argument("--out", default="runs")
    p.add_argument("--limit", type=int, default=0, help="evaluate a seeded random sample of this many questions")
    p.add_argument("--seed", type=int, default=13)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-steps", type=int, default=8)
    p.add_argument("--few-shot", type=int, default=0)
    p.add_argument("--eval-timeout", type=float, default=30.0, help="seconds for scoring queries")
    p.add_argument("--metrics-only", action="store_true", help="recompute metrics.json from episodes.jsonl")
    p.add_argument("--oracle-style", default="explore", choices=["direct", "explore", "full"])
    p.add_argument("--model")
    p.add_argument("--provider", choices=["groq", "gemini", "openrouter"], help="for --backend api; key from GROQ_API_KEY / GEMINI_API_KEY / OPENROUTER_API_KEY")
    p.add_argument("--api-extra", default="{}", help='JSON merged into the API request body, e.g. \'{"reasoning_effort": "low"}\'')
    p.add_argument("--workers", type=int, default=2, help="api concurrency")
    p.add_argument("--min-interval", type=float, default=0.0, help="api: min seconds between requests (rate limits)")
    p.add_argument("--adapter")
    p.add_argument("--dtype", default="float16")
    p.add_argument("--load-in-4bit", action="store_true")
    p.add_argument("--no-schema-in-prompt", action="store_true", help="hf: do not print the tool schemas in the prompt (for models fine-tuned that way)")
    p.add_argument("--plain-calls", action="store_true", help="hf: show earlier tool calls as plain JSON text (for models trained with --plain-calls)")
    p.add_argument("--repetition-penalty", type=float, default=None, help="hf: override the model default (Qwen2.5 ships 1.05, which also applies to greedy decoding)")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--template-kwargs", default="{}", help='JSON, e.g. \'{"enable_thinking": false}\' for Qwen3')
    return p.parse_args()


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except Exception:
        return ""


def versions() -> dict:
    out = {"python": sys.version.split()[0]}
    for pkg in ("torch", "transformers", "peft", "vllm"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            pass
    return out


def make_backend(args, examples):
    if args.backend == "oracle":
        return OracleBackend(examples, style=args.oracle_style)
    if not args.model:
        raise SystemExit(f"--backend {args.backend} needs --model")
    if args.backend == "api":
        from sqlagent.backends import ApiBackend

        if not args.provider:
            raise SystemExit("--backend api needs --provider")
        return ApiBackend(args.provider, args.model, temperature=args.temperature, workers=args.workers, min_interval_s=args.min_interval, max_tokens=args.max_new_tokens, extra=json.loads(args.api_extra))
    from sqlagent.backends import HFBackend

    return HFBackend(
        args.model, adapter=args.adapter, dtype=args.dtype, max_new_tokens=args.max_new_tokens,
        temperature=args.temperature, load_in_4bit=args.load_in_4bit, template_kwargs=json.loads(args.template_kwargs), schema_in_prompt=not args.no_schema_in_prompt,
        plain_calls=args.plain_calls, repetition_penalty=args.repetition_penalty,
    )  # fmt: skip


def main() -> int:
    args = parse_args()
    run_dir = Path(args.out) / args.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    episodes_path, config_path = run_dir / "episodes.jsonl", run_dir / "config.json"
    split_path = Path(args.data) / f"{args.split}.jsonl"

    if not args.metrics_only:
        settings = {k: getattr(args, k) for k in GUARDED}
        if config_path.exists():
            old = json.loads(config_path.read_text())["settings"]
            changed = {k: (old[k], v) for k, v in settings.items() if k in old and old[k] != v}  # settings added later are not compared
            if changed:
                print(f"run '{args.run_name}' already exists with different settings {changed}; use a new --run-name", file=sys.stderr)
                return 2
        else:
            config_path.write_text(json.dumps(
                {"settings": settings, "git_sha": git_sha(), "split_file_sha256": sha256(split_path),
                 "versions": versions(), "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=2))  # fmt: skip

        examples = read_jsonl(split_path)
        if args.limit and args.limit < len(examples):
            examples = random.Random(args.seed).sample(examples, args.limit)
        done = {r["example_id"] for r in read_episodes(episodes_path)} if episodes_path.exists() else set()
        todo = [e for e in examples if e.example_id not in done]
        print(f"{len(examples)} questions selected, {len(done)} already done, {len(todo)} to run")

        if todo:
            backend = make_backend(args, examples)
            few_shot = None
            if args.mode == "agent" and args.few_shot:
                few_shot = build_few_shot(read_jsonl(Path(args.data) / "train.jsonl"), args.few_shot, seed=args.seed, max_steps=args.max_steps)
            t0, count = time.time(), 0
            with open(episodes_path, "a", encoding="utf-8") as fh:

                def write(rec):
                    nonlocal count
                    fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fh.flush()
                    count += 1
                    if count % 25 == 0:
                        print(f"  {count}/{len(todo)} done, {time.time() - t0:.0f}s elapsed", flush=True)

                if args.mode == "agent":
                    run_episodes(todo, backend, max_steps=args.max_steps, batch_size=args.batch_size,
                                 few_shot=few_shot, eval_timeout_s=args.eval_timeout, on_record=write)  # fmt: skip
                else:
                    run_single_shot(todo, backend, batch_size=args.batch_size, eval_timeout_s=args.eval_timeout, on_record=write)
            print(f"ran {len(todo)} episodes in {time.time() - t0:.0f}s")
        ids = {e.example_id for e in examples}
        records = [r for r in read_episodes(episodes_path) if r["example_id"] in ids]
    else:
        records = read_episodes(episodes_path)

    metrics = aggregate(records)
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    print(format_summary(metrics))
    return 0


if __name__ == "__main__":
    sys.exit(main())
