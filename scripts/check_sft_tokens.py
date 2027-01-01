#!/usr/bin/env python
"""Verify the SFT loss mask against the REAL tokenizer/chat template (needs `pip install transformers`; no GPU, no model weights).

  python scripts/check_sft_tokens.py --model Qwen/Qwen2.5-Coder-3B-Instruct
Prints token-length statistics and one decoded example with the trained spans marked as [[ ... ]]. Any template problem
raises TemplateMismatch. Paste the output back before running any training job.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlagent.sft_data import tokenize_file, tokenize_record  # noqa: E402
from sqlagent.tools import TOOL_SCHEMAS  # noqa: E402


def marked(tok, item) -> str:
    out, i, ids, labels = [], 0, item["input_ids"], item["labels"]
    while i < len(ids):
        j = i
        while j < len(ids) and (labels[j] != -100) == (labels[i] != -100):
            j += 1
        text = tok.decode(ids[i:j])
        out.append(f"[[{text}]]" if labels[i] != -100 else text)
        i = j
    return "".join(out)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-Coder-3B-Instruct")
    ap.add_argument("--data", default="data/sft")
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--template-kwargs", default="{}")
    ap.add_argument("--show-style", default="recover_column")
    ap.add_argument("--no-schema-in-prompt", action="store_true")
    ap.add_argument("--plain-calls", action="store_true")
    args = ap.parse_args()
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    kw = json.loads(args.template_kwargs)
    tools = None if args.no_schema_in_prompt else TOOL_SCHEMAS
    for split in ("train", "val"):
        items, stats = tokenize_file(tok, f"{args.data}/{split}.jsonl", tools, max_len=args.max_len, template_kwargs=kw, plain_calls=args.plain_calls)
        print(split, json.dumps(stats))
    record = next(json.loads(line) for line in open(f"{args.data}/train.jsonl", encoding="utf-8") if json.loads(line)["style"] == args.show_style)
    item = tokenize_record(tok, record, tools, max_len=100000, template_kwargs=kw, plain_calls=args.plain_calls)
    text = marked(tok, item)
    if tools is not None:
        assert "<tools>" in text or "list_tables" in text, "the chat template did not render the tool schemas"
    if args.plain_calls:
        assert "<tool_call>" not in text, "plain-calls text must contain no <tool_call> tokens"
        assert all(s.startswith('{"name"') for s in (x.split("]]")[0] for x in text.split("[[")[1:])), "a trained span does not start with the JSON call"
    else:
        assert "<tool_call>" in text
    for span in text.split("[[")[1:]:
        trained = span.split("]]")[0]
        assert "<|im_start|>" not in trained and "<tool_response>" not in trained, f"trained span leaks context: {trained[:80]!r}"
    print(f"\n=== {record['example_id']} ({record['style']}), trained turns {record['train_turns']} ===\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
