"""Turn SFT trajectories into (input_ids, labels) with loss only on the assistant turns in ``train_turns``.

Method (robust to any append-only chat template): render the chat template to text, compute the character range of
each trained assistant turn by diffing ``template(messages[:i], add_generation_prompt=True)`` against
``template(messages[:i+1])``, tokenize the whole conversation once with offsets, and label the tokens inside those
ranges. Every assumption is checked; a template or tokenizer that breaks one raises instead of silently mis-masking.
"""

from __future__ import annotations

import json
from typing import Sequence

from sqlagent.toolparse import plain_tool_calls


class TemplateMismatch(ValueError):
    """The chat template is not append-only, or a mask boundary does not fall on a token boundary."""


def _render(tok, messages, tools, add_generation_prompt: bool, kw: dict) -> str:
    return tok.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=add_generation_prompt, **kw)


def completion_spans(tok, messages: Sequence[dict], train_turns: Sequence[int], tools, kw: dict | None = None) -> tuple[str, list[tuple[int, int]]]:
    """(full conversation text, [(start, end) char range of each trained assistant completion])."""
    kw = kw or {}
    full = _render(tok, messages, tools, False, kw)
    spans = []
    for i in train_turns:
        prompt = _render(tok, messages[:i], tools, True, kw)
        upto = _render(tok, messages[: i + 1], tools, False, kw)
        if not upto.startswith(prompt):
            raise TemplateMismatch(f"turn {i}: template(messages[:{i + 1}]) does not extend the generation prompt")
        if not full.startswith(upto):
            raise TemplateMismatch(f"turn {i}: the template is not append-only (a later message changed earlier text)")
        spans.append((len(prompt), len(upto.rstrip())))  # drop the newline the template adds after <|im_end|>
    return full, spans


def tokenize_record(tok, record: dict, tools, *, max_len: int = 2048, template_kwargs: dict | None = None, plain_calls: bool = False) -> dict | None:
    """None if the conversation is longer than ``max_len`` tokens (dropped, never truncated)."""
    messages = plain_tool_calls(record["messages"]) if plain_calls else record["messages"]  # one message in, one out: train_turns still index it
    full, spans = completion_spans(tok, messages, record["train_turns"], tools, template_kwargs)
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(enc["input_ids"]), enc["offset_mapping"]
    if len(ids) > max_len:
        return None
    labels = [-100] * len(ids)
    covered = [[] for _ in spans]
    for k, (s, e) in enumerate(offsets):
        if e <= s:
            continue
        for j, (a, b) in enumerate(spans):
            if a <= s and e <= b:
                labels[k] = ids[k]
                covered[j].append((s, e))
            elif s < b and e > a:  # a token straddles the boundary of a trained span
                raise TemplateMismatch(f"{record['example_id']}: token {k} straddles a mask boundary ({s},{e}) vs ({a},{b})")
    for (a, b), toks in zip(spans, covered):
        if not toks or toks[0][0] != a or toks[-1][1] != b:
            raise TemplateMismatch(f"{record['example_id']}: trained span ({a},{b}) is not fully covered by tokens")
    return {
        "example_id": record["example_id"], "style": record["style"], "input_ids": ids, "labels": labels,
        "n_train_tokens": sum(1 for x in labels if x != -100),
    }  # fmt: skip


def percentile(values: list[int], p: float) -> int:
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))] if values else 0


def tokenize_file(tok, path: str, tools, *, max_len: int = 2048, limit: int = 0, template_kwargs: dict | None = None, plain_calls: bool = False):
    """(examples, stats) for a data/sft/*.jsonl file."""
    out, dropped = [], 0
    with open(path, encoding="utf-8") as fh:
        for n, line in enumerate(fh):
            if limit and n >= limit:
                break
            item = tokenize_record(tok, json.loads(line), tools, max_len=max_len, template_kwargs=template_kwargs, plain_calls=plain_calls)
            if item is None:
                dropped += 1
            else:
                out.append(item)
    lengths = [len(x["input_ids"]) for x in out]
    total = sum(lengths)
    stats = {
        "kept": len(out), "dropped_too_long": dropped, "max_len": max_len,
        "tokens": {"p50": percentile(lengths, 0.5), "p95": percentile(lengths, 0.95), "max": max(lengths, default=0), "total": total},
        "train_token_fraction": round(sum(x["n_train_tokens"] for x in out) / total, 4) if total else 0.0,
    }  # fmt: skip
    return out, stats
