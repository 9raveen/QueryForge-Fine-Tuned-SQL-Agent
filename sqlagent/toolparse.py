"""Extract a tool call from raw model text (Hermes/Qwen-style ``<tool_call>{json}</tool_call>`` tags)."""

from __future__ import annotations

import json
import re

_TAG = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)
_TAG_BLOCK = re.compile(r"<tool_call>.*?(?:</tool_call>|$)", re.DOTALL)


_FENCE = re.compile(r"```(?:json|JSON)?\s*(\{.*?\})\s*```", re.DOTALL)
_DEC = json.JSONDecoder()


def _find_json_call(text: str):
    """Fallback for models that ignore the tag format: first JSON object with a string 'name' and
    'arguments'/'parameters', fenced or not. Returns (obj, (start, end)) or (None, None)."""
    for m in re.finditer(r"\{", text):
        try:
            obj, end = _DEC.raw_decode(text, m.start())
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and ("arguments" in obj or "parameters" in obj):
            start = m.start()
            fence = _FENCE.search(text)
            if fence and fence.start() <= start and fence.end() >= end:
                return obj, (fence.start(), fence.end())
            return obj, (start, end)
    return None, None


def parse_tool_call(text: str) -> tuple[dict | None, str | None]:
    """Return ({"name": str, "arguments": dict | str}, None) or (None, reason). Takes the first call."""
    text = text or ""
    candidates = _TAG.findall(text)
    if candidates:
        try:
            obj = json.loads(candidates[0])
        except json.JSONDecodeError as exc:
            return None, f"tool call is not valid JSON ({exc.msg})"
    else:
        obj, _ = _find_json_call(text)  # tolerate fenced / bare JSON
        if obj is None:
            return None, "no tool call found (expected <tool_call>{...}</tool_call>)"
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None, "tool call JSON needs a string 'name' field"
    args = obj.get("arguments", obj.get("parameters", {}))
    return {"name": obj["name"], "arguments": {} if args is None else args}, None


def plain_tool_calls(messages: list[dict]) -> list[dict]:
    """Copy of ``messages`` where each assistant tool call is written as plain JSON text in ``content``.

    Qwen's chat template renders structured calls with the special tokens <tool_call> / </tool_call>. Their output
    embeddings are barely trained in Qwen2.5-Coder, so LoRA cannot teach the model to *emit* them (it wrote
    <|im_start|>/<|im_end|> instead). Plain JSON uses ordinary tokens; the parser accepts bare JSON.
    """
    out = []
    for m in messages:
        calls = m.get("tool_calls") if m.get("role") == "assistant" else None
        if not calls:
            out.append(m)
            continue
        parts = [(m.get("content") or "").strip()]
        for tc in calls:
            fn = tc["function"]
            args = fn["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
            parts.append(json.dumps({"name": fn["name"], "arguments": args}))
        out.append({"role": "assistant", "content": "\n".join(p for p in parts if p)})
    return out


def strip_tool_call(text: str) -> str:
    """The free-text part of a turn, without the tool-call tags (chat templates re-add those from structure)."""
    text = text or ""
    if _TAG.search(text):
        return _TAG_BLOCK.sub("", text).strip()
    obj, span = _find_json_call(text)
    return (text[: span[0]] + text[span[1] :]).strip() if obj is not None else text.strip()
