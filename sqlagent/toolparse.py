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


def strip_tool_call(text: str) -> str:
    """The free-text part of a turn, without the tool-call tags (chat templates re-add those from structure)."""
    text = text or ""
    if _TAG.search(text):
        return _TAG_BLOCK.sub("", text).strip()
    obj, span = _find_json_call(text)
    return (text[: span[0]] + text[span[1] :]).strip() if obj is not None else text.strip()
