"""Extract a tool call from raw model text (Hermes/Qwen-style ``<tool_call>{json}</tool_call>`` tags)."""

from __future__ import annotations

import json
import re

_TAG = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL)
_TAG_BLOCK = re.compile(r"<tool_call>.*?(?:</tool_call>|$)", re.DOTALL)


def parse_tool_call(text: str) -> tuple[dict | None, str | None]:
    """Return ({"name": str, "arguments": dict | str}, None) or (None, reason). Takes the first call."""
    text = text or ""
    candidates = _TAG.findall(text)
    if not candidates and text.strip().startswith("{"):
        candidates = [text.strip()]  # tolerate a bare JSON object
    if not candidates:
        return None, "no tool call found (expected <tool_call>{...}</tool_call>)"
    try:
        obj = json.loads(candidates[0])
    except json.JSONDecodeError as exc:
        return None, f"tool call is not valid JSON ({exc.msg})"
    if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
        return None, "tool call JSON needs a string 'name' field"
    args = obj.get("arguments", obj.get("parameters", {}))
    return {"name": obj["name"], "arguments": {} if args is None else args}, None


def strip_tool_call(text: str) -> str:
    """The free-text part of a turn, without the tool-call tags (chat templates re-add those from structure)."""
    return _TAG_BLOCK.sub("", text or "").strip()
