import json
import re

import pytest

from sqlagent.sft_data import TemplateMismatch, completion_spans, percentile, tokenize_file, tokenize_record
from sqlagent.tools import TOOL_SCHEMAS
from sqlagent.trajectories import build_trajectories

SPECIAL = r"<\|im_start\|>|<\|im_end\|>|<tool_call>|</tool_call>|<tool_response>|</tool_response>"


class FakeTok:
    """Qwen-style chat template (grouped tool responses) and an offset-mapping tokenizer, no downloads."""

    def __init__(self, merge_newline_before_tag=False, rewrite_history=False):
        self.vocab, self.merge, self.rewrite = {}, merge_newline_before_tag, rewrite_history

    def apply_chat_template(self, messages, tools=None, tokenize=False, add_generation_prompt=False, **kw):
        out = ""
        for j, m in enumerate(messages):
            role = m["role"]
            if role == "system":
                out += "<|im_start|>system\n" + m["content"] + ("\n# Tools\n" + json.dumps(tools) if tools else "") + "<|im_end|>\n"
            elif role == "user":
                out += "<|im_start|>user\n" + m["content"] + "<|im_end|>\n"
            elif role == "assistant":
                content = m.get("content") or ""
                if self.rewrite and j < len(messages) - 1:
                    content = "(elided)"  # a template that rewrites earlier assistant turns once more messages follow
                out += "<|im_start|>assistant" + ("\n" + content if content else "")
                for tc in m.get("tool_calls") or []:
                    out += "\n<tool_call>\n" + json.dumps({"name": tc["function"]["name"], "arguments": tc["function"]["arguments"]}) + "\n</tool_call>"
                out += "<|im_end|>\n"
            else:
                if messages[j - 1]["role"] != "tool":
                    out += "<|im_start|>user"
                out += "\n<tool_response>\n" + m["content"] + "\n</tool_response>"
                if j == len(messages) - 1 or messages[j + 1]["role"] != "tool":
                    out += "<|im_end|>\n"
        return out + ("<|im_start|>assistant\n" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        pieces = SPECIAL + r"|\n<tool_call>" if self.merge else SPECIAL
        ids, offs = [], []
        for m in re.finditer(f"{pieces}|\\w+|\\s+|[^\\w\\s]", text):
            ids.append(self.vocab.setdefault(m.group(), len(self.vocab)))
            offs.append((m.start(), m.end()))
        return {"input_ids": ids, "offset_mapping": offs}


@pytest.fixture
def records(processed):
    recs, _ = build_trajectories(processed["train"])
    assert {r["style"] for r in recs} >= {"full", "recover_column"}
    return recs


def trained_text(tok, rec, tools=TOOL_SCHEMAS):
    full, spans = completion_spans(tok, rec["messages"], rec["train_turns"], tools)
    return full, [full[a:b] for a, b in spans]


def test_spans_are_exactly_the_trained_assistant_turns(records):
    tok = FakeTok()
    for rec in records[:12]:
        full, texts = trained_text(tok, rec)
        assert len(texts) == len(rec["train_turns"])
        for t in texts:
            assert t.startswith("<tool_call>") and t.endswith("<|im_end|>") and t.count("<tool_call>") == 1
            assert "<tool_response>" not in t and "<|im_start|>" not in t


def test_labels_cover_only_trained_text(records):
    tok = FakeTok()
    for rec in records[:12]:
        item = tokenize_record(tok, rec, TOOL_SCHEMAS)
        inv = {v: k for k, v in tok.vocab.items()}
        trained = "".join(inv[i] for i, l in zip(item["input_ids"], item["labels"]) if l != -100)
        _, texts = trained_text(tok, rec)
        assert re.sub(r"\s+", "", trained) == re.sub(r"\s+", "", "".join(texts))
        assert all(l in (-100, i) for i, l in zip(item["input_ids"], item["labels"]))
        assert item["n_train_tokens"] == sum(1 for l in item["labels"] if l != -100) > 0
        assert "<tool_response>" not in trained and "Error:" not in trained


def test_injected_error_turn_is_not_trained(records):
    tok = FakeTok()
    rec = next(r for r in records if r["style"] == "recover_column")
    bad_sql = rec["messages"][4]["tool_calls"][0]["function"]["arguments"]["sql"]
    assert 4 not in rec["train_turns"]
    item = tokenize_record(tok, rec, TOOL_SCHEMAS)
    inv = {v: k for k, v in tok.vocab.items()}
    trained = "".join(inv[i] for i, l in zip(item["input_ids"], item["labels"]) if l != -100)
    assert bad_sql not in trained and "no such column" not in trained


def test_too_long_is_dropped_not_truncated(records):
    assert tokenize_record(FakeTok(), records[0], TOOL_SCHEMAS, max_len=10) is None


def test_non_append_only_template_is_rejected(records):
    rec = next(r for r in records if r["n_steps"] >= 3)
    with pytest.raises(TemplateMismatch, match="append-only"):
        tokenize_record(FakeTok(rewrite_history=True), rec, TOOL_SCHEMAS)


def test_token_straddling_a_mask_boundary_is_rejected(records):
    with pytest.raises(TemplateMismatch):
        tokenize_record(FakeTok(merge_newline_before_tag=True), records[0], TOOL_SCHEMAS)


def test_tokenize_file_and_stats(records, tmp_path):
    path = tmp_path / "sft.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n")
    items, stats = tokenize_file(FakeTok(), str(path), TOOL_SCHEMAS, max_len=100000)
    assert stats["kept"] == len(records) == len(items) and stats["dropped_too_long"] == 0
    assert 0 < stats["train_token_fraction"] < 0.6 and stats["tokens"]["p50"] <= stats["tokens"]["p95"] <= stats["tokens"]["max"]
    _, tight = tokenize_file(FakeTok(), str(path), TOOL_SCHEMAS, max_len=300)
    assert tight["dropped_too_long"] > 0 and tight["kept"] + tight["dropped_too_long"] == len(records)
    assert percentile([], 0.5) == 0 and percentile([3, 1, 2], 0.5) == 2


def test_schema_free_prompt_is_shorter_with_the_same_trained_text(records):
    tok = FakeTok()
    inv = lambda: {v: k for k, v in tok.vocab.items()}  # noqa: E731
    for rec in records[:8]:
        with_tools = tokenize_record(tok, rec, TOOL_SCHEMAS)
        without = tokenize_record(tok, rec, None)
        assert len(without["input_ids"]) < len(with_tools["input_ids"]) - 50
        v = inv()
        text = lambda it: "".join(v[i] for i, l in zip(it["input_ids"], it["labels"]) if l != -100)  # noqa: E731
        assert text(with_tools) == text(without) and without["n_train_tokens"] == with_tools["n_train_tokens"]


def test_plain_calls_trains_json_text_without_tool_call_tokens(records):
    from sqlagent.toolparse import parse_tool_call, plain_tool_calls

    tok = FakeTok()
    inv = lambda: {v: k for k, v in tok.vocab.items()}  # noqa: E731
    for rec in records[:12]:
        item = tokenize_record(tok, rec, None, plain_calls=True)
        v = inv()
        trained = "".join(v[i] for i, l in zip(item["input_ids"], item["labels"]) if l != -100)
        full = "".join(v[i] for i in item["input_ids"])
        assert "<tool_call>" not in full and "</tool_call>" not in full
        plain = plain_tool_calls(rec["messages"])
        assert len(plain) == len(rec["messages"]) and all("tool_calls" not in m for m in plain)
        for i in rec["train_turns"]:  # every trained turn is exactly a JSON call the eval parser accepts
            call, err = parse_tool_call(plain[i]["content"])
            assert err is None and call == rec["messages"][i]["tool_calls"][0]["function"] | {} and plain[i]["content"].startswith('{"name"')
            assert re.sub(r"\s+", "", plain[i]["content"]) in re.sub(r"\s+", "", trained)
        assert item["n_train_tokens"] > 0 and "<|im_end|>" in trained


def test_plain_tool_calls_keeps_other_messages_and_free_text():
    from sqlagent.toolparse import plain_tool_calls

    msgs = [
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": "thinking", "tool_calls": [{"type": "function", "function": {"name": "run_sql", "arguments": '{"sql": "SELECT 1"}'}}]},
        {"role": "tool", "name": "run_sql", "content": "1"},
    ]
    out = plain_tool_calls(msgs)
    assert out[0] is msgs[0] and out[2] is msgs[2]
    assert out[1] == {"role": "assistant", "content": 'thinking\n{"name": "run_sql", "arguments": {"sql": "SELECT 1"}}'}
    assert "tool_calls" in msgs[1]  # the input is not modified
