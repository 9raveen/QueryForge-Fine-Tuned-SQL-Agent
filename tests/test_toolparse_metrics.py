import pytest

from sqlagent.metrics import aggregate, bootstrap_ci, execution_match, format_summary
from sqlagent.prompts import extract_sql
from sqlagent.sandbox import Sandbox
from sqlagent.toolparse import parse_tool_call, strip_tool_call
from sqlagent.tools import ToolEnv

from conftest import make_db


# ---- tool-call parsing ------------------------------------------------------------------


def test_parse_wellformed_with_preamble():
    text = 'I will look.\n<tool_call>\n{"name": "describe_table", "arguments": {"table": "singer"}}\n</tool_call>'
    call, err = parse_tool_call(text)
    assert err is None and call == {"name": "describe_table", "arguments": {"table": "singer"}}
    assert strip_tool_call(text) == "I will look."


def test_parse_first_of_several_and_aliases():
    text = '<tool_call>{"name": "list_tables", "parameters": {}}</tool_call><tool_call>{"name": "run_sql", "arguments": {"sql": "x"}}</tool_call>'
    call, _ = parse_tool_call(text)
    assert call == {"name": "list_tables", "arguments": {}}
    assert strip_tool_call(text) == ""


@pytest.mark.parametrize(
    "text,fragment",
    [
        ("just prose, no call", "no tool call found"),
        ('<tool_call>{"name": "run_sql", "arguments": {"sql": "SEL', "not valid JSON"),  # truncated generation
        ("<tool_call>[1, 2]</tool_call>", "string 'name'"),
        ('<tool_call>{"name": 5}</tool_call>', "string 'name'"),
        ("", "no tool call found"),
    ],
)
def test_parse_failures(text, fragment):
    call, err = parse_tool_call(text)
    assert call is None and fragment in err


def test_parse_fenced_and_embedded_json_fallback():
    fenced = 'Plan: look first.\n\n```json\n{"name": "list_tables", "arguments": {}}\n```\nDone'
    assert parse_tool_call(fenced)[0] == {"name": "list_tables", "arguments": {}}
    assert strip_tool_call(fenced).split() == ["Plan:", "look", "first.", "Done"]
    nested = 'ok {"name": "run_sql", "arguments": {"sql": "SELECT \'{x}\'"}} bye'
    assert parse_tool_call(nested)[0]["arguments"] == {"sql": "SELECT '{x}'"}
    assert strip_tool_call(nested) == "ok  bye"
    # JSON that is not a tool call does not count; tags still win over fenced JSON
    assert parse_tool_call('```json\n{"a": 1}\n```')[1].startswith("no tool call found")
    both = '<tool_call>{"name": "list_tables", "arguments": {}}</tool_call> {"name": "run_sql", "arguments": {}}'
    assert parse_tool_call(both)[0]["name"] == "list_tables"


def test_parse_bare_json_and_null_arguments():
    assert parse_tool_call('{"name": "list_tables", "arguments": null}')[0] == {"name": "list_tables", "arguments": {}}


def test_check_call(concert_db):
    assert ToolEnv.check_call("run_sql", {"sql": "SELECT 1"}) is None
    assert ToolEnv.check_call("run_sql", '{"sql": "SELECT 1"}') is None
    assert "unknown tool" in ToolEnv.check_call("drop_db", {})
    assert "missing required" in ToolEnv.check_call("run_sql", {})
    assert "not valid JSON" in ToolEnv.check_call("run_sql", "{oops")


def test_extract_sql():
    assert extract_sql("Sure:\n```sql\nSELECT 1;\n```\nDone") == "SELECT 1;"
    assert extract_sql("```\nSELECT 2\n```") == "SELECT 2"
    assert extract_sql("SELECT 3") == "SELECT 3"
    assert extract_sql("   ") is None and extract_sql(None) is None


def test_schema_sql(concert_db):
    with Sandbox(concert_db) as sb:
        schema = sb.schema_sql()
    assert "CREATE TABLE singer" in schema and "CREATE TABLE concert" in schema and schema.endswith(";")


# ---- execution match --------------------------------------------------------------------


@pytest.fixture
def nums_db(tmp_path):
    return make_db(
        tmp_path / "n.sqlite",
        ["CREATE TABLE t (a INTEGER, b TEXT, c REAL)"],
        [("INSERT INTO t VALUES (?,?,?)", [(1, "x", 0.1), (1, "x", 0.1), (2, "y", 0.30000000000000004), (3, None, None)])],
    )


def match(db, pred, gold):
    with Sandbox(db) as sb:
        return execution_match(sb, pred, gold)


def test_match_ignores_row_order_without_order_by(nums_db):
    m = match(nums_db, "SELECT a FROM t ORDER BY a DESC", "SELECT a FROM t")
    assert m.ex and m.ex_set and m.reason == "match"


def test_order_by_in_gold_makes_order_matter(nums_db):
    m = match(nums_db, "SELECT a FROM t ORDER BY a DESC", "SELECT a FROM t ORDER BY a")
    assert not m.ex and m.ex_set and m.reason == "mismatch"


def test_duplicates_distinguish_multiset_from_set(nums_db):
    m = match(nums_db, "SELECT DISTINCT a FROM t", "SELECT a FROM t")
    assert not m.ex and m.ex_set


def test_column_order_and_values_matter(nums_db):
    assert not match(nums_db, "SELECT b, a FROM t", "SELECT a, b FROM t").ex
    assert not match(nums_db, "SELECT a FROM t WHERE a > 1", "SELECT a FROM t").ex_set


def test_floats_are_rounded_and_ints_equal_floats(nums_db):
    assert match(nums_db, "SELECT 0.3", "SELECT 0.30000000000000004").ex
    assert match(nums_db, "SELECT 2.0", "SELECT 2").ex


def test_nulls_compare_equal(nums_db):
    assert match(nums_db, "SELECT b FROM t WHERE b IS NULL", "SELECT b FROM t WHERE a = 3").ex


def test_failure_reasons(nums_db):
    assert match(nums_db, None, "SELECT 1").reason == "no_answer"
    assert match(nums_db, "  ", "SELECT 1").reason == "no_answer"
    err = match(nums_db, "SELECT nope", "SELECT 1")
    assert err.reason == "pred_error" and "no such column" in err.detail
    assert match(nums_db, "DELETE FROM t", "SELECT 1").reason == "pred_error"
    assert match(nums_db, "SELECT 1", "SELECT nope").reason == "gold_error"
    with Sandbox(nums_db, timeout_s=0.2) as sb:
        slow = execution_match(sb, "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT COUNT(*) FROM c", "SELECT 1")
    assert slow.reason == "pred_timeout"


# ---- statistics -------------------------------------------------------------------------


def test_bootstrap_ci_properties():
    assert bootstrap_ci([]) == {"mean": None, "lo": None, "hi": None, "n": 0}
    assert bootstrap_ci([1.0] * 20) == {"mean": 1.0, "lo": 1.0, "hi": 1.0, "n": 20}
    values = [1.0] * 30 + [0.0] * 70
    a, b = bootstrap_ci(values, seed=1), bootstrap_ci(values, seed=1)
    assert a == b and a["mean"] == 0.3 and 0.2 < a["lo"] < 0.3 < a["hi"] < 0.4


def rec(ex, **kw):
    base = {
        "example_id": "x", "mode": "agent", "source": "spider", "difficulty": "", "gold_n_rows": 3, "ex": ex, "ex_set": ex,
        "reason": "match" if ex else "mismatch", "final_sql": "SELECT 1", "steps": 3, "n_calls": 3, "n_invalid_calls": 0,
        "n_sql_errors": 0, "prompt_tokens": 10, "completion_tokens": 5,
    }  # fmt: skip
    return {**base, **kw}


def test_aggregate_handcrafted():
    records = [
        rec(True, difficulty="simple"),
        rec(True, difficulty="simple", n_sql_errors=1),
        rec(False, difficulty="challenging", n_sql_errors=1, n_invalid_calls=1),
        rec(False, final_sql=None, reason="no_answer", steps=8, n_calls=8, gold_n_rows=0, source="bird"),
    ]
    m = aggregate(records)
    assert m["n"] == 4 and m["ex"]["mean"] == 0.5
    assert m["answered_rate"] == 0.75
    assert m["valid_call_rate"] == pytest.approx(1 - 1 / 17)
    assert m["error_recovery"] == {"episodes": 2, "recovered": 1, "rate": 0.5}
    assert m["by_difficulty"]["simple"]["mean"] == 1.0 and m["by_difficulty"]["challenging"]["mean"] == 0.0
    assert m["by_gold_rows"]["gold_empty"]["n"] == 1 and m["by_source"]["bird"]["n"] == 1
    assert m["failure_reasons"] == {"mismatch": 1, "no_answer": 1}
    assert m["tokens"] == {"prompt": 40, "completion": 20}
    assert "execution accuracy" in format_summary(m)


def test_aggregate_empty():
    m = aggregate([])
    assert m["n"] == 0 and m["ex"]["mean"] is None and m["valid_call_rate"] is None
