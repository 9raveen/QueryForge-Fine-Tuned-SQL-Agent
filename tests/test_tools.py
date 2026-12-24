import json

import pytest

from sqlagent.tools import TOOL_NAMES, TOOL_SCHEMAS, ToolEnv


def test_schemas_well_formed():
    assert TOOL_NAMES == ["list_tables", "describe_table", "sample_rows", "run_sql", "final_answer"]
    json.dumps(TOOL_SCHEMAS)
    for t in TOOL_SCHEMAS:
        params = t["function"]["parameters"]
        assert t["type"] == "function" and set(params["required"]) <= set(params["properties"])


def test_list_and_describe(concert_db):
    with ToolEnv(concert_db) as env:
        listing = env.call("list_tables").observation
        assert "2 tables:" in listing and "- singer (3 rows)" in listing and "- concert (3 rows)" in listing
        singer = env.call("describe_table", {"table": "singer"}).observation
        assert "Table: singer (3 rows)" in singer
        assert "- singer_id INTEGER PRIMARY KEY" in singer and "- name TEXT NOT NULL" in singer
        concert = env.call("describe_table", {"table": "concert"}).observation
        assert "Foreign keys:" in concert and "- singer_id -> singer(singer_id)" in concert
        assert "Table: singer" in env.call("describe_table", {"table": "SINGER"}).observation  # case-insensitive


def test_unknown_table_lists_candidates(concert_db):
    with ToolEnv(concert_db) as env:
        r = env.call("describe_table", {"table": "nope"})
    assert r.is_error and "no such table 'nope'" in r.observation and "Tables: concert, singer" in r.observation


def test_sample_rows_default_and_clamping(big_db, concert_db):
    with ToolEnv(concert_db) as env:
        assert env.call("sample_rows", {"table": "singer"}).observation.count("\n") == 4  # header + 3 rows + footer
    with ToolEnv(big_db) as env:
        many = env.call("sample_rows", {"table": "t", "n": 99}).observation
        assert "(5 rows)" in many and "adjusted to 5" in many
        few = env.call("sample_rows", {"table": "t", "n": 0}).observation
        assert "(1 row)" in few and "adjusted to 1" in few


def test_run_sql_success_error_and_truncation(concert_db, big_db):
    with ToolEnv(concert_db) as env:
        ok = env.call("run_sql", {"sql": "SELECT name FROM singer WHERE country IS NULL"})
        assert ok.observation == "name\nCy\n(1 row)" and not ok.is_error
        nulls = env.call("run_sql", {"sql": "SELECT country FROM singer ORDER BY singer_id"}).observation
        assert "NULL" in nulls
        bad = env.call("run_sql", {"sql": "SELECT nope FROM singer"})
        assert bad.is_error and bad.observation == "Error: no such column: nope"
        write = env.call("run_sql", {"sql": "DELETE FROM singer"})
        assert write.is_error and "read-only" in write.observation
    with ToolEnv(big_db) as env:
        assert "(20 rows shown; more rows exist)" in env.call("run_sql", {"sql": "SELECT id FROM t"}).observation


def test_final_answer_ends_episode(concert_db):
    with ToolEnv(concert_db) as env:
        r = env.call("final_answer", {"sql": "  SELECT name FROM singer  "})
        assert r.done and r.final_sql == "SELECT name FROM singer"
        assert env.done and env.status == "answered" and env.final_sql == "SELECT name FROM singer"
        with pytest.raises(RuntimeError):
            env.call("list_tables")


def test_empty_final_answer_is_an_error_and_not_final(concert_db):
    with ToolEnv(concert_db) as env:
        r = env.call("final_answer", {"sql": "   "})
        assert r.is_error and not r.done and not env.done and env.steps_used == 1


def test_step_budget_exhaustion(concert_db):
    with ToolEnv(concert_db, max_steps=8) as env:
        results = [env.call("list_tables") for _ in range(8)]
        assert not any(r.done for r in results[:-1])
        assert results[-1].done and env.status == "budget_exhausted" and env.final_sql is None
        assert "Step budget of 8 exhausted" in results[-1].observation


def test_final_answer_on_last_step_still_counts(concert_db):
    with ToolEnv(concert_db, max_steps=3) as env:
        env.call("list_tables")
        env.call("list_tables")
        env.call("final_answer", {"sql": "SELECT 1"})
        assert env.status == "answered" and env.steps_used == 3


@pytest.mark.parametrize(
    "name,args,fragment",
    [
        ("describe_table", {}, "missing required argument 'table'"),
        ("describe_table", {"table": "a", "x": 1}, "unexpected argument 'x'"),
        ("describe_table", {"table": 5}, "must be a string"),
        ("sample_rows", {"table": "singer", "n": True}, "must be a integer"),
        ("sample_rows", {"table": "singer", "n": "3"}, "must be a integer"),
        ("describe_table", "{not json", "not valid JSON"),
        ("describe_table", "[1]", "must be a JSON object"),
        ("nope", {}, "unknown tool 'nope'"),
    ],
)
def test_invalid_calls_error_and_spend_a_step(concert_db, name, args, fragment):
    with ToolEnv(concert_db) as env:
        r = env.call(name, args)
        assert r.is_error and fragment in r.observation, r.observation
        assert env.steps_used == 1 and not env.done


def test_arguments_may_be_a_json_string(concert_db):
    with ToolEnv(concert_db) as env:
        assert env.call("run_sql", '{"sql": "SELECT 1"}').observation.endswith("(1 row)")
        assert env.call("list_tables", "").observation.startswith("2 tables")


def test_record_invalid_spends_a_step(concert_db):
    with ToolEnv(concert_db, max_steps=2) as env:
        r = env.record_invalid("could not parse model output")
        assert r.is_error and env.steps_used == 1 and not env.done
        env.record_invalid("again")
        assert env.done and env.status == "budget_exhausted"
        assert [h[0] for h in env.history] == ["<invalid>", "<invalid>"]
