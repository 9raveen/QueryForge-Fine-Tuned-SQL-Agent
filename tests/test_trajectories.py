import json
import random
import subprocess
import sys
from pathlib import Path

import pytest

from sqlagent.data import Example
from sqlagent.sandbox import Sandbox
from sqlagent.trajectories import (
    DEFAULT_MIX, build_trajectories, cap_per_db, dataset_stats, make_bad_sql, mask_literals, plan_trajectory, used_tables,
)

from conftest import make_db

ROOT = Path(__file__).resolve().parent.parent


def calls(rec):
    """[(tool name, arguments)] of every assistant turn."""
    return [(m["tool_calls"][0]["function"]["name"], m["tool_calls"][0]["function"]["arguments"]) for m in rec["messages"] if m["role"] == "assistant"]


def train(processed):
    return processed["train"]


# ---- helpers ---------------------------------------------------------------------------


def test_literals_are_masked_and_tables_found_in_order():
    sql = "SELECT a FROM t2 JOIN t1 ON t1.id = t2.id WHERE x = 't3'"
    assert mask_literals(sql).count("t3") == 0 and len(mask_literals(sql)) == len(sql)
    assert used_tables(sql, ["t1", "t2", "t3"]) == ["t2", "t1"]  # order of first appearance; the literal 't3' is not a table
    assert used_tables("SELECT 1 FROM Singer", ["singer"]) == ["singer"]  # case-insensitive


def test_bad_sql_is_verified_and_leaves_literals_alone(tmp_path):
    db = make_db(tmp_path / "a.sqlite", ["CREATE TABLE people (id INTEGER, name TEXT, city TEXT)"], [("INSERT INTO people VALUES (?,?,?)", [(1, "name", "x")])])
    sql = "SELECT name FROM people WHERE city = 'name' AND name = 'people'"
    with Sandbox(db) as sb:
        for kind, expected in (("column", "no such column"), ("table", "no such table")):
            for seed in range(20):
                bad = make_bad_sql(sb, sql, ["people"], kind, random.Random(seed))
                assert bad is not None and bad != sql
                assert "'name'" in bad and "'people'" in bad  # literals untouched
                r = sb.run(bad)
                assert not r.ok and expected in r.error.lower()


def test_bad_sql_gives_up_when_nothing_can_be_corrupted(tmp_path):
    db = make_db(tmp_path / "b.sqlite", ["CREATE TABLE t (a INTEGER)"])
    with Sandbox(db) as sb:
        assert make_bad_sql(sb, "SELECT 1", ["t"], "column", random.Random(0)) is None  # no identifier in the SQL


# ---- styles, replayed through the real tools -----------------------------------------------


def test_full_style(processed):
    ex = train(processed)
    records, skipped = build_trajectories(ex, mix={"full": 1})
    assert len(records) == len(ex) and not skipped
    for r in records:
        names = [c[0] for c in calls(r)]
        assert names[0] == "list_tables" and names[-2:] == ["run_sql", "final_answer"] and set(names[1:-2]) == {"describe_table"}
        assert r["train_turns"] == [2 + 2 * k for k in range(r["n_steps"])]  # loss on every assistant turn


def test_describe_always_precedes_sql(processed):
    records, _ = build_trajectories(train(processed))
    for r in records:
        seen_describe = False
        for name, args in calls(r):
            seen_describe |= name == "describe_table"
            if name in ("run_sql", "final_answer") and r["style"] not in ("recover_table", "recover_column"):
                assert seen_describe, r["example_id"]


def test_sample_and_lean_styles(processed):
    records, _ = build_trajectories(train(processed), mix={"sample": 1})
    assert all("sample_rows" in [c[0] for c in calls(r)] for r in records)
    lean, _ = build_trajectories(train(processed), mix={"lean": 1})
    assert all([c[0] for c in calls(r)][-1] == "final_answer" and "run_sql" not in [c[0] for c in calls(r)] for r in lean)


def test_recover_column_masks_the_injected_error(processed):
    ex = train(processed)
    records, skipped = build_trajectories(ex, mix={"recover_column": 1})
    assert len(records) == len(ex)
    for r in records:
        msgs = r["messages"]
        names = [c[0] for c in calls(r)]
        assert names[:2] == ["list_tables", "run_sql"] and names[2] == "describe_table" and names[-1] == "final_answer"
        assert "no such column" in msgs[5]["content"].lower()  # observation of the injected bad query
        assert 4 not in r["train_turns"] and 2 in r["train_turns"] and 6 in r["train_turns"]
        assert calls(r)[1][1]["sql"] != calls(r)[-1][1]["sql"]
        assert r["n_steps"] - len(r["train_turns"]) == 1


def test_recover_table_masks_the_first_turn(processed):
    records, _ = build_trajectories(train(processed), mix={"recover_table": 1})
    assert records
    for r in records:
        names = [c[0] for c in calls(r)]
        assert names[:2] == ["run_sql", "list_tables"]
        assert "no such table" in r["messages"][3]["content"].lower()
        assert r["train_turns"][0] == 4 and 2 not in r["train_turns"]


def test_every_train_turn_is_an_assistant_tool_call(processed):
    records, _ = build_trajectories(train(processed))
    for r in records:
        assert all(r["messages"][i]["role"] == "assistant" and r["messages"][i]["tool_calls"] for i in r["train_turns"])
        assert r["messages"][-1]["role"] == "tool"


def test_deterministic_and_seed_sensitive(processed):
    ex = train(processed)
    a, _ = build_trajectories(ex, seed=5)
    b, _ = build_trajectories(ex, seed=5)
    assert json.dumps(a) == json.dumps(b)
    styles = {tuple(r["style"] for r in build_trajectories(ex, seed=s)[0]) for s in range(6)}
    assert len(styles) > 1


# ---- budget, fallbacks, caps, stats ---------------------------------------------------------


def wide_example(tmp_path, n_tables):
    ddl = [f"CREATE TABLE t{i} (a INTEGER, b INTEGER)" for i in range(n_tables)]
    db = make_db(tmp_path / "w.sqlite", ddl, [(f"INSERT INTO t{i} VALUES (?,?)", [(1, 1)]) for i in range(n_tables)])
    sql = "SELECT t0.a FROM " + ", ".join(f"t{i}" for i in range(n_tables))
    return Example("w-1", "spider", "train", "w", str(db), "q?", sql)


def test_plans_beyond_the_step_budget_are_skipped(tmp_path):
    ok, _ = build_trajectories([wide_example(tmp_path, 5)], mix={"full": 1})  # 1 + 5 + 2 = 8 steps
    assert len(ok) == 1 and ok[0]["n_steps"] == 8
    too_wide, skipped = build_trajectories([wide_example(tmp_path / "x", 6)], mix={"full": 1})  # 9 steps > 8
    assert too_wide == [] and skipped == {"no_feasible_plan": 1}


def test_failed_injection_falls_back_to_full(tmp_path):
    db = make_db(tmp_path / "c.sqlite", ["CREATE TABLE t (a INTEGER)"], [("INSERT INTO t VALUES (?)", [(1,)])])
    e = Example("c-1", "spider", "train", "c", str(db), "q?", "SELECT 1 FROM t")  # t only appears as the table; no column to corrupt
    records, skipped = build_trajectories([e], mix={"recover_column": 1})
    assert [r["style"] for r in records] == ["full"] and skipped == {"fallback_from_recover_column": 1}


def test_missing_database_is_skipped(processed):
    e = train(processed)[0]
    ghost = Example(**{**e.__dict__, "example_id": "ghost", "db_path": "/nonexistent/x.sqlite"})
    records, skipped = build_trajectories([ghost])
    assert records == [] and skipped == {"db_missing": 1}


def test_cap_per_db_is_deterministic_and_keeps_order():
    recs = [{"db_key": f"d{i % 2}", "i": i} for i in range(20)]
    a, b = cap_per_db(recs, 3, seed=1), cap_per_db(recs, 3, seed=1)
    assert a == b and len(a) == 6 and [r["i"] for r in a] == sorted(r["i"] for r in a)
    assert cap_per_db(recs, 0) == recs and cap_per_db(recs, 99) == recs


def test_stats(processed):
    records, skipped = build_trajectories(train(processed), mix=DEFAULT_MIX)
    s = dataset_stats(records, skipped)
    assert s["n"] == len(records) and sum(s["by_style"].values()) == s["n"] and sum(s["steps"].values()) == s["n"]
    assert s["train_turns"] + s["masked_turns"] == sum(r["n_steps"] for r in records)
    assert 0 < s["approx_tokens"]["p50"] <= s["approx_tokens"]["p95"] <= s["approx_tokens"]["max"]


# ---- CLI --------------------------------------------------------------------------------------


def test_build_sft_cli_and_leakage_guard(processed, bench):
    data, out, stats = str(bench["tmp"] / "out"), str(bench["tmp"] / "sft"), str(bench["tmp"] / "stats.json")
    cmd = [sys.executable, str(ROOT / "scripts" / "build_sft.py"), "--data", data, "--out", out, "--stats", stats]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    rows = [json.loads(line) for line in (Path(out) / "train.jsonl").read_text().splitlines()]
    assert len(rows) == len(processed["train"]) and {"messages", "train_turns", "style", "example_id"} <= set(rows[0])
    s = json.loads(Path(stats).read_text())
    assert s["train"]["n"] == len(rows) and "val" in s and s["seed"] == 13
    assert {x["example_id"] for x in rows} <= {e.example_id for e in processed["train"]}

    # a training example that duplicates a test gold SQL must stop the build
    train_path = Path(data) / "train.jsonl"
    lines = train_path.read_text().splitlines()
    first = json.loads(lines[0])
    test_sql = json.loads((Path(data) / "test_b.jsonl").read_text().splitlines()[0])["gold_sql"]
    first["gold_sql"] = test_sql
    train_path.write_text("\n".join([json.dumps(first), *lines[1:]]) + "\n")
    bad = subprocess.run(cmd, capture_output=True, text=True)
    assert bad.returncode != 0 and "LEAKAGE" in bad.stderr
