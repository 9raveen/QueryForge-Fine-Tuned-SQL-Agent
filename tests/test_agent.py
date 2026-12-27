import json
import subprocess
import sys
from pathlib import Path

import pytest

from sqlagent.agent import build_few_shot, run_episodes, run_single_shot
from sqlagent.backends import FunctionBackend, Generation, OracleBackend, tool_gen
from sqlagent.metrics import aggregate

ROOT = Path(__file__).resolve().parent.parent
EVAL = [sys.executable, str(ROOT / "scripts" / "run_eval.py")]


def all_examples(processed):
    return [e for exs in processed.values() for e in exs]


# ---- the Phase 1 gate: the oracle must score 100% everywhere -------------------------------


@pytest.mark.parametrize("style,expected_steps", [("direct", {1}), ("explore", {3}), ("full", {3, 4, 5})])
def test_oracle_scores_perfectly_on_every_split(processed, style, expected_steps):
    for split in ("val", "test_a", "test_b"):
        examples = processed[split]
        records = run_episodes(examples, OracleBackend(examples, style), batch_size=4)  # several chunks
        assert [r["example_id"] for r in records] == [e.example_id for e in examples]
        assert all(r["ex"] and r["ex_set"] and r["status"] == "answered" for r in records), split
        assert all(r["n_invalid_calls"] == 0 and r["n_sql_errors"] == 0 for r in records)
        assert {r["steps"] for r in records} <= expected_steps


def test_episode_messages_have_the_training_format(processed):
    ex = processed["val"][:1]
    (rec,) = run_episodes(ex, OracleBackend(ex, "explore"))
    roles = [m["role"] for m in rec["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant", "tool", "assistant", "tool"]
    first = rec["messages"][2]
    assert first["content"] == "" and first["tool_calls"][0]["function"] == {"name": "list_tables", "arguments": {}}
    assert rec["messages"][-1]["content"] == "Final answer recorded."
    assert ex[0].question in rec["messages"][1]["content"]


# ---- failure modes --------------------------------------------------------------------------


def test_budget_exhaustion(processed):
    ex = processed["val"][:2]
    backend = FunctionBackend(lambda r: tool_gen("list_tables"))
    records = run_episodes(ex, backend, max_steps=8)
    for r in records:
        assert r["status"] == "budget_exhausted" and r["steps"] == 8 and r["final_sql"] is None
        assert not r["ex"] and r["reason"] == "no_answer" and r["n_invalid_calls"] == 0


def test_malformed_output_spends_steps_and_counts_invalid(processed):
    ex = processed["val"][:2]
    backend = FunctionBackend(lambda r: Generation(text="blah", error="no tool call found"))
    records = run_episodes(ex, backend, max_steps=5)
    for r in records:
        assert r["steps"] == 5 and r["n_invalid_calls"] == 5 and r["n_calls"] == 5 and not r["ex"]
        assert r["messages"][3]["role"] == "user" and "invalid tool call" in r["messages"][3]["content"]
    assert aggregate(records)["valid_call_rate"] == 0.0


def test_bad_arguments_count_as_invalid_but_episode_continues(processed):
    ex = processed["val"][:1]
    gold = ex[0].gold_sql

    def fn(r):
        return [tool_gen("describe_table"), tool_gen("final_answer", sql=gold)][r.step]  # first call misses 'table'

    (rec,) = run_episodes(ex, FunctionBackend(fn))
    assert rec["n_invalid_calls"] == 1 and rec["ex"] and rec["steps"] == 2


def test_sql_error_then_recovery(processed):
    ex = processed["val"]
    by_id = {e.example_id: e for e in ex}

    def fn(r):
        gold = by_id[r.example_id].gold_sql
        return [tool_gen("run_sql", sql="SELECT nope FROM nowhere"), tool_gen("run_sql", sql=gold), tool_gen("final_answer", sql=gold)][r.step]

    records = run_episodes(ex, FunctionBackend(fn), batch_size=3)
    assert all(r["n_sql_errors"] == 1 and r["ex"] for r in records)
    assert aggregate(records)["error_recovery"] == {"episodes": len(ex), "recovered": len(ex), "rate": 1.0}


def test_wrong_final_answer_is_a_mismatch(processed):
    ex = processed["test_b"][:2]
    records = run_episodes(ex, FunctionBackend(lambda r: tool_gen("final_answer", sql="SELECT -1")))
    assert all(not r["ex"] and r["reason"] == "mismatch" and r["status"] == "answered" for r in records)


def test_mixed_episode_lengths_stay_matched_to_their_questions(processed):
    ex = processed["test_a"] + processed["test_b"] + processed["val"]
    by_id = {e.example_id: e for e in ex}
    order = {e.example_id: i for i, e in enumerate(ex)}

    def fn(r):  # even episodes answer at once, odd ones explore first
        gold = by_id[r.example_id].gold_sql
        steps = [tool_gen("final_answer", sql=gold)] if order[r.example_id] % 2 == 0 else [tool_gen("list_tables"), tool_gen("run_sql", sql=gold), tool_gen("final_answer", sql=gold)]
        return steps[r.step]

    records = run_episodes(ex, FunctionBackend(fn), batch_size=len(ex))  # everything in one lockstep batch
    assert len(records) == len(ex) and all(r["ex"] for r in records)
    for rec in records:
        assert rec["messages"][-2]["tool_calls"][0]["function"]["arguments"]["sql"] == by_id[rec["example_id"]].gold_sql
        assert rec["steps"] == (1 if order[rec["example_id"]] % 2 == 0 else 3)


def test_aggregate_over_oracle_records(processed):
    ex = processed["test_a"]
    m = aggregate(run_episodes(ex, OracleBackend(ex, "full")))
    assert m["ex"]["mean"] == 1.0 and m["valid_call_rate"] == 1.0 and m["error_recovery"]["rate"] is None
    assert set(m["by_difficulty"]) == {"simple", "challenging"} and m["by_source"]["bird"]["n"] == len(ex)


# ---- single-shot baseline, few-shot -----------------------------------------------------------


def test_single_shot(processed):
    ex = processed["val"] + processed["test_b"]
    by_id = {e.example_id: e for e in ex}
    backend = FunctionBackend(lambda r: Generation(text=f"Here you go:\n```sql\n{by_id[r.example_id].gold_sql}\n```"))
    records = run_single_shot(ex, backend, batch_size=4)
    assert all(r["ex"] and r["mode"] == "single_shot" and r["final_sql"] for r in records)
    assert "CREATE TABLE" in records[0]["messages"][1]["content"] and ex[0].question in records[0]["messages"][1]["content"]
    # a reply without any SQL scores as no answer
    empty = run_single_shot(ex[:1], FunctionBackend(lambda r: Generation(text="")))
    assert empty[0]["reason"] == "no_answer" and empty[0]["n_invalid_calls"] == 1


def test_few_shot_demos_are_prefixed_and_distinct(processed):
    train = processed["train"]
    demos = build_few_shot(train, 3, seed=5)
    assert demos[0]["role"] == "user" and sum(1 for m in demos if m["role"] == "user") == 3
    assert sum(1 for m in demos if m.get("tool_calls")) >= 9  # each demo makes at least 3 tool calls
    assert build_few_shot(train, 0) == [] and demos == build_few_shot(train, 3, seed=5)

    ex = processed["val"][:2]
    records = run_episodes(ex, OracleBackend(ex, "direct"), few_shot=demos)
    for r in records:
        roles = [m["role"] for m in r["messages"]]
        assert roles[0] == "system" and roles[1] == "user" and roles[-3:] == ["user", "assistant", "tool"]
        assert len(r["messages"]) == 1 + len(demos) + 3


# ---- CLI ----------------------------------------------------------------------------------------


def test_cli_oracle_run_resume_and_config_guard(processed, bench):
    data, runs = str(bench["tmp"] / "out"), str(bench["tmp"] / "runs")
    cmd = EVAL + ["--data", data, "--out", runs, "--run-name", "o1", "--split", "val", "--backend", "oracle", "--oracle-style", "full", "--batch-size", "3"]
    first = subprocess.run(cmd, capture_output=True, text=True)
    assert first.returncode == 0, first.stderr
    run_dir = Path(runs) / "o1"
    n = len(processed["val"])
    assert len((run_dir / "episodes.jsonl").read_text().splitlines()) == n
    metrics = json.loads((run_dir / "metrics.json").read_text())
    assert metrics["n"] == n and metrics["ex"]["mean"] == 1.0
    config = json.loads((run_dir / "config.json").read_text())
    assert config["settings"]["oracle_style"] == "full" and config["split_file_sha256"]

    again = subprocess.run(cmd, capture_output=True, text=True)
    assert again.returncode == 0 and f"{n} already done, 0 to run" in again.stdout
    assert len((run_dir / "episodes.jsonl").read_text().splitlines()) == n

    changed = subprocess.run([*cmd[:-4], "--oracle-style", "direct"], capture_output=True, text=True)
    assert changed.returncode == 2 and "different settings" in changed.stderr

    only = subprocess.run(EVAL + ["--data", data, "--out", runs, "--run-name", "o1", "--split", "val", "--backend", "oracle", "--metrics-only"], capture_output=True, text=True)
    assert only.returncode == 0 and "execution accuracy" in only.stdout


def test_cli_limit_is_a_seeded_sample_and_single_shot_needs_model(processed, bench):
    data, runs = str(bench["tmp"] / "out"), str(bench["tmp"] / "runs")
    base = EVAL + ["--data", data, "--out", runs, "--split", "test_b", "--backend", "oracle", "--oracle-style", "direct", "--limit", "2"]
    for name in ("a", "b"):
        assert subprocess.run([*base, "--run-name", name], capture_output=True, text=True).returncode == 0
    ids = lambda name: [json.loads(line)["example_id"] for line in (Path(runs) / name / "episodes.jsonl").read_text().splitlines()]  # noqa: E731
    assert len(ids("a")) == 2 and ids("a") == ids("b")
    hf = subprocess.run(EVAL + ["--data", data, "--out", runs, "--run-name", "hf1", "--split", "val", "--backend", "hf"], capture_output=True, text=True)
    assert hf.returncode != 0 and "--backend hf needs --model" in hf.stderr


def test_single_shot_records_backend_errors(processed, capsys):
    ex = processed["val"][:3]
    backend = FunctionBackend(lambda r: Generation(error="api error: HTTP 400: bad field"))
    records = run_single_shot(ex, backend)
    assert all(r["reason"] == "no_answer" and "HTTP 400: bad field" in r["messages"][-1]["content"] for r in records)
    assert capsys.readouterr().err.count("[backend error]") == 1  # warned once, not per question
