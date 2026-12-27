"""Programmatic SFT trajectories (Phase 2a): gold SQL replayed through the real tools.

Every trajectory is executed through ``run_episodes`` with the real ``ToolEnv``, so the transcript is
byte-compatible with what the model sees at inference, and every observation is authentic.

Design rules
- The model must see a table's columns before it writes SQL that uses them (no "blind" answers: those teach
  the model to guess schema). The only exception is a deliberate guess in the error-injection styles, whose
  assistant turn is excluded from the loss (``train_turns``), so the model learns to *recover*, not to err.
- Styles: full, sample, lean (clean), recover_column, recover_table (one injected, verified SQL error).
- Deterministic: everything is derived from ``seed`` and the example id.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

from .agent import run_episodes
from .backends import Generation, ScriptedBackend, tool_gen
from .data import Example
from .sandbox import Sandbox

DEFAULT_MIX = {"full": 0.35, "sample": 0.20, "lean": 0.10, "recover_column": 0.20, "recover_table": 0.15}
RECOVER_STYLES = ("recover_column", "recover_table")

_LITERAL = re.compile(r"'(?:[^']|'')*'")


def mask_literals(sql: str) -> str:
    """Blank out the inside of '...' literals (same length), so identifiers are only matched outside strings."""
    return _LITERAL.sub(lambda m: "'" + "\0" * (len(m.group()) - 2) + "'", sql)


def _ident_re(name: str) -> re.Pattern:
    return re.compile(r"(?<![\w`\"\[])" + re.escape(name) + r"(?![\w`\"\]])", re.I)


def used_tables(sql: str, tables: Sequence[str]) -> list[str]:
    """Tables mentioned in the SQL (outside string literals), in order of first appearance."""
    masked = mask_literals(sql)
    found = []
    for t in tables:
        m = _ident_re(t).search(masked)
        if m:
            found.append((m.start(), t))
    return [t for _, t in sorted(found)]


def _mutations(name: str, rng: random.Random) -> list[str]:
    cands = []
    if len(name) > 3:
        cands.append(name[:-1])
        i = rng.randrange(1, len(name) - 2)
        cands.append(name[:i] + name[i + 1] + name[i] + name[i + 2 :])  # swap two adjacent characters
    if not name.lower().endswith("s"):
        cands.append(name + "s")
    if "_" in name:
        cands.append(name.replace("_", ""))
    cands.append(name + "_name")
    cands = [c for c in dict.fromkeys(cands) if c.lower() != name.lower()]
    rng.shuffle(cands)
    return cands


def make_bad_sql(sb: Sandbox, sql: str, used: Sequence[str], kind: str, rng: random.Random) -> str | None:
    """Corrupt one identifier of the gold SQL so that it fails with 'no such column/table'; verified by execution."""
    tables = sb.table_names()
    columns = {t: [c.name for c in sb.table_info(t)] for t in used}
    taken = {t.lower() for t in tables} | {c.lower() for t in tables for c in (columns.get(t) or [x.name for x in sb.table_info(t)])}
    masked = mask_literals(sql)
    if kind == "column":
        cands = [(c, t) for t in used for c in columns[t]]
        expected = "no such column"
    else:
        cands = [(t, t) for t in used]
        expected = "no such table"
    rng.shuffle(cands)
    for name, _ in cands:
        m = _ident_re(name).search(masked)
        if not m:
            continue
        for new in _mutations(name, rng)[:4]:
            if new.lower() in taken:
                continue
            bad = sql[: m.start()] + new + sql[m.end() :]
            r = sb.run(bad)
            if not r.ok and r.error_kind == "sql_error" and expected in (r.error or "").lower():
                return bad
    return None


@dataclass
class Plan:
    style: str
    steps: list[Generation]
    masked: frozenset  # step indexes whose assistant turn is excluded from the loss


def plan_trajectory(e: Example, sb: Sandbox, rng: random.Random, style: str, max_steps: int = 8) -> Plan | None:
    tables = sb.table_names()
    used = used_tables(e.gold_sql, tables)
    if not used:
        if len(tables) > 3:
            return None
        used = tables
    list_ = tool_gen("list_tables")
    describe = [tool_gen("describe_table", table=t) for t in used]
    run = tool_gen("run_sql", sql=e.gold_sql)
    final = tool_gen("final_answer", sql=e.gold_sql)
    masked: frozenset = frozenset()
    if style == "full":
        steps = [list_, *describe, run, final]
    elif style == "lean":
        steps = [list_, *describe, final]
    elif style == "sample":
        args = {"table": rng.choice(used)}
        if rng.random() < 0.5:
            args["n"] = rng.choice([2, 3, 5])
        steps = [list_, *describe, tool_gen("sample_rows", **args), run, final]
    elif style == "recover_column":
        bad = make_bad_sql(sb, e.gold_sql, used, "column", rng)
        if bad is None:
            return None
        steps, masked = [list_, tool_gen("run_sql", sql=bad), *describe, run, final], frozenset({1})
    elif style == "recover_table":
        bad = make_bad_sql(sb, e.gold_sql, used, "table", rng)
        if bad is None:
            return None
        steps, masked = [tool_gen("run_sql", sql=bad), list_, *describe, run, final], frozenset({0})
    else:
        raise ValueError(f"unknown style: {style}")
    return Plan(style, steps, masked) if len(steps) <= max_steps else None


def _check(rec: dict, plan: Plan, max_steps: int) -> str | None:
    """Why a replayed trajectory is not usable, or None."""
    if rec["status"] != "answered":
        return "not_answered"
    if not rec["ex"]:
        return "ex_mismatch"
    if rec["n_invalid_calls"]:
        return "invalid_call"
    if rec["steps"] != len(plan.steps) or rec["steps"] > max_steps:
        return "step_count"
    if rec["n_sql_errors"] != (1 if plan.style in RECOVER_STYLES else 0):
        return "unexpected_sql_errors"
    return None


def build_trajectories(
    examples: Sequence[Example], *, seed: int = 13, mix: dict | None = None, max_steps: int = 8, batch_size: int = 64
) -> tuple[list[dict], dict]:
    """Returns (sft_records, skipped_counter). Each record: messages + train_turns (assistant message indexes with loss)."""
    mix = mix or DEFAULT_MIX
    styles, weights = list(mix), list(mix.values())
    skipped: Counter = Counter()
    plans: dict[str, Plan] = {}
    todo: list[Example] = []
    for e in examples:
        if not e.db_path or not Path(e.db_path).exists():
            skipped["db_missing"] += 1
            continue
        rng = random.Random(f"{seed}:{e.example_id}")
        first = rng.choices(styles, weights)[0]
        plan = None
        with Sandbox(e.db_path) as sb:
            for style in dict.fromkeys([first, "full"]):
                plan = plan_trajectory(e, sb, rng, style, max_steps)
                if plan:
                    break
        if plan is None:
            skipped["no_feasible_plan"] += 1
            continue
        if plan.style != first:
            skipped[f"fallback_from_{first}"] += 1
        plans[e.example_id] = plan
        todo.append(e)

    backend = ScriptedBackend({eid: p.steps for eid, p in plans.items()})
    records = []
    for e, rec in zip(todo, run_episodes(todo, backend, max_steps=max_steps, batch_size=batch_size)):
        plan = plans[e.example_id]
        problem = _check(rec, plan, max_steps)
        if problem:
            skipped[f"invalid_{problem}"] += 1
            continue
        turns = [2 + 2 * k for k in range(len(plan.steps)) if k not in plan.masked]
        assert all(rec["messages"][i]["role"] == "assistant" for i in turns), "loss mask misaligned"
        records.append(
            {
                "example_id": e.example_id, "source": e.source, "db_key": e.db_key, "style": plan.style,
                "n_steps": rec["steps"], "messages": rec["messages"], "train_turns": turns,
            }  # fmt: skip
        )
    return records, dict(skipped)


def cap_per_db(records: list[dict], cap: int, seed: int = 13) -> list[dict]:
    """At most ``cap`` trajectories per database (deterministic), keeping the original order."""
    if cap <= 0:
        return records
    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        groups[r["db_key"]].append(i)
    keep = set()
    for db, idx in groups.items():
        keep.update(random.Random(f"{seed}:{db}").sample(idx, cap) if len(idx) > cap else idx)
    return [r for i, r in enumerate(records) if i in keep]


def _chars(record: dict) -> int:
    n = 0
    for m in record["messages"]:
        n += len(m.get("content") or "")
        if m.get("tool_calls"):
            n += len(json.dumps(m["tool_calls"]))
    return n


def _pct(values: list[int], p: float) -> int:
    values = sorted(values)
    return values[min(len(values) - 1, int(p * len(values)))] if values else 0


def dataset_stats(records: list[dict], skipped: dict) -> dict:
    chars = [_chars(r) for r in records]
    tokens = [round(c / 3.2) for c in chars]  # rough: SQL/JSON-heavy text; replace with the real tokenizer in Phase 3
    return {
        "n": len(records),
        "databases": len({r["db_key"] for r in records}),
        "by_style": dict(Counter(r["style"] for r in records)),
        "by_source": dict(Counter(r["source"] for r in records)),
        "steps": dict(sorted(Counter(r["n_steps"] for r in records).items())),
        "train_turns": sum(len(r["train_turns"]) for r in records),
        "masked_turns": sum(r["n_steps"] - len(r["train_turns"]) for r in records),
        "approx_tokens": {"p50": _pct(tokens, 0.5), "p95": _pct(tokens, 0.95), "max": max(tokens, default=0)},
        "skipped": skipped,
    }
