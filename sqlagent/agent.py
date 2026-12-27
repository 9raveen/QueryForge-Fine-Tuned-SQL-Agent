"""Batched episode runners.

Many episodes advance in lockstep: every step collects the prompts of all unfinished episodes, sends them to the
backend as one batch, executes the returned tool calls, and repeats. Every active episode spends exactly one step
per iteration, so a chunk always finishes within ``max_steps`` iterations.
"""

from __future__ import annotations

import json
import random
import sys
from dataclasses import dataclass
from typing import Callable, Sequence

from .backends import Backend, OracleBackend, Request
from .data import Example
from .metrics import execution_match
from .prompts import SINGLE_SHOT_SYSTEM, agent_system_prompt, extract_sql, single_shot_user, user_message
from .sandbox import Sandbox
from .toolparse import strip_tool_call
from .tools import TOOL_SCHEMAS, ToolEnv


@dataclass
class _State:
    example: Example
    env: ToolEnv
    messages: list[dict]
    step: int = 0
    n_calls: int = 0
    n_invalid: int = 0
    n_sql_errors: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0


def _new_state(example: Example, max_steps: int, few_shot: list[dict] | None) -> _State:
    messages = [{"role": "system", "content": agent_system_prompt(max_steps)}]
    messages += [dict(m) for m in (few_shot or [])]
    messages.append({"role": "user", "content": user_message(example)})
    return _State(example, ToolEnv(example.db_path, max_steps=max_steps), messages)


def _step_chunk(states: list[_State], backend: Backend) -> None:
    active = list(states)
    while active:
        requests = [Request(s.messages, s.example.example_id, s.step) for s in active]
        generations = backend.generate(requests, TOOL_SCHEMAS)
        still_active = []
        for s, g in zip(active, generations):
            s.step += 1
            s.n_calls += 1
            s.prompt_tokens += g.prompt_tokens
            s.completion_tokens += g.completion_tokens
            if g.tool_call is None:
                s.n_invalid += 1
                s.messages.append({"role": "assistant", "content": g.text})
                result = s.env.record_invalid(g.error or "no tool call")
                s.messages.append({"role": "user", "content": result.observation})
            else:
                name, args = g.tool_call["name"], g.tool_call["arguments"]
                problem = ToolEnv.check_call(name, args)
                if problem:
                    s.n_invalid += 1
                if isinstance(args, str):
                    try:
                        parsed = json.loads(args)
                        args = parsed if isinstance(parsed, dict) else args
                    except json.JSONDecodeError:
                        pass
                s.messages.append(
                    {
                        "role": "assistant",
                        "content": strip_tool_call(g.text),
                        "tool_calls": [{"type": "function", "function": {"name": name, "arguments": args}}],
                    }
                )
                result = s.env.call(name, args)
                if name == "run_sql" and result.is_error and not problem:
                    s.n_sql_errors += 1
                s.messages.append({"role": "tool", "name": name, "content": result.observation})
            if not s.env.done:
                still_active.append(s)
        active = still_active


def _record(example: Example, mode: str, match, **fields) -> dict:
    return {
        "example_id": example.example_id,
        "source": example.source,
        "db_key": example.db_key,
        "difficulty": example.difficulty,
        "mode": mode,
        "question": example.question,
        "gold_sql": example.gold_sql,
        "gold_n_rows": example.gold_n_rows,
        "ex": match.ex,
        "ex_set": match.ex_set,
        "reason": match.reason,
        "detail": match.detail,
        **fields,
    }


def _finalize(s: _State, eval_timeout_s: float) -> dict:
    final_sql = s.env.final_sql
    status = s.env.status
    steps = s.env.steps_used
    s.env.close()
    with Sandbox(s.example.db_path, timeout_s=eval_timeout_s) as sb:
        match = execution_match(sb, final_sql, s.example.gold_sql)
    return _record(
        s.example, "agent", match,
        status=status, final_sql=final_sql, steps=steps, n_calls=s.n_calls, n_invalid_calls=s.n_invalid,
        n_sql_errors=s.n_sql_errors, prompt_tokens=s.prompt_tokens, completion_tokens=s.completion_tokens,
        messages=s.messages,
    )  # fmt: skip


def run_episodes(
    examples: Sequence[Example],
    backend: Backend,
    *,
    max_steps: int = 8,
    batch_size: int = 16,
    few_shot: list[dict] | None = None,
    eval_timeout_s: float = 30.0,
    on_record: Callable[[dict], None] | None = None,
) -> list[dict]:
    records = []
    for i in range(0, len(examples), batch_size):
        states = [_new_state(e, max_steps, few_shot) for e in examples[i : i + batch_size]]
        try:
            _step_chunk(states, backend)
        except BaseException:
            for s in states:
                s.env.close()
            raise
        for s in states:
            rec = _finalize(s, eval_timeout_s)
            records.append(rec)
            if on_record:
                on_record(rec)
    return records


def run_single_shot(
    examples: Sequence[Example],
    backend: Backend,
    *,
    batch_size: int = 16,
    eval_timeout_s: float = 30.0,
    on_record: Callable[[dict], None] | None = None,
) -> list[dict]:
    """Baseline (a): the full schema in the prompt, one SQL answer, no tools."""
    records, warned = [], False
    for i in range(0, len(examples), batch_size):
        chunk = examples[i : i + batch_size]
        requests = []
        for e in chunk:
            with Sandbox(e.db_path) as sb:
                schema = sb.schema_sql()
            messages = [
                {"role": "system", "content": SINGLE_SHOT_SYSTEM},
                {"role": "user", "content": single_shot_user(schema, e)},
            ]
            requests.append(Request(messages, e.example_id, 0))
        for e, req, g in zip(chunk, requests, backend.generate(requests, None)):
            sql = extract_sql(g.text)
            if g.error and not g.text:
                if not warned:
                    print(f"  [backend error] {g.error[:400]}", file=sys.stderr, flush=True)
                    warned = True
            with Sandbox(e.db_path, timeout_s=eval_timeout_s) as sb:
                match = execution_match(sb, sql, e.gold_sql)
            rec = _record(
                e, "single_shot", match,
                status="single_shot", final_sql=sql, steps=1, n_calls=1, n_invalid_calls=0 if sql else 1,
                n_sql_errors=0, prompt_tokens=g.prompt_tokens, completion_tokens=g.completion_tokens,
                messages=req.messages + [{"role": "assistant", "content": g.text or (f"[backend error: {g.error}]" if g.error else "")}],
            )  # fmt: skip
            records.append(rec)
            if on_record:
                on_record(rec)
    return records


def build_few_shot(train: Sequence[Example], n: int, *, seed: int = 13, max_steps: int = 8) -> list[dict]:
    """n demonstration episodes (distinct databases, short gold SQL) as chat messages, via the oracle."""
    if n <= 0:
        return []
    pool = [e for e in train if len(e.gold_sql) < 220 and e.gold_n_rows]
    random.Random(seed).shuffle(pool)
    chosen, seen = [], set()
    for e in pool:
        if e.db_id not in seen:
            seen.add(e.db_id)
            chosen.append(e)
        if len(chosen) == n:
            break
    records = run_episodes(chosen, OracleBackend(chosen, style="full"), max_steps=max_steps, batch_size=max(1, n))
    messages: list[dict] = []
    for r in records:
        messages += r["messages"][1:]  # drop each demo's system message
    return messages
