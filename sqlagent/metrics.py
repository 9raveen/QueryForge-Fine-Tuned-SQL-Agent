"""Scoring: execution match against the gold query, plus aggregation with bootstrap confidence intervals."""

from __future__ import annotations

import json
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from .data import normalize_sql
from .sandbox import Sandbox

RESULT_CAP = 100_000  # results longer than this are compared on their first RESULT_CAP rows


@dataclass
class Match:
    ex: bool  # multiset of rows equal (row order only matters if the gold SQL has ORDER BY)
    ex_set: bool  # BIRD-style: sets of rows equal
    reason: str  # match | mismatch | no_answer | pred_error | pred_timeout | gold_error
    detail: str = ""


def _norm_value(v):
    if isinstance(v, float):
        return round(v, 6)
    if isinstance(v, bool):
        return int(v)
    if isinstance(v, (bytes, bytearray, memoryview)):
        return bytes(v)
    return v


def _norm_rows(rows) -> list[tuple]:
    return [tuple(_norm_value(v) for v in row) for row in rows]


def execution_match(sandbox: Sandbox, pred_sql: str | None, gold_sql: str) -> Match:
    gold = sandbox.run(gold_sql, max_rows=RESULT_CAP, truncate_cells=False)
    if not gold.ok:
        return Match(False, False, "gold_error", gold.error or "")
    if not pred_sql or not pred_sql.strip():
        return Match(False, False, "no_answer")
    pred = sandbox.run(pred_sql, max_rows=RESULT_CAP, truncate_cells=False)
    if not pred.ok:
        return Match(False, False, "pred_timeout" if pred.error_kind == "timeout" else "pred_error", pred.error or "")
    g, p = _norm_rows(gold.rows), _norm_rows(pred.rows)
    ordered = "order by" in normalize_sql(gold_sql)
    ex = g == p if ordered else Counter(g) == Counter(p)
    ex_set = set(g) == set(p)
    return Match(ex, ex_set, "match" if ex else "mismatch")


def bootstrap_ci(values: list[float], *, n_boot: int = 1000, seed: int = 0, alpha: float = 0.05) -> dict:
    n = len(values)
    if n == 0:
        return {"mean": None, "lo": None, "hi": None, "n": 0}
    mean = sum(values) / n
    if all(v == values[0] for v in values):
        return {"mean": mean, "lo": mean, "hi": mean, "n": n}
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_boot))
    return {
        "mean": mean,
        "lo": means[int(alpha / 2 * n_boot)],
        "hi": means[min(n_boot - 1, int((1 - alpha / 2) * n_boot))],
        "n": n,
    }


def read_episodes(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def aggregate(records: list[dict], *, n_boot: int = 1000, seed: int = 0) -> dict:
    n = len(records)
    ci = lambda rows, key: bootstrap_ci([1.0 if r[key] else 0.0 for r in rows], n_boot=n_boot, seed=seed)  # noqa: E731
    calls = sum(r["n_calls"] for r in records)
    invalid = sum(r["n_invalid_calls"] for r in records)
    with_error = [r for r in records if r["n_sql_errors"] > 0]
    recovered = sum(1 for r in with_error if r["ex"])

    def grouped(key_fn) -> dict:
        groups: dict[str, list[dict]] = defaultdict(list)
        for r in records:
            k = key_fn(r)
            if k:
                groups[k].append(r)
        return {k: ci(v, "ex") for k, v in sorted(groups.items())}

    return {
        "n": n,
        "modes": dict(Counter(r["mode"] for r in records)),
        "ex": ci(records, "ex"),
        "ex_set": ci(records, "ex_set"),
        "answered_rate": sum(1 for r in records if r["final_sql"]) / n if n else None,
        "valid_call_rate": (1 - invalid / calls) if calls else None,
        "mean_steps": sum(r["steps"] for r in records) / n if n else None,
        "error_recovery": {
            "episodes": len(with_error),
            "recovered": recovered,
            "rate": recovered / len(with_error) if with_error else None,
        },
        "by_difficulty": grouped(lambda r: r.get("difficulty")),
        "by_source": grouped(lambda r: r.get("source")),
        "by_gold_rows": grouped(lambda r: None if r.get("gold_n_rows") is None else ("gold_empty" if r["gold_n_rows"] == 0 else "gold_nonempty")),
        "failure_reasons": dict(Counter(r["reason"] for r in records if not r["ex"])),
        "tokens": {
            "prompt": sum(r.get("prompt_tokens", 0) for r in records),
            "completion": sum(r.get("completion_tokens", 0) for r in records),
        },
    }


def format_summary(m: dict) -> str:
    def pct(c):
        return "n/a" if c["mean"] is None else f"{100 * c['mean']:.1f}% [{100 * c['lo']:.1f}, {100 * c['hi']:.1f}]"

    lines = [
        f"episodes            {m['n']}  ({m['modes']})",
        f"execution accuracy  {pct(m['ex'])}",
        f"  BIRD-style (set)  {pct(m['ex_set'])}",
        f"answered            {100 * m['answered_rate']:.1f}%" if m["n"] else "answered            n/a",
        f"valid tool calls    {100 * m['valid_call_rate']:.1f}%" if m["valid_call_rate"] is not None else "valid tool calls    n/a",
        f"mean steps          {m['mean_steps']:.2f}" if m["n"] else "mean steps          n/a",
    ]
    er = m["error_recovery"]
    lines.append(f"error recovery      {er['recovered']}/{er['episodes']} episodes with a SQL error ended correct")
    for title, key in (("difficulty", "by_difficulty"), ("source", "by_source"), ("gold rows", "by_gold_rows")):
        for k, c in m[key].items():
            lines.append(f"  {title:10s} {k:12s} {pct(c)}  (n={c['n']})")
    if m["failure_reasons"]:
        lines.append(f"failure reasons     {m['failure_reasons']}")
    return "\n".join(lines)
