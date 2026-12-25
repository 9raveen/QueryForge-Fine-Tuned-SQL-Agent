"""The five agent tools, their JSON schemas, and the episode state machine (step budget).

The same ``ToolEnv`` is used for data generation, evaluation and serving, so the model sees
identical observations everywhere.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .sandbox import QueryResult, Sandbox, quote_ident  # noqa: F401  (quote_ident re-exported)

MAX_SAMPLE_ROWS = 5
DEFAULT_SAMPLE_ROWS = 3


def _tool(name: str, description: str, properties: dict, required: list[str]) -> dict:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOL_SCHEMAS: list[dict] = [
    _tool("list_tables", "List all tables in the database with their row counts.", {}, []),
    _tool(
        "describe_table",
        "Show a table's columns, types, primary key and foreign keys.",
        {"table": {"type": "string", "description": "Table name."}},
        ["table"],
    ),
    _tool(
        "sample_rows",
        f"Show up to {MAX_SAMPLE_ROWS} example rows from a table.",
        {
            "table": {"type": "string", "description": "Table name."},
            "n": {"type": "integer", "description": f"Number of rows (1-{MAX_SAMPLE_ROWS}, default {DEFAULT_SAMPLE_ROWS})."},
        },
        ["table"],
    ),
    _tool(
        "run_sql",
        "Execute one read-only SQLite SELECT query and see up to 20 result rows, or the error message.",
        {"sql": {"type": "string", "description": "A single SELECT statement."}},
        ["sql"],
    ),
    _tool(
        "final_answer",
        "Submit the final SQLite query that answers the question. This ends the episode.",
        {"sql": {"type": "string", "description": "The final SELECT statement."}},
        ["sql"],
    ),
]
TOOL_NAMES = [t["function"]["name"] for t in TOOL_SCHEMAS]
_PY_TYPES = {"string": str, "integer": int}


@dataclass
class ToolResult:
    observation: str
    is_error: bool = False
    done: bool = False
    final_sql: str | None = None


def format_query_result(res: QueryResult, max_rows: int) -> str:
    if not res.ok:
        return f"Error: {res.error}"
    if not res.columns:
        return "(query returned no columns)"
    lines = [" | ".join(res.columns)]
    for row in res.rows:
        lines.append(" | ".join("NULL" if v is None else str(v) for v in row))
    n = len(res.rows)
    if res.truncated:
        lines.append(f"({n} rows shown; more rows exist)")
    else:
        lines.append(f"({n} row{'s' if n != 1 else ''})")
    return "\n".join(lines)


def _count_label(n: int | None) -> str:
    if n is None:
        return "row count unavailable"
    return f"{n:,} row{'s' if n != 1 else ''}"


class ToolEnv:
    """One episode over one database. ``call`` executes a tool and spends one step."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        max_steps: int = 8,
        timeout_s: float = 10.0,
        max_rows: int = 20,
        max_cell_chars: int = 200,
    ):
        self.sandbox = Sandbox(db_path, timeout_s=timeout_s, max_rows=max_rows, max_cell_chars=max_cell_chars)
        self.max_steps = max_steps
        self.steps_used = 0
        self.done = False
        self.status = "running"  # running | answered | budget_exhausted
        self.final_sql: str | None = None
        self.history: list[tuple[str, Any, ToolResult]] = []
        self._handlers = {
            "list_tables": self._list_tables,
            "describe_table": self._describe_table,
            "sample_rows": self._sample_rows,
            "run_sql": self._run_sql,
            "final_answer": self._final_answer,
        }

    def close(self) -> None:
        self.sandbox.close()

    def __enter__(self) -> "ToolEnv":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    # ---- public API --------------------------------------------------------------------

    def call(self, name: str, arguments: dict | str | None = None) -> ToolResult:
        if self.done:
            raise RuntimeError(f"episode already finished ({self.status})")
        self.steps_used += 1
        result = self._dispatch(name, arguments)
        result = self._account(result)
        self.history.append((name, arguments, result))
        return result

    def record_invalid(self, reason: str) -> ToolResult:
        """A model turn that did not parse into a tool call still spends a step."""
        if self.done:
            raise RuntimeError(f"episode already finished ({self.status})")
        self.steps_used += 1
        result = self._account(ToolResult(f"Error: invalid tool call: {reason}", is_error=True))
        self.history.append(("<invalid>", reason, result))
        return result

    @classmethod
    def check_call(cls, name: str, arguments=None) -> str | None:
        """Why a call is malformed (unknown tool, bad JSON, missing/extra/mistyped arguments), else None."""
        if name not in TOOL_NAMES:
            return f"unknown tool '{name}'"
        try:
            args = cls._parse_args(arguments)
        except ValueError as exc:
            return str(exc)
        return cls._validate(name, args)

    # ---- internals ---------------------------------------------------------------------

    def _account(self, result: ToolResult) -> ToolResult:
        if result.done:
            self.done, self.status, self.final_sql = True, "answered", result.final_sql
        elif self.steps_used >= self.max_steps:
            self.done, self.status = True, "budget_exhausted"
            result = ToolResult(
                result.observation + f"\n[Step budget of {self.max_steps} exhausted without a final answer.]",
                is_error=result.is_error,
                done=True,
            )
        return result

    def _dispatch(self, name: str, arguments) -> ToolResult:
        handler = self._handlers.get(name)
        if handler is None:
            return ToolResult(f"Error: unknown tool '{name}'. Available tools: {', '.join(TOOL_NAMES)}.", is_error=True)
        try:
            args = self._parse_args(arguments)
        except ValueError as exc:
            return ToolResult(f"Error: {exc}", is_error=True)
        problem = self._validate(name, args)
        if problem:
            return ToolResult(f"Error: {problem}", is_error=True)
        return handler(**args)

    @staticmethod
    def _parse_args(arguments) -> dict:
        if arguments is None:
            return {}
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments) if arguments.strip() else {}
            except json.JSONDecodeError as exc:
                raise ValueError(f"arguments are not valid JSON ({exc.msg})") from None
        if not isinstance(arguments, dict):
            raise ValueError("arguments must be a JSON object")
        return arguments

    @staticmethod
    def _validate(name: str, args: dict) -> str | None:
        params = next(t["function"]["parameters"] for t in TOOL_SCHEMAS if t["function"]["name"] == name)
        props, required = params["properties"], params["required"]
        for key in required:
            if key not in args:
                return f"{name} is missing required argument '{key}'."
        for key, value in args.items():
            if key not in props:
                allowed = ", ".join(props) or "none"
                return f"{name} got unexpected argument '{key}' (allowed: {allowed})."
            expected = _PY_TYPES[props[key]["type"]]
            if not isinstance(value, expected) or isinstance(value, bool):
                return f"argument '{key}' of {name} must be a {props[key]['type']}."
        return None

    def _table_or_error(self, table: str):
        actual = self.sandbox.resolve_table(table)
        if actual is not None:
            return actual, None
        names = self.sandbox.table_names()
        shown = ", ".join(names[:50]) + (" ..." if len(names) > 50 else "")
        return None, ToolResult(f"Error: no such table '{table}'. Tables: {shown or '(none)'}", is_error=True)

    # ---- handlers ----------------------------------------------------------------------

    def _list_tables(self) -> ToolResult:
        names = self.sandbox.table_names()
        if not names:
            return ToolResult("(database has no tables)")
        lines = [f"{len(names)} table{'s' if len(names) != 1 else ''}:"]
        lines += [f"- {t} ({_count_label(self.sandbox.row_count(t))})" for t in names]
        return ToolResult("\n".join(lines))

    def _describe_table(self, table: str) -> ToolResult:
        actual, err = self._table_or_error(table)
        if err:
            return err
        lines = [f"Table: {actual} ({_count_label(self.sandbox.row_count(actual))})", "Columns:"]
        for col in self.sandbox.table_info(actual):
            parts = [col.name, col.type or "(no type)"]
            if col.pk:
                parts.append("PRIMARY KEY")
            if col.notnull:
                parts.append("NOT NULL")
            lines.append("- " + " ".join(parts))
        fks = self.sandbox.foreign_keys(actual)
        if fks:
            lines.append("Foreign keys:")
            for fk in fks:
                target = f"{fk.to_table}({fk.to_col})" if fk.to_col else f"{fk.to_table}(primary key)"
                lines.append(f"- {fk.from_col} -> {target}")
        return ToolResult("\n".join(lines))

    def _sample_rows(self, table: str, n: int = DEFAULT_SAMPLE_ROWS) -> ToolResult:
        actual, err = self._table_or_error(table)
        if err:
            return err
        capped = min(max(n, 1), MAX_SAMPLE_ROWS)
        res = self.sandbox.run(f"SELECT * FROM {quote_ident(actual)} LIMIT {capped}", max_rows=capped)
        text = format_query_result(res, capped)
        if capped != n:
            text += f"\n(n was adjusted to {capped}; allowed range is 1-{MAX_SAMPLE_ROWS})"
        return ToolResult(text, is_error=not res.ok)

    def _run_sql(self, sql: str) -> ToolResult:
        res = self.sandbox.run(sql)
        return ToolResult(format_query_result(res, self.sandbox.max_rows), is_error=not res.ok)

    def _final_answer(self, sql: str) -> ToolResult:
        sql = sql.strip()
        if not sql:
            return ToolResult("Error: final_answer requires a non-empty SQL string.", is_error=True)
        return ToolResult("Final answer recorded.", done=True, final_sql=sql)
