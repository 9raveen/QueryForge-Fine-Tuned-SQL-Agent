"""Prompts shared by evaluation, data generation and serving (changing them invalidates earlier runs)."""

from __future__ import annotations

import re

from .data import Example


def agent_system_prompt(max_steps: int = 8) -> str:
    return (
        "You are a careful data analyst. Answer the user's question by writing one SQLite query.\n"
        "Explore the database with the tools list_tables, describe_table, sample_rows and run_sql. "
        "Test your query with run_sql, fix any errors you see, then call final_answer with the final SELECT. "
        "Use only tables and columns that exist. "
        f"You have at most {max_steps} tool calls in total. Make exactly one tool call per turn."
    )


def user_message(example: Example) -> str:
    text = f"Question: {example.question}"
    if example.evidence:
        text += f"\nHint: {example.evidence}"
    return text


SINGLE_SHOT_SYSTEM = (
    "You are a careful data analyst. Write one SQLite SELECT query that answers the question. "
    "Reply with only the query inside a ```sql code block."
)


def single_shot_user(schema: str, example: Example) -> str:
    return f"Database schema:\n{schema}\n\n{user_message(example)}"


_FENCE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_sql(text: str) -> str | None:
    match = _FENCE.search(text or "")
    sql = (match.group(1) if match else (text or "")).strip()
    return sql or None
