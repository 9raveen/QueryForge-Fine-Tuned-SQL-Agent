"""Read-only SQLite sandbox: the only way the agent (or the verifier) touches a database.

Defence in depth, so a misbehaving model can never change data or hang a run:
  1. the file is opened with ``mode=ro`` and ``PRAGMA query_only=ON``;
  2. an authorizer allows only SELECT / column reads / functions / recursive CTEs
     (so INSERT, UPDATE, DELETE, DROP, CREATE, ATTACH, PRAGMA ... are rejected at prepare time);
  3. a progress handler aborts any query that runs past ``timeout_s``;
  4. results are fetched with a row cap, and SQLite's value-length limit bounds blobs/strings.
"""

from __future__ import annotations

import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

# SQLite authorizer codes (stable, from the SQLite C API).
_OK, _DENY = 0, 1
_READ, _SELECT, _FUNCTION, _RECURSIVE = 20, 21, 31, 33
_ALLOWED_ACTIONS = frozenset({_READ, _SELECT, _FUNCTION, _RECURSIVE})
_LIMIT_LENGTH = getattr(sqlite3, "SQLITE_LIMIT_LENGTH", 0)
_PROGRESS_STEPS = 10_000  # VM instructions between timeout checks


def _authorizer(action, arg1, arg2, db_name, trigger):
    return _OK if action in _ALLOWED_ACTIONS else _DENY


def _decode(raw: bytes) -> str:
    # Spider/BIRD contain a few invalid UTF-8 byte sequences; never crash on them.
    return raw.decode("utf-8", errors="replace")


def quote_ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


@dataclass
class QueryResult:
    ok: bool
    columns: list[str] = field(default_factory=list)
    rows: list[tuple] = field(default_factory=list)
    truncated: bool = False  # more rows existed than max_rows
    error: str | None = None
    error_kind: str | None = None  # empty | timeout | forbidden | resource | sql_error
    elapsed_s: float = 0.0


@dataclass(frozen=True)
class ColumnInfo:
    name: str
    type: str
    notnull: bool
    pk: bool


@dataclass(frozen=True)
class ForeignKey:
    from_col: str
    to_table: str
    to_col: str | None  # None: references the parent's primary key


class Sandbox:
    def __init__(
        self,
        db_path: str | Path,
        *,
        timeout_s: float = 10.0,
        max_rows: int = 20,
        max_cell_chars: int = 200,
        max_value_bytes: int = 1_000_000,
    ):
        path = Path(db_path)
        if not path.is_file():
            raise FileNotFoundError(f"database not found: {path}")
        self.db_path = path
        self.timeout_s = timeout_s
        self.max_rows = max_rows
        self.max_cell_chars = max_cell_chars
        self._max_value_bytes = max_value_bytes
        self._row_counts: dict[str, int | None] = {}
        self._agent = self._admin = None
        try:
            self._agent = self._connect(restricted=True)
            self._admin = self._connect(restricted=False)
        except Exception:
            self.close()
            raise

    # ---- connections -------------------------------------------------------------------

    def _connect(self, *, restricted: bool) -> sqlite3.Connection:
        uri = self.db_path.resolve().as_uri() + "?mode=ro"  # as_uri() percent-encodes odd paths
        conn = sqlite3.connect(uri, uri=True)
        try:
            conn.text_factory = _decode
            if hasattr(conn, "setlimit"):
                conn.setlimit(_LIMIT_LENGTH, self._max_value_bytes)
            conn.execute("PRAGMA query_only = ON")
            if restricted:
                conn.set_authorizer(_authorizer)
        except Exception:
            conn.close()
            raise
        return conn

    def close(self) -> None:
        for conn in (self._agent, self._admin):
            if conn is not None:
                conn.close()
        self._agent = self._admin = None

    def __enter__(self) -> "Sandbox":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @contextmanager
    def _deadline(self, conn: sqlite3.Connection):
        end = time.monotonic() + self.timeout_s
        conn.set_progress_handler(lambda: 1 if time.monotonic() > end else 0, _PROGRESS_STEPS)
        try:
            yield
        finally:
            conn.set_progress_handler(None, 0)

    # ---- agent-facing execution --------------------------------------------------------

    def run(self, sql: str, *, max_rows: int | None = None, truncate_cells: bool = True) -> QueryResult:
        """Execute one SELECT through the restricted connection. Never raises on SQL problems."""
        max_rows = self.max_rows if max_rows is None else max_rows
        sql = (sql or "").strip()
        if not sql:
            return QueryResult(ok=False, error="Empty query.", error_kind="empty")
        t0 = time.monotonic()
        cur = None
        try:
            with self._deadline(self._agent):
                cur = self._agent.execute(sql)
                columns = [d[0] for d in cur.description] if cur.description else []
                raw = cur.fetchmany(max_rows + 1)
        except (sqlite3.Error, sqlite3.Warning) as exc:
            kind, msg = self._classify(exc)
            return QueryResult(ok=False, error=msg, error_kind=kind, elapsed_s=time.monotonic() - t0)
        finally:
            if cur is not None:
                cur.close()
        rows = [tuple(self._clean(v, truncate_cells) for v in r) for r in raw[:max_rows]]
        return QueryResult(
            ok=True,
            columns=columns,
            rows=rows,
            truncated=len(raw) > max_rows,
            elapsed_s=time.monotonic() - t0,
        )

    def _clean(self, value, truncate: bool):
        if not truncate:
            return value
        if isinstance(value, (bytes, bytearray, memoryview)):
            return f"<blob {len(value)} bytes>"
        if isinstance(value, str) and len(value) > self.max_cell_chars:
            return value[: self.max_cell_chars] + "..."
        return value

    def _classify(self, exc: Exception) -> tuple[str, str]:
        msg = str(exc)
        low = msg.lower()
        if "interrupted" in low:
            return "timeout", f"Query exceeded the {self.timeout_s:g}s time limit and was stopped."
        if any(s in low for s in ("not authorized", "authorization denied", "readonly", "read-only", "attempt to write")):
            return "forbidden", "Only read-only SELECT queries are allowed in this sandbox."
        if "one statement at a time" in low:
            return "sql_error", "Only one SQL statement is allowed per query."
        if "too big" in low:
            return "resource", "A value in the query is too large (limit 1,000,000 bytes)."
        return "sql_error", msg

    # ---- schema introspection (privileged, read-only connection, our own SQL only) ------

    def table_names(self) -> list[str]:
        rows = self._admin.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        return [r[0] for r in rows]

    def schema_sql(self) -> str:
        """CREATE statements for all tables and views (used by the single-shot baseline prompt)."""
        rows = self._admin.execute(
            "SELECT sql FROM sqlite_master WHERE type IN ('table', 'view') AND sql IS NOT NULL "
            "AND name NOT LIKE 'sqlite_%' ORDER BY CASE type WHEN 'table' THEN 0 ELSE 1 END, name"
        ).fetchall()
        return "\n".join(r[0].strip().rstrip(";") + ";" for r in rows)

    def resolve_table(self, name: str) -> str | None:
        """Case-insensitive table lookup; returns the real table name or None."""
        wanted = name.strip().lower()
        for table in self.table_names():
            if table.lower() == wanted:
                return table
        return None

    def row_count(self, table: str) -> int | None:
        if table not in self._row_counts:
            count = None
            try:
                with self._deadline(self._admin):
                    count = self._admin.execute(f"SELECT COUNT(*) FROM {quote_ident(table)}").fetchone()[0]
            except sqlite3.Error:
                pass
            self._row_counts[table] = count
        return self._row_counts[table]

    def table_info(self, table: str) -> list[ColumnInfo]:
        rows = self._admin.execute(f"PRAGMA table_info({quote_ident(table)})").fetchall()
        return [ColumnInfo(r[1], r[2] or "", bool(r[3]), bool(r[5])) for r in rows]

    def foreign_keys(self, table: str) -> list[ForeignKey]:
        rows = self._admin.execute(f"PRAGMA foreign_key_list({quote_ident(table)})").fetchall()
        return [ForeignKey(r[3], r[2], r[4]) for r in rows]
