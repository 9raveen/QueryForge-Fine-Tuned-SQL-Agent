import hashlib
import sqlite3
import time

import pytest

from sqlagent.sandbox import ForeignKey, Sandbox, quote_ident

from conftest import make_db


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_select_basic(concert_db):
    with Sandbox(concert_db) as sb:
        r = sb.run("SELECT name FROM singer ORDER BY singer_id")
    assert r.ok and r.columns == ["name"] and r.rows == [("Ann",), ("Bo",), ("Cy",)] and not r.truncated


def test_recursive_cte_and_sqlite_master_are_allowed(concert_db):
    with Sandbox(concert_db) as sb:
        r = sb.run("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c WHERE x<5) SELECT SUM(x) FROM c")
        assert r.ok and r.rows == [(15,)]
        assert sb.run("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name").ok


def test_row_cap_and_truncation_flag(big_db):
    with Sandbox(big_db) as sb:
        capped = sb.run("SELECT id FROM t")
        full = sb.run("SELECT id FROM t", max_rows=100)
    assert len(capped.rows) == 20 and capped.truncated
    assert len(full.rows) == 50 and not full.truncated


def test_cell_truncation_and_blob_display(big_db):
    with Sandbox(big_db) as sb:
        short = sb.run("SELECT txt, b FROM t LIMIT 1")
        raw = sb.run("SELECT txt, b FROM t LIMIT 1", truncate_cells=False)
    assert short.rows[0][0] == "x" * 200 + "..." and short.rows[0][1] == "<blob 4 bytes>"
    assert raw.rows[0][0] == "x" * 500 and raw.rows[0][1] == b"\x00\x01\x02\x03"


@pytest.mark.parametrize(
    "sql",
    [
        "INSERT INTO singer VALUES (9,'X','Y')",
        "REPLACE INTO singer VALUES (1,'a','b')",
        "UPDATE singer SET name='x'",
        "DELETE FROM singer",
        "DROP TABLE singer",
        "CREATE TABLE x(a)",
        "CREATE TEMP TABLE x(a)",
        "ALTER TABLE singer ADD COLUMN z",
        "ATTACH DATABASE ':memory:' AS m",
        "PRAGMA writable_schema=ON",
        "VACUUM",
        "BEGIN",
    ],
)
def test_writes_and_admin_statements_are_blocked(concert_db, sql):
    before = sha(concert_db)
    with Sandbox(concert_db) as sb:
        r = sb.run(sql)
        assert not r.ok and r.error_kind == "forbidden", r
        assert sb.run("SELECT COUNT(*) FROM singer").rows == [(3,)]
    assert sha(concert_db) == before


def test_multiple_statements_rejected(concert_db):
    with Sandbox(concert_db) as sb:
        r = sb.run("SELECT 1; DROP TABLE singer")
        assert not r.ok and "one SQL statement" in r.error
        assert sb.run("SELECT COUNT(*) FROM singer").ok


def test_timeout_stops_runaway_query(concert_db):
    with Sandbox(concert_db, timeout_s=0.3) as sb:
        t0 = time.monotonic()
        r = sb.run("WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x+1 FROM c) SELECT COUNT(*) FROM c")
        assert time.monotonic() - t0 < 5
        assert not r.ok and r.error_kind == "timeout" and "0.3s" in r.error
        assert sb.run("SELECT 1").ok  # connection is still usable afterwards


def test_sql_errors_keep_sqlite_message(concert_db):
    with Sandbox(concert_db) as sb:
        bad_col = sb.run("SELECT nope FROM singer")
        bad_syntax = sb.run("SELEC name FROM singer")
        empty = sb.run("   ")
    assert bad_col.error_kind == "sql_error" and "no such column: nope" in bad_col.error
    assert bad_syntax.error_kind == "sql_error" and "syntax error" in bad_syntax.error
    assert empty.error_kind == "empty"


@pytest.mark.skipif(not hasattr(sqlite3.Connection, "setlimit"), reason="needs Python 3.11+")
def test_huge_values_are_rejected(concert_db):
    with Sandbox(concert_db) as sb:
        r = sb.run("SELECT hex(zeroblob(5000000))")
    assert not r.ok and r.error_kind == "resource"


def test_invalid_utf8_does_not_crash(tmp_path):
    db = make_db(
        tmp_path / "bad.sqlite",
        ["CREATE TABLE t (v TEXT)"],
        [("INSERT INTO t VALUES (CAST(x'ff41' AS TEXT))", [()])],
    )
    with Sandbox(db) as sb:
        r = sb.run("SELECT v FROM t")
    assert r.ok and r.rows[0][0].endswith("A")


def test_odd_paths_work(tmp_path):
    db = make_db(tmp_path / "my dir" / "db #1 %20.sqlite", ["CREATE TABLE t (a)"], [("INSERT INTO t VALUES (?)", [(1,)])])
    with Sandbox(db) as sb:
        assert sb.run("SELECT a FROM t").rows == [(1,)]


def test_missing_database_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        Sandbox(tmp_path / "nope.sqlite")


def test_introspection(concert_db):
    with Sandbox(concert_db) as sb:
        assert sb.table_names() == ["concert", "singer"]
        assert sb.resolve_table("SINGER") == "singer" and sb.resolve_table("nope") is None
        assert sb.row_count("singer") == 3
        cols = {c.name: c for c in sb.table_info("singer")}
        assert cols["singer_id"].pk and cols["singer_id"].type == "INTEGER"
        assert cols["name"].notnull and not cols["country"].notnull
        assert sb.foreign_keys("concert") == [ForeignKey("singer_id", "singer", "singer_id")]
        assert sb.foreign_keys("singer") == []


def test_quote_ident_escapes_quotes():
    assert quote_ident('we"ird') == '"we""ird"'
