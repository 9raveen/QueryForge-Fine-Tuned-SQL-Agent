import json
import subprocess
import sys
from pathlib import Path

import pytest

from sqlagent.data import (
    Example,
    LeakageError,
    _clusters,
    assert_no_leakage,
    check_processed,
    inspect_database,
    leakage_report,
    load_bird,
    load_frozen,
    load_processed,
    load_spider,
    normalize_question,
    normalize_sql,
    prepare_dataset,
    resolve_db_path,
    write_jsonl,
)

from conftest import make_db, simple_db

ROOT = Path(__file__).resolve().parent.parent


def run(bench, **kw):
    out = bench["tmp"] / "out"
    return prepare_dataset(
        out_dir=out,
        splits_file=bench["tmp"] / "splits.json",
        spider_root=bench["spider"],
        bird_train_root=bench["bird_train"],
        bird_dev_root=bench["bird_dev"],
        log=lambda *_: None,
        **kw,
    )


def ex(example_id, db_key, *, fp="", question=None, sql=None):
    source, db_id = db_key.split("/")
    sql = sql or f"SELECT '{example_id}'"
    return Example(
        example_id=example_id,
        source=source,
        orig_split="train",
        db_id=db_id,
        db_path="/x",
        question=question or f"q {example_id}",
        gold_sql=sql,
        db_fingerprint=fp,
    )


# ---- loaders ----------------------------------------------------------------------------


def test_load_spider(bench):
    train, dev = load_spider(bench["spider"])
    assert len(train) == 33 and len(dev) == 4
    assert len({e.example_id for e in train + dev}) == 37
    assert [e for e in train if e.db_id == "ghost"][0].db_path == ""
    assert all(e.db_path for e in train if e.db_id != "ghost")
    assert train[0].source == "spider" and train[0].orig_split == "train" and train[0].gold_sql.startswith("SELECT")


def test_load_bird(bench):
    train, dev = load_bird(bench["bird_train"], bench["bird_dev"])
    assert len(train) == 14 and len(dev) == 6
    assert train[0].evidence == "e" and {e.difficulty for e in dev} == {"simple", "challenging"}
    assert load_bird() == ([], [])


def test_loader_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_spider(tmp_path)
    with pytest.raises(FileNotFoundError):
        load_bird(train_root=tmp_path)


def test_resolve_db_path_handles_double_nesting(tmp_path):
    db_dir = tmp_path / "train_databases"
    simple_db(db_dir / "train_databases" / "x" / "x.sqlite", "t")
    assert resolve_db_path(db_dir, "x") == db_dir / "train_databases" / "x" / "x.sqlite"
    assert resolve_db_path(db_dir, "missing") is None


# ---- helpers ----------------------------------------------------------------------------


def test_normalizers():
    assert normalize_sql("  SELECT  a\nFROM t ;") == "select a from t"
    assert normalize_question("  How   MANY? ") == "how many?"


def test_clusters_link_by_name_or_schema_but_not_empty_fingerprint():
    attrs = {
        "a/x": ("x", "f1"),
        "b/x": ("x", "f2"),  # same bare id as a/x
        "c/y": ("y", "f2"),  # same schema as b/x
        "d/z": ("z", ""),
        "e/w": ("w", ""),  # empty fingerprints never link
    }
    assert _clusters(attrs) == [["a/x", "b/x", "c/y"], ["d/z"], ["e/w"]]


def test_fingerprint_ignores_column_order_but_not_schema(tmp_path):
    a = make_db(tmp_path / "a.sqlite", ["CREATE TABLE t (x INTEGER, y TEXT)"])
    b = make_db(tmp_path / "b.sqlite", ["CREATE TABLE T (y TEXT, x INTEGER)"])
    c = make_db(tmp_path / "c.sqlite", ["CREATE TABLE t (x INTEGER, z TEXT)"])
    empty = make_db(tmp_path / "e.sqlite", [])
    fa, fb, fc = (inspect_database(str(p)).fingerprint for p in (a, b, c))
    assert fa == fb and fa != fc
    assert inspect_database(str(empty)).fingerprint == ""


def test_inspect_reports_unreadable_database(tmp_path):
    bad = tmp_path / "bad.sqlite"
    bad.write_text("this is not a database")
    assert inspect_database(str(bad)).error


# ---- end-to-end prepare -----------------------------------------------------------------


def test_prepare_end_to_end(bench):
    report = run(bench)
    out = bench["tmp"] / "out"
    splits = load_processed(out)

    assert report["dropped_by_reason"] == {
        "db_missing": 1,
        "gold_error": 1,
        "overlaps_test_database": 3,
        "question_in_test": 1,
    }
    assert len(splits["test_a"]) == 6 and len(splits["test_b"]) == 4
    assert {e.source for e in splits["test_a"]} == {"bird"} and {e.source for e in splits["test_b"]} == {"spider"}
    assert len(splits["train"]) + len(splits["val"]) == 41

    assert leakage_report(splits) == []
    assert check_processed(out, bench["tmp"] / "splits.json") == []

    frozen = load_frozen(bench["tmp"] / "splits.json")
    assert frozen["spider/s_train_5"] == frozen["bird/b_clone"]  # same schema -> same split
    assert frozen["spider/s_train_3"].startswith("dropped:") and "overlaps_test" in frozen["spider/s_train_3"]
    val_sources = {e.source for e in splits["val"]}
    assert val_sources == {"spider", "bird"}  # validation is stratified by source

    assert all(e.gold_n_rows is not None and e.db_fingerprint for e in splits["train"] + splits["val"])
    assert all(e.gold_n_rows is not None for e in splits["test_a"] + splits["test_b"])
    assert (out / "data_report.json").exists() and (out / "dropped.jsonl").exists()


def test_frozen_splits_are_reused(bench):
    first = run(bench)
    before = {n: [e.example_id for e in exs] for n, exs in load_processed(bench["tmp"] / "out").items()}
    second = run(bench)
    after = {n: [e.example_id for e in exs] for n, exs in load_processed(bench["tmp"] / "out").items()}
    assert not first["frozen_reused"] and second["frozen_reused"]
    assert before == after


def test_check_detects_tampering(bench):
    run(bench)
    out = bench["tmp"] / "out"
    splits = load_processed(out)
    moved = splits["val"][0]
    write_jsonl(out / "train.jsonl", splits["train"] + [moved])  # same example now in train AND val
    problems = check_processed(out, bench["tmp"] / "splits.json")
    assert any("database shared by train and val" in p for p in problems)
    assert any("example_id appears in more than one split" in p for p in problems)
    assert any("frozen splits file says" in p for p in problems)


def _add_empty_gold_examples(bench):
    """One train example and one Spider-dev example whose gold query matches no rows."""
    for fname, item in (
        ("train_spider.json", {"db_id": "s_train_2", "question": "nothing matches", "query": "SELECT name FROM st2 WHERE val > 1000"}),
        ("dev.json", {"db_id": "s_dev_1", "question": "empty dev", "query": "SELECT name FROM sd1 WHERE val > 1000"}),
    ):
        path = bench["spider"] / fname
        path.write_text(json.dumps(json.loads(path.read_text()) + [item]))


def test_empty_gold_dropped_from_train_and_val_but_kept_in_tests(bench):
    _add_empty_gold_examples(bench)
    report = run(bench)
    splits = load_processed(bench["tmp"] / "out")
    assert report["dropped_by_reason"]["empty_gold_result"] == 1
    assert all(e.gold_n_rows != 0 for e in splits["train"] + splits["val"])
    assert len(splits["train"]) + len(splits["val"]) == 41  # same as without the extra example
    assert sum(e.gold_n_rows == 0 for e in splits["test_b"]) == 1 and len(splits["test_b"]) == 5
    per_db = report["empty_gold_by_database"]["train"] + report["empty_gold_by_database"]["val"]
    assert any(r["db_key"] == "spider/s_train_2" and r["empty"] == 1 for r in per_db)
    assert check_processed(bench["tmp"] / "out", bench["tmp"] / "splits.json") == []


def test_keep_empty_gold_flag(bench):
    _add_empty_gold_examples(bench)
    report = run(bench, drop_empty_gold=False)
    splits = load_processed(bench["tmp"] / "out")
    assert "empty_gold_result" not in report["dropped_by_reason"]
    assert sum(e.gold_n_rows == 0 for e in splits["train"] + splits["val"]) == 1


# ---- leakage detection ------------------------------------------------------------------


def test_leakage_report_catches_each_kind():
    ok = {"train": [ex("a", "spider/x", fp="f1")], "test_a": [ex("b", "bird/y", fp="f2")]}
    assert leakage_report(ok) == []

    same_db = {"train": [ex("a", "spider/x", fp="f1")], "test_b": [ex("b", "spider/x", fp="f1")]}
    assert any("database shared" in p for p in leakage_report(same_db))

    same_name = {"train": [ex("a", "spider/x", fp="f1")], "test_a": [ex("b", "bird/x", fp="f2")]}
    assert any("db_id shared" in p for p in leakage_report(same_name))

    same_schema = {"val": [ex("a", "spider/x", fp="f1")], "test_a": [ex("b", "bird/y", fp="f1")]}
    assert any("schema fingerprint shared" in p for p in leakage_report(same_schema))

    same_q = {"train": [ex("a", "spider/x", question="Hello  World")], "test_a": [ex("b", "bird/y", question="hello world")]}
    assert any("also appear in a test set" in p for p in leakage_report(same_q))

    same_sql = {"train": [ex("a", "spider/x", sql="select 1;")], "test_a": [ex("b", "bird/y", sql="SELECT  1")]}
    assert any("also appear in a test set" in p for p in leakage_report(same_sql))

    with pytest.raises(LeakageError):
        assert_no_leakage(same_db)


def test_test_sets_may_share_names_with_each_other():
    shared = {"test_a": [ex("a", "bird/x", fp="f")], "test_b": [ex("b", "spider/x", fp="f")]}
    assert leakage_report(shared) == []


# ---- CLI --------------------------------------------------------------------------------


def test_cli_build_and_check(bench):
    out, splits = bench["tmp"] / "cli_out", bench["tmp"] / "cli_splits.json"
    cmd = [
        sys.executable, str(ROOT / "scripts" / "prepare_data.py"),
        "--spider-root", str(bench["spider"]),
        "--bird-train-root", str(bench["bird_train"]),
        "--bird-dev-root", str(bench["bird_dev"]),
        "--out", str(out), "--splits-file", str(splits),
    ]  # fmt: skip
    built = subprocess.run(cmd, capture_output=True, text=True)
    assert built.returncode == 0, built.stderr
    assert "GATE leakage check: passed" in built.stdout

    check = [sys.executable, str(ROOT / "scripts" / "prepare_data.py"), "--check-only", "--out", str(out), "--splits-file", str(splits)]
    assert subprocess.run(check, capture_output=True, text=True).returncode == 0

    rows = [json.loads(line) for line in (out / "val.jsonl").read_text().splitlines()]
    with open(out / "train.jsonl", "a") as f:
        f.write(json.dumps(rows[0]) + "\n")
    bad = subprocess.run(check, capture_output=True, text=True)
    assert bad.returncode == 1 and "LEAKAGE" in bad.stdout