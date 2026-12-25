import json
import sqlite3
from pathlib import Path

import pytest


def make_db(path: Path, ddl, inserts=()) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    for stmt in ddl:
        conn.execute(stmt)
    for sql, rows in inserts:
        conn.executemany(sql, rows)
    conn.commit()
    conn.close()
    return path


def simple_db(path: Path, table: str, n: int = 4) -> Path:
    return make_db(
        path,
        [f"CREATE TABLE {table} (id INTEGER PRIMARY KEY, name TEXT, val INTEGER)"],
        [(f"INSERT INTO {table} VALUES (?,?,?)", [(i, f"n{i}", i * 10) for i in range(n)])],
    )


@pytest.fixture
def concert_db(tmp_path):
    return make_db(
        tmp_path / "concert.sqlite",
        [
            "CREATE TABLE singer (singer_id INTEGER PRIMARY KEY, name TEXT NOT NULL, country TEXT)",
            "CREATE TABLE concert (concert_id INTEGER PRIMARY KEY, singer_id INTEGER, year TEXT,"
            " FOREIGN KEY (singer_id) REFERENCES singer(singer_id))",
        ],
        [
            ("INSERT INTO singer VALUES (?,?,?)", [(1, "Ann", "US"), (2, "Bo", "UK"), (3, "Cy", None)]),
            ("INSERT INTO concert VALUES (?,?,?)", [(1, 1, "2020"), (2, 1, "2021"), (3, 2, "2021")]),
        ],
    )


@pytest.fixture
def big_db(tmp_path):
    """50 rows, one 500-char text cell per row and a 4-byte blob."""
    return make_db(
        tmp_path / "big.sqlite",
        ["CREATE TABLE t (id INTEGER PRIMARY KEY, txt TEXT, b BLOB)"],
        [("INSERT INTO t VALUES (?,?,?)", [(i, "x" * 500, b"\x00\x01\x02\x03") for i in range(50)])],
    )


@pytest.fixture
def processed(bench):
    """The synthetic benchmark after prepare_dataset: {split name: [Example]}; files are in bench['tmp']/out."""
    from sqlagent.data import load_processed, prepare_dataset

    prepare_dataset(
        out_dir=bench["tmp"] / "out",
        splits_file=bench["tmp"] / "splits.json",
        spider_root=bench["spider"],
        bird_train_root=bench["bird_train"],
        bird_dev_root=bench["bird_dev"],
        log=lambda *_: None,
    )
    return load_processed(bench["tmp"] / "out")


@pytest.fixture
def bench(tmp_path):
    """Synthetic Spider + BIRD trees with deliberate traps:

    - spider/s_train_3 shares its *name* with a BIRD dev database      -> must be dropped
    - bird/b_clone has the same *schema* as spider/s_train_5            -> must share a split with it
    - one train example points at a database that does not exist        -> db_missing
    - one train example has gold SQL that fails to execute              -> gold_error
    - one train question is identical to a Spider dev question          -> question_in_test
    """
    raw = tmp_path / "raw"
    spider, bird_train, bird_dev = raw / "spider", raw / "bird" / "train", raw / "bird" / "dev"
    sdb, btdb, bddb = spider / "database", bird_train / "train_databases", bird_dev / "dev_databases"

    def db(root, db_id, table):
        simple_db(root / db_id / f"{db_id}.sqlite", table)

    train_spider, train_others = [], []
    for i in range(10):
        db(sdb, f"s_train_{i}", f"st{i}")
        for j in range(3):
            item = {
                "db_id": f"s_train_{i}",
                "question": f"spider train {i} question {j}",
                "query": f"SELECT name FROM st{i} WHERE val > {j * 10}",
            }
            (train_spider if i < 8 else train_others).append(item)
    train_spider.append({"db_id": "ghost", "question": "ghost question", "query": "SELECT 1"})
    train_spider.append({"db_id": "s_train_0", "question": "broken gold", "query": "SELECT nope FROM st0"})
    train_spider.append({"db_id": "s_train_1", "question": "Shared question?", "query": "SELECT id FROM st1"})

    dev_spider = []
    for i in range(2):
        db(sdb, f"s_dev_{i}", f"sd{i}")
        dev_spider.append({"db_id": f"s_dev_{i}", "question": f"spider dev {i} a", "query": f"SELECT name FROM sd{i}"})
        dev_spider.append(
            {
                "db_id": f"s_dev_{i}",
                "question": "Shared question?" if i == 0 else f"spider dev {i} b",
                "query": f"SELECT COUNT(*) FROM sd{i}",
            }
        )

    train_bird = []
    for i in range(6):
        db(btdb, f"b_train_{i}", f"bt{i}")
        for j in range(2):
            train_bird.append(
                {"db_id": f"b_train_{i}", "question": f"bird train {i} q{j}", "evidence": "e", "SQL": f"SELECT name FROM bt{i}"}
            )
    db(btdb, "b_clone", "st5")  # same schema as spider/s_train_5
    for j in range(2):
        train_bird.append({"db_id": "b_clone", "question": f"clone q{j}", "evidence": "", "SQL": "SELECT name FROM st5"})

    dev_bird = []
    for name, table in (("b_dev_0", "bd0"), ("b_dev_1", "bd1"), ("s_train_3", "zz3")):
        db(bddb, name, table)
        for j, diff in enumerate(("simple", "challenging")):
            dev_bird.append(
                {"db_id": name, "question": f"bird dev {name} q{j}", "evidence": "", "SQL": f"SELECT name FROM {table}", "difficulty": diff}
            )

    def dump(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    dump(spider / "train_spider.json", train_spider)
    dump(spider / "train_others.json", train_others)
    dump(spider / "dev.json", dev_spider)
    dump(bird_train / "train.json", train_bird)
    dump(bird_dev / "dev.json", dev_bird)
    return {"spider": spider, "bird_train": bird_train, "bird_dev": bird_dev, "tmp": tmp_path}
