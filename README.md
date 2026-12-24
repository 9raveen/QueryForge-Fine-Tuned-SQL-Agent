# sql-agent

Fine-tuned tool-calling SQL agent, built end to end on free compute (Kaggle / Colab T4).
Plan: see the project plan doc. This repo is currently at **Phase 0: setup**.

## Layout

```
sqlagent/sandbox.py   read-only SQLite sandbox (authorizer, timeout, row/cell/value caps)
sqlagent/tools.py     the 5 agent tools, JSON schemas, step budget (ToolEnv)
sqlagent/data.py      Spider/BIRD loaders, gold-SQL verification, database-level splits, leakage check
scripts/prepare_data.py   build or re-verify the frozen splits
configs/splits.json   frozen database -> split assignment (generated; commit it)
tests/                58 tests on synthetic Spider/BIRD-shaped databases
```

## Quickstart

```bash
pip install -e ".[dev]"
make test
```

Get the datasets yourself (official sites: Spider at yale-lily.github.io/spider, BIRD at bird-bench.github.io)
and unpack them like this. Directory names are searched recursively, so small layout differences are fine:

```
data/raw/spider/            train_spider.json  train_others.json  dev.json  database/<db_id>/<db_id>.sqlite
data/raw/bird/train/        train.json  train_databases/<db_id>/<db_id>.sqlite
data/raw/bird/dev/          dev.json    dev_databases/<db_id>/<db_id>.sqlite
```

```bash
make data    # loads, verifies every gold query, splits by database, writes data/processed/*.jsonl
make check   # re-verifies processed files against configs/splits.json; run before every training job
```

## Splits

| Split | Source | Use |
| --- | --- | --- |
| train / val | Spider train + BIRD train, split by database cluster (about 10% of databases to val, stratified by source) | training, early stopping |
| test_a | BIRD dev | headline metric |
| test_b | Spider dev | cross-benchmark generalisation |

- Databases that share a **name or a schema** with a test database are dropped from train/val.
- Databases that share a name or schema with each other always land in the same split.
- Exact question or gold-SQL matches with a test set are dropped from train/val.
- Gold queries that fail to execute are excluded and logged in `data/processed/dropped.jsonl`.
- `configs/splits.json` freezes the assignment; later runs reuse it (`--refreeze` to recompute).

## Phase 0 gate

- [x] sandbox and tool unit tests pass (writes blocked, timeouts, row cap, step budget)
- [x] leakage check passes on the synthetic benchmark trees
- [ ] on the real data: `make data` finishes and reports gold failures; `make check` passes
- [ ] `configs/splits.json` committed
