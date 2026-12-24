"""Data pipeline: load Spider/BIRD, verify gold SQL by execution, split by database, check leakage.

Split policy (see the project plan):
  train / val : Spider train + BIRD train, split by *database cluster* (never by question)
  test_a      : BIRD dev        (headline metric)
  test_b      : Spider dev      (cross-benchmark generalisation)
Databases that share a name or a schema with a test database are dropped from train/val, and
databases that share a name or schema with each other are always kept in the same split.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, fields
from itertools import combinations
from pathlib import Path
from typing import Callable, Sequence

from .sandbox import Sandbox

SPLIT_NAMES = ("train", "val", "test_a", "test_b")
TEST_SPLITS = ("test_a", "test_b")
FROZEN_VERSION = 1
GOLD_MAX_ROWS = 100_000

_WS = re.compile(r"\s+")


# ---- examples ---------------------------------------------------------------------------


@dataclass
class Example:
    example_id: str
    source: str  # "spider" | "bird"
    orig_split: str  # "train" | "dev"
    db_id: str
    db_path: str  # absolute path on the machine that ran prepare_data; "" if missing
    question: str
    gold_sql: str
    evidence: str = ""  # BIRD only
    difficulty: str = ""  # BIRD dev only
    db_fingerprint: str = ""
    gold_n_rows: int | None = None
    gold_elapsed_s: float | None = None

    @property
    def db_key(self) -> str:
        return f"{self.source}/{self.db_id}"

    def to_json(self) -> dict:
        d = asdict(self)
        d["db_key"] = self.db_key
        return d

    @classmethod
    def from_json(cls, d: dict) -> "Example":
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})


def normalize_sql(sql: str) -> str:
    return _WS.sub(" ", sql.strip().rstrip(";").strip()).lower()


def normalize_question(question: str) -> str:
    return _WS.sub(" ", question.strip()).lower()


# ---- loading ----------------------------------------------------------------------------


def _read_json(path: Path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _find(root: Path, names: Sequence[str], *, want_dir: bool) -> Path | None:
    hits = [p for name in names for p in Path(root).rglob(name) if p.is_dir() == want_dir]
    return min(hits, key=lambda p: (len(p.parts), str(p))) if hits else None


def resolve_db_path(db_dir: Path, db_id: str) -> Path | None:
    candidates = (
        db_dir / db_id / f"{db_id}.sqlite",
        db_dir / db_id / f"{db_id}.db",
        db_dir / f"{db_id}.sqlite",
        db_dir / db_dir.name / db_id / f"{db_id}.sqlite",  # double-nested archives
    )
    return next((c for c in candidates if c.is_file()), None)


def _to_examples(items: list[dict], *, source: str, orig_split: str, db_dir: Path, start: int = 0) -> list[Example]:
    out = []
    for i, item in enumerate(items, start=start):
        db_id = item["db_id"]
        path = resolve_db_path(db_dir, db_id)
        out.append(
            Example(
                example_id=f"{source}-{orig_split}-{i:05d}",
                source=source,
                orig_split=orig_split,
                db_id=db_id,
                db_path=str(path.resolve()) if path else "",
                question=item["question"].strip(),
                gold_sql=(item.get("SQL") or item.get("query") or "").strip(),
                evidence=(item.get("evidence") or "").strip(),
                difficulty=item.get("difficulty") or "",
            )
        )
    return out


def load_spider(root: str | Path) -> tuple[list[Example], list[Example]]:
    """Expects train_spider.json (+ train_others.json), dev.json and a database/ directory."""
    root = Path(root)
    db_dir = _find(root, ["database"], want_dir=True)
    if db_dir is None:
        raise FileNotFoundError(f"no 'database' directory under {root}")
    train: list[Example] = []
    for name in ("train_spider.json", "train_others.json"):
        f = _find(root, [name], want_dir=False)
        if f is not None:
            train += _to_examples(_read_json(f), source="spider", orig_split="train", db_dir=db_dir, start=len(train))
    dev_file = _find(root, ["dev.json"], want_dir=False)
    if not train or dev_file is None:
        raise FileNotFoundError(f"need train_spider.json and dev.json under {root}")
    dev = _to_examples(_read_json(dev_file), source="spider", orig_split="dev", db_dir=db_dir)
    return train, dev


def _load_bird_part(root, json_name: str, db_dir_name: str, orig_split: str) -> list[Example]:
    root = Path(root)
    f = _find(root, [json_name], want_dir=False)
    db_dir = _find(root, [db_dir_name], want_dir=True)
    if f is None or db_dir is None:
        raise FileNotFoundError(f"need {json_name} and a {db_dir_name}/ directory under {root}")
    return _to_examples(_read_json(f), source="bird", orig_split=orig_split, db_dir=db_dir)


def load_bird(train_root=None, dev_root=None) -> tuple[list[Example], list[Example]]:
    train = _load_bird_part(train_root, "train.json", "train_databases", "train") if train_root else []
    dev = _load_bird_part(dev_root, "dev.json", "dev_databases", "dev") if dev_root else []
    return train, dev


# ---- database inspection and gold-SQL verification ----------------------------------------


@dataclass
class DatabaseInfo:
    db_path: str
    fingerprint: str = ""
    n_tables: int = 0
    n_rows: int = 0
    size_bytes: int = 0
    error: str = ""


def inspect_database(db_path: str, timeout_s: float = 30.0) -> DatabaseInfo:
    info = DatabaseInfo(db_path=db_path, size_bytes=Path(db_path).stat().st_size)
    try:
        with Sandbox(db_path, timeout_s=timeout_s) as sb:
            tables = sb.table_names()
            schema = {t.lower(): sorted(c.name.lower() for c in sb.table_info(t)) for t in tables}
            info.n_tables = len(tables)
            info.n_rows = sum(sb.row_count(t) or 0 for t in tables)
            if schema:  # an empty schema must not fingerprint-collide with other empty schemas
                payload = json.dumps(sorted(schema.items()), separators=(",", ":"))
                info.fingerprint = hashlib.sha1(payload.encode()).hexdigest()[:16]
    except Exception as exc:  # sqlite3.Error, OSError, ...
        info.error = f"{type(exc).__name__}: {exc}"
    return info


@dataclass
class GoldResult:
    example_id: str
    ok: bool
    n_rows: int = 0
    elapsed_s: float = 0.0
    error: str = ""


def run_gold(
    examples: Sequence[Example],
    *,
    workers: int = 4,
    timeout_s: float = 30.0,
    log: Callable[[str], None] | None = None,
) -> dict[str, GoldResult]:
    """Execute every gold query once, one connection per database."""
    by_db: dict[str, list[Example]] = defaultdict(list)
    for e in examples:
        by_db[e.db_path].append(e)

    def work(item):
        path, exs = item
        out: list[GoldResult] = []
        try:
            with Sandbox(path, timeout_s=timeout_s) as sb:
                for e in exs:
                    r = sb.run(e.gold_sql, max_rows=GOLD_MAX_ROWS, truncate_cells=False)
                    out.append(GoldResult(e.example_id, r.ok, len(r.rows), r.elapsed_s, r.error or ""))
        except Exception as exc:
            seen = {g.example_id for g in out}
            out += [GoldResult(e.example_id, False, error=f"{type(exc).__name__}: {exc}") for e in exs if e.example_id not in seen]
        return out

    results: dict[str, GoldResult] = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for i, out in enumerate(pool.map(work, sorted(by_db.items())), 1):
            for g in out:
                results[g.example_id] = g
            if log and i % 25 == 0:
                log(f"  gold: {i}/{len(by_db)} databases")
    return results


# ---- splitting --------------------------------------------------------------------------


@dataclass
class SplitResult:
    splits: dict[str, list[Example]]
    db_assignment: dict[str, str]  # db_key -> split
    dropped: list[dict] = field(default_factory=list)
    dropped_databases: dict[str, str] = field(default_factory=dict)


def _clusters(attrs: dict[str, tuple[str, str]]) -> list[list[str]]:
    """Group databases that share a bare db_id or a schema fingerprint (union-find)."""
    parent = {k: k for k in attrs}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    seen: dict[str, str] = {}
    for key in sorted(attrs):
        bare, fp = attrs[key]
        for token in (f"id:{bare}", f"fp:{fp}" if fp else None):
            if token is None:
                continue
            if token in seen:
                ra, rb = find(key), find(seen[token])
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
            else:
                seen[token] = key
    groups: dict[str, list[str]] = defaultdict(list)
    for key in sorted(attrs):
        groups[find(key)].append(key)
    return [groups[r] for r in sorted(groups)]


def _pick_val(clusters: list[list[str]], seed: int, fraction: float) -> set[str]:
    rng = random.Random(seed)
    by_source: dict[str, list[list[str]]] = defaultdict(list)
    for c in clusters:
        by_source[c[0].split("/", 1)[0]].append(c)
    val: set[str] = set()
    for source in sorted(by_source):  # stratified: each source contributes ~fraction of its databases
        group = by_source[source]
        n_dbs = sum(len(c) for c in group)
        if n_dbs < 2:
            continue
        target = math.ceil(fraction * n_dbs)
        rng.shuffle(group)
        taken = 0
        for c in group:
            if taken >= target:
                break
            val.update(c)
            taken += len(c)
    return val


def build_splits(
    train_pool: Sequence[Example],
    test_a: Sequence[Example],
    test_b: Sequence[Example],
    *,
    seed: int = 13,
    val_fraction: float = 0.1,
    frozen: dict[str, str] | None = None,
) -> SplitResult:
    tests = {"test_a": list(test_a), "test_b": list(test_b)}
    all_test = tests["test_a"] + tests["test_b"]
    assignment: dict[str, str] = {}
    for name, exs in tests.items():
        for e in exs:
            assignment[e.db_key] = name
    dropped: list[dict] = []
    dropped_dbs: dict[str, str] = {}

    attrs: dict[str, tuple[str, str]] = {}
    for e in train_pool:
        attrs.setdefault(e.db_key, (e.db_id, e.db_fingerprint))

    if frozen is not None:
        for key in attrs:
            s = frozen.get(key)
            if s in ("train", "val"):
                assignment[key] = s
            elif s and s.startswith("dropped:"):
                dropped_dbs[key] = s[len("dropped:"):]
            else:
                dropped_dbs[key] = "not_in_frozen_splits" if s is None else f"frozen_as_{s}"
    else:
        test_ids = {e.db_id for e in all_test}
        test_fps = {e.db_fingerprint for e in all_test if e.db_fingerprint}
        usable: list[list[str]] = []
        for cluster in _clusters(attrs):
            clash = any(attrs[k][0] in test_ids or (attrs[k][1] and attrs[k][1] in test_fps) for k in cluster)
            if clash:
                for k in cluster:
                    dropped_dbs[k] = "overlaps_test_database"
            else:
                usable.append(cluster)
        val_keys = _pick_val(usable, seed, val_fraction)
        for cluster in usable:
            for k in cluster:
                assignment[k] = "val" if k in val_keys else "train"

    splits: dict[str, list[Example]] = {n: [] for n in SPLIT_NAMES}
    splits.update(tests)
    for e in train_pool:
        s = assignment.get(e.db_key)
        if e.db_key in dropped_dbs or s not in ("train", "val"):
            dropped.append(_drop(e, dropped_dbs.get(e.db_key, "unassigned_database")))
        else:
            splits[s].append(e)

    test_q = {normalize_question(e.question) for e in all_test}
    test_sql = {normalize_sql(e.gold_sql) for e in all_test}
    for s in ("train", "val"):
        kept = []
        for e in splits[s]:
            if normalize_question(e.question) in test_q:
                dropped.append(_drop(e, "question_in_test"))
            elif normalize_sql(e.gold_sql) in test_sql:
                dropped.append(_drop(e, "sql_in_test"))
            else:
                kept.append(e)
        splits[s] = kept
    return SplitResult(splits, assignment, dropped, dropped_dbs)


def _drop(e: Example, reason: str, detail: str = "") -> dict:
    return {"example_id": e.example_id, "db_key": e.db_key, "reason": reason, "detail": detail}


# ---- frozen split file ------------------------------------------------------------------


def save_frozen(path: str | Path, result: SplitResult, *, seed: int, val_fraction: float) -> None:
    payload = {
        "version": FROZEN_VERSION,
        "seed": seed,
        "val_fraction": val_fraction,
        "databases": {n: sorted(k for k, s in result.db_assignment.items() if s == n) for n in SPLIT_NAMES},
        "dropped_databases": dict(sorted(result.dropped_databases.items())),
    }
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.write("\n")


def load_frozen(path: str | Path) -> dict[str, str]:
    d = _read_json(Path(path))
    if d.get("version") != FROZEN_VERSION:
        raise ValueError(f"unsupported splits file version: {d.get('version')}")
    out = {k: s for s, keys in d["databases"].items() for k in keys}
    out.update({k: f"dropped:{reason}" for k, reason in d.get("dropped_databases", {}).items()})
    return out


# ---- leakage check ----------------------------------------------------------------------


class LeakageError(RuntimeError):
    pass


def _preview(items, n: int = 5) -> str:
    items = sorted(items)
    return ", ".join(items[:n]) + (f" (+{len(items) - n} more)" if len(items) > n else "")


def leakage_report(splits: dict[str, list[Example]]) -> list[str]:
    problems: list[str] = []
    names = [n for n in SPLIT_NAMES if n in splits]
    views = {
        "database": {n: {e.db_key for e in splits[n]} for n in names},
        "db_id": {n: {e.db_id for e in splits[n]} for n in names},
        "schema fingerprint": {n: {e.db_fingerprint for e in splits[n] if e.db_fingerprint} for n in names},
    }
    for a, b in combinations(names, 2):
        if a in TEST_SPLITS and b in TEST_SPLITS:
            continue  # test sets are never trained on, so they may share names
        for label, sets in views.items():
            shared = sets[a] & sets[b]
            if shared:
                problems.append(f"{label} shared by {a} and {b}: {_preview(shared)}")
    counts = Counter(e.example_id for n in names for e in splits[n])
    dups = [k for k, v in counts.items() if v > 1]
    if dups:
        problems.append(f"example_id appears in more than one split: {_preview(dups)}")
    tests = [e for n in TEST_SPLITS if n in splits for e in splits[n]]
    tq = {normalize_question(e.question) for e in tests}
    ts = {normalize_sql(e.gold_sql) for e in tests}
    for n in ("train", "val"):
        bad = [e.example_id for e in splits.get(n, []) if normalize_question(e.question) in tq or normalize_sql(e.gold_sql) in ts]
        if bad:
            problems.append(f"{n} contains questions or gold SQL that also appear in a test set: {_preview(bad)}")
    return problems


def assert_no_leakage(splits: dict[str, list[Example]]) -> None:
    problems = leakage_report(splits)
    if problems:
        raise LeakageError("; ".join(problems))


# ---- io ---------------------------------------------------------------------------------


def write_jsonl(path: str | Path, rows) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r.to_json() if isinstance(r, Example) else r, ensure_ascii=False) + "\n")


def read_jsonl(path: str | Path) -> list[Example]:
    with open(path, encoding="utf-8") as f:
        return [Example.from_json(json.loads(line)) for line in f if line.strip()]


def load_processed(out_dir: str | Path) -> dict[str, list[Example]]:
    out_dir = Path(out_dir)
    return {n: read_jsonl(out_dir / f"{n}.jsonl") for n in SPLIT_NAMES if (out_dir / f"{n}.jsonl").exists()}


def check_processed(out_dir: str | Path, splits_file: str | Path | None = None) -> list[str]:
    """Re-verify processed files on disk (used by CLI --check-only and before every training job)."""
    splits = load_processed(out_dir)
    if not splits:
        return [f"no processed split files found in {out_dir}"]
    problems = leakage_report(splits)
    if splits_file and Path(splits_file).exists():
        frozen = load_frozen(splits_file)
        for name, exs in splits.items():
            for key in sorted({e.db_key for e in exs}):
                if frozen.get(key) != name:
                    problems.append(f"{key} is in {name}.jsonl but the frozen splits file says {frozen.get(key)}")
    return problems


# ---- orchestration ----------------------------------------------------------------------


def _pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(p / 100 * len(s)))]


def _summarize_split(exs: list[Example]) -> dict:
    return {
        "examples": len(exs),
        "databases": len({e.db_key for e in exs}),
        "by_source": dict(Counter(e.source for e in exs)),
        "by_difficulty": dict(Counter(e.difficulty for e in exs if e.difficulty)),
        "gold_empty_result": sum(1 for e in exs if e.gold_n_rows == 0),
    }


def _empty_gold_by_database(splits: dict[str, list[Example]], top: int = 10) -> dict[str, list[dict]]:
    """Per split, the databases with the most gold queries that return no rows (diagnostics)."""
    out: dict[str, list[dict]] = {}
    for name, exs in splits.items():
        counts: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # db_key -> [empty, total]
        for e in exs:
            counts[e.db_key][1] += 1
            if e.gold_n_rows == 0:
                counts[e.db_key][0] += 1
        rows = sorted(((k, v[0], v[1]) for k, v in counts.items() if v[0]), key=lambda r: (-r[1], r[0]))[:top]
        out[name] = [{"db_key": k, "empty": empty, "examples": total} for k, empty, total in rows]
    return out


def prepare_dataset(
    *,
    out_dir: str | Path,
    splits_file: str | Path,
    spider_root: str | Path | None = None,
    bird_train_root: str | Path | None = None,
    bird_dev_root: str | Path | None = None,
    seed: int = 13,
    val_fraction: float = 0.1,
    workers: int = 4,
    gold_timeout_s: float = 30.0,
    refreeze: bool = False,
    drop_empty_gold: bool = True,
    log: Callable[[str], None] = print,
) -> dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    examples: list[Example] = []
    if spider_root:
        tr, dv = load_spider(spider_root)
        examples += tr + dv
    if bird_train_root or bird_dev_root:
        tr, dv = load_bird(bird_train_root, bird_dev_root)
        examples += tr + dv
    if not examples:
        raise ValueError("no dataset roots given")
    log(f"loaded {len(examples)} raw examples")

    dropped: list[dict] = []
    present = []
    for e in examples:
        if e.db_path:
            present.append(e)
        else:
            dropped.append(_drop(e, "db_missing"))

    paths = sorted({e.db_path for e in present})
    log(f"inspecting {len(paths)} databases")
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        infos = dict(zip(paths, pool.map(lambda p: inspect_database(p, gold_timeout_s), paths)))
    readable = []
    for e in present:
        info = infos[e.db_path]
        if info.error:
            dropped.append(_drop(e, "db_unreadable", info.error))
        else:
            e.db_fingerprint = info.fingerprint
            readable.append(e)

    log(f"running {len(readable)} gold queries")
    gold = run_gold(readable, workers=workers, timeout_s=gold_timeout_s, log=log)
    runnable = []
    for e in readable:
        g = gold[e.example_id]
        if g.ok:
            e.gold_n_rows, e.gold_elapsed_s = g.n_rows, round(g.elapsed_s, 4)
            runnable.append(e)
        else:
            dropped.append(_drop(e, "gold_error", g.error))

    train_pool = [e for e in runnable if e.orig_split == "train"]
    test_a = [e for e in runnable if e.source == "bird" and e.orig_split == "dev"]
    test_b = [e for e in runnable if e.source == "spider" and e.orig_split == "dev"]

    frozen_path = Path(splits_file)
    frozen = load_frozen(frozen_path) if frozen_path.exists() and not refreeze else None
    log("reusing frozen splits" if frozen is not None else "computing new splits")
    result = build_splits(train_pool, test_a, test_b, seed=seed, val_fraction=val_fraction, frozen=frozen)
    dropped += result.dropped

    # A gold query that returns no rows cannot verify anything (every empty-result query "matches").
    # Train/val lose them; the test sets keep them so scores stay comparable with published numbers.
    empty_by_db = _empty_gold_by_database(result.splits)
    if drop_empty_gold:
        for name in ("train", "val"):
            kept = []
            for e in result.splits[name]:
                if e.gold_n_rows == 0:
                    dropped.append(_drop(e, "empty_gold_result"))
                else:
                    kept.append(e)
            result.splits[name] = kept

    assert_no_leakage(result.splits)  # raises LeakageError; nothing is written on failure
    if frozen is None:
        save_frozen(frozen_path, result, seed=seed, val_fraction=val_fraction)

    for name in SPLIT_NAMES:
        write_jsonl(out_dir / f"{name}.jsonl", result.splits[name])
    write_jsonl(out_dir / "dropped.jsonl", dropped)

    gold_ok = [gold[e.example_id] for e in runnable]
    times = [g.elapsed_s for g in gold_ok]
    slowest = sorted(gold_ok, key=lambda g: -g.elapsed_s)[:5]
    report = {
        "seed": seed,
        "val_fraction": val_fraction,
        "frozen_reused": frozen is not None,
        "raw_examples": len(examples),
        "dropped_by_reason": dict(Counter(d["reason"] for d in dropped)),
        "splits": {n: _summarize_split(result.splits[n]) for n in SPLIT_NAMES},
        "drop_empty_gold": drop_empty_gold,
        "empty_gold_by_database": empty_by_db,  # measured before the filter is applied
        "databases": {
            "inspected": len(paths),
            "total_size_mb": round(sum(i.size_bytes for i in infos.values()) / 1e6, 2),
            "total_rows": sum(i.n_rows for i in infos.values()),
        },
        "gold": {
            "median_s": round(_pct(times, 50), 4),
            "p95_s": round(_pct(times, 95), 4),
            "slowest": [{"example_id": g.example_id, "elapsed_s": round(g.elapsed_s, 3)} for g in slowest],
        },
        "leakage_problems": [],
    }
    with open(out_dir / "data_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
        f.write("\n")

    n_gold_err = report["dropped_by_reason"].get("gold_error", 0)
    log(f"GATE gold queries: {n_gold_err} failed and were excluded; 0 failing gold queries remain in the splits")
    log("GATE leakage check: passed")
    n_empty = report["dropped_by_reason"].get("empty_gold_result", 0)
    log(f"train/val examples removed because the gold query returns no rows: {n_empty}")
    for n in SPLIT_NAMES:
        s = report["splits"][n]
        log(f"  {n:7s} {s['examples']:6d} examples  {s['databases']:4d} databases")
    return report