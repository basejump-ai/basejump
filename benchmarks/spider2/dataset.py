"""Loads the Spider 2.0-Snow questions, gold tables and table schemas from a checkout of the Spider2 repo.

Building the table schemas is slow (formatting table_info costs about 0.4 ms per column and there are about
1.25 million columns), so each database is cached on disk after it is first built and big builds are spread over
worker processes.
"""

import csv
import gc
import hashlib
import inspect
import json
import os
import pickle
import re
import subprocess
import sys
import tempfile
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import cache, lru_cache
from importlib import metadata
from pathlib import Path

import sqlglot
from sqlglot import exp
from sqlglot.errors import SqlglotError

from basejump.core.database.manager import TableManager
from basejump.core.models import schemas as sch

csv.field_size_limit(10**9)

REPO_ROOT = Path(__file__).resolve().parents[2]
SPIDER2_ROOT = REPO_ROOT / "data" / "Spider2"
BENCH_NAMESPACE = uuid.UUID("5b1de2a0-0000-4000-8000-000000000000")
DATABASES_ROOT = SPIDER2_ROOT / "spider2-snow" / "resource" / "databases"
CACHE_DIR = REPO_ROOT / "data" / "spider2_bench" / "dataset_cache"
# Tables that differ only by a trailing date or number (events_20210107, charges_2014) count as one family
FAMILY_SUFFIX = re.compile(r"\d{4,}$")
COLUMN_LINE = re.compile(r'^\s*"?([^"\s]+)"?\s+([A-Za-z_]+(?:\([^)]*\))?)', re.MULTILINE)
# The shape nearly every DDL has: a CREATE TABLE line, one `name TYPE,` line per column, then `);`
DDL_FIRST_LINE = re.compile(r"create (?:or replace )?table \S+ \($", re.IGNORECASE)
SIMPLE_COLUMN_LINE = re.compile(r'\s+(?:"([^"]+)"|([^\s"]+))\s+([A-Za-z_]+(?:\(\d+(?:,\d+)?\))?),?')
# Building takes roughly 10 seconds per MB of DDL.csv, so smaller builds are not worth starting workers for
WORKER_MIN_BYTES = 1_000_000
MAX_WORKERS = 8

# One table as stored in the cache: table name, schema, description, table_info, [(column name, type, comment)]
RawColumn = tuple[str, str, str | None]
RawTable = tuple[str, str, str | None, str, list[RawColumn]]


@dataclass
class Question:
    instance_id: str
    db_id: str
    text: str
    gold_tables: list[str]


@dataclass
class Database:
    db_id: str
    db_uuid: uuid.UUID
    tables: list[sch.SQLTable] = field(default_factory=list)
    # Maps the name Basejump indexes (SCHEMA.TABLE) to the name the gold tables use (DB.SCHEMA.TABLE)
    gold_names: dict[str, str] = field(default_factory=dict)


def family(gold_name: str) -> str:
    return FAMILY_SUFFIX.sub("#", gold_name)


@cache
def _column_type(ddl_type: str) -> str | None:
    """Render a DDL type the way sqlglot does for a whole table (NUMBER(38,0) becomes DECIMAL(38, 0))."""
    try:
        column = sqlglot.parse_one(f"CREATE TABLE t (c {ddl_type})", read="snowflake").find(exp.ColumnDef)
    except SqlglotError:
        return None
    if column is None or column.kind is None:
        return None
    return sys.intern(column.kind.sql(dialect="snowflake"))


def _columns_from_lines(ddl: str) -> list[RawColumn] | None:
    """Read the columns line by line, or return None when the DDL is not in the usual simple shape."""
    lines = ddl.strip().split("\n")
    if len(lines) < 3 or lines[-1].strip() != ");" or not DDL_FIRST_LINE.fullmatch(lines[0].strip()):
        return None
    columns: list[RawColumn] = []
    for line in lines[1:-1]:
        match = SIMPLE_COLUMN_LINE.fullmatch(line.rstrip())
        if not match:
            return None
        quoted_name, bare_name, ddl_type = match.groups()
        column_type = _column_type(ddl_type)
        if column_type is None:
            return None
        columns.append((quoted_name or bare_name, column_type, None))
    return columns


def _columns_with_sqlglot(ddl: str) -> list[RawColumn]:
    columns: list[RawColumn] = []
    try:
        parsed = sqlglot.parse_one(ddl, read="snowflake")
    except SqlglotError:
        parsed = None
    if parsed is not None:
        for column in parsed.find_all(exp.ColumnDef):
            comment = column.find(exp.CommentColumnConstraint)
            columns.append(
                (
                    column.name,
                    column.kind.sql(dialect="snowflake") if column.kind else "UNKNOWN",
                    comment.this.name if comment else None,
                )
            )
    if columns:
        return columns
    # The DDL is one column per line, so a line match is a usable fallback when sqlglot cannot parse it
    body = ddl.split("(", 1)[1] if "(" in ddl else ""
    return [(name, kind, None) for name, kind in COLUMN_LINE.findall(body)]


def _raw_columns_from_ddl(ddl: str) -> list[RawColumn]:
    # sqlglot takes about a third of the build time on wide tables, so it is only used for DDL that is not in
    # the simple shape (column comments, constraints, quoted names with spaces and so on)
    columns = _columns_from_lines(ddl)
    return columns if columns is not None else _columns_with_sqlglot(ddl)


def _columns_from_ddl(ddl: str) -> list[sch.SQLTableColumn]:
    return [
        sch.SQLTableColumn(column_name=name, column_type=kind, description=comment)
        for name, kind, comment in _raw_columns_from_ddl(ddl)
    ]


def _table_from_raw(db_uuid: uuid.UUID, raw: RawTable, with_table_info: bool = True) -> sch.SQLTable:
    table_name, schema, description, table_info, columns = raw
    full_table_name = TableManager.get_full_table_name(table_name=table_name, schema=schema)
    table = sch.SQLTable(
        table_name=table_name,
        full_table_name=full_table_name,
        table_schema=schema,
        table_schema_rendered=schema,
        description=description,
        columns=[
            sch.SQLTableColumn(column_name=name, column_type=kind, description=comment)
            for name, kind, comment in columns
        ],
        tbl_uuid=uuid.uuid5(db_uuid, full_table_name),
    )
    if with_table_info:
        table.table_info = table_info
    return table


def _ddl_paths(db_ids: set[str] | None) -> dict[str, list[Path]]:
    paths: dict[str, list[Path]] = {}
    for ddl_path in sorted(DATABASES_ROOT.glob("*/*/DDL.csv")):
        db_id = ddl_path.parts[-3]
        if db_ids is None or db_id in db_ids:
            paths.setdefault(db_id, []).append(ddl_path)
    return paths


def _iter_rows(ddl_paths: list[Path]) -> Iterator[tuple[str, str, str | None, str]]:
    """Yield (table name, schema, description, DDL) for each distinct table of one database."""
    seen: set[str] = set()
    for ddl_path in ddl_paths:
        schema = ddl_path.parts[-2]
        with open(ddl_path, newline="") as ddl_file:
            for row in csv.DictReader(ddl_file):
                # Some DDL files give the table name fully qualified
                table_name = row["table_name"].split(".")[-1]
                full_table_name = TableManager.get_full_table_name(table_name=table_name, schema=schema)
                if full_table_name in seen:
                    continue
                seen.add(full_table_name)
                yield table_name, schema, row.get("description") or None, row.get("DDL") or ""


def _build_raw_table(db_uuid: uuid.UUID, table_name: str, schema: str, description: str | None, ddl: str) -> RawTable:
    columns = _raw_columns_from_ddl(ddl)
    table = _table_from_raw(db_uuid, (table_name, schema, description, "", columns), with_table_info=False)
    return table_name, schema, description, TableManager.format_table_info(table=table), columns


def _build_shard(paths: dict[str, list[Path]], shard: int, shards: int) -> dict[str, list[tuple[int, RawTable]]]:
    """Build every table whose position (counted across all the databases given) falls in this shard."""
    built: dict[str, list[tuple[int, RawTable]]] = {db_id: [] for db_id in paths}
    position = 0
    for db_id, ddl_paths in paths.items():
        db_uuid = uuid.uuid5(BENCH_NAMESPACE, db_id)
        for row in _iter_rows(ddl_paths):
            if position % shards == shard:
                built[db_id].append((position, _build_raw_table(db_uuid, *row)))
            position += 1
    return built


def _build_with_workers(paths: dict[str, list[Path]], workers: int) -> dict[str, list[tuple[int, RawTable]]]:
    # The workers are started as plain subprocesses of this file rather than with multiprocessing, so the
    # script that called load_databases is never imported again in the children
    built: dict[str, list[tuple[int, RawTable]]] = {db_id: [] for db_id in paths}
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=CACHE_DIR, prefix="build-") as work_dir:
        processes: list[subprocess.Popen] = []
        out_paths = [Path(work_dir) / f"shard-{shard}.pkl" for shard in range(workers)]
        for shard, out_path in enumerate(out_paths):
            spec_path = Path(work_dir) / f"spec-{shard}.json"
            spec = {
                "paths": {db_id: [str(path) for path in ddl_paths] for db_id, ddl_paths in paths.items()},
                "shard": shard,
                "shards": workers,
                "out": str(out_path),
            }
            spec_path.write_text(json.dumps(spec))
            command = [sys.executable, str(Path(__file__).resolve()), "--build-shard", str(spec_path)]
            processes.append(subprocess.Popen(command))
        failed = [shard for shard, process in enumerate(processes) if process.wait() != 0]
        if failed:
            raise RuntimeError(f"Spider2 dataset build failed in worker shard(s) {failed}")
        for out_path in out_paths:
            with open(out_path, "rb") as shard_file:
                for db_id, tables in pickle.load(shard_file).items():
                    built[db_id].extend(tables)
    return built


def _run_worker(spec_path: str) -> None:
    spec = json.loads(Path(spec_path).read_text())
    paths = {db_id: [Path(path) for path in ddl_paths] for db_id, ddl_paths in spec["paths"].items()}
    with open(spec["out"], "wb") as out_file:
        pickle.dump(_build_shard(paths, spec["shard"], spec["shards"]), out_file, protocol=pickle.HIGHEST_PROTOCOL)


@lru_cache(maxsize=1)
def _code_fingerprint() -> str:
    """Changes whenever something that decides the cached content changes, apart from the DDL files."""
    digest = hashlib.sha256(Path(__file__).read_bytes())
    for source in (TableManager.format_table_info, TableManager.get_full_table_name, sch.SQLTable, sch.SQLTableColumn):
        digest.update(inspect.getsource(source).encode())
    for package in ("sqlglot", "ruamel.yaml", "pydantic"):
        digest.update(f"{package}={metadata.version(package)}".encode())
    return digest.hexdigest()


def _cache_path(db_id: str, ddl_paths: list[Path]) -> Path:
    digest = hashlib.sha256(_code_fingerprint().encode())
    for ddl_path in ddl_paths:
        stat = ddl_path.stat()
        digest.update(f"{ddl_path.relative_to(DATABASES_ROOT)}|{stat.st_size}|{stat.st_mtime_ns}".encode())
    return CACHE_DIR / f"{db_id}.{digest.hexdigest()[:16]}.pkl"


def _write_cache(cache_path: Path, db_id: str, tables: list[RawTable]) -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for stale_path in CACHE_DIR.glob(f"{db_id}.*.pkl"):
        stale_path.unlink(missing_ok=True)
    # Written under another name first so a concurrent load never reads half a file
    temp_path = cache_path.with_suffix(f".{os.getpid()}.tmp")
    with open(temp_path, "wb") as cache_file:
        pickle.dump(tables, cache_file, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(temp_path, cache_path)


def _read_cache(cache_path: Path) -> list[RawTable] | None:
    try:
        with open(cache_path, "rb") as cache_file:
            return pickle.load(cache_file)
    except (OSError, EOFError, pickle.UnpicklingError):
        return None


def load_databases(db_ids: set[str] | None = None) -> dict[str, Database]:
    paths = _ddl_paths(db_ids)
    cache_paths = {db_id: _cache_path(db_id, ddl_paths) for db_id, ddl_paths in paths.items()}
    raw_tables: dict[str, list[RawTable]] = {}
    missing: dict[str, list[Path]] = {}
    for db_id, ddl_paths in paths.items():
        cached = _read_cache(cache_paths[db_id])
        if cached is None:
            missing[db_id] = ddl_paths
        else:
            raw_tables[db_id] = cached

    if missing:
        ddl_bytes = sum(path.stat().st_size for ddl_paths in missing.values() for path in ddl_paths)
        workers = min(MAX_WORKERS, os.cpu_count() or 1, ddl_bytes // WORKER_MIN_BYTES)
        built = _build_with_workers(missing, workers) if workers > 1 else _build_shard(missing, 0, 1)
        for db_id, positioned in built.items():
            raw_tables[db_id] = [raw for _, raw in sorted(positioned, key=lambda item: item[0])]
            _write_cache(cache_paths[db_id], db_id, raw_tables[db_id])

    databases: dict[str, Database] = {}
    # Creating over a million column objects is several times slower with the garbage collector running
    gc_was_enabled = gc.isenabled()
    gc.disable()
    try:
        for db_id in paths:
            database = Database(db_id=db_id, db_uuid=uuid.uuid5(BENCH_NAMESPACE, db_id))
            for raw in raw_tables[db_id]:
                table = _table_from_raw(database.db_uuid, raw)
                database.tables.append(table)
                database.gold_names[table.full_table_name] = f"{db_id}.{table.table_schema}.{table.table_name}".upper()
            databases[db_id] = database
    finally:
        if gc_was_enabled:
            gc.enable()
    return databases


def load_questions() -> list[Question]:
    with open(SPIDER2_ROOT / "methods" / "gold-tables" / "spider2-snow-gold-tables.jsonl") as gold_file:
        gold = {row["instance_id"]: row["gold_tables"] for row in map(json.loads, gold_file)}
    with open(SPIDER2_ROOT / "spider2-snow" / "spider2-snow.jsonl") as question_file:
        return [
            Question(
                instance_id=row["instance_id"],
                db_id=row["db_id"],
                text=row["instruction"],
                gold_tables=sorted({name.upper() for name in gold[row["instance_id"]]}),
            )
            for row in map(json.loads, question_file)
        ]


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--build-shard":
        _run_worker(sys.argv[2])
    else:
        sys.exit("This module is imported by the benchmark scripts; it has no command line of its own")
