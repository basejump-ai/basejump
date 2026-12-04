"""DuckDB helpers that run in the data venv (data/spider2_dbt/venv: duckdb 1.1.3, the version the task files need).

The runner calls this file as a script with that venv's Python (``python -I duck.py ...``), so it imports nothing from
the repo. Commands:

  schema <file.duckdb>                       tables and views of every schema with columns, types and row counts, as
                                             JSON on stdout
  mirror <file.duckdb> <pg_db> <row_cap>     copy every table and view to Postgres database <pg_db> (dropped and
                                             recreated first) and print a JSON report
  values <file.duckdb> <requests.json>       for the sqlground arm's value check: per request {"key", "schema",
                                             "table", "column", "patterns"}, the column's distinct values whose
                                             lower-cased text is LIKE any pattern (null when more than MAX_MATCHES
                                             match), or a sample of SAMPLE values when none does (null when the
                                             column has no non-null value); JSON {key: values}

mirror follows data/spider2_dbt/scripts/pg_roundtrip.py: views are materialized as tables, table and column names are
lowercased, every schema keeps its name (DuckDB's postgres extension maps an attached catalog's `main` to `public`,
so schemas are written under a staging name and renamed), STRUCT/MAP/UNION columns become JSON text and HUGEINT
DECIMAL(38,0). Tables over row_cap rows (0: no cap) are cut to their first row_cap rows, which the report lists.
Postgres connection from PGHOST, PGPORT, PGUSER and PGPASSWORD.
"""

import json
import os
import sys

import duckdb  # type: ignore[import-not-found]  # in the data venv only
import psycopg2

STAGE = "ld__"


def q(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


def pg_conninfo(db: str) -> str:
    return (
        f"host={os.environ.get('PGHOST', 'localhost')} port={os.environ.get('PGPORT', '5432')} "
        f"user={os.environ['PGUSER']} password={os.environ['PGPASSWORD']} dbname={db}"
    )


def attach(con, path: str) -> str:
    # Attach under the file's own catalog name, so views that name it (playbook.main.x) resolve
    catalog = os.path.splitext(os.path.basename(path))[0]
    con.execute(f"ATTACH '{path}' AS {q(catalog)} (READ_ONLY)")
    con.execute(f"USE {q(catalog)}")
    return catalog


def list_tables(con, catalog: str) -> list:
    return con.execute(
        "select table_schema, table_name, table_type from information_schema.tables where table_catalog=? "
        "order by 1, 2",
        [catalog],
    ).fetchall()


def columns(con, catalog: str, schema: str, name: str) -> list:
    return con.execute(
        "select column_name, data_type from information_schema.columns where table_catalog=? and table_schema=? "
        "and table_name=? order by ordinal_position",
        [catalog, schema, name],
    ).fetchall()


def schema(path: str) -> None:
    con = duckdb.connect()
    catalog = attach(con, path)
    out = []
    for sch, name, ttype in list_tables(con, catalog):
        try:
            rows = con.execute(f"select count(*) from {q(catalog)}.{q(sch)}.{q(name)}").fetchone()[0]
            error = None
        except Exception as e:  # a view over a missing table
            rows, error = None, str(e).splitlines()[0][:200]
        out.append(
            {
                "schema": sch,
                "name": name,
                "type": ttype,
                "rows": rows,
                "error": error,
                "columns": [[c, t] for c, t in columns(con, catalog, sch, name)],
            }
        )
    con.close()
    print(json.dumps({"catalog": catalog, "tables": out}))


def mirror(path: str, db: str, row_cap: int) -> None:
    admin = psycopg2.connect(pg_conninfo("postgres"))
    admin.autocommit = True
    with admin.cursor() as c:
        c.execute(f"drop database if exists {q(db)} with (force)")
        c.execute(f"create database {q(db)}")
    admin.close()
    con = duckdb.connect()
    con.execute("LOAD postgres")
    catalog = attach(con, path)
    con.execute(f"ATTACH '{pg_conninfo(db)}' AS pg (TYPE postgres)")
    report: dict = {"db": db, "loaded": [], "skipped": [], "converted": [], "capped": []}
    for sch, name, ttype in list_tables(con, catalog):
        select = []
        for col, ty in columns(con, catalog, sch, name):
            expr = q(col)
            if ty.startswith(("STRUCT", "MAP", "UNION")):
                expr = f"to_json({q(col)})::VARCHAR"
                report["converted"].append([sch, name, col, ty, "json text"])
            elif ty in ("HUGEINT", "UHUGEINT"):
                expr = f"{q(col)}::DECIMAL(38,0)"
                report["converted"].append([sch, name, col, ty, "DECIMAL(38,0)"])
            select.append(f"{expr} AS {q(col.lower())}")
        stage = STAGE + sch.lower()
        con.execute(f"CREATE SCHEMA IF NOT EXISTS pg.{q(stage)}")
        source = f"{q(catalog)}.{q(sch)}.{q(name)}"
        limit = ""
        try:
            if row_cap:
                rows = con.execute(f"select count(*) from {source}").fetchone()[0]
                if rows > row_cap:
                    limit = f" LIMIT {row_cap}"
                    report["capped"].append([sch, name, rows, row_cap])
            con.execute(
                f"CREATE TABLE pg.{q(stage)}.{q(name.lower())} AS SELECT {', '.join(select)} FROM {source}{limit}"
            )
            report["loaded"].append([sch, name, ttype])
        except Exception as e:
            report["skipped"].append([sch, name, ttype, str(e).splitlines()[0][:300]])
    con.close()
    pc = psycopg2.connect(pg_conninfo(db))
    pc.autocommit = True
    with pc.cursor() as c:
        c.execute("select nspname from pg_namespace where nspname like %s", (STAGE.replace("_", "\\_") + "%",))
        for (stage,) in c.fetchall():
            c.execute(f"alter schema {q(stage)} rename to {q(stage[len(STAGE):])}")
    pc.close()
    print(json.dumps(report))


MAX_MATCHES = 10_000
SAMPLE = 50


def values(path: str, requests_file: str) -> None:
    con = duckdb.connect()
    catalog = attach(con, path)
    with open(requests_file) as f:
        requests = json.load(f)
    out: dict = {}
    for req in requests:
        col = q(req["column"])
        source = f"{q(catalog)}.{q(req['schema'] or 'main')}.{q(req['table'])}"
        select = f"select distinct {col} from {source}"
        try:
            where = " or ".join(f"lower(cast({col} as varchar)) like ?" for _ in req["patterns"])
            rows = con.execute(f"{select} where {where} limit {MAX_MATCHES + 1}", req["patterns"]).fetchall()
            if len(rows) > MAX_MATCHES:
                out[req["key"]] = None
                continue
            if not rows:
                rows = con.execute(f"{select} where {col} is not null limit {SAMPLE}").fetchall()
                if not rows:  # an empty table or an all-null column: no value to ground a literal against
                    out[req["key"]] = None
                    continue
            out[req["key"]] = [r[0] if r[0] is None or isinstance(r[0], str) else str(r[0]) for r in rows]
        except Exception as e:
            out[req["key"]] = {"error": str(e).splitlines()[0][:200]}
    con.close()
    print(json.dumps(out))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "schema":
        schema(sys.argv[2])
    elif len(sys.argv) == 4 and sys.argv[1] == "values":
        values(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 5 and sys.argv[1] == "mirror":
        mirror(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        sys.exit(__doc__)
