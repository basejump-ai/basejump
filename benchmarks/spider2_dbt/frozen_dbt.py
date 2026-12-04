"""Run dbt with DuckDB's clock frozen at a given instant: ``python frozen_dbt.py <instant> <dbt args...>``.

Runs in the data venv (dbt-core 1.9, dbt-duckdb 1.9, duckdb 1.1.3). Every DuckDB cursor dbt-duckdb hands out (model
SQL, tests, and ``run_query`` in Jinja, such as quickbooks' date spine) first creates temporary macros that shadow
DuckDB's clock functions, so ``current_date``, ``current_timestamp``, ``now()``, ``today()``,
``get_current_timestamp()``, ``transaction_timestamp()``, ``localtimestamp`` and ``current_time`` return the frozen
instant. dbt's own date macros all end in one of these on DuckDB: ``dbt.current_timestamp()`` and
``current_timestamp_backcompat()`` render ``now()``, ``dbt_date.today()`` / ``dbt_date.now()`` cast
``dbt.current_timestamp()``, and ``dbt_utils.date_spine`` end dates are SQL expressions over them.

Temporary macros live in the connection's temp catalog: nothing is written to the database file. A temporary macro in
DuckDB 1.1.3 shadows the built-in function of the same name, checked by ``selftest``
(``python frozen_dbt.py --selftest``).

Not covered (checked absent from the 68 projects' SQL): one-argument ``age(x)``, Python-side clocks in Jinja
(``modules.datetime``, ``run_started_at``) and dbt Python models.
"""

import sys

CLOCK = {
    "now": "timestamptz",
    "get_current_timestamp": "timestamptz",
    "current_timestamp": "timestamptz",
    "transaction_timestamp": "timestamptz",
    "localtimestamp": "timestamp",
    "current_localtimestamp": "timestamp",
    "current_date": "date",
    "today": "date",
    "current_time": "time",
    "get_current_time": "time",
}


def macro_sql(instant: str) -> list[str]:
    """CREATE TEMP MACRO statements for an instant 'YYYY-MM-DD[ HH:MM:SS]' (in the session time zone)."""
    if len(instant) == 10:
        instant += " 12:00:00"
    day, clock = instant[:10], instant[11:19]
    values = {
        "timestamptz": f"timestamptz '{instant}'",
        "timestamp": f"timestamp '{instant}'",
        "date": f"date '{day}'",
        "time": f"time '{clock}'",
    }
    return [f"create or replace temp macro {name}() as {values[kind]}" for name, kind in CLOCK.items()]


def install(instant: str) -> None:
    from dbt.adapters.duckdb.environments import local

    statements = macro_sql(instant)
    original = local.DuckDBConnectionWrapper.__init__

    def init(self, cursor, env):
        for sql in statements:
            cursor.execute(sql)
        original(self, cursor, env)

    local.DuckDBConnectionWrapper.__init__ = init


def selftest() -> None:
    import duckdb

    con = duckdb.connect()
    cur = con.cursor()
    for sql in macro_sql("2024-09-08 12:00:00"):
        cur.execute(sql)
    got = cur.execute(
        "select current_date, today(), cast(now() as date), cast(current_timestamp as date),"
        " cast(get_current_timestamp() as date), cast(localtimestamp as date), current_date - interval 1 day"
    ).fetchone()
    print(got)
    assert all(str(v)[:10] in ("2024-09-08", "2024-09-07") for v in got), got


def main() -> None:
    if sys.argv[1:2] == ["--selftest"]:
        selftest()
        return
    instant = sys.argv.pop(1)
    install(instant)
    from dbt.cli.main import cli

    sys.argv[0] = "dbt"
    sys.exit(cli())


if __name__ == "__main__":
    main()
