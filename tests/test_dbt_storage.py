# mypy: disable-error-code="arg-type,attr-defined,union-attr,index"
# (the tests pass simple stand-ins for the stored tables)
"""Storing a database's dbt metadata and applying it to the tables already indexed.

These tests need no Postgres: the dbt tables and a stand-in for connect.database are created in SQLite, and the
indexed tables are simple stand-ins, since their array columns only exist in Postgres. Run them with --noconftest.
"""

import asyncio
import datetime
from types import SimpleNamespace
from typing import Optional
from unittest import mock

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles

from basejump.core.database.crud import crud_dbt
from basejump.core.database.dbt.project import DbtColumn, DbtProject, DbtRelation
from basejump.core.models import errors, models
from basejump.core.models import schemas as sch

SCHEMAS = [sch.DBSchema(schema_nm="sales", schema_nm_rendered="sales")]
ORDERS = "model.shop.orders"
CUSTOMERS = "model.shop.customers"
# The databases that exist, as (client_id, db_id)
DATABASES = [(1, 7), (1, 8), (2, 9)]


@compiles(JSONB, "sqlite")
def _compile_jsonb_for_sqlite(type_, compiler, **kwargs):
    return "JSON"


async def sqlite_session():
    """An engine with the dbt tables and the databases of two clients, and a session maker for it."""
    engine = create_async_engine(
        "sqlite+aiosqlite://", execution_options={"schema_translate_map": {"connect": None, "account": None}}
    )

    @sa.event.listens_for(engine.sync_engine, "connect")
    def add_now(dbapi_connection, connection_record):
        dbapi_connection.create_function("now", 0, lambda: datetime.datetime.now().isoformat())

    async with engine.begin() as conn:
        await conn.run_sync(lambda sync_conn: models.DbtProjectInfo.__table__.create(sync_conn))
        await conn.run_sync(lambda sync_conn: models.DbtRelationInfo.__table__.create(sync_conn))
        # Only the columns the storage reads: the real table has Postgres-only defaults
        await conn.execute(sa.text('CREATE TABLE "database" (client_id INTEGER NOT NULL, db_id INTEGER PRIMARY KEY)'))
        for client_id, db_id in DATABASES:
            await conn.execute(
                sa.text('INSERT INTO "database" (client_id, db_id) VALUES (:client_id, :db_id)'),
                {"client_id": client_id, "db_id": db_id},
            )
    return engine, async_sessionmaker(engine, expire_on_commit=False)


def relation(
    unique_id: str,
    description: Optional[str] = None,
    columns: Optional[list[DbtColumn]] = None,
    raw_code: Optional[str] = "select 1",
    **kwargs,
) -> DbtRelation:
    identifier = unique_id.rsplit(".", 1)[-1]
    return DbtRelation(
        unique_id=unique_id,
        resource_type="model",
        name=identifier,
        schema_name="sales",
        identifier=identifier,
        description=description,
        columns=columns or [],
        raw_code=raw_code,
        compiled_code=f"-- compiled\n{raw_code}" if raw_code else None,
        **kwargs,
    )


def project(*relations: DbtRelation, name: str = "shop") -> DbtProject:
    return DbtProject(project_name=name, manifest_schema_version=12, relations=list(relations))


def stored_table(table_name, columns, context=None):
    """A stand-in for an indexed table. columns are (name, description, distinct_values)."""
    return SimpleNamespace(
        tbl_id=abs(hash(table_name)),
        table_name=table_name,
        context=context,
        primary_keys=None,
        columns=[
            SimpleNamespace(
                column_name=name,
                description=description,
                distinct_values=distinct_values,
                primary_key=None,
                foreign_key_table_name=None,
                foreign_key_column_name=None,
            )
            for name, description, distinct_values in columns
        ],
    )


def stored_tables(*tables):
    return mock.patch.object(crud_dbt.crud_table, "get_tables_using_db_id", mock.AsyncMock(return_value=list(tables)))


# Ownership


def test_saving_is_refused_for_a_database_that_is_not_the_clients():
    async def run():
        engine, session_maker = await sqlite_session()
        refused = []
        async with session_maker() as db:
            # A database of another client, a database that doesn't exist, and the right database for the wrong client
            for client_id, db_id in [(1, 9), (1, 99), (2, 7)]:
                with pytest.raises(errors.NotFoundError, match=f"Database {db_id} "):
                    await crud_dbt.save_dbt_project(
                        db=db, client_id=client_id, db_id=db_id, project=project(relation(ORDERS))
                    )
                await db.rollback()
                refused.append(await crud_dbt.is_dbt_sourced(db=db, db_id=db_id))
            await crud_dbt.save_dbt_project(db=db, client_id=1, db_id=7, project=project(relation(ORDERS)))
            saved = await crud_dbt.is_dbt_sourced(db=db, db_id=7)
            rows = (await db.execute(sa.select(sa.func.count()).select_from(models.DbtRelationInfo))).scalar_one()
        await engine.dispose()
        return refused, saved, rows

    refused, saved, rows = asyncio.run(run())
    assert refused == [False, False, False]
    assert saved and rows == 1


def test_replacing_is_refused_for_a_database_that_is_not_the_clients():
    async def run():
        engine, session_maker = await sqlite_session()
        async with session_maker() as db:
            with stored_tables(), pytest.raises(errors.NotFoundError):
                await crud_dbt.replace_dbt_project(
                    db=db, client_id=1, db_id=9, project=project(relation(ORDERS)), schemas=SCHEMAS
                )
            sourced = await crud_dbt.is_dbt_sourced(db=db, db_id=9)
        await engine.dispose()
        return sourced

    assert asyncio.run(run()) is False


# Replacing a project


def test_replace_stores_the_project_and_updates_the_indexed_tables():
    first = project(
        relation(
            ORDERS,
            description="One row per order.",
            columns=[
                DbtColumn(name="status", description="Where the order is.", accepted_values=["open", "shipped"]),
                DbtColumn(name="channel", description="How it was placed."),
            ],
        ),
        relation(CUSTOMERS, description="One row per customer."),
    )
    second = project(
        relation(
            ORDERS,
            description="One row per order, including cancelled ones.",
            columns=[
                DbtColumn(name="status", description="The order status.", accepted_values=["open", "cancelled"]),
                DbtColumn(name="channel", description="The sales channel."),
            ],
        ),
        relation(CUSTOMERS, description="One row per customer."),
        name="shop_v2",
    )
    orders = stored_table("sales.orders", [("status", None, None), ("channel", None, None)])
    customers = stored_table("sales.customers", [])
    untouched = stored_table("sales.not_in_dbt", [("id", "Kept", None)], context="Kept")

    async def run():
        engine, session_maker = await sqlite_session()
        with stored_tables(orders, customers, untouched):
            async with session_maker() as db:
                first_changed = await crud_dbt.replace_dbt_project(
                    db=db, client_id=1, db_id=7, project=first, schemas=SCHEMAS
                )
            after_first = (orders.context, orders.columns[0].description, orders.columns[0].distinct_values)
            # Edited in Basejump between the uploads, so the second upload must leave it alone
            orders.columns[1].description = "Edited in Basejump"
            async with session_maker() as db:
                second_changed = await crud_dbt.replace_dbt_project(
                    db=db, client_id=1, db_id=7, project=second, schemas=SCHEMAS
                )
        # A new session, so only what was committed is read
        async with session_maker() as db:
            stored = await crud_dbt.get_dbt_project(db=db, db_id=7, include_code=True)
        await engine.dispose()
        return first_changed, after_first, second_changed, stored

    first_changed, after_first, second_changed, stored = asyncio.run(run())
    assert {table.table_name for table in first_changed} == {"sales.orders", "sales.customers"}
    assert after_first == ("One row per order.", "Where the order is.", ["open", "shipped"])
    # customers has the same description in both projects, so only orders changed the second time
    assert [table.table_name for table in second_changed] == ["sales.orders"]
    assert orders.context == "One row per order, including cancelled ones."
    assert orders.columns[0].description == "The order status."
    assert orders.columns[0].distinct_values == ["open", "cancelled"]
    assert orders.columns[1].description == "Edited in Basejump"
    assert customers.context == "One row per customer."
    assert (untouched.context, untouched.columns[0].description) == ("Kept", "Kept")
    assert stored.project_name == "shop_v2"
    assert {relation.unique_id: relation for relation in stored.relations} == {
        relation.unique_id: relation for relation in second.relations
    }


def test_replace_stores_nothing_when_the_tables_cannot_be_updated():
    first = project(relation(ORDERS, description="One row per order."))
    second = project(relation(ORDERS, description="Changed."), relation(CUSTOMERS), name="shop_v2")

    async def run():
        engine, session_maker = await sqlite_session()
        async with session_maker() as db:
            await crud_dbt.save_dbt_project(db=db, client_id=1, db_id=7, project=first)
        failing = mock.AsyncMock(side_effect=RuntimeError("The tables could not be read"))
        async with session_maker() as db:
            with mock.patch.object(crud_dbt.crud_table, "get_tables_using_db_id", failing):
                with pytest.raises(RuntimeError, match="could not be read"):
                    await crud_dbt.replace_dbt_project(db=db, client_id=1, db_id=7, project=second, schemas=SCHEMAS)
            # The session is usable again and sees the metadata from before the failed upload
            same_session = await crud_dbt.get_dbt_project(db=db, db_id=7)
        async with session_maker() as db:
            new_session = await crud_dbt.get_dbt_project(db=db, db_id=7)
        await engine.dispose()
        return same_session, new_session

    for stored in asyncio.run(run()):
        assert stored.project_name == "shop"
        assert [(relation.unique_id, relation.description) for relation in stored.relations] == [
            (ORDERS, "One row per order.")
        ]


# Reading without the code


def test_the_code_is_only_read_from_the_database_when_asked_for():
    stored_project = project(relation(ORDERS, depends_on=[CUSTOMERS]), relation(CUSTOMERS))

    async def run():
        engine, session_maker = await sqlite_session()
        statements: list[str] = []

        @sa.event.listens_for(engine.sync_engine, "before_cursor_execute")
        def record(conn, cursor, statement, parameters, context, executemany):
            if statement.lstrip().upper().startswith("SELECT") and "dbt_relation" in statement:
                statements.append(statement)

        def selected_since_last_call() -> str:
            sql = "\n".join(statements)
            statements.clear()
            return sql

        async with session_maker() as db:
            await crud_dbt.save_dbt_project(db=db, client_id=1, db_id=7, project=stored_project)
        # New sessions, so nothing is answered from the rows the save left in the session
        async with session_maker() as db:
            without_code = await crud_dbt.get_dbt_project(db=db, db_id=7)
            without_code_sql = selected_since_last_call()
            # The code is read when asked for, even for rows this session already loaded without it
            by_name = await crud_dbt.get_dbt_relations_by_name(
                db=db, db_id=7, schema_name="SALES", identifier="Orders"
            )
            by_name_sql = selected_since_last_call()
            with_code = await crud_dbt.get_dbt_project(db=db, db_id=7, include_code=True)
            with_code_sql = selected_since_last_call()
        async with session_maker() as db:
            upstream = await crud_dbt.get_dbt_relations(db=db, db_id=7, unique_ids=[CUSTOMERS, "model.shop.missing"])
            upstream_sql = selected_since_last_call()
        await engine.dispose()
        return without_code, without_code_sql, by_name, by_name_sql, with_code, with_code_sql, upstream, upstream_sql

    (
        without_code,
        without_code_sql,
        by_name,
        by_name_sql,
        with_code,
        with_code_sql,
        upstream,
        upstream_sql,
    ) = asyncio.run(run())
    for sql in (without_code_sql, upstream_sql):
        assert "dbt_relation" in sql and "details" in sql
        assert "raw_code" not in sql and "compiled_code" not in sql
    for sql in (by_name_sql, with_code_sql):
        assert "raw_code" in sql and "compiled_code" in sql
    assert [relation.unique_id for relation in without_code.relations] == [CUSTOMERS, ORDERS]
    assert all(relation.raw_code is None and relation.compiled_code is None for relation in without_code.relations)
    assert without_code.get_relation(ORDERS).depends_on == [CUSTOMERS]
    assert [(relation.unique_id, relation.raw_code) for relation in upstream] == [(CUSTOMERS, None)]
    assert [(relation.unique_id, relation.raw_code) for relation in by_name] == [(ORDERS, "select 1")]
    assert with_code.relations == sorted(stored_project.relations, key=lambda relation: relation.unique_id)


# Values dbt no longer has


def apply(new: DbtProject, previous: Optional[DbtProject], *tables) -> list:
    db = mock.MagicMock()
    db.commit = mock.AsyncMock()
    with stored_tables(*tables):
        return asyncio.run(
            crud_dbt.apply_dbt_project_to_tables(
                db=db, db_id=7, project=new, schemas=SCHEMAS, previous_project=previous
            )
        )


def test_values_the_previous_project_set_are_cleared_when_dbt_no_longer_has_them():
    previous = project(
        relation(
            ORDERS,
            description="One row per order.",
            columns=[
                DbtColumn(name="status", description="Where the order is.", accepted_values=["open", "shipped"]),
                DbtColumn(name="channel", description="How it was placed.", accepted_values=["web", "store"]),
                DbtColumn(name="dropped", description="No longer listed in dbt.", accepted_values=["a"]),
            ],
        )
    )
    # The descriptions and accepted values are gone, and dbt no longer lists the dropped column at all
    new = project(relation(ORDERS, columns=[DbtColumn(name="status"), DbtColumn(name="channel")]))
    orders = stored_table(
        "sales.orders",
        [
            ("status", "Where the order is.", ["open", "shipped"]),
            ("channel", "Edited in Basejump", ["web", "store", "phone"]),
            ("dropped", "No longer listed in dbt.", ["a"]),
            ("warehouse_only", "Never in dbt", ["x"]),
        ],
        context="One row per order.",
    )
    changed = apply(new, previous, orders)
    assert changed == [orders]
    assert orders.context is None
    columns = {column.column_name: column for column in orders.columns}
    assert (columns["status"].description, columns["status"].distinct_values) == (None, None)
    assert (columns["dropped"].description, columns["dropped"].distinct_values) == (None, None)
    # Edited since the previous upload, or never set by dbt, so kept
    assert (columns["channel"].description, columns["channel"].distinct_values) == (
        "Edited in Basejump",
        ["web", "store", "phone"],
    )
    assert (columns["warehouse_only"].description, columns["warehouse_only"].distinct_values) == (
        "Never in dbt",
        ["x"],
    )


def test_nothing_is_cleared_when_the_previous_project_is_unknown_or_the_value_was_edited():
    new = project(relation(ORDERS, columns=[DbtColumn(name="status")]))

    def orders_table():
        return stored_table(
            "sales.orders", [("status", "Where the order is.", ["open", "shipped"])], context="One row per order."
        )

    def values(table):
        return table.context, table.columns[0].description, table.columns[0].distinct_values

    kept = ("One row per order.", "Where the order is.", ["open", "shipped"])
    # Without the previous project there is no telling who set the values
    orders = orders_table()
    assert apply(new, None, orders) == [] and values(orders) == kept
    # The previous project set other values, so these were edited in Basejump since
    previous = project(
        relation(
            ORDERS,
            description="An older description.",
            columns=[DbtColumn(name="status", description="An older one.", accepted_values=["open"])],
        )
    )
    orders = orders_table()
    assert apply(new, previous, orders) == [] and values(orders) == kept
    # The previous project had no values either, so there is nothing of its own to clear
    orders = orders_table()
    assert apply(new, new, orders) == [] and values(orders) == kept


# NUL characters


def test_nul_characters_are_removed_before_storing():
    with_nuls = project(
        relation(
            ORDERS,
            description="One row\x00 per order.",
            raw_code="select '\x00' as nul",
            columns=[DbtColumn(name="status", description="Sta\x00tus.", accepted_values=["op\x00en"])],
            tags=["nightly\x00"],
            meta={"own\x00er": {"team": ["sales\x00"]}},
        ),
        name="sh\x00op",
    )

    async def run():
        engine, session_maker = await sqlite_session()
        async with session_maker() as db:
            await crud_dbt.save_dbt_project(db=db, client_id=1, db_id=7, project=with_nuls)
        async with session_maker() as db:
            stored = await crud_dbt.get_dbt_project(db=db, db_id=7, include_code=True)
            rows = (await db.execute(sa.select(models.DbtRelationInfo))).scalars().all()
            raw = [(row.raw_code, row.compiled_code, row.details) for row in rows]
        await engine.dispose()
        return stored, raw

    stored, raw = asyncio.run(run())
    assert "\x00" not in repr(raw) and "\\u0000" not in repr(raw)
    assert stored.project_name == "shop"
    orders = stored.get_relation(ORDERS)
    assert orders.description == "One row per order."
    assert orders.raw_code == "select '' as nul" and orders.compiled_code == "-- compiled\nselect '' as nul"
    assert (orders.columns[0].description, orders.columns[0].accepted_values) == ("Status.", ["open"])
    assert orders.tags == ["nightly"] and orders.meta == {"owner": {"team": ["sales"]}}
    # Everything else is stored as it was
    assert crud_dbt.strip_nul({"a": [1, None, True, 1.5, "b"]}) == {"a": [1, None, True, 1.5, "b"]}
