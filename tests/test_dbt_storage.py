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
from basejump.core.database.dbt.project import (
    DbtColumn,
    DbtForeignKey,
    DbtProject,
    DbtRelation,
)
from basejump.core.models import enums, errors, models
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


def apply(new: DbtProject, previous: Optional[DbtProject], *tables, **kwargs) -> list:
    db = mock.MagicMock()
    db.commit = mock.AsyncMock()
    with stored_tables(*tables):
        return asyncio.run(
            crud_dbt.apply_dbt_project_to_tables(
                db=db, db_id=7, project=new, schemas=SCHEMAS, previous_project=previous, **kwargs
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


def test_characters_postgres_cannot_store_never_reach_the_indexed_tables():
    def with_bad_characters(description: Optional[str]) -> DbtProject:
        return project(
            relation(
                ORDERS,
                description=description,
                notes=["Loaded\x00 nightly."],
                columns=[
                    DbtColumn(
                        name="status",
                        description="Sta\x00tus\ud800.",
                        notes=["Never\x00 null."],
                        accepted_values=["op\x00en", "ship\udfffped"],
                    )
                ],
            )
        )

    orders = stored_table("sales.orders", [("status", None, None)])

    def values():
        return orders.context, orders.columns[0].description, orders.columns[0].distinct_values

    async def run():
        engine, session_maker = await sqlite_session()
        with stored_tables(orders):
            async with session_maker() as db:
                await crud_dbt.replace_dbt_project(
                    db=db,
                    client_id=1,
                    db_id=7,
                    project=with_bad_characters("One row\x00 per \ud800order."),
                    schemas=SCHEMAS,
                )
            after_first = values()
            # What was written is what was stored, so the next upload still recognises the values as dbt's
            async with session_maker() as db:
                changed = await crud_dbt.replace_dbt_project(
                    db=db, client_id=1, db_id=7, project=project(relation(ORDERS)), schemas=SCHEMAS
                )
        await engine.dispose()
        return after_first, changed

    after_first, changed = asyncio.run(run())
    assert after_first == ("One row per order. Loaded nightly.", "Status. Never null.", ["open", "shipped"])
    assert changed == [orders] and values() == (None, None, None)
    # The same without storing the project
    orders = stored_table("sales.orders", [("status", None, None)])
    assert apply(with_bad_characters("One row\x00 per \ud800order."), None, orders) == [orders]
    assert values() == after_first


def test_clean_project_returns_a_copy_without_nul_and_lone_surrogates():
    dirty = project(
        relation(
            ORDERS,
            description="One\x00 row\ud800.",
            raw_code="select '\udc00\x00'",
            columns=[
                DbtColumn(name="status", notes=["a\x00"], accepted_values=["\udfffb"], meta={"k\x00": "v\ud83d"})
            ],
            foreign_keys=[DbtForeignKey(column="status", to_unique_id=CUSTOMERS, to_column="id\x00", origin="test")],
            primary_key=["sta\x00tus"],
        ),
        name="sh\x00op",
    )
    clean = crud_dbt.clean_project(dirty)
    assert clean is not dirty and dirty.project_name == "sh\x00op"
    orders = clean.get_relation(ORDERS)
    assert clean.project_name == "shop" and orders.description == "One row."
    assert orders.raw_code == "select ''" and orders.compiled_code == "-- compiled\nselect ''"
    column = orders.columns[0]
    assert (column.notes, column.accepted_values, column.meta) == (["a"], ["b"], {"k": "v"})
    assert orders.foreign_keys[0].to_column == "id" and orders.primary_key == ["status"]
    assert clean.find_relation(schema="sales", identifier="orders") is orders
    # A project without such characters is copied unchanged, and characters outside the BMP are kept
    plain = project(relation(ORDERS, description="Sent \U0001f600 daily."), relation(CUSTOMERS))
    assert crud_dbt.clean_project(plain) == plain
    assert crud_dbt.strip_nul("a\x00b\ud800c\udfffd\U0001f600") == "abcd\U0001f600"


# A relation that is missing from an upload


def test_a_relation_missing_from_an_upload_is_cleared_and_filled_again_when_it_returns():
    first = project(
        relation(
            ORDERS,
            description="One row per order.",
            columns=[
                DbtColumn(name="id", description="The order.", primary_key=True),
                DbtColumn(name="status", description="Where the order is.", accepted_values=["open", "shipped"]),
                DbtColumn(name="channel", description="How it was placed.", accepted_values=["web", "store"]),
                DbtColumn(name="customer_id", description="Who ordered."),
            ],
            primary_key=["id"],
            foreign_keys=[DbtForeignKey(column="customer_id", to_unique_id=CUSTOMERS, to_column="id", origin="test")],
        ),
        relation(CUSTOMERS, description="One row per customer.", columns=[DbtColumn(name="id")]),
    )
    without_orders = project(relation(CUSTOMERS, description="One row per customer.", columns=[DbtColumn(name="id")]))
    third = project(
        relation(
            ORDERS,
            description="Every order.",
            columns=[
                DbtColumn(name="id", description="The order number.", primary_key=True),
                DbtColumn(name="status", description="The status.", accepted_values=["open", "cancelled"]),
                DbtColumn(name="channel", description="The channel.", accepted_values=["web"]),
                DbtColumn(name="customer_id", description="The customer."),
            ],
            primary_key=["id"],
            foreign_keys=[DbtForeignKey(column="customer_id", to_unique_id=CUSTOMERS, to_column="id", origin="test")],
        ),
        relation(CUSTOMERS, description="One row per customer.", columns=[DbtColumn(name="id")]),
    )
    orders = stored_table(
        "sales.orders",
        [("id", None, None), ("status", None, None), ("channel", None, None), ("customer_id", None, None)],
    )
    customers = stored_table("sales.customers", [("id", None, None)])
    columns = {column.column_name: column for column in orders.columns}

    async def run():
        engine, session_maker = await sqlite_session()
        changes = []
        with stored_tables(orders, customers):
            for number, uploaded in enumerate([first, without_orders, third]):
                if number == 1:
                    assert orders.primary_keys == ["id"] and columns["id"].primary_key is True
                    assert columns["customer_id"].foreign_key_table_name == "sales.customers"
                    columns["channel"].description = "Edited in Basejump"
                    columns["channel"].distinct_values = ["web", "store", "phone"]
                if number == 2:
                    changes.append(
                        (
                            orders.context,
                            orders.primary_keys,
                            [(column.description, column.distinct_values) for column in orders.columns],
                            columns["id"].primary_key,
                            (
                                columns["customer_id"].foreign_key_table_name,
                                columns["customer_id"].foreign_key_column_name,
                            ),
                        )
                    )
                async with session_maker() as db:
                    changed = await crud_dbt.replace_dbt_project(
                        db=db, client_id=1, db_id=7, project=uploaded, schemas=SCHEMAS
                    )
                changes.append([table.table_name for table in changed])
        await engine.dispose()
        return changes

    first_changed, second_changed, after_second, third_changed = asyncio.run(run())
    assert sorted(first_changed) == ["sales.customers", "sales.orders"]
    # Everything the first upload set is cleared, and what was edited in Basejump is kept
    assert second_changed == ["sales.orders"]
    assert after_second == (
        None,
        None,
        [(None, None), (None, None), ("Edited in Basejump", ["web", "store", "phone"]), (None, None)],
        None,
        (None, None),
    )
    # The relation is back: the cleared values are filled with its new ones
    assert third_changed == ["sales.orders"]
    assert orders.context == "Every order." and orders.primary_keys == ["id"]
    assert (columns["id"].description, columns["id"].primary_key) == ("The order number.", True)
    assert (columns["status"].description, columns["status"].distinct_values) == ("The status.", ["open", "cancelled"])
    assert (columns["channel"].description, columns["channel"].distinct_values) == (
        "Edited in Basejump",
        ["web", "store", "phone"],
    )
    assert columns["customer_id"].description == "The customer."
    assert (columns["customer_id"].foreign_key_table_name, columns["customer_id"].foreign_key_column_name) == (
        "sales.customers",
        "id",
    )
    assert customers.context == "One row per customer."


# Keys


def keyed_orders(primary_key: list[str], foreign_keys: Optional[dict[str, tuple[str, str]]] = None) -> DbtRelation:
    """The orders relation with a primary key and foreign keys given as {column: (unique ID, column)}."""
    return relation(
        ORDERS,
        columns=[
            DbtColumn(name=name, primary_key=name in primary_key) for name in ("ID", "ORDER_NUMBER", "CUSTOMER_ID")
        ],
        primary_key=primary_key,
        foreign_keys=[
            DbtForeignKey(column=column, to_unique_id=to_unique_id, to_column=to_column, origin="test")
            for column, (to_unique_id, to_column) in (foreign_keys or {}).items()
        ],
    )


def key_tables():
    orders = stored_table(
        "sales.orders", [("id", None, None), ("order_number", None, None), ("customer_id", None, None)]
    )
    customers = stored_table("sales.customers", [("id", None, None)])
    accounts = stored_table("sales.accounts", [("account_id", None, None)])
    return orders, customers, accounts


def keys(table):
    return (
        table.primary_keys,
        [column.primary_key for column in table.columns],
        [(column.foreign_key_table_name, column.foreign_key_column_name) for column in table.columns],
    )


ACCOUNTS = "model.shop.accounts"
NO_FOREIGN_KEYS = [(None, None), (None, None), (None, None)]


def test_a_primary_key_that_moves_to_another_column_replaces_the_one_dbt_set():
    orders, customers, accounts = key_tables()
    first = project(keyed_orders(["ID"]))
    assert apply(first, None, orders) == [orders]
    # Stored with the warehouse's spelling of the column
    assert keys(orders) == (["id"], [True, None, None], NO_FOREIGN_KEYS)
    second = project(keyed_orders(["ORDER_NUMBER"]))
    assert apply(second, first, orders) == [orders]
    assert keys(orders) == (["order_number"], [None, True, None], NO_FOREIGN_KEYS)
    # The same upload again changes nothing
    assert apply(second, second, orders) == []
    composite = project(keyed_orders(["ORDER_NUMBER", "ID"]))
    assert apply(composite, second, orders) == [orders]
    assert keys(orders) == (["order_number", "id"], [True, True, None], NO_FOREIGN_KEYS)


def test_a_primary_key_edited_in_basejump_is_kept():
    orders, customers, accounts = key_tables()
    first = project(keyed_orders(["ID"]))
    apply(first, None, orders)
    orders.primary_keys = ["customer_id"]
    orders.columns[0].primary_key, orders.columns[2].primary_key = None, True
    # dbt drops its primary key: the one set in Basejump stays, with its flag
    assert apply(project(keyed_orders([])), first, orders) == []
    assert keys(orders) == (["customer_id"], [None, None, True], NO_FOREIGN_KEYS)


def test_a_foreign_key_follows_dbt_to_another_table():
    orders, customers, accounts = key_tables()
    targets = [relation(CUSTOMERS), relation(ACCOUNTS)]
    first = project(keyed_orders(["ID"], {"CUSTOMER_ID": (CUSTOMERS, "ID")}), *targets)
    assert apply(first, None, orders, customers, accounts) == [orders]
    assert keys(orders)[2] == [(None, None), (None, None), ("sales.customers", "id")]
    second = project(keyed_orders(["ID"], {"CUSTOMER_ID": (ACCOUNTS, "ACCOUNT_ID")}), *targets)
    assert apply(second, first, orders, customers, accounts) == [orders]
    assert keys(orders) == (["id"], [True, None, None], [(None, None), (None, None), ("sales.accounts", "account_id")])
    # A target that isn't an indexed table can't be stored, so the foreign key dbt set before is cleared
    third = project(keyed_orders(["ID"], {"CUSTOMER_ID": ("model.shop.not_indexed", "ID")}), *targets)
    assert apply(third, second, orders, customers, accounts) == [orders]
    assert keys(orders)[2] == NO_FOREIGN_KEYS


def test_keys_dbt_no_longer_has_are_cleared():
    orders, customers, accounts = key_tables()
    first = project(keyed_orders(["ID", "ORDER_NUMBER"], {"CUSTOMER_ID": (CUSTOMERS, "ID")}), relation(CUSTOMERS))
    apply(first, None, orders, customers)
    assert keys(orders) == (
        ["id", "order_number"],
        [True, True, None],
        [(None, None), (None, None), ("sales.customers", "id")],
    )
    second = project(keyed_orders([]), relation(CUSTOMERS))
    assert apply(second, first, orders, customers) == [orders]
    assert keys(orders) == (None, [None, None, None], NO_FOREIGN_KEYS)
    assert apply(second, second, orders, customers) == []


def test_keys_that_did_not_come_from_dbt_are_kept():
    orders, customers, accounts = key_tables()
    # Read from the warehouse when the table was indexed, or set in Basejump
    orders.primary_keys = ["order_number"]
    orders.columns[1].primary_key = True
    orders.columns[2].foreign_key_table_name, orders.columns[2].foreign_key_column_name = (
        "sales.accounts",
        "account_id",
    )
    stored = (["order_number"], [None, True, None], [(None, None), (None, None), ("sales.accounts", "account_id")])
    targets = [relation(CUSTOMERS), relation(ACCOUNTS)]
    first = project(keyed_orders([], {"CUSTOMER_ID": (CUSTOMERS, "ID")}), *targets)
    assert apply(first, None, orders, customers, accounts) == []
    assert keys(orders) == stored
    # dbt then drops its own foreign key, which the column never held: the stored one is not dbt's
    second = project(keyed_orders([]), *targets)
    assert apply(second, first, orders, customers, accounts) == []
    assert keys(orders) == stored


# Accepted values


def test_reordered_accepted_values_are_still_dbts_and_an_empty_list_becomes_none():
    def with_values(*values: Optional[list[str]]) -> DbtProject:
        columns = [DbtColumn(name=f"c{number}", accepted_values=value) for number, value in enumerate(values)]
        return project(relation(ORDERS, columns=columns))

    previous = with_values(["open", "shipped"], ["web", "store"], [], None)
    orders = stored_table(
        "sales.orders",
        [("c0", None, ["shipped", "open"]), ("c1", None, ["store", "web"]), ("c2", None, []), ("c3", None, [])],
    )
    # The stored lists are in another order than dbt's: still dbt's, so replaced with the new order, or cleared
    assert apply(with_values(["shipped", "cancelled", "open"], None, None, None), previous, orders) == [orders]
    assert [column.distinct_values for column in orders.columns] == [
        ["shipped", "cancelled", "open"],
        None,
        None,
        None,
    ]
    # An empty list from dbt is no list of values
    orders = stored_table("sales.orders", [("c0", None, ["open"]), ("c1", None, None)])
    assert apply(with_values([], []), with_values(["open"], None), orders) == [orders]
    assert [column.distinct_values for column in orders.columns] == [None, None]


# Relations dbt builds in another database


def test_a_relation_in_another_database_is_only_skipped_when_the_database_type_is_given():
    other_database = project(
        relation(ORDERS, description="Built in ANALYTICS.", database="ANALYTICS", columns=[DbtColumn(name="id")]),
        relation(
            CUSTOMERS,
            database="tuva",
            columns=[DbtColumn(name="order_id")],
            foreign_keys=[DbtForeignKey(column="order_id", to_unique_id=ORDERS, to_column="id", origin="test")],
        ),
    )

    def tables():
        return stored_table("sales.orders", [("id", None, None)]), stored_table(
            "sales.customers", [("order_id", None, None)]
        )

    orders, customers = tables()
    changed = apply(
        other_database, None, orders, customers, database_name="tuva", database_type=enums.DatabaseType.SNOWFLAKE
    )
    # Neither the metadata nor a foreign key to the relation is applied
    assert changed == [] and orders.context is None
    assert customers.columns[0].foreign_key_table_name is None
    orders, customers = tables()
    assert apply(other_database, None, orders, customers, database_name="tuva") == [orders, customers]
    assert orders.context == "Built in ANALYTICS."
    assert (customers.columns[0].foreign_key_table_name, customers.columns[0].foreign_key_column_name) == (
        "sales.orders",
        "id",
    )

    async def replace():
        engine, session_maker = await sqlite_session()
        orders, customers = tables()
        with stored_tables(orders, customers):
            async with session_maker() as db:
                changed = await crud_dbt.replace_dbt_project(
                    db=db,
                    client_id=1,
                    db_id=7,
                    project=other_database,
                    schemas=SCHEMAS,
                    database_name="tuva",
                    database_type=enums.DatabaseType.SNOWFLAKE,
                )
        await engine.dispose()
        return changed, orders.context

    assert asyncio.run(replace()) == ([], None)


# Failures, locking and long ID lists


def test_a_failed_update_or_save_rolls_the_session_back():
    db = mock.MagicMock()
    db.commit, db.rollback = mock.AsyncMock(), mock.AsyncMock()
    failing = mock.AsyncMock(side_effect=RuntimeError("The tables could not be read"))
    with mock.patch.object(crud_dbt.crud_table, "get_tables_using_db_id", failing):
        with pytest.raises(RuntimeError, match="could not be read"):
            asyncio.run(
                crud_dbt.apply_dbt_project_to_tables(
                    db=db, db_id=7, project=project(relation(ORDERS)), schemas=SCHEMAS
                )
            )
    db.rollback.assert_awaited_once()
    db.commit.assert_not_awaited()

    async def save_for_the_wrong_client():
        engine, session_maker = await sqlite_session()
        async with session_maker() as db:
            with pytest.raises(errors.NotFoundError):
                await crud_dbt.save_dbt_project(db=db, client_id=2, db_id=7, project=project(relation(ORDERS)))
            in_transaction = db.in_transaction()
        await engine.dispose()
        return in_transaction

    assert asyncio.run(save_for_the_wrong_client()) is False


def postgres_session(owner_ids: list[int]):
    """A stand-in for a Postgres session that records the statements it is given."""
    db = mock.MagicMock()
    db.get_bind.return_value.dialect.name = "postgresql"
    result = mock.MagicMock()
    result.scalars.return_value.all.return_value = owner_ids
    db.execute = mock.AsyncMock(return_value=result)
    db.commit, db.rollback, db.flush = mock.AsyncMock(), mock.AsyncMock(), mock.AsyncMock()
    return db


def executed(db) -> list[str]:
    return [str(call.args[0]) for call in db.execute.await_args_list]


def test_the_lock_is_taken_before_anything_is_read_or_deleted_on_postgres():
    db = postgres_session(owner_ids=[2])
    with pytest.raises(errors.NotFoundError):
        asyncio.run(crud_dbt.save_dbt_project(db=db, client_id=1, db_id=7, project=project(relation(ORDERS))))
    statements = executed(db)
    assert len(statements) == 2
    assert "pg_advisory_xact_lock" in statements[0] and "pg_advisory_xact_lock" not in statements[1]
    assert statements[1].lstrip().upper().startswith("SELECT")
    db.rollback.assert_awaited_once()

    db = postgres_session(owner_ids=[])
    asyncio.run(crud_dbt.delete_dbt_project(db=db, db_id=7))
    statements = executed(db)
    assert "pg_advisory_xact_lock" in statements[0]
    assert [statement.split()[0] for statement in statements[1:]] == ["DELETE", "DELETE"]
    db.commit.assert_awaited_once()


def test_delete_removes_the_project_and_leaves_the_tables_alone():
    orders = stored_table("sales.orders", [("id", None, None)])
    uploaded = project(relation(ORDERS, description="One row per order.", columns=[DbtColumn(name="id")]))

    async def run():
        engine, session_maker = await sqlite_session()
        with stored_tables(orders):
            async with session_maker() as db:
                await crud_dbt.replace_dbt_project(db=db, client_id=1, db_id=7, project=uploaded, schemas=SCHEMAS)
            async with session_maker() as db:
                await crud_dbt.delete_dbt_project(db=db, db_id=7)
            async with session_maker() as db:
                sourced = await crud_dbt.is_dbt_sourced(db=db, db_id=7)
                rows = (await db.execute(sa.select(sa.func.count()).select_from(models.DbtRelationInfo))).scalar_one()
        await engine.dispose()
        return sourced, rows

    assert asyncio.run(run()) == (False, 0)
    assert orders.context == "One row per order."


def test_relations_are_read_in_batches_of_unique_ids():
    unique_ids = [f"model.shop.m{number}" for number in range(5)]

    async def run():
        engine, session_maker = await sqlite_session()
        statements: list[str] = []

        @sa.event.listens_for(engine.sync_engine, "before_cursor_execute")
        def record(conn, cursor, statement, parameters, context, executemany):
            if statement.lstrip().upper().startswith("SELECT") and "dbt_relation" in statement:
                statements.append(statement)

        async with session_maker() as db:
            await crud_dbt.save_dbt_project(
                db=db, client_id=1, db_id=7, project=project(*[relation(unique_id) for unique_id in unique_ids])
            )
        statements.clear()
        async with session_maker() as db:
            with mock.patch.object(crud_dbt, "IN_CLAUSE_BATCH_SIZE", 2):
                # An ID asked for twice is read once
                found = await crud_dbt.get_dbt_relations(
                    db=db, db_id=7, unique_ids=unique_ids + unique_ids[:1] + ["model.shop.missing"]
                )
        await engine.dispose()
        return found, len(statements)

    found, selects = asyncio.run(run())
    assert sorted(relation.unique_id for relation in found) == unique_ids
    assert selects == 3
