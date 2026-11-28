# mypy: disable-error-code="arg-type,attr-defined"
# (the tests pass simple stand-ins for sessions, table managers and the vector indexer)
"""reindex_db returns the tables it indexed, whether they were already stored or had to be ingested first.

These tests need no database, Redis, LLM or client database: sessions, the table manager and the vector indexer
are replaced with mocks, while index_db, upload_table_names and process_db_tables run for real. Run them with
--noconftest.
"""

import asyncio
import itertools
import uuid
from typing import Optional
from unittest import mock

import pytest

from basejump.core.database.client import index
from basejump.core.models import errors
from basejump.core.models import schemas as sch

INDEX_NAME = "index"
VECTOR_UUID = uuid.uuid4()


class FakeSession:
    def __init__(self, *args, **kwargs):
        self.closed = False
        self.db = mock.MagicMock()
        self.db.commit = mock.AsyncMock()
        self.db.rollback = mock.AsyncMock()

    async def open(self):
        return self.db

    async def close(self):
        self.closed = True


def stored_table(name: str) -> sch.GetSQLTable:
    return sch.GetSQLTable(
        table_name=name,
        tbl_uuid=uuid.uuid4(),
        columns=[sch.GetSQLTableColumn(column_name="id", column_type="INTEGER", col_uuid=uuid.uuid4())],
    )


def client_table(name: str) -> sch.SQLTable:
    schema, table_name = name.split(".")
    return sch.SQLTable(
        table_name=table_name,
        table_schema=schema,
        full_table_name=name,
        table_info=f"table_name: {name}",
        columns=[sch.SQLTableColumn(column_name="id", column_type="INTEGER")],
    )


def make_indexer() -> mock.Mock:
    indexer = mock.Mock(index_name=INDEX_NAME, vector_uuid=VECTOR_UUID)
    indexer.create_index = mock.AsyncMock()
    return indexer


def make_table_manager(tables: list[sch.SQLTable]) -> mock.Mock:
    table_manager = mock.Mock()
    table_manager.get_db_tables = mock.AsyncMock(return_value=tables)
    table_manager.ingest_table_names.return_value = tables
    return table_manager


def run_reindex_db(
    stored_tables: list[sch.GetSQLTable],
    client_tables: list[sch.SQLTable],
    indexer: mock.Mock,
    dbt_project=None,
    table_manager_calls: Optional[list] = None,
) -> tuple[sch.IndexedTables, list[FakeSession]]:
    sessions: list[FakeSession] = []

    def make_session(*args, **kwargs):
        sessions.append(FakeSession())
        return sessions[-1]

    # The class is replaced so no client database is contacted, but formatting stays the real one
    table_manager_cls = mock.Mock(return_value=make_table_manager(client_tables))
    if table_manager_calls is not None:
        table_manager_calls.append(table_manager_cls)
    table_manager_cls.format_table_info = index.TableManager.format_table_info
    next_tbl_id = itertools.count(1)
    with (
        mock.patch.object(index, "LocalSession", side_effect=make_session),
        mock.patch.object(index.crud_table, "get_tables_using_db_id", mock.AsyncMock(return_value=stored_tables)),
        mock.patch.object(index.sch.GetSQLTable, "from_orm", side_effect=lambda table: table),
        mock.patch.object(index, "DBTableIndexer", return_value=indexer),
        mock.patch.object(index, "TableManager", table_manager_cls),
        mock.patch.object(index.crud_dbt, "get_dbt_project", mock.AsyncMock(return_value=dbt_project)),
        mock.patch.object(
            index.crud_table.crud_utils, "get_next_val", mock.AsyncMock(side_effect=lambda **kwargs: next(next_tbl_id))
        ),
    ):
        try:
            indexed_tables = asyncio.run(
                index.reindex_db(
                    client_user=mock.Mock(client_id=1, client_uuid=uuid.uuid4()),
                    conn_params=mock.Mock(),
                    vector_uuid=VECTOR_UUID,
                    db_id=1,
                    db_uuid=uuid.uuid4(),
                    conn_id=1,
                    index_name=INDEX_NAME,
                    redis_client_async=mock.Mock(),
                    small_model_info=mock.Mock(),
                    embedding_model_info=mock.Mock(),
                    sql_engine=mock.Mock(),
                )
            )
        except BaseException as e:
            e.sessions = sessions
            raise
    return indexed_tables, sessions


def assert_indexed_tables_shape(indexed_tables: sch.IndexedTables, table_names: list[str]) -> None:
    assert isinstance(indexed_tables, sch.IndexedTables)
    assert indexed_tables.index_name == INDEX_NAME
    assert indexed_tables.vector_uuid == VECTOR_UUID
    assert [table.full_table_name for table in indexed_tables.tables] == table_names
    for table in indexed_tables.tables:
        assert isinstance(table, sch.SQLTable)
        assert isinstance(table.tbl_uuid, uuid.UUID)
        assert table.table_info


def test_reindex_db_stored_tables_returns_them():
    stored_tables = [stored_table("public.orders"), stored_table("public.customers")]
    indexer = make_indexer()
    indexed_tables, sessions = run_reindex_db(stored_tables=stored_tables, client_tables=[], indexer=indexer)
    assert_indexed_tables_shape(indexed_tables, ["public.orders", "public.customers"])
    assert [table.tbl_uuid for table in indexed_tables.tables] == [table.tbl_uuid for table in stored_tables]
    indexer.create_index.assert_awaited_once()
    assert indexer.create_index.call_args.kwargs["tables"] == indexed_tables.tables
    assert len(sessions) == 1
    assert sessions[0].closed


def test_reindex_db_no_stored_tables_returns_the_tables_index_db_indexed():
    client_tables = [client_table("public.orders"), client_table("public.customers")]
    indexer = make_indexer()
    indexed_tables, sessions = run_reindex_db(stored_tables=[], client_tables=client_tables, indexer=indexer)
    assert_indexed_tables_shape(indexed_tables, ["public.orders", "public.customers"])
    indexer.create_index.assert_awaited_once()
    assert indexer.create_index.call_args.kwargs["tables"] == indexed_tables.tables
    # One session for reading the stored tables and one opened by index_db to store the ingested ones
    assert len(sessions) == 2
    assert all(session.closed for session in sessions)


def test_reindex_db_database_with_no_tables_raises_no_tables_found():
    indexer = make_indexer()
    with pytest.raises(errors.NoTablesFound) as exc_info:
        run_reindex_db(stored_tables=[], client_tables=[], indexer=indexer)
    indexer.create_index.assert_not_awaited()
    sessions = exc_info.value.sessions
    assert len(sessions) == 2
    assert all(session.closed for session in sessions)


def test_reindex_db_from_scratch_describes_the_tables_with_the_stored_dbt_metadata():
    client_tables = [client_table("public.orders")]
    dbt_project = mock.Mock()
    table_manager_calls: list = []
    run_reindex_db(
        stored_tables=[],
        client_tables=client_tables,
        indexer=make_indexer(),
        dbt_project=dbt_project,
        table_manager_calls=table_manager_calls,
    )
    assert table_manager_calls[0].call_args.kwargs["dbt_project"] is dbt_project
