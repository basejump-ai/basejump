# mypy: disable-error-code="arg-type,attr-defined"
# (the tests pass simple stand-ins for Redis, sessions, the vector store and the retriever)
"""The index update flag: a failed write to a database's vector index flags it, and a later successful write clears it.

DB_INDEX_UPDATE_STATUS_KEY in the vector_uuid hash is set by a failed index update or reindex and removed by a
successful one, and the table retriever refuses to query a flagged index. These tests need no database, Redis, LLM
or client database: Redis is an in-memory stub, and the vector store, embedding model and sessions are mocks, while
DBTableIndexer, index_db, reindex_db and the retriever's decision run for real. Run them with --noconftest.
"""

import asyncio
import uuid
from types import SimpleNamespace
from typing import Optional
from unittest import mock

import pytest
import redis
from llama_index.vector_stores.redis.base import NO_DOCS

from basejump.core.database.client import index
from basejump.core.models import constants, enums, errors
from basejump.core.models import schemas as sch
from basejump.core.service.agents.tools.sql.retriever import TableRetrieverTool

VECTOR_UUID = uuid.uuid4()
INDEX_NAME = "index"
FLAG = enums.RedisHashKeys.DB_INDEX_UPDATE_STATUS_KEY.value
ERROR = enums.RedisValues.ERROR_UPDATING_DB_INDEX.value


class FakeRedis:
    # Only the hash commands the flag uses. Values come back as bytes, as with the app's decode_responses=False client.
    def __init__(self):
        self.hashes: dict[str, dict[str, bytes]] = {}

    async def hset(self, name, key, value):
        self.hashes.setdefault(name, {})[key] = value.encode("utf-8") if isinstance(value, str) else value
        return 1

    async def hget(self, name, key):
        return self.hashes.get(name, {}).get(key)

    async def hdel(self, name, *keys):
        fields = self.hashes.get(name, {})
        return sum(1 for key in keys if fields.pop(key, None) is not None)

    def flag(self) -> Optional[bytes]:
        return self.hashes.get(str(VECTOR_UUID), {}).get(FLAG)


class FakeVectorStore:
    """Stands in for RedisVectorStore. Records the flag seen while nodes are being written, and fails on request."""

    fail_delete = False
    fail_add = False
    redis: Optional[FakeRedis] = None
    flag_during_add: list = []

    def __init__(self, *args, **kwargs):
        pass

    async def adelete_nodes(self, node_ids):
        if FakeVectorStore.fail_delete:
            raise RuntimeError("delete failed")

    async def async_add(self, nodes):
        assert FakeVectorStore.redis is not None
        FakeVectorStore.flag_during_add.append(FakeVectorStore.redis.flag())
        if FakeVectorStore.fail_add:
            raise RuntimeError("add failed")
        return [node.node_id for node in nodes]


@pytest.fixture
def fake_redis():
    fake = FakeRedis()
    FakeVectorStore.fail_delete = False
    FakeVectorStore.fail_add = False
    FakeVectorStore.redis = fake
    FakeVectorStore.flag_during_add = []
    embed_model = mock.Mock()
    embed_model.aget_text_embedding = mock.AsyncMock(return_value=[0.0] * 4)
    ai_catalog = mock.Mock()
    ai_catalog.return_value.get_embedding_model.return_value = embed_model
    with (
        mock.patch.object(index, "RedisVectorStore", FakeVectorStore),
        mock.patch.object(index, "AICatalog", ai_catalog),
        # No waiting between embedding attempts
        mock.patch.object(index, "EMBEDDING_RETRY_SECONDS", 0),
    ):
        yield fake


def embedding_mock() -> mock.AsyncMock:
    return index.AICatalog.return_value.get_embedding_model.return_value.aget_text_embedding


def client_table(name: str) -> sch.SQLTable:
    schema, table_name = name.split(".")
    return sch.SQLTable(
        table_name=table_name,
        table_schema=schema,
        full_table_name=name,
        table_info=f"table_name: {name}",
        tbl_uuid=uuid.uuid4(),
        columns=[sch.SQLTableColumn(column_name="id", column_type="INTEGER")],
    )


def stored_table(name: str) -> sch.GetSQLTable:
    return sch.GetSQLTable(
        table_name=name,
        tbl_uuid=uuid.uuid4(),
        columns=[sch.GetSQLTableColumn(column_name="id", column_type="INTEGER", col_uuid=uuid.uuid4())],
    )


def make_indexer() -> index.DBTableIndexer:
    return index.DBTableIndexer(
        client_id=1,
        client_uuid=uuid.uuid4(),
        db_uuid=uuid.uuid4(),
        embedding_model_info=mock.Mock(),
        index_name=INDEX_NAME,
        vector_uuid=VECTOR_UUID,
    )


def update_index(fake_redis: FakeRedis) -> None:
    asyncio.run(
        make_indexer().update_index_from_tables(tables=[client_table("public.orders")], redis_client_async=fake_redis)
    )


class FakeSession:
    def __init__(self, *args, **kwargs):
        self.db = mock.MagicMock()
        self.db.commit = mock.AsyncMock()
        self.db.rollback = mock.AsyncMock()

    async def open(self):
        return self.db

    async def close(self):
        pass


def reindex(fake_redis: FakeRedis, stored_tables: list[sch.GetSQLTable]) -> sch.IndexedTables:
    with (
        mock.patch.object(index, "LocalSession", FakeSession),
        mock.patch.object(index.crud_table, "get_tables_using_db_id", mock.AsyncMock(return_value=stored_tables)),
        mock.patch.object(index.sch.GetSQLTable, "from_orm", side_effect=lambda table: table),
    ):
        return asyncio.run(
            index.reindex_db(
                client_user=mock.Mock(client_id=1, client_uuid=uuid.uuid4()),
                conn_params=mock.Mock(),
                vector_uuid=VECTOR_UUID,
                db_id=1,
                db_uuid=uuid.uuid4(),
                conn_id=1,
                index_name=INDEX_NAME,
                redis_client_async=fake_redis,
                small_model_info=mock.Mock(),
                embedding_model_info=mock.Mock(),
                sql_engine=mock.Mock(),
            )
        )


def index_db(fake_redis: FakeRedis) -> sch.IndexedTables:
    tables = [client_table("public.orders")]
    table_manager = mock.Mock()
    table_manager.ingest_table_names.return_value = tables
    with (
        mock.patch.object(index, "LocalSession", FakeSession),
        mock.patch.object(index, "TableManager", mock.Mock(return_value=table_manager)),
        mock.patch.object(index.crud_table, "upload_table_names", mock.AsyncMock(return_value=tables)),
        mock.patch.object(index.crud_dbt, "get_dbt_project", mock.AsyncMock(return_value=None)),
    ):
        return asyncio.run(
            index.index_db(
                index_db_tables=make_indexer(),
                conn_params=mock.Mock(),
                client_user=mock.Mock(client_id=1),
                db_id=1,
                db_uuid=uuid.uuid4(),
                conn_id=1,
                small_model_info=mock.Mock(),
                redis_client_async=fake_redis,
                sql_engine=mock.Mock(),
                tables=tables,
            )
        )


# Writers


def test_successful_update_leaves_the_flag_absent(fake_redis):
    update_index(fake_redis)
    assert fake_redis.flag() is None


def test_failed_upsert_sets_the_flag(fake_redis):
    FakeVectorStore.fail_add = True
    with pytest.raises(Exception, match="Error when updating Redis index"):
        update_index(fake_redis)
    assert fake_redis.flag() == ERROR.encode("utf-8")


def test_failed_delete_sets_the_flag_and_upserts_nothing(fake_redis):
    FakeVectorStore.fail_delete = True
    with pytest.raises(Exception, match="Error when updating Redis index") as raised:
        update_index(fake_redis)
    assert fake_redis.flag() == ERROR.encode("utf-8")
    assert FakeVectorStore.flag_during_add == []
    assert str(raised.value.__cause__) == "delete failed"


def test_failed_upsert_chains_its_cause(fake_redis):
    FakeVectorStore.fail_add = True
    with pytest.raises(Exception, match="Error when updating Redis index") as raised:
        update_index(fake_redis)
    assert str(raised.value.__cause__) == "add failed"


def test_failed_upsert_raises_its_own_error_when_flagging_fails(fake_redis):
    FakeVectorStore.fail_add = True
    fake_redis.hset = mock.AsyncMock(side_effect=ConnectionError("redis unavailable"))
    with pytest.raises(Exception, match="Error when updating Redis index"):
        update_index(fake_redis)
    fake_redis.hset.assert_awaited_once()


def test_cancelled_upsert_sets_the_flag(fake_redis):
    with mock.patch.object(FakeVectorStore, "async_add", mock.AsyncMock(side_effect=asyncio.CancelledError())):
        with pytest.raises(asyncio.CancelledError):
            update_index(fake_redis)
    assert fake_redis.flag() == ERROR.encode("utf-8")


def test_update_failing_before_it_writes_leaves_the_flag_absent(fake_redis):
    # An update on its own cannot tell whether its tables are committed to Postgres. A caller that indexes before it
    # commits rolls back on this error, and then the untouched index still matches the stored tables.
    embedding_mock().side_effect = RuntimeError("embedding service down")
    with pytest.raises(RuntimeError, match="embedding service down"):
        update_index(fake_redis)
    assert fake_redis.flag() is None


def test_update_of_no_tables_failing_leaves_the_flag_absent(fake_redis):
    index.AICatalog.return_value.get_embedding_model.side_effect = RuntimeError("embedding model misconfigured")
    with pytest.raises(RuntimeError, match="embedding model misconfigured"):
        asyncio.run(make_indexer().update_index_from_tables(tables=[], redis_client_async=fake_redis))
    assert fake_redis.flag() is None


def test_failed_node_creation_in_index_db_sets_the_flag(fake_redis):
    # index_db has committed the tables to Postgres by the time it indexes them, so an update that fails before it
    # writes anything still leaves the index behind the stored tables
    with mock.patch.object(
        index.DBTableIndexer, "to_nodes_from_tables", mock.AsyncMock(side_effect=RuntimeError("node creation failed"))
    ):
        with pytest.raises(RuntimeError, match="node creation failed"):
            index_db(fake_redis)
    assert fake_redis.flag() == ERROR.encode("utf-8")


def test_failed_embedding_in_index_db_sets_the_flag(fake_redis):
    embedding_mock().side_effect = RuntimeError("embedding service down")
    with pytest.raises(RuntimeError, match="embedding service down"):
        index_db(fake_redis)
    assert fake_redis.flag() == ERROR.encode("utf-8")
    assert FakeVectorStore.flag_during_add == []
    assert embedding_mock().await_count == index.EMBEDDING_ATTEMPTS


def test_failed_embedding_in_index_db_raises_its_own_error_when_flagging_fails(fake_redis):
    embedding_mock().side_effect = RuntimeError("embedding service down")
    fake_redis.hset = mock.AsyncMock(side_effect=ConnectionError("redis unavailable"))
    with pytest.raises(RuntimeError, match="embedding service down"):
        index_db(fake_redis)
    fake_redis.hset.assert_awaited_once()


def test_cancelled_embedding_in_index_db_sets_the_flag(fake_redis):
    embedding_mock().side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        index_db(fake_redis)
    assert fake_redis.flag() == ERROR.encode("utf-8")
    # A cancellation is not retried
    embedding_mock().assert_awaited_once()


def test_cancelled_reindex_sets_the_flag(fake_redis):
    embedding_mock().side_effect = asyncio.CancelledError()
    with pytest.raises(asyncio.CancelledError):
        reindex(fake_redis, stored_tables=[stored_table("public.orders")])
    assert fake_redis.flag() == ERROR.encode("utf-8")


def test_flag_is_still_written_when_the_caller_is_cancelled_while_flagging(fake_redis):
    async def scenario() -> None:
        writing = asyncio.Event()
        release = asyncio.Event()
        write_flag = fake_redis.hset

        async def slow_hset(*args):
            writing.set()
            await release.wait()
            return await write_flag(*args)

        fake_redis.hset = slow_hset
        caller = asyncio.ensure_future(
            index.flag_index_update_failed(redis_client_async=fake_redis, vector_uuid=VECTOR_UUID)
        )
        await writing.wait()
        caller.cancel()
        with pytest.raises(asyncio.CancelledError):
            await caller
        assert fake_redis.flag() is None
        release.set()
        await asyncio.gather(*index._BACKGROUND_FLAGS)

    asyncio.run(scenario())
    assert fake_redis.flag() == ERROR.encode("utf-8")
    assert not index._BACKGROUND_FLAGS


def test_embedding_is_tried_again_after_an_error(fake_redis):
    embedding_mock().side_effect = [RuntimeError("rate limited"), [0.0] * 4]
    update_index(fake_redis)
    assert embedding_mock().await_count == 2
    assert FakeVectorStore.flag_during_add == [None]
    assert fake_redis.flag() is None


def test_embedding_gives_up_after_waiting_longer_each_time(fake_redis):
    embedding_mock().side_effect = RuntimeError("rate limited")
    sleep = mock.AsyncMock()
    with (
        mock.patch.object(index, "EMBEDDING_RETRY_SECONDS", 1.0),
        mock.patch.object(index.asyncio, "sleep", sleep),
        pytest.raises(RuntimeError, match="rate limited"),
    ):
        update_index(fake_redis)
    assert embedding_mock().await_count == index.EMBEDDING_ATTEMPTS == 3
    assert [call.args[0] for call in sleep.await_args_list] == [1.0, 2.0]


def test_later_successful_update_clears_the_flag(fake_redis):
    FakeVectorStore.fail_add = True
    with pytest.raises(Exception):
        update_index(fake_redis)
    FakeVectorStore.fail_add = False
    update_index(fake_redis)
    assert fake_redis.flag() is None


def test_flag_stays_set_while_the_index_is_rewritten(fake_redis):
    FakeVectorStore.fail_add = True
    with pytest.raises(Exception):
        update_index(fake_redis)
    FakeVectorStore.fail_add = False
    update_index(fake_redis)
    # The failed write saw no flag; the repairing write still saw it set and only cleared it afterwards
    assert FakeVectorStore.flag_during_add == [None, ERROR.encode("utf-8")]
    assert fake_redis.flag() is None


def test_successful_index_db_clears_the_flag(fake_redis):
    asyncio.run(index.mark_index_update_failed(redis_client_async=fake_redis, vector_uuid=VECTOR_UUID))
    index_db(fake_redis)
    assert fake_redis.flag() is None


def test_successful_reindex_clears_the_flag(fake_redis):
    asyncio.run(index.mark_index_update_failed(redis_client_async=fake_redis, vector_uuid=VECTOR_UUID))
    reindex(fake_redis, stored_tables=[stored_table("public.orders")])
    assert FakeVectorStore.flag_during_add == [ERROR.encode("utf-8")]
    assert fake_redis.flag() is None


def test_failed_reindex_sets_the_flag(fake_redis):
    FakeVectorStore.fail_add = True
    with pytest.raises(Exception):
        reindex(fake_redis, stored_tables=[stored_table("public.orders")])
    assert fake_redis.flag() == ERROR.encode("utf-8")


def test_reindex_failing_before_it_writes_sets_the_flag(fake_redis):
    # The index may already be missing, e.g. a reindex started for a ResponseError, so a reindex that never got as
    # far as writing still leaves it flagged
    with (
        mock.patch.object(index, "LocalSession", FakeSession),
        mock.patch.object(
            index.crud_table, "get_tables_using_db_id", mock.AsyncMock(side_effect=RuntimeError("db down"))
        ),
        pytest.raises(RuntimeError, match="db down"),
    ):
        asyncio.run(
            index.reindex_db(
                client_user=mock.Mock(client_id=1, client_uuid=uuid.uuid4()),
                conn_params=mock.Mock(),
                vector_uuid=VECTOR_UUID,
                db_id=1,
                db_uuid=uuid.uuid4(),
                conn_id=1,
                index_name=INDEX_NAME,
                redis_client_async=fake_redis,
                small_model_info=mock.Mock(),
                embedding_model_info=mock.Mock(),
                sql_engine=mock.Mock(),
            )
        )
    assert fake_redis.flag() == ERROR.encode("utf-8")


def test_failed_reindex_raises_its_own_error_when_flagging_fails(fake_redis):
    FakeVectorStore.fail_add = True
    fake_redis.hset = mock.AsyncMock(side_effect=ConnectionError("redis unavailable"))
    with mock.patch.object(index.DBTableIndexer, "_update_index", mock.AsyncMock(side_effect=RuntimeError("add"))):
        with pytest.raises(RuntimeError, match="add"):
            reindex(fake_redis, stored_tables=[stored_table("public.orders")])
    fake_redis.hset.assert_awaited_once()


# Reader


def make_retriever(fake_redis: FakeRedis) -> TableRetrieverTool:
    retriever = object.__new__(TableRetrieverTool)
    retriever.service_context = SimpleNamespace(redis_client_async=fake_redis)
    retriever.vector_uuid = VECTOR_UUID
    return retriever


def make_sql_retriever(result=None, error: Optional[Exception] = None) -> mock.Mock:
    sql_retriever = mock.Mock()
    sql_retriever._aget_table_context = mock.AsyncMock(
        return_value=result if result is not None else ["orders"], side_effect=error
    )
    return sql_retriever


def get_tables(fake_redis: FakeRedis, sql_retriever: mock.Mock) -> list:
    return asyncio.run(make_retriever(fake_redis).get_sql_tables_helper(inquiry="q", sql_retriever=sql_retriever))


@pytest.mark.parametrize("stored", [None, b""])
def test_retriever_queries_when_the_flag_is_absent(fake_redis, stored):
    if stored is not None:
        fake_redis.hashes[str(VECTOR_UUID)] = {FLAG: stored}
    sql_retriever = make_sql_retriever()
    assert get_tables(fake_redis, sql_retriever) == ["orders"]
    sql_retriever._aget_table_context.assert_awaited_once()


@pytest.mark.parametrize("stored", [ERROR.encode("utf-8"), ERROR])
def test_retriever_refuses_a_flagged_index_without_querying_it(fake_redis, stored):
    fake_redis.hashes[str(VECTOR_UUID)] = {FLAG: stored}
    sql_retriever = make_sql_retriever()
    with pytest.raises(errors.SQLIndexError, match=constants.REINDEXING_DB_ERROR_MSG):
        get_tables(fake_redis, sql_retriever)
    sql_retriever._aget_table_context.assert_not_awaited()


def test_retriever_ignores_values_other_than_the_error(fake_redis):
    fake_redis.hashes[str(VECTOR_UUID)] = {FLAG: b"something else"}
    assert get_tables(fake_redis, make_sql_retriever()) == ["orders"]


@pytest.mark.parametrize(
    "error", [redis.exceptions.ResponseError("no such index"), ValueError(f"{NO_DOCS} for this query")]
)
def test_retriever_asks_for_a_reindex_when_the_index_is_missing_or_empty(fake_redis, error):
    with pytest.raises(errors.SQLIndexError, match=constants.REINDEXING_DB_ERROR_MSG):
        get_tables(fake_redis, make_sql_retriever(error=error))


def test_retriever_passes_other_errors_through(fake_redis):
    with pytest.raises(RuntimeError, match="embedding service down"):
        get_tables(fake_redis, make_sql_retriever(error=RuntimeError("embedding service down")))


def test_retriever_reports_no_relevant_tables(fake_redis):
    with pytest.raises(errors.NoRelevantTables):
        get_tables(fake_redis, make_sql_retriever(result=[]))


def test_failed_update_then_successful_reindex(fake_redis):
    sql_retriever = make_sql_retriever()
    FakeVectorStore.fail_add = True
    with pytest.raises(Exception):
        update_index(fake_redis)
    with pytest.raises(errors.SQLIndexError):
        get_tables(fake_redis, sql_retriever)
    FakeVectorStore.fail_add = False
    reindex(fake_redis, stored_tables=[stored_table("public.orders")])
    assert get_tables(fake_redis, sql_retriever) == ["orders"]
    sql_retriever._aget_table_context.assert_awaited_once()
