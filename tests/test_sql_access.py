"""Tests for the option that turns the read-only protection of the agent's SQL off (enums.SQLAccess).

READ_ONLY is the default at every enforcement point and keeps everything as it was; UNRESTRICTED lets one statement
of any kind through and commits it. These need no database, Redis or LLM, except the Postgres test at the end, which
runs only when the BASEJUMP_LOCAL_DB_* variables point at a reachable Postgres. Run them with --noconftest.
"""

import asyncio
import os
import sqlite3
import uuid
from types import SimpleNamespace
from typing import Any, Optional
from unittest import mock

import pytest
import sqlalchemy as sa
from sqlalchemy.pool import NullPool

from basejump.core.database.client import query as query_module
from basejump.core.database.client import read_only
from basejump.core.database.client.query import ClientQueryRecorder, ClientQueryRunner
from basejump.core.database.client.statement import RunningStatement
from basejump.core.models import enums, errors
from basejump.core.models import schemas as sch
from basejump.core.service.agents.tools.sql import base as sql_base_module
from basejump.core.service.agents.tools.sql import runner as runner_module
from basejump.core.service.agents.tools.sql.runner import STUCK_IN_LOOP_MAX_CT, SQLRunnerTool
from basejump.core.service.agents.types import data_chat
from basejump.core.service.agents.types import utils as agent_utils

DIALECTS = sorted(set(enums.DB_TYPE_TO_SQLGLOT_DIALECT_LKUP.values()))
UNRESTRICTED = enums.SQLAccess.UNRESTRICTED


def build(cls: Any, *args: Any, **kwargs: Any) -> Any:
    """Build cls with stand-ins for the arguments a test does not use"""
    return cls(*args, **kwargs)


# Statements that change data or the schema, written so that every supported dialect parses them
WRITES = {
    "insert": "INSERT INTO sales.customers (id, name) VALUES (1, 'x')",
    "insert_select": "INSERT INTO sales.customers (id) SELECT id FROM sales.staging",
    "update": "UPDATE sales.customers SET name = 'x' WHERE id = 1",
    "delete": "DELETE FROM sales.customers WHERE id = 1",
    "create": "CREATE TABLE sales.t (id INT)",
    "create_as_select": "CREATE TABLE sales.t AS SELECT id FROM sales.customers",
    "alter": "ALTER TABLE sales.t ADD COLUMN c INT",
    "drop": "DROP TABLE sales.customers",
    "grant": "GRANT SELECT ON sales.customers TO someone",
    "function_with_side_effects": "SELECT setval('sales.seq', 1)",
}

# Rejected whatever the access
NOT_ONE_STATEMENT = {
    "multiple_statements": "SELECT 1; DROP TABLE sales.customers",
    "two_writes": "INSERT INTO sales.t VALUES (1); DELETE FROM sales.t",
    "empty": "",
    "only_semicolon": ";",
    "only_comment": "-- nothing here",
    "unparsable": "SELEC id FRM sales.customers",
    "begin": "BEGIN TRANSACTION",
    "commit": "COMMIT",
    "rollback": "ROLLBACK",
}


# The checks of the SQL text


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("sql_query", WRITES.values(), ids=WRITES.keys())
def test_writes_are_rejected_by_default(dialect, sql_query):
    with pytest.raises(errors.ReadOnlySQLError) as exc_info:
        read_only.ensure_allowed_sql(sql_query=sql_query, sqlglot_dialect=dialect)
    assert not isinstance(exc_info.value, errors.SingleStatementSQLError)
    assert str(exc_info.value).startswith("Only a single read-only query can be run")
    with pytest.raises(errors.ReadOnlySQLError):
        read_only.ensure_allowed_sql(
            sql_query=sql_query, sqlglot_dialect=dialect, sql_access=enums.SQLAccess.READ_ONLY
        )


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("sql_query", WRITES.values(), ids=WRITES.keys())
def test_writes_pass_when_unrestricted(dialect, sql_query):
    read_only.ensure_allowed_sql(sql_query=sql_query, sqlglot_dialect=dialect, sql_access=UNRESTRICTED)


@pytest.mark.parametrize("dialect", DIALECTS)
def test_read_only_queries_pass_in_both_modes(dialect):
    for sql_access in enums.SQLAccess:
        read_only.ensure_allowed_sql(
            sql_query="SELECT id FROM sales.customers", sqlglot_dialect=dialect, sql_access=sql_access
        )


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("sql_query", NOT_ONE_STATEMENT.values(), ids=NOT_ONE_STATEMENT.keys())
def test_only_one_statement_runs_when_unrestricted(dialect, sql_query):
    with pytest.raises(errors.SingleStatementSQLError) as exc_info:
        read_only.ensure_allowed_sql(sql_query=sql_query, sqlglot_dialect=dialect, sql_access=UNRESTRICTED)
    message = str(exc_info.value)
    assert message.startswith("Only a single SQL statement can be run at a time.")
    # Not the read-only wording, which would tell the LLM to rewrite it as a SELECT
    assert "read-only" not in message
    assert isinstance(exc_info.value, errors.ReadOnlySQLError)


@pytest.mark.parametrize("sql_query", ["SELECT 1 /*!50000 ; DROP TABLE t */", "DELETE FROM t WHERE id = 1 --1 OR 1=1"])
def test_mysql_comment_checks_apply_when_unrestricted(sql_query):
    with pytest.raises(errors.SingleStatementSQLError):
        read_only.ensure_allowed_sql(sql_query=sql_query, sqlglot_dialect="mysql", sql_access=UNRESTRICTED)


@pytest.mark.parametrize("sql_access", list(enums.SQLAccess))
def test_the_length_limit_applies_in_both_modes(monkeypatch, sql_access):
    monkeypatch.setattr(read_only, "MAX_SQL_QUERY_CHARS", 50)
    with pytest.raises(errors.SQLQueryTooLongError):
        read_only.ensure_allowed_sql(
            sql_query="DELETE FROM t".ljust(51), sqlglot_dialect="postgres", sql_access=sql_access
        )
    with pytest.raises(errors.SQLQueryTooLongError):
        read_only.ensure_allowed_sql(sql_query="SELECT 1".ljust(51), sqlglot_dialect="postgres", sql_access=sql_access)
    read_only.ensure_allowed_sql(sql_query="SELECT 1".ljust(50), sqlglot_dialect="postgres", sql_access=sql_access)


@pytest.mark.parametrize("value", [False, True, None, 0, "UNRESTRICTED", "READ_ONLY"])
def test_only_the_enum_member_is_accepted(value):
    """A bool, None or a string from a setting must not turn the protection off, or be mistaken for the default."""
    with pytest.raises(TypeError):
        read_only.ensure_allowed_sql(sql_query="SELECT 1", sqlglot_dialect="postgres", sql_access=value)
    with pytest.raises(TypeError):
        read_only.ensure_allowed_client_sql(
            sql_query="SELECT 1", database_type=enums.DatabaseType.POSTGRES, sql_access=value
        )
    with mock.patch.object(query_module.Connector, "get_database_to_connect"):
        with pytest.raises(TypeError):
            build(ClientQueryRunner, client_conn_params=SimpleNamespace(), sql_query="SELECT 1", sql_access=value)
    with pytest.raises(TypeError):
        build(SQLRunnerTool, *[None] * 8, sql_access=value)
    with pytest.raises(TypeError):
        build(data_chat.DataChatAgent, *[None] * 4, sql_access=value)


def test_an_unsupported_database_type_is_rejected_in_both_modes():
    for sql_access in enums.SQLAccess:
        with pytest.raises(errors.ReadOnlySQLError):
            read_only.ensure_allowed_client_sql(
                sql_query="SELECT 1", database_type=enums.DatabaseType.ORACLE, sql_access=sql_access
            )


# ClientQueryRunner and ClientQueryRecorder


@pytest.fixture
def sqlite_engine(tmp_path):
    """A file database, so that what one connection commits can be read from another"""
    path = tmp_path / "client.db"
    with sqlite3.connect(path) as conn:
        conn.execute("CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT)")
        conn.execute("INSERT INTO customers VALUES (1, 'a')")
    engine = sa.create_engine(f"sqlite:///{path}", poolclass=NullPool)
    yield engine
    engine.dispose()


def names(engine) -> list:
    with engine.connect() as conn:
        return [row.name for row in conn.execute(sa.text("SELECT name FROM customers ORDER BY id"))]


class _EngineMustNotBeUsed:
    def connect_db(self):
        raise AssertionError("The client database must not be connected to for rejected SQL")


def make_runner(cls, sql_query: str, engine=None, **sql_access):
    runner = cls.__new__(cls)
    runner.client_conn_params = SimpleNamespace(database_type=enums.DatabaseType.POSTGRES, schemas=[])
    runner.client_db = _EngineMustNotBeUsed()
    runner._sql_query = sql_query
    runner._client_engine = engine
    if sql_access:
        runner.sql_access = sql_access["sql_access"]
    return runner


class FakeResultStore:
    def __init__(self):
        self.stored: list = []
        self.discarded: list = []

    def get_file_info(self, result_uuid):
        return None

    def store(self, result, sql_query, **kwargs):
        rows = list(result)
        query_result = mock.Mock(spec=sch.QueryResult)
        query_result.rows = rows
        self.stored.append(query_result)
        return query_result

    def discard(self, query_result):
        self.discarded.append(query_result)


def make_recorder(sql_query: str, engine, **sql_access) -> Any:
    recorder = make_runner(ClientQueryRecorder, sql_query, engine, **sql_access)
    recorder.result_store = FakeResultStore()
    recorder.small_model_info = None
    recorder.initial_prompt = ""
    recorder.callback_manager = None
    return recorder


def test_the_runner_is_read_only_by_default():
    with mock.patch.object(query_module.Connector, "get_database_to_connect"):
        runner = build(ClientQueryRunner, client_conn_params=SimpleNamespace(), sql_query="SELECT 1")
    assert runner.sql_access is enums.SQLAccess.READ_ONLY


@pytest.mark.parametrize("cls", [ClientQueryRunner, ClientQueryRecorder])
def test_the_runner_rejects_a_write_by_default(cls, sqlite_engine):
    runner = make_runner(cls, "UPDATE customers SET name = 'changed'", sqlite_engine)
    with pytest.raises(errors.ReadOnlySQLError):
        runner.sql_query
    assert names(sqlite_engine) == ["a"]


def test_the_runner_runs_and_commits_a_write_when_unrestricted(sqlite_engine):
    runner = make_runner(
        ClientQueryRunner, "UPDATE customers SET name = 'changed'", sqlite_engine, sql_access=UNRESTRICTED
    )
    result = runner.run_client_query()
    assert result.num_rows == 0
    assert names(sqlite_engine) == ["changed"]


def test_the_runner_does_not_commit_a_query_by_default(sqlite_engine):
    """Read-only mode never commits: the SQL that reaches the database there is a read-only query"""
    runner = make_runner(ClientQueryRunner, "SELECT name FROM customers", sqlite_engine)
    with mock.patch.object(sa.Connection, "commit") as commit:
        assert runner.run_client_query().num_rows == 1
    commit.assert_not_called()


def test_the_recorder_reports_a_statement_without_rows_and_stores_nothing(sqlite_engine):
    recorder = make_recorder("INSERT INTO customers VALUES (2, 'b')", sqlite_engine, sql_access=UNRESTRICTED)
    result = asyncio.run(recorder.astore_query_result())
    assert result == sch.StatementResult(sql_query="INSERT INTO customers VALUES (2, 'b')", rows_affected=1)
    assert recorder.result_store.stored == []
    assert names(sqlite_engine) == ["a", "b"]


def test_the_recorder_stores_the_rows_a_write_returns_and_commits_it(sqlite_engine):
    recorder = make_recorder(
        "UPDATE customers SET name = 'changed' RETURNING id, name", sqlite_engine, sql_access=UNRESTRICTED
    )
    result = recorder.store_query_result()
    assert result is recorder.result_store.stored[0]
    assert [tuple(row) for row in result.rows] == [(1, "changed")]
    assert names(sqlite_engine) == ["changed"]


def test_a_write_told_to_stop_before_its_commit_is_not_committed(sqlite_engine):
    recorder = make_recorder(
        "UPDATE customers SET name = 'changed' RETURNING id", sqlite_engine, sql_access=UNRESTRICTED
    )
    statement = RunningStatement(timeout=60)
    real_commit = recorder._commit_if_unrestricted

    def stop_then_commit(client_db, statement):
        statement._stop.set()
        real_commit(client_db=client_db, statement=statement)

    recorder._commit_if_unrestricted = stop_then_commit
    with pytest.raises(sch.SQLTimeoutError):
        recorder._store_query_result(statement=statement)
    assert names(sqlite_engine) == ["a"]
    # The rows stored for it are discarded, since the write did not happen
    assert recorder.result_store.discarded == recorder.result_store.stored


def test_a_failed_write_is_rolled_back(sqlite_engine):
    recorder = make_recorder("INSERT INTO customers VALUES (1, 'duplicate')", sqlite_engine, sql_access=UNRESTRICTED)
    with pytest.raises(sa.exc.IntegrityError):
        recorder.store_query_result()
    assert names(sqlite_engine) == ["a"]


def test_the_runner_still_allows_only_one_statement_when_unrestricted(sqlite_engine):
    runner = make_runner(
        ClientQueryRunner,
        "UPDATE customers SET name = 'changed'; DELETE FROM customers",
        sqlite_engine,
        sql_access=UNRESTRICTED,
    )
    with pytest.raises(errors.SingleStatementSQLError):
        runner.run_client_query()
    assert names(sqlite_engine) == ["a"]


def test_the_runner_checks_the_rendered_jinja_when_unrestricted():
    schemas = [sch.DBSchema(schema_nm="sales{{region}}", jinja_values={"region": "x; DROP TABLE sales"})]
    runner = make_runner(ClientQueryRunner, "DELETE FROM sales{{region}}.customers", sql_access=UNRESTRICTED)
    runner.client_conn_params = SimpleNamespace(database_type=enums.DatabaseType.POSTGRES, schemas=schemas)
    with pytest.raises(errors.SingleStatementSQLError):
        runner.sql_query


# The SQL tool


class Passed:
    """A sql-ground result that passes"""

    ok = True
    corrected_sql = None


class Failed:
    ok = False

    def feedback(self, include_warnings=False):
        return "The SQL query has 1 problem."


def sql_tool(sql_access: Optional[enums.SQLAccess] = None, check_result=None) -> tuple[SQLRunnerTool, list]:
    """The SQL tool with sql-ground and the client database replaced, and the list of calls they get"""
    calls: list = []
    tool = SQLRunnerTool.__new__(SQLRunnerTool)
    if sql_access is not None:
        tool.sql_access = sql_access
    tool.sqlglot_dialect = "postgres"
    tool.schemas = []
    tool.prior_sql_query = None
    tool.stuck_in_loop_ct = 0
    tool.col_check_ct = 0
    tool.provided_sample_vals = False
    tool.select_sample_values = False
    tool.verbose = False
    tool.sql_checks = enums.SQLChecks.FULL
    tool.llm = SimpleNamespace()  # type: ignore[assignment]
    tool.chat_metadata = SimpleNamespace(semcache_response=None)  # type: ignore[assignment]
    tool.check_strict_mode = lambda: None  # type: ignore[method-assign]

    async def check(sql_query):
        calls.append(("check", sql_query))
        return check_result or Passed()

    async def verify_filter_values(sql_query, before_fetch=None):
        calls.append(("verify_filter_values", sql_query))
        return None

    async def run_ai_sql_query(sql_query):
        calls.append(("run", sql_query))
        return "ran"

    tool.guardrails = SimpleNamespace(check=check, verify_filter_values=verify_filter_values)  # type: ignore
    tool.run_ai_sql_query = run_ai_sql_query  # type: ignore[method-assign]
    return tool, calls


def run(tool: SQLRunnerTool, sql_query: str) -> str:
    return asyncio.run(tool.run_sql(sql_query))


@pytest.mark.parametrize("sql_query", WRITES.values(), ids=WRITES.keys())
def test_the_tool_rejects_a_write_by_default(sql_query):
    tool, calls = sql_tool()
    assert tool.sql_access is enums.SQLAccess.READ_ONLY
    assert run(tool, sql_query).startswith("Only a single read-only query can be run")
    assert calls == []


@pytest.mark.parametrize("sql_query", WRITES.values(), ids=WRITES.keys())
def test_the_tool_runs_a_write_when_unrestricted_without_the_checks_that_cannot_analyse_it(sql_query):
    tool, calls = sql_tool(UNRESTRICTED, check_result=Failed())
    assert run(tool, sql_query) == "ran"
    # sql-ground only analyses queries, so its checks are skipped instead of rejecting every write
    assert calls == [("run", sql_query)]


@pytest.mark.parametrize("sql_access", list(enums.SQLAccess))
def test_the_accuracy_checks_still_apply_to_queries(sql_access):
    tool, calls = sql_tool(sql_access, check_result=Failed())
    assert run(tool, "SELECT nme FROM sales.customers") == "The SQL query has 1 problem."
    assert calls == [("check", "SELECT nme FROM sales.customers")]
    tool, calls = sql_tool(sql_access)
    assert run(tool, "SELECT name FROM sales.customers") == "ran"
    assert [call[0] for call in calls] == ["check", "verify_filter_values", "run"]


def test_the_tool_still_runs_one_statement_at_a_time_when_unrestricted():
    tool, calls = sql_tool(UNRESTRICTED)
    message = run(tool, "DELETE FROM sales.t; DROP TABLE sales.t")
    assert message.startswith("Only a single SQL statement can be run at a time.")
    assert calls == []


def test_the_tool_still_applies_the_length_limit_when_unrestricted(monkeypatch):
    monkeypatch.setattr(read_only, "MAX_SQL_QUERY_CHARS", 50)
    tool, calls = sql_tool(UNRESTRICTED)
    message = run(tool, "DELETE FROM sales.t".ljust(51))
    assert message.startswith("The SQL query is 51 characters long. Queries longer than 50 characters")
    assert calls == []


def test_strict_mode_still_stops_a_member_when_unrestricted():
    tool, calls = sql_tool(UNRESTRICTED)
    del tool.check_strict_mode  # the real one
    tool.prompt_metadata = SimpleNamespace(user_role=enums.UserRoles.MEMBER.value)  # type: ignore[assignment]
    tool.chat_metadata = SimpleNamespace(  # type: ignore[assignment]
        semcache_response=None, verify_mode=enums.VerifyMode.STRICT
    )
    with pytest.raises(errors.StrictModeFlagged):
        run(tool, "DELETE FROM sales.customers")
    assert calls == []


def test_the_repeated_query_guard_still_applies_when_unrestricted():
    tool, _ = sql_tool(UNRESTRICTED)
    for _ in range(1 + STUCK_IN_LOOP_MAX_CT):
        assert run(tool, "DELETE FROM sales.t WHERE id = 1") == "ran"
    with pytest.raises(Exception, match="Reached max iterations."):
        run(tool, "DELETE FROM sales.t WHERE id = 1")


def test_a_timeout_still_stops_the_chat_when_unrestricted():
    tool, _ = sql_tool(UNRESTRICTED)
    tool.db = SimpleNamespace(rollback=mock.AsyncMock())  # type: ignore[assignment]

    async def time_out(sql_query):
        raise sch.SQLTimeoutError("SQL query took longer to execute than the max 30.0 minute time out limit.")

    tool.run_ai_sql_query = time_out  # type: ignore[method-assign]
    with pytest.raises(sch.SQLTimeoutError):
        run(tool, "DELETE FROM sales.t")


def real_tool(sql_access: Optional[enums.SQLAccess] = None) -> SQLRunnerTool:
    context = SimpleNamespace(
        service_context=None,
        client_conn_params=SimpleNamespace(database_type=enums.DatabaseType.POSTGRES, schemas=[]),
        conn_id=1,
        db_id=1,
        db_uuid=uuid.uuid4(),
        verbose=False,
    )
    kwargs: dict[str, Any] = {} if sql_access is None else {"sql_access": sql_access}
    with mock.patch.object(runner_module, "SQLGuardrails"):
        return SQLRunnerTool(
            db=None,  # type: ignore[arg-type]
            llm=None,  # type: ignore[arg-type]
            query_result=None,  # type: ignore[arg-type]
            sql_tool_context=context,  # type: ignore[arg-type]
            result_store=None,  # type: ignore[arg-type]
            db_conn_params=None,  # type: ignore[arg-type]
            prompt_metadata=None,  # type: ignore[arg-type]
            chat_metadata=None,  # type: ignore[arg-type]
            **kwargs,
        )


def test_the_tool_description_matches_the_access():
    read_only_tool = asyncio.run(real_tool().get_tools())[0]
    assert read_only_tool.metadata.description == runner_module.RUN_SQL_DESCRIPTION
    unrestricted_tool = asyncio.run(real_tool(UNRESTRICTED).get_tools())[0]
    assert "change data" in unrestricted_tool.metadata.description
    assert "committed" in unrestricted_tool.metadata.description


def test_the_model_cannot_set_the_access():
    tool = real_tool()
    function_tool = asyncio.run(tool.get_tools())[0]
    # The only argument the model can pass is the SQL
    assert set(function_tool.metadata.get_parameters_dict()["properties"]) == {"sql_query"}
    with mock.patch.object(read_only, "ensure_allowed_sql", wraps=read_only.ensure_allowed_sql) as ensure:
        with pytest.raises(TypeError):
            asyncio.run(function_tool.acall(sql_query="DELETE FROM t", sql_access="UNRESTRICTED"))
        message = asyncio.run(function_tool.acall(sql_query="DELETE FROM t"))
    assert str(message).startswith("Only a single read-only query can be run")
    assert ensure.call_args.kwargs["sql_access"] is enums.SQLAccess.READ_ONLY
    assert tool.sql_access is enums.SQLAccess.READ_ONLY


class FakeHandler:
    def __init__(self, **kwargs):
        pass

    async def create_message(self, **kwargs):
        pass

    async def send_api_message(self):
        pass


@pytest.mark.parametrize("sql_access", list(enums.SQLAccess))
def test_the_tool_runs_the_sql_with_its_own_access(sql_access):
    """The recorder gets the tool's access, and a statement that returned no rows is reported, not saved"""
    tool = real_tool(sql_access)
    tool.prompt_metadata = SimpleNamespace(  # type: ignore[assignment]
        initial_prompt="", client_id=1, callback_manager=None
    )
    tool.chat_metadata = SimpleNamespace(return_sql_in_thoughts=False)  # type: ignore[assignment]
    tool.service_context = SimpleNamespace(redis_client_async=None, small_model_info=None)  # type: ignore
    tool.query_result = sch.MessageQueryResult(sql_query="SELECT 1", result_uuid=uuid.uuid4())
    recorders = []

    class FakeRecorder:
        def __init__(self, **kwargs):
            recorders.append(kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def astore_query_result(self):
            return sch.StatementResult(sql_query="DELETE FROM t", rows_affected=3)

    with (
        mock.patch.object(runner_module, "ChatMessageHandler", FakeHandler),
        mock.patch.object(runner_module, "ClientQueryRecorder", FakeRecorder),
        mock.patch.object(runner_module.asyncio, "sleep", mock.AsyncMock()),
    ):
        message = asyncio.run(tool.run_ai_sql_query("DELETE FROM t"))
    assert recorders[0]["sql_access"] is sql_access
    assert message.startswith("The SQL statement ran and was committed. It returned no rows. It affected 3 rows.")
    # The result of the earlier query is not left in place as if it were this statement's
    assert tool.query_result.sql_query == "DELETE FROM t"
    assert tool.query_result.result_uuid is None


# Threading from the agent


def test_the_sql_tool_passes_the_access_to_the_runner():
    with (
        mock.patch.object(sql_base_module.retriever, "TableRetrieverTool"),
        mock.patch.object(sql_base_module.runner, "SQLRunnerTool") as runner_tool,
    ):
        build(sql_base_module.SQLTool, *[None] * 8)
        assert runner_tool.call_args.kwargs["sql_access"] is enums.SQLAccess.READ_ONLY
        build(sql_base_module.SQLTool, *[None] * 8, sql_access=UNRESTRICTED)
        assert runner_tool.call_args.kwargs["sql_access"] is UNRESTRICTED


def build_agent(**kwargs) -> tuple[data_chat.DataChatAgent, mock.Mock]:
    memory = SimpleNamespace(semantic_memory=None, chat_history=[])

    def chat_agent_init(self, **kwargs):
        self.verbose = False

    with (
        mock.patch.object(data_chat.ChatAgent, "__init__", chat_agent_init),
        mock.patch.object(data_chat, "logger") as logger,
    ):
        agent = build(data_chat.DataChatAgent, *[None] * 4, memory=memory, **kwargs)
    return agent, logger


def test_the_agent_is_read_only_by_default_and_warns_when_built_unrestricted():
    agent, logger = build_agent()
    assert agent.sql_access is enums.SQLAccess.READ_ONLY
    logger.warning.assert_not_called()
    agent, logger = build_agent(sql_access=UNRESTRICTED)
    assert agent.sql_access is UNRESTRICTED
    logger.warning.assert_called_once()
    assert "read-only protection off" in logger.warning.call_args.args[0]


# Paths that re-run stored queries


def test_refreshing_a_result_is_always_read_only():
    recorders = []

    class FakeRecorder:
        def __init__(self, **kwargs):
            recorders.append(kwargs)
            # The check the real recorder makes before connecting, with the access it was given
            self.access = kwargs.get("sql_access", enums.SQLAccess.READ_ONLY)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def astore_query_result(self):
            read_only.ensure_allowed_client_sql(
                sql_query=recorders[0]["sql_query"], database_type=enums.DatabaseType.POSTGRES, sql_access=self.access
            )
            raise AssertionError("A stored statement that is not read-only must not be re-run")

    db_conn = mock.Mock(awaitable_attrs=SimpleNamespace(database_params=mock.AsyncMock()()))
    with (
        mock.patch.object(agent_utils.crud_connection, "get_db_conn_from_id", mock.AsyncMock(return_value=db_conn)),
        mock.patch.object(agent_utils.Connector, "get_db_conn", mock.AsyncMock()),
        mock.patch.object(agent_utils.crud_chat, "get_initial_prompt_for_result", mock.AsyncMock(return_value="q")),
        mock.patch.object(agent_utils.query, "ClientQueryRecorder", FakeRecorder),
    ):
        with pytest.raises(errors.ReadOnlySQLError):
            asyncio.run(
                agent_utils.refresh_result(
                    db=None,  # type: ignore[arg-type]
                    service_context=SimpleNamespace(small_model_info=None),  # type: ignore[arg-type]
                    client_user=SimpleNamespace(client_id=1),  # type: ignore[arg-type]
                    result_store=None,  # type: ignore[arg-type]
                    result=SimpleNamespace(  # type: ignore[arg-type]
                        result_conn_id=1, result_uuid=uuid.uuid4(), sql_query="DELETE FROM t"
                    ),
                )
            )
    # No access is passed, so the recorder is read-only
    assert "sql_access" not in recorders[0]


def test_a_cached_answer_whose_sql_is_not_read_only_is_not_refreshed():
    agent: Any = data_chat.DataChatAgent.__new__(data_chat.DataChatAgent)
    agent.sql_access = UNRESTRICTED
    agent.db = None
    agent.memory = SimpleNamespace(query_result=None)
    agent.prompt_metadata = SimpleNamespace(callback_manager=None)
    agent.llm = agent.result_store = agent.service_context = None
    semcache_response = SimpleNamespace(result_uuid=str(uuid.uuid4()), timestamp="2020-01-01 00:00:00.000000+0000")
    refresh = mock.AsyncMock(side_effect=errors.ReadOnlySQLError("The query contains a DELETE operation."))
    with (
        mock.patch.object(data_chat.crud_result, "get_result", mock.AsyncMock()),
        mock.patch.object(data_chat.crud_result, "get_visual_result_from_result", mock.AsyncMock(return_value=None)),
        mock.patch.object(data_chat.sch.MessageQueryResult, "from_orm"),
        mock.patch.object(data_chat.sch.ClientUserInfo, "model_validate"),
        mock.patch.object(data_chat, "refresh_results", refresh),
    ):
        assert asyncio.run(agent._get_cached_response(semcache_response=semcache_response)) is None
    refresh.assert_awaited_once()


# Postgres, when a local server is configured


def postgres_url():
    keys = ["BASEJUMP_LOCAL_DB_HOST", "BASEJUMP_LOCAL_DB_USER", "BASEJUMP_LOCAL_DB_PASSWORD", "BASEJUMP_LOCAL_DB_NAME"]
    if not all(os.getenv(key) for key in keys):
        return None
    return sa.URL.create(
        "postgresql+psycopg2",
        host=os.environ["BASEJUMP_LOCAL_DB_HOST"],
        port=int(os.getenv("BASEJUMP_LOCAL_DB_PORT") or 5432),
        username=os.environ["BASEJUMP_LOCAL_DB_USER"],
        password=os.environ["BASEJUMP_LOCAL_DB_PASSWORD"],
        database=os.environ["BASEJUMP_LOCAL_DB_NAME"],
    )


@pytest.fixture
def postgres_engine():
    url = postgres_url()
    if url is None:
        pytest.skip("Set the BASEJUMP_LOCAL_DB_* variables to run the Postgres tests")
    engine = sa.create_engine(url, poolclass=NullPool, connect_args={"connect_timeout": 3})
    try:
        with engine.connect() as conn:
            conn.execute(sa.text("SELECT 1"))
    except sa.exc.OperationalError as e:
        pytest.skip(f"Postgres is not reachable: {e}")
    yield engine
    engine.dispose()


def test_postgres_write_persists_only_when_unrestricted(postgres_engine):
    table = f"sql_access_{uuid.uuid4().hex}"
    try:
        for sql_query in [
            f"CREATE TABLE {table} (id INT PRIMARY KEY, name TEXT)",
            f"INSERT INTO {table} VALUES (1, 'a')",
        ]:
            recorder = make_recorder(sql_query, postgres_engine, sql_access=UNRESTRICTED)
            assert isinstance(asyncio.run(recorder.astore_query_result()), sch.StatementResult)
        # Read back on a new connection: the statements were committed, not rolled back when the connection closed
        with postgres_engine.connect() as conn:
            assert conn.execute(sa.text(f"SELECT id, name FROM {table}")).all() == [(1, "a")]

        # A failing write is rolled back
        recorder = make_recorder(
            f"INSERT INTO {table} VALUES (2, 'b'), (1, 'dup')", postgres_engine, sql_access=UNRESTRICTED
        )
        with pytest.raises(sa.exc.IntegrityError):
            recorder.store_query_result()

        # By default the write is rejected before the database is connected to
        recorder = make_recorder(f"DELETE FROM {table}", postgres_engine)
        with pytest.raises(errors.ReadOnlySQLError):
            recorder.store_query_result()
        with postgres_engine.connect() as conn:
            assert conn.execute(sa.text(f"SELECT id, name FROM {table}")).all() == [(1, "a")]
    finally:
        with postgres_engine.begin() as conn:
            conn.execute(sa.text(f"DROP TABLE IF EXISTS {table}"))
