"""Tests for the query length limit a caller can pass in (max_sql_query_chars).

None, the default everywhere, is read_only.MAX_SQL_QUERY_CHARS, so nothing changes when it is not passed. These need
no database, Redis or LLM. Run them with --noconftest.
"""

import asyncio
import uuid
from types import SimpleNamespace
from typing import Any, Optional
from unittest import mock

import pytest

from basejump.core.database.client import read_only
from basejump.core.database.client.query import ClientQueryRecorder, ClientQueryRunner
from basejump.core.models import enums, errors
from basejump.core.models import schemas as sch
from basejump.core.service.agents.tools.sql import base as sql_base_module
from basejump.core.service.agents.tools.sql import runner as runner_module
from basejump.core.service.agents.tools.sql.runner import SQLRunnerTool
from basejump.core.service.agents.types import data_chat

INVALID = [0, -1, True, False, 1.5, "100", float("inf")]


def build(cls: Any, *args: Any, **kwargs: Any) -> Any:
    """Build cls with stand-ins for the arguments a test does not use"""
    return cls(*args, **kwargs)


def query_of_length(length: int, sql_query: str = "SELECT 1") -> str:
    """A valid statement padded with spaces to exactly the given length"""
    return sql_query.ljust(length)


# The limit itself


def test_none_is_the_default_limit():
    assert read_only.resolve_max_sql_query_chars() == read_only.MAX_SQL_QUERY_CHARS == 1_000_000
    assert read_only.resolve_max_sql_query_chars(None) == read_only.MAX_SQL_QUERY_CHARS


@pytest.mark.parametrize("value", [1, 50, 2_000_000])
def test_a_positive_integer_is_the_limit(value):
    assert read_only.resolve_max_sql_query_chars(value) == value


@pytest.mark.parametrize("value", INVALID, ids=repr)
def test_other_values_are_rejected(value):
    with pytest.raises(ValueError, match="max_sql_query_chars must be a positive integer or None"):
        read_only.resolve_max_sql_query_chars(value)
    with pytest.raises(ValueError):
        read_only.ensure_allowed_sql(sql_query="SELECT 1", sqlglot_dialect="postgres", max_sql_query_chars=value)


@pytest.mark.parametrize("sql_access", list(enums.SQLAccess))
def test_the_default_limit_is_unchanged(sql_access):
    at_limit = query_of_length(read_only.MAX_SQL_QUERY_CHARS)
    read_only.ensure_allowed_sql(sql_query=at_limit, sqlglot_dialect="postgres", sql_access=sql_access)
    with pytest.raises(errors.SQLQueryTooLongError) as exc_info:
        read_only.ensure_allowed_sql(sql_query=at_limit + " ", sqlglot_dialect="postgres", sql_access=sql_access)
    assert "longer than 1,000,000 characters are not allowed" in str(exc_info.value)


@pytest.mark.parametrize(
    "sql_access, sql_query",
    [
        (enums.SQLAccess.READ_ONLY, "SELECT 1"),
        (enums.SQLAccess.UNRESTRICTED, "SELECT 1"),
        (enums.SQLAccess.UNRESTRICTED, "DELETE FROM sales.t"),
    ],
)
def test_a_lower_limit_applies_in_both_modes(sql_access, sql_query):
    read_only.ensure_allowed_sql(
        sql_query=query_of_length(50, sql_query),
        sqlglot_dialect="postgres",
        sql_access=sql_access,
        max_sql_query_chars=50,
    )
    with pytest.raises(errors.SQLQueryTooLongError) as exc_info:
        read_only.ensure_allowed_sql(
            sql_query=query_of_length(51, sql_query),
            sqlglot_dialect="postgres",
            sql_access=sql_access,
            max_sql_query_chars=50,
        )
    # The message the LLM gets quotes the limit that was set
    assert str(exc_info.value) == (
        "The SQL query is 51 characters long. Queries longer than 50 characters are not allowed, so it was not run. "
        "Write a shorter query."
    )


def test_a_write_over_the_limit_is_rejected_for_its_length_when_unrestricted():
    with pytest.raises(errors.SQLQueryTooLongError):
        read_only.ensure_allowed_sql(
            sql_query=query_of_length(51, "DELETE FROM sales.t"),
            sqlglot_dialect="postgres",
            sql_access=enums.SQLAccess.UNRESTRICTED,
            max_sql_query_chars=50,
        )


@pytest.mark.parametrize("sql_access", list(enums.SQLAccess))
def test_a_higher_limit_lets_a_longer_query_through(sql_access):
    sql_query = query_of_length(read_only.MAX_SQL_QUERY_CHARS + 100)
    with pytest.raises(errors.SQLQueryTooLongError):
        read_only.ensure_allowed_sql(sql_query=sql_query, sqlglot_dialect="postgres", sql_access=sql_access)
    read_only.ensure_allowed_sql(
        sql_query=sql_query, sqlglot_dialect="postgres", sql_access=sql_access, max_sql_query_chars=2_000_000
    )
    assert read_only.is_read_only_sql(sql_query=sql_query, sqlglot_dialect="postgres", max_sql_query_chars=2_000_000)


def test_the_read_only_functions_take_the_limit():
    with pytest.raises(errors.SQLQueryTooLongError):
        read_only.ensure_read_only_sql(
            sql_query=query_of_length(11), sqlglot_dialect="postgres", max_sql_query_chars=10
        )
    with pytest.raises(errors.SQLQueryTooLongError):
        read_only.ensure_read_only_client_sql(
            sql_query=query_of_length(11), database_type=enums.DatabaseType.POSTGRES, max_sql_query_chars=10
        )
    assert not read_only.is_read_only_sql(
        sql_query=query_of_length(11), sqlglot_dialect="postgres", max_sql_query_chars=10
    )


def test_a_query_over_a_custom_limit_is_not_parsed(monkeypatch):
    def must_not_parse(*args, **kwargs):
        raise AssertionError("A query over the length limit must not be parsed")

    monkeypatch.setattr(read_only.sqlglot, "parse", must_not_parse)
    monkeypatch.setattr(read_only.sqlglot, "tokenize", must_not_parse)
    for sql_access in enums.SQLAccess:
        with pytest.raises(errors.SQLQueryTooLongError):
            read_only.ensure_allowed_sql(
                sql_query=query_of_length(101), sqlglot_dialect="mysql", sql_access=sql_access, max_sql_query_chars=100
            )


# ClientQueryRunner


class _EngineMustNotBeUsed:
    def connect_db(self):
        raise AssertionError("The client database must not be connected to for rejected SQL")


def make_runner(cls, sql_query: str, **options) -> Any:
    runner = cls.__new__(cls)
    runner.client_conn_params = SimpleNamespace(database_type=enums.DatabaseType.POSTGRES, schemas=[])
    runner.client_db = _EngineMustNotBeUsed()
    runner._sql_query = sql_query
    runner._client_engine = None
    runner.__dict__.update(options)
    return runner


@pytest.mark.parametrize("sql_access", list(enums.SQLAccess))
@pytest.mark.parametrize("cls", [ClientQueryRunner, ClientQueryRecorder])
def test_the_runner_applies_the_limit_before_connecting(cls, sql_access):
    runner = make_runner(cls, query_of_length(51), sql_access=sql_access, max_sql_query_chars=50)
    with pytest.raises(errors.SQLQueryTooLongError, match="longer than 50 characters"):
        runner.sql_query
    assert make_runner(cls, query_of_length(50), sql_access=sql_access, max_sql_query_chars=50).sql_query


def test_the_runner_uses_the_default_limit_when_none_is_passed():
    with mock.patch("basejump.core.database.client.query.Connector.get_database_to_connect"):
        runner = build(ClientQueryRunner, client_conn_params=SimpleNamespace(), sql_query="SELECT 1")
    assert runner.max_sql_query_chars is None
    runner = make_runner(ClientQueryRunner, query_of_length(read_only.MAX_SQL_QUERY_CHARS + 1))
    with pytest.raises(errors.SQLQueryTooLongError):
        runner.sql_query


@pytest.mark.parametrize("value", INVALID, ids=repr)
def test_an_invalid_limit_is_rejected_when_the_runner_is_built(value):
    with mock.patch("basejump.core.database.client.query.Connector.get_database_to_connect"):
        with pytest.raises(ValueError):
            build(
                ClientQueryRunner,
                client_conn_params=SimpleNamespace(),
                sql_query="SELECT 1",
                max_sql_query_chars=value,
            )


# The SQL tool and the agent


def sql_tool(**options) -> tuple[SQLRunnerTool, list]:
    calls: list = []
    tool = SQLRunnerTool.__new__(SQLRunnerTool)
    tool.__dict__.update(options)
    tool.sqlglot_dialect = "postgres"
    tool.schemas = []

    async def must_not_run(*args, **kwargs):
        calls.append("verify or run")
        return "ran"

    tool._verify_sql_query = must_not_run  # type: ignore[method-assign]
    tool._run_sql = must_not_run  # type: ignore[method-assign]
    return tool, calls


@pytest.mark.parametrize("sql_access", list(enums.SQLAccess))
def test_the_tool_tells_the_llm_the_limit_that_was_set(sql_access):
    tool, calls = sql_tool(sql_access=sql_access, max_sql_query_chars=50)
    message = asyncio.run(tool.run_sql(query_of_length(51)))
    assert message == (
        "The SQL query is 51 characters long. Queries longer than 50 characters are not allowed, so it was not run. "
        "Write a shorter query."
    )
    assert calls == []
    assert asyncio.run(tool.run_sql(query_of_length(50))) == "ran"


@pytest.mark.parametrize("sql_access", list(enums.SQLAccess))
def test_the_tool_lets_a_query_under_a_higher_limit_through(sql_access):
    tool, calls = sql_tool(sql_access=sql_access, max_sql_query_chars=2_000_000)
    assert asyncio.run(tool.run_sql(query_of_length(read_only.MAX_SQL_QUERY_CHARS + 100))) == "ran"
    tool, calls = sql_tool(sql_access=sql_access)
    assert asyncio.run(tool.run_sql(query_of_length(read_only.MAX_SQL_QUERY_CHARS + 100))).startswith(
        "The SQL query is 1,000,100 characters long. Queries longer than 1,000,000 characters"
    )


def test_a_long_query_under_a_higher_limit_still_gets_the_accuracy_checks_when_unrestricted():
    """Whether the checks apply depends on the statement, not on whether it is over the default limit"""
    tool, _ = sql_tool(sql_access=enums.SQLAccess.UNRESTRICTED, max_sql_query_chars=2_000_000)
    assert tool._is_query(query_of_length(read_only.MAX_SQL_QUERY_CHARS + 100))


def real_tool(max_sql_query_chars: Optional[Any] = None) -> SQLRunnerTool:
    context = SimpleNamespace(
        service_context=None,
        client_conn_params=SimpleNamespace(database_type=enums.DatabaseType.POSTGRES, schemas=[]),
        conn_id=1,
        db_id=1,
        db_uuid=uuid.uuid4(),
        verbose=False,
    )
    with mock.patch.object(runner_module, "SQLGuardrails"):
        return build(SQLRunnerTool, *[None] * 3, context, *[None] * 4, max_sql_query_chars=max_sql_query_chars)


@pytest.mark.parametrize("value", INVALID, ids=repr)
def test_an_invalid_limit_is_rejected_when_the_agent_is_built(value):
    with pytest.raises(ValueError):
        build(data_chat.DataChatAgent, *[None] * 4, max_sql_query_chars=value)
    with pytest.raises(ValueError):
        real_tool(value)


def test_the_limit_is_threaded_from_the_agent_to_the_runner():
    assert real_tool().max_sql_query_chars is None
    assert real_tool(50).max_sql_query_chars == 50
    with (
        mock.patch.object(sql_base_module.retriever, "TableRetrieverTool"),
        mock.patch.object(sql_base_module.runner, "SQLRunnerTool") as runner_tool,
    ):
        build(sql_base_module.SQLTool, *[None] * 8)
        assert runner_tool.call_args.kwargs["max_sql_query_chars"] is None
        build(sql_base_module.SQLTool, *[None] * 8, max_sql_query_chars=50)
        assert runner_tool.call_args.kwargs["max_sql_query_chars"] == 50

    def chat_agent_init(self, **kwargs):
        self.verbose = False

    memory = SimpleNamespace(semantic_memory=None, chat_history=[])
    with mock.patch.object(data_chat.ChatAgent, "__init__", chat_agent_init):
        assert build(data_chat.DataChatAgent, *[None] * 4, memory=memory).max_sql_query_chars is None
        assert (
            build(data_chat.DataChatAgent, *[None] * 4, memory=memory, max_sql_query_chars=50).max_sql_query_chars
            == 50
        )


@pytest.mark.parametrize("max_sql_query_chars", [None, 50])
def test_the_tool_runs_the_sql_with_its_own_limit(max_sql_query_chars):
    tool: Any = real_tool(max_sql_query_chars)
    tool.prompt_metadata = SimpleNamespace(initial_prompt="", client_id=1, callback_manager=None)
    tool.chat_metadata = SimpleNamespace(return_sql_in_thoughts=False)
    tool.service_context = SimpleNamespace(redis_client_async=None, small_model_info=None)
    tool.query_result = sch.MessageQueryResult()
    recorders = []

    class FakeHandler:
        def __init__(self, **kwargs):
            pass

        async def create_message(self, **kwargs):
            pass

        async def send_api_message(self):
            pass

    class FakeRecorder:
        def __init__(self, **kwargs):
            recorders.append(kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def astore_query_result(self):
            return sch.StatementResult(sql_query="SELECT 1")

    with (
        mock.patch.object(runner_module, "ChatMessageHandler", FakeHandler),
        mock.patch.object(runner_module, "ClientQueryRecorder", FakeRecorder),
        mock.patch.object(runner_module.asyncio, "sleep", mock.AsyncMock()),
    ):
        asyncio.run(tool.run_ai_sql_query("SELECT 1"))
    assert recorders[0]["max_sql_query_chars"] == max_sql_query_chars


def test_the_semantic_cache_refresh_uses_the_agents_limit():
    agent: Any = data_chat.DataChatAgent.__new__(data_chat.DataChatAgent)
    agent.max_sql_query_chars = 2_000_000
    agent.db = agent.llm = agent.result_store = agent.service_context = None
    agent.memory = SimpleNamespace(query_result=None)
    agent.prompt_metadata = SimpleNamespace(callback_manager=None)
    semcache_response = SimpleNamespace(result_uuid=str(uuid.uuid4()), timestamp="2020-01-01 00:00:00.000000+0000")
    refresh = mock.AsyncMock(side_effect=errors.ReadOnlySQLError("stop here"))
    with (
        mock.patch.object(data_chat.crud_result, "get_result", mock.AsyncMock()),
        mock.patch.object(data_chat.crud_result, "get_visual_result_from_result", mock.AsyncMock(return_value=None)),
        mock.patch.object(data_chat.sch.MessageQueryResult, "from_orm"),
        mock.patch.object(data_chat.sch.ClientUserInfo, "model_validate"),
        mock.patch.object(data_chat, "refresh_results", refresh),
    ):
        asyncio.run(agent._get_cached_response(semcache_response=semcache_response))
    assert refresh.call_args.kwargs["max_sql_query_chars"] == 2_000_000
