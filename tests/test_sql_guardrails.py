"""Tests for the checks of the SQL the LLM writes: the schema they use, what the LLM is told, and the query that runs.

These need no database, Redis or LLM: the index and the client database are replaced. Run them with --noconftest.
"""

import asyncio
from types import SimpleNamespace
from typing import Optional
from unittest import mock

import pytest
from sql_ground import Schema

from basejump.core.models import enums, errors
from basejump.core.models import schemas as sch
from basejump.core.service.agents.tools.sql import guardrails as guardrails_module
from basejump.core.service.agents.tools.sql.guardrails import SQLGuardrails, build_schema
from basejump.core.service.agents.tools.sql.runner import STUCK_IN_LOOP_MAX_CT, SQLRunnerTool

JINJA_SCHEMAS = [sch.DBSchema(schema_nm="sales{{region}}", jinja_values={"region": "_nw"})]


def row(table_name: str, column_name: str, **fields) -> SimpleNamespace:
    """A row of crud_table.get_all_columns"""
    values = dict(table_ignore=False, column_type="VARCHAR(50)", distinct_values=None, ignore=False, quoted=False)
    values.update(fields)
    return SimpleNamespace(table_name=table_name, column_name=column_name, **values)


INDEX_ROWS = [
    row("sales{{region}}.customers", "id", column_type="INTEGER"),
    row("sales{{region}}.customers", "name"),
    row("sales{{region}}.customers", "CustomerCode", quoted=True),
    row("sales{{region}}.customers", "REGION"),
    row("sales{{region}}.customers", "ssn", ignore=True),
    row("sales{{region}}.customers", "state", distinct_values=["CA", "NY"]),
    row("sales{{region}}.orders", "id", column_type="INTEGER"),
    row("sales{{region}}.orders", "customer_id", column_type="INTEGER"),
    row("sales{{region}}.salaries", "amount", table_ignore=True),
    row("audit", "event"),
    row("sales{{region}}.empty", "secret", ignore=True),
]


def schema_from(rows: list) -> Schema:
    async def get_all_columns(db, conn_id):
        return rows

    with mock.patch.object(guardrails_module.crud_table, "get_all_columns", get_all_columns):
        return asyncio.run(build_schema(db=None, conn_id=1, schemas=JINJA_SCHEMAS))  # type: ignore[arg-type]


def guard(dialect: str = "postgres") -> SQLGuardrails:
    sql_guard = SQLGuardrails(
        db=None,  # type: ignore[arg-type]
        sqlglot_dialect=dialect,
        conn_id=1,
        schemas=JINJA_SCHEMAS,
        conn_params=SimpleNamespace(),  # type: ignore[arg-type]
    )
    sql_guard._schema = schema_from(INDEX_ROWS)
    return sql_guard


def check(sql_query: str, dialect: str = "postgres"):
    return asyncio.run(guard(dialect).check(sql_query))


# Building the schema from the index


def test_schema_has_the_rendered_tables_without_ignored_ones():
    schema = schema_from(INDEX_ROWS)
    assert sorted(table.qualified_name for table in schema.tables) == [
        "audit",
        "sales_nw.customers",
        "sales_nw.empty",
        "sales_nw.orders",
    ]


def test_schema_columns():
    customers = schema_from(INDEX_ROWS).table("customers", schema="sales_nw")
    assert customers is not None
    assert [column.name for column in customers.columns] == ["id", "name", "CustomerCode", "REGION", "state"]
    assert customers.column("ssn") is None
    code, name, region, state = (customers.column(name) for name in ["CustomerCode", "name", "REGION", "state"])
    assert code is not None and code.case_sensitive is True
    # Not marked quoted: sql-ground infers it from the spelling where the dialect makes that safe
    assert name is not None and name.case_sensitive is None
    assert region is not None and region.case_sensitive is None
    assert state is not None and state.values == ("CA", "NY") and state.type == "VARCHAR(50)"
    assert name.values is None


def test_table_names_with_three_parts():
    schema = schema_from([row("warehouse.sales.orders", "id")])
    assert [(t.database, t.schema, t.name) for t in schema.tables] == [("warehouse", "sales", "orders")]


def test_schema_without_columns_is_an_error():
    with pytest.raises(ValueError, match="Missing column information"):
        schema_from([])


def test_schema_is_built_once():
    calls = []

    async def get_all_columns(db, conn_id):
        calls.append(conn_id)
        return INDEX_ROWS

    sql_guard = SQLGuardrails(
        db=None,  # type: ignore[arg-type]
        sqlglot_dialect="postgres",
        conn_id=7,
        schemas=JINJA_SCHEMAS,
        conn_params=SimpleNamespace(),  # type: ignore[arg-type]
    )
    with mock.patch.object(guardrails_module.crud_table, "get_all_columns", get_all_columns):
        asyncio.run(sql_guard.check("SELECT id FROM sales_nw.orders"))
        asyncio.run(sql_guard.check("SELECT name FROM sales_nw.customers"))
    assert calls == [7]


# Tables and columns


def test_known_tables_and_columns_pass():
    result = check(
        "SELECT c.name, COUNT(o.id) FROM sales_nw.customers c JOIN sales_nw.orders o ON o.customer_id = c.id "
        "WHERE c.state = 'CA' GROUP BY c.name"
    )
    assert result.ok
    assert result.corrected_sql == (
        "SELECT c.name, COUNT(o.id) FROM sales_nw.customers c JOIN sales_nw.orders o ON o.customer_id = c.id "
        "WHERE c.state = 'CA' GROUP BY c.name"
    )


def test_unqualified_table_name_matches_its_only_table():
    assert check("SELECT event FROM audit").ok
    assert check("SELECT customer_id FROM orders").ok


def test_unknown_table_is_reported_with_suggestions():
    result = check("SELECT id FROM sales_nw.customer")
    assert not result.ok
    assert "Table `sales_nw.customer` does not exist. Did you mean `sales_nw.customers`" in result.feedback()


def test_unknown_column_is_reported():
    result = check("SELECT c.nme FROM sales_nw.customers c")
    assert not result.ok
    assert "Column `c.nme` in the SELECT list does not exist in table `sales_nw.customers`" in result.feedback()
    assert "Did you mean `name`?" in result.feedback()


def test_ignored_table_does_not_exist_for_the_llm():
    result = check("SELECT amount FROM sales_nw.salaries")
    assert not result.ok
    assert "Table `sales_nw.salaries` does not exist" in result.feedback()


def test_ignored_column_does_not_exist_for_the_llm():
    for sql_query in ["SELECT ssn FROM sales_nw.customers", "SELECT name FROM sales_nw.customers WHERE ssn = '1'"]:
        result = check(sql_query)
        assert not result.ok
        assert "Column `ssn`" in result.feedback() and "does not exist" in result.feedback()
        assert "`ssn`" not in result.feedback().split("does not exist")[1]  # never suggested


def test_table_whose_columns_are_all_ignored_has_no_columns():
    result = check("SELECT secret FROM sales_nw.empty")
    assert not result.ok
    assert "Column `secret`" in result.feedback()


def test_select_star_is_rejected_with_the_columns_listed():
    for sql_query in ["SELECT * FROM sales_nw.customers", "SELECT c.* FROM sales_nw.customers c"]:
        result = check(sql_query)
        assert not result.ok
        assert "Selecting columns with * is not allowed" in result.feedback()
        assert "`name`" in result.feedback() and "`ssn`" not in result.feedback()


def test_count_star_is_allowed():
    assert check("SELECT COUNT(*) FROM sales_nw.customers").ok


def test_sql_that_does_not_parse_is_reported():
    result = check("SELECT id FROM {{ region }}.customers")
    assert not result.ok
    assert "could not be parsed" in result.feedback()


def test_filter_values_are_not_checked_with_the_tables_and_columns():
    assert check("SELECT name FROM sales_nw.customers WHERE state = 'California'").ok


# Quoting


def test_names_the_database_only_finds_spelled_exactly_are_quoted():
    result = check("SELECT customercode, region FROM sales_nw.customers WHERE name = 'x'")
    assert result.ok
    assert result.corrected_sql == 'SELECT "CustomerCode", "REGION" FROM sales_nw.customers WHERE name = \'x\''


def test_names_are_not_quoted_where_case_does_not_matter():
    sql_query = "SELECT customercode FROM sales_nw.customers"
    assert check(sql_query, dialect="tsql").corrected_sql == sql_query
    assert check(sql_query, dialect="mysql").corrected_sql == sql_query


def test_snowflake_lower_case_names_from_the_index_are_not_quoted():
    sql_query = "SELECT NAME, Name, name FROM sales_nw.customers"
    assert check(sql_query, dialect="snowflake").corrected_sql == sql_query


# The SQL tool


def sql_tool() -> SQLRunnerTool:
    tool = SQLRunnerTool.__new__(SQLRunnerTool)
    tool.sqlglot_dialect = "postgres"
    tool.schemas = JINJA_SCHEMAS
    tool.guardrails = guard()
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
    return tool


def run_tool(tool: SQLRunnerTool, sql_query: str, filter_feedback: Optional[str] = None) -> tuple[str, list]:
    """Run the SQL tool, with the filter value check and the client database replaced. Returns the message for
    the LLM and the calls made."""
    calls: list = []

    async def verify_filter_values(sql_query, before_fetch=None):
        calls.append(("verify_filter_values", sql_query))
        return filter_feedback

    async def run_ai_sql_query(sql_query):
        calls.append(("run", sql_query))
        return "ran"

    tool.guardrails.verify_filter_values = verify_filter_values  # type: ignore[method-assign]
    tool.run_ai_sql_query = run_ai_sql_query  # type: ignore[method-assign]
    return asyncio.run(tool.run_sql(sql_query)), calls


def test_sql_tool_returns_table_and_column_problems_to_the_llm():
    msg, calls = run_tool(sql_tool(), "SELECT * FROM sales_nw.customers c JOIN sales_nw.order o ON o.id = c.id")
    assert msg.startswith("The SQL query has 2 problems.")
    assert "sales_nw.order" in msg and "*" in msg
    assert calls == []


def test_sql_tool_runs_the_query_with_names_quoted():
    tool = sql_tool()
    sql_query = "SELECT customercode FROM sales_nw.customers WHERE state = 'CA'"
    quoted = "SELECT \"CustomerCode\" FROM sales_nw.customers WHERE state = 'CA'"
    msg, calls = run_tool(tool, sql_query)
    assert msg == "ran"
    assert calls == [("verify_filter_values", quoted), ("run", quoted)]
    # Repeating the query is recognised as the same query the LLM wrote
    assert tool.prior_sql_query == sql_query


def test_sql_tool_returns_filter_value_problems_to_the_llm():
    msg, calls = run_tool(sql_tool(), "SELECT name FROM sales_nw.customers WHERE state = 'Cal'", "Fix the filter")
    assert msg == "Fix the filter"
    assert [call[0] for call in calls] == ["verify_filter_values"]


def test_sql_tool_runs_a_new_query_on_the_first_call():
    msg, calls = run_tool(sql_tool(), "SELECT name FROM sales_nw.customers")
    assert msg == "ran"
    assert calls == [
        ("verify_filter_values", "SELECT name FROM sales_nw.customers"),
        ("run", "SELECT name FROM sales_nw.customers"),
    ]


@pytest.mark.parametrize("select_sample_values", [True, False])
def test_sql_tool_falls_back_to_sample_values_when_filters_cannot_be_verified(select_sample_values):
    tool = sql_tool()
    tool.select_sample_values = select_sample_values
    sample_calls = []

    async def verify_filter_values(sql_query, before_fetch=None):
        raise errors.UnverifiedColumns("Column verification failed")

    class FakeSampler:
        def __init__(self, sqlglot_dialect, conn_params):
            pass

        async def get_where_clause_sample_values(self, sql_query):
            sample_calls.append(sql_query)
            return "Column: sales_nw.customers.state\n    Values: CA, NY"

    async def run_ai_sql_query(sql_query):
        return "ran"

    tool.client_conn_params = SimpleNamespace()  # type: ignore[assignment]
    tool.guardrails.verify_filter_values = verify_filter_values  # type: ignore[method-assign]
    tool.run_ai_sql_query = run_ai_sql_query  # type: ignore[method-assign]
    sql_query = "SELECT name FROM sales_nw.customers WHERE state = 'Cal'"
    with mock.patch("basejump.core.service.agents.tools.sql.runner.SQLSampler", FakeSampler):
        if not select_sample_values:
            # Sampling is off, so the client database is not sampled and the query runs
            assert asyncio.run(tool.run_sql(sql_query)) == "ran"
            assert sample_calls == []
            return
        msg = asyncio.run(tool.run_sql(sql_query))
        assert "Values: CA, NY" in msg
        assert sample_calls == [sql_query]
        # The sample values are shown once; after that the query runs
        assert asyncio.run(tool.run_sql(sql_query)) == "ran"
    assert sample_calls == [sql_query]


def test_semantic_cache_response_differing_only_in_its_where_clause_stays_verified():
    tool = sql_tool()
    semcache_response = SimpleNamespace(
        sql_query="SELECT name FROM sales_nw.customers WHERE state = 'NY'", verified=True
    )
    tool.chat_metadata = SimpleNamespace(semcache_response=semcache_response)  # type: ignore[assignment]
    asyncio.run(tool._check_semantic_cache("SELECT name FROM sales_nw.customers WHERE state = 'CA'"))
    assert semcache_response.verified is True
    asyncio.run(tool._check_semantic_cache("SELECT id FROM sales_nw.customers WHERE state = 'CA'"))
    assert semcache_response.verified is False


# The checks option

HALLUCINATED = "SELECT * FROM sales_nw.orders_typo WHERE region = 'Cal'"


def failing_check(sql_query):
    raise AssertionError("The table and column check must not run")


def tool_with_checks(sql_checks: enums.SQLChecks) -> SQLRunnerTool:
    tool = sql_tool()
    tool.sql_checks = sql_checks
    return tool


def test_without_checks_the_query_runs_as_written():
    tool = tool_with_checks(enums.SQLChecks.NONE)
    tool.guardrails.check = failing_check  # type: ignore[method-assign]
    msg, calls = run_tool(tool, HALLUCINATED, filter_feedback="Fix the filter")
    assert msg == "ran"
    # No filter value check either
    assert calls == [("run", HALLUCINATED)]


def test_without_checks_names_are_not_quoted():
    sql_query = "SELECT customercode FROM sales_nw.customers"
    _, calls = run_tool(tool_with_checks(enums.SQLChecks.NONE), sql_query)
    assert calls == [("run", sql_query)]


def test_without_checks_strict_mode_still_stops_a_member():
    tool = tool_with_checks(enums.SQLChecks.NONE)
    del tool.check_strict_mode  # the real one
    tool.prompt_metadata = SimpleNamespace(user_role=enums.UserRoles.MEMBER.value)  # type: ignore[assignment]
    tool.chat_metadata = SimpleNamespace(  # type: ignore[assignment]
        semcache_response=None, verify_mode=enums.VerifyMode.STRICT
    )
    with pytest.raises(errors.StrictModeFlagged):
        run_tool(tool, "SELECT name FROM sales_nw.customers")


def test_without_checks_only_read_only_queries_run():
    msg, calls = run_tool(tool_with_checks(enums.SQLChecks.NONE), "DELETE FROM sales_nw.customers")
    assert msg.startswith("Only a single read-only query can be run")
    assert calls == []


def test_without_checks_the_repeated_query_guard_still_applies():
    tool = tool_with_checks(enums.SQLChecks.NONE)
    for _ in range(1 + STUCK_IN_LOOP_MAX_CT):
        assert run_tool(tool, HALLUCINATED)[0] == "ran"
    with pytest.raises(Exception, match="Reached max iterations."):
        run_tool(tool, HALLUCINATED)


@pytest.mark.parametrize("sql_checks", [enums.SQLChecks.SQL_GROUND, enums.SQLChecks.FULL])
def test_sql_ground_checks_run_in_both_modes_that_check(sql_checks):
    msg, calls = run_tool(tool_with_checks(sql_checks), HALLUCINATED)
    assert msg.startswith("The SQL query has 2 problems.")
    assert calls == []
    tool = tool_with_checks(sql_checks)
    msg, calls = run_tool(tool, "SELECT name FROM sales_nw.customers WHERE state = 'Cal'", "Fix the filter")
    assert msg == "Fix the filter"
    # The corrected SQL of the table and column check is what runs
    msg, calls = run_tool(tool, "SELECT customercode FROM sales_nw.customers")
    assert calls[-1] == ("run", 'SELECT "CustomerCode" FROM sales_nw.customers')


@pytest.mark.parametrize("sql_checks", [enums.SQLChecks.SQL_GROUND, enums.SQLChecks.FULL])
def test_sample_values_are_only_offered_with_full_checks(sql_checks):
    tool = tool_with_checks(sql_checks)
    tool.select_sample_values = True
    tool.client_conn_params = SimpleNamespace()  # type: ignore[assignment]

    async def verify_filter_values(sql_query, before_fetch=None):
        raise errors.UnverifiedColumns("Column verification failed")

    class FakeSampler:
        def __init__(self, sqlglot_dialect, conn_params):
            pass

        async def get_where_clause_sample_values(self, sql_query):
            return "Column: sales_nw.customers.state\n    Values: CA, NY"

    async def run_ai_sql_query(sql_query):
        return "ran"

    tool.guardrails.verify_filter_values = verify_filter_values  # type: ignore[method-assign]
    tool.run_ai_sql_query = run_ai_sql_query  # type: ignore[method-assign]
    with mock.patch("basejump.core.service.agents.tools.sql.runner.SQLSampler", FakeSampler):
        msg = asyncio.run(tool.run_sql("SELECT name FROM sales_nw.customers WHERE state = 'Cal'"))
    if sql_checks is enums.SQLChecks.FULL:
        assert "Values: CA, NY" in msg
    else:
        assert msg == "ran"


@pytest.mark.parametrize("sql_checks", list(enums.SQLChecks))
def test_the_rewrite_hint_on_a_database_error_is_only_given_with_full_checks(sql_checks):
    tool = tool_with_checks(sql_checks)
    tool.db = SimpleNamespace(rollback=mock.AsyncMock())  # type: ignore[assignment]

    async def run_ai_sql_query(sql_query):
        raise RuntimeError('column "nme" does not exist')

    tool.run_ai_sql_query = run_ai_sql_query  # type: ignore[method-assign]
    msg = asyncio.run(tool._run_sql("SELECT nme FROM sales_nw.customers"))
    assert 'column "nme" does not exist' in msg
    assert ("Let's verify step by step" in msg) is (sql_checks is enums.SQLChecks.FULL)


# Query similarity


# The repeated-query guard


def test_the_same_query_runs_at_most_four_times_in_a_row():
    tool = sql_tool()
    sql_query = "SELECT name FROM sales_nw.customers"
    for _ in range(1 + STUCK_IN_LOOP_MAX_CT):
        assert run_tool(tool, sql_query)[0] == "ran"
    with pytest.raises(Exception, match="Reached max iterations."):
        run_tool(tool, sql_query)


def test_a_different_query_starts_the_count_again():
    tool = sql_tool()
    for _ in range(STUCK_IN_LOOP_MAX_CT):
        run_tool(tool, "SELECT name FROM sales_nw.customers")
    for _ in range(1 + STUCK_IN_LOOP_MAX_CT):
        assert run_tool(tool, "SELECT state FROM sales_nw.customers")[0] == "ran"
    with pytest.raises(Exception, match="Reached max iterations."):
        run_tool(tool, "SELECT state FROM sales_nw.customers")


def test_queries_rejected_by_the_table_and_column_checks_are_not_counted():
    tool = sql_tool()
    sql_query = "SELECT * FROM sales_nw.customers"
    for _ in range(2 * (1 + STUCK_IN_LOOP_MAX_CT)):
        assert run_tool(tool, sql_query)[0].startswith("The SQL query has 1 problem")
    assert tool.stuck_in_loop_ct == 0


def test_an_equivalent_query_is_not_a_new_prior_query():
    tool = SQLRunnerTool.__new__(SQLRunnerTool)
    tool.sqlglot_dialect = "postgres"
    tool.stuck_in_loop_ct = 0
    tool.prior_sql_query = "SELECT c.name, c.state FROM sales_nw.customers c"
    # The same query with another alias and column order
    asyncio.run(tool._check_prior_sql("SELECT x.state, x.name FROM sales_nw.customers x"))
    assert tool.prior_sql_query == "SELECT c.name, c.state FROM sales_nw.customers c"
    asyncio.run(tool._check_prior_sql("SELECT id FROM sales_nw.orders"))
    assert tool.prior_sql_query == "SELECT id FROM sales_nw.orders"


def test_semantic_cache_is_unverified_when_the_query_cannot_be_compared():
    tool = SQLRunnerTool.__new__(SQLRunnerTool)
    tool.sqlglot_dialect = "postgres"
    tool.check_strict_mode = mock.Mock()  # type: ignore[method-assign]
    semcache_response = SimpleNamespace(sql_query="SELECT name FROM sales_nw.customers WHERE (", verified=True)
    tool.chat_metadata = SimpleNamespace(semcache_response=semcache_response)  # type: ignore[assignment]
    asyncio.run(tool._check_semantic_cache("SELECT name FROM sales_nw.customers"))
    assert semcache_response.verified is False
