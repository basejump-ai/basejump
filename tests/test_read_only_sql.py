"""Tests for the read-only SQL check run before SQL reaches a client database.

These need no database, Redis or LLM.
"""

import asyncio
from types import SimpleNamespace

import pytest

from basejump.core.database.client import read_only
from basejump.core.database.client.query import ClientQueryRecorder, ClientQueryRunner
from basejump.core.models import enums, errors
from basejump.core.models import schemas as sch
from basejump.core.service.agents.tools.sql.runner import SQLRunnerTool

DIALECTS = sorted(set(enums.DB_TYPE_TO_SQLGLOT_DIALECT_LKUP.values()))

ALLOWED = {
    "select": "SELECT id, name FROM sales.customers WHERE id > 10 ORDER BY name",
    "select_trailing_semicolon": "SELECT id FROM sales.customers;",
    "select_trailing_semicolon_and_comment": "SELECT id FROM sales.customers; -- done",
    "cte": "WITH recent AS (SELECT id FROM sales.orders WHERE amount > 5) SELECT id FROM recent",
    "union": "SELECT id FROM sales.a UNION SELECT id FROM sales.b",
    "union_all_with_cte": "WITH x AS (SELECT 1 AS n) SELECT n FROM x UNION ALL SELECT 2",
    "intersect": "SELECT id FROM sales.a INTERSECT SELECT id FROM sales.b",
    "except": "SELECT id FROM sales.a EXCEPT SELECT id FROM sales.b",
    "parenthesised": "(SELECT id FROM sales.a)",
    "parenthesised_union": "(SELECT id FROM sales.a) UNION (SELECT id FROM sales.b)",
    "subqueries": (
        "SELECT c.id, (SELECT COUNT(*) FROM sales.orders o WHERE o.customer_id = c.id) AS order_ct "
        "FROM (SELECT id FROM sales.customers) c WHERE c.id IN (SELECT customer_id FROM sales.returns)"
    ),
    "keywords_in_literals": (
        "SELECT 'delete from t; drop table x' AS note, deleted_at AS drop_date, update_ct "
        "FROM sales.events WHERE status = 'DROP' OR action LIKE '%insert%'"
    ),
    "keywords_in_comments": "SELECT id /* ; DROP TABLE t */ FROM sales.a -- ; DELETE FROM t",
    "optimizer_hint_comment": "SELECT /*+ hint */ id FROM sales.a",
    "line_comment_starting_with_bang": "SELECT 1 -- ! important",
    "block_comment_with_bang_after_space": "SELECT 1 /* ! important */",
    "executable_comment_in_literal": "SELECT '/*! DROP TABLE t */' AS note",
    "column_with_nextval_in_name": "SELECT o.nextval_id, o.next_value FROM sales.orders o",
    "unqualified_nextval_column": "SELECT nextval FROM sales.orders",
    "lock_named_columns": "SELECT o.get_lock_ct, o.pg_advisory_lock FROM sales.orders o",
}

REJECTED = {
    "multiple_statements": "SELECT 1; DROP TABLE sales.customers",
    "two_selects": "SELECT 1; SELECT 2",
    "empty": "",
    "only_semicolon": ";",
    "only_comment": "-- nothing here",
    "insert": "INSERT INTO sales.customers (id) VALUES (1)",
    "insert_select": "INSERT INTO sales.customers SELECT * FROM sales.staging",
    "update": "UPDATE sales.customers SET name = 'x'",
    "delete": "DELETE FROM sales.customers",
    "merge": "MERGE INTO sales.t USING sales.s ON t.id = s.id WHEN MATCHED THEN DELETE",
    "data_modifying_cte_delete": "WITH d AS (DELETE FROM sales.t RETURNING *) SELECT * FROM d",
    "data_modifying_cte_insert": "WITH d AS (INSERT INTO sales.t VALUES (1) RETURNING *) SELECT * FROM d",
    "data_modifying_cte_update": "WITH d AS (UPDATE sales.t SET a = 1 RETURNING *) SELECT * FROM d",
    "select_into": "SELECT * INTO new_table FROM sales.customers",
    "select_into_variable": "SELECT id INTO @v FROM sales.customers",
    "select_for_update": "SELECT id FROM sales.customers FOR UPDATE",
    "create": "CREATE TABLE sales.t (id INT)",
    "create_as_select": "CREATE TABLE sales.t AS SELECT 1 AS id",
    "alter": "ALTER TABLE sales.t ADD COLUMN c INT",
    "drop": "DROP TABLE sales.customers",
    "truncate": "TRUNCATE TABLE sales.customers",
    "grant": "GRANT SELECT ON sales.customers TO someone",
    "revoke": "REVOKE SELECT ON sales.customers FROM someone",
    "copy": "COPY sales.customers FROM '/tmp/x.csv'",
    "unload": "UNLOAD ('select 1') TO 's3://bucket/x'",
    "call": "CALL sales.do_thing()",
    "exec": "EXEC sales.do_thing",
    "execute": "EXECUTE sales.do_thing",
    "set": "SET search_path = sales",
    "begin": "BEGIN",
    "start_transaction": "START TRANSACTION",
    "commit": "COMMIT",
    "rollback": "ROLLBACK",
    "use": "USE sales",
    "show": "SHOW TABLES",
    "describe": "DESCRIBE sales.customers",
    "explain": "EXPLAIN SELECT 1",
    "explain_analyze_delete": "EXPLAIN ANALYZE DELETE FROM sales.customers",
    "vacuum": "VACUUM",
    "values": "VALUES (1)",
    "function_that_runs_sql": "SELECT * FROM OPENQUERY(srv, 'DELETE FROM t')",
    "function_with_side_effects": "SELECT setval('sales.seq', 1)",
    "advisory_lock": "SELECT pg_advisory_lock(1)",
    "try_advisory_xact_lock": "SELECT pg_try_advisory_xact_lock(1, 2) FROM sales.customers",
    "large_object_write": "SELECT lowrite(0, 'x')",
    "named_lock": "SELECT GET_LOCK('basejump', 10)",
    "notify": "SELECT pg_notify('channel', 'payload')",
    "unparsable": "SELEC id FRM sales.customers",
}

MYSQL_DIALECTS = ["mysql", "doris", "singlestore", "starrocks"]

EXECUTABLE_COMMENTS = {
    "versioned": "SELECT 1 /*!50000 DROP TABLE t */",
    "unversioned": "SELECT 1 /*! INTO OUTFILE '/tmp/x' */",
    "mariadb": "SELECT 1 /*M!100100 , SLEEP(10) */",
    "after_harmless_comments": "SELECT 1 -- ! fine\n/* ! fine */ /*!50000 DROP TABLE t */",
    "multiline": "SELECT 1 /*!50000\nDROP TABLE t\n*/",
}

# MySQL reads -- as two minus signs unless whitespace follows, so it runs what sqlglot sees as a comment
MYSQL_DASHES_WITHOUT_SPACE = {
    "lock": "SELECT id FROM sales.a WHERE id = 1 --1 FOR UPDATE",
    "into_outfile": "SELECT 1 --1 INTO OUTFILE '/tmp/x'",
    "arithmetic": "SELECT 5--2",
    "after_real_comment": "SELECT 1 -- fine\n--1 FOR UPDATE",
}

MYSQL_DASH_COMMENTS = {
    "space": "SELECT 1 -- note",
    "tab": "SELECT 1 --\tnote",
    "empty_line": "SELECT 1 --\nFROM sales.a",
    "end_of_query": "SELECT 1 --",
    "dashes_in_literal": "SELECT '--1 FOR UPDATE' AS note",
    "block_comment": "SELECT 1 /*1 FOR UPDATE*/",
    "hash_comment": "SELECT 1 #1 FOR UPDATE",
}

SNOWFLAKE_NEXTVAL = {
    "qualified": "SELECT s.nextval",
    "upper_case": "SELECT S.NEXTVAL",
    "fully_qualified": "SELECT db.sales.seq.nextval",
    "deeply_qualified": "SELECT a.b.c.seq.NextVal",
    "quoted": 'SELECT "seq"."NEXTVAL"',
    "in_subquery": "SELECT id FROM sales.a WHERE id > (SELECT s.nextval)",
    "in_from_generator": "SELECT s.nextval FROM TABLE(GENERATOR(ROWCOUNT => 3))",
}


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("sql_query", ALLOWED.values(), ids=ALLOWED.keys())
def test_read_only_queries_pass(dialect, sql_query):
    read_only.ensure_read_only_sql(sql_query=sql_query, sqlglot_dialect=dialect)


@pytest.mark.parametrize("dialect", DIALECTS)
@pytest.mark.parametrize("sql_query", REJECTED.values(), ids=REJECTED.keys())
def test_non_read_only_queries_are_rejected(dialect, sql_query):
    with pytest.raises(errors.ReadOnlySQLError):
        read_only.ensure_read_only_sql(sql_query=sql_query, sqlglot_dialect=dialect)


@pytest.mark.parametrize("dialect", MYSQL_DIALECTS)
@pytest.mark.parametrize("sql_query", EXECUTABLE_COMMENTS.values(), ids=EXECUTABLE_COMMENTS.keys())
def test_executable_comments_are_rejected_on_mysql_dialects(dialect, sql_query):
    with pytest.raises(errors.ReadOnlySQLError, match="Executable comments"):
        read_only.ensure_read_only_sql(sql_query=sql_query, sqlglot_dialect=dialect)


@pytest.mark.parametrize("dialect", [dialect for dialect in DIALECTS if dialect not in MYSQL_DIALECTS])
@pytest.mark.parametrize("sql_query", ["SELECT 1 /*!50000 note */", "SELECT 1 /*M! note */"])
def test_executable_comment_syntax_is_an_ordinary_comment_elsewhere(dialect, sql_query):
    read_only.ensure_read_only_sql(sql_query=sql_query, sqlglot_dialect=dialect)


@pytest.mark.parametrize("dialect", MYSQL_DIALECTS)
@pytest.mark.parametrize("sql_query", MYSQL_DASHES_WITHOUT_SPACE.values(), ids=MYSQL_DASHES_WITHOUT_SPACE.keys())
def test_dashes_without_a_space_are_rejected_on_mysql_dialects(dialect, sql_query):
    with pytest.raises(errors.ReadOnlySQLError, match="-- comment"):
        read_only.ensure_read_only_sql(sql_query=sql_query, sqlglot_dialect=dialect)


@pytest.mark.parametrize("dialect", MYSQL_DIALECTS)
@pytest.mark.parametrize("sql_query", MYSQL_DASH_COMMENTS.values(), ids=MYSQL_DASH_COMMENTS.keys())
def test_ordinary_comments_pass_on_mysql_dialects(dialect, sql_query):
    if dialect == "starrocks" and sql_query == MYSQL_DASH_COMMENTS["hash_comment"]:
        # sqlglot 30 does not read # as a comment in StarRocks, so the query does not parse and is rejected
        with pytest.raises(errors.ReadOnlySQLError, match="could not be parsed"):
            read_only.ensure_read_only_sql(sql_query=sql_query, sqlglot_dialect=dialect)
        return
    read_only.ensure_read_only_sql(sql_query=sql_query, sqlglot_dialect=dialect)


@pytest.mark.parametrize("sql_query", SNOWFLAKE_NEXTVAL.values(), ids=SNOWFLAKE_NEXTVAL.keys())
def test_snowflake_sequence_nextval_is_rejected(sql_query):
    with pytest.raises(errors.ReadOnlySQLError, match="NEXTVAL"):
        read_only.ensure_read_only_sql(sql_query=sql_query, sqlglot_dialect="snowflake")


def test_nextval_column_is_allowed_where_it_is_not_a_sequence_read():
    """Only Snowflake reads a sequence with seq.NEXTVAL; elsewhere it is a column that happens to have that name."""
    read_only.ensure_read_only_sql(sql_query="SELECT o.nextval FROM sales.orders o", sqlglot_dialect="postgres")


def test_sql_server_next_value_for_is_rejected():
    with pytest.raises(errors.ReadOnlySQLError):
        read_only.ensure_read_only_sql(sql_query="SELECT NEXT VALUE FOR dbo.seq", sqlglot_dialect="tsql")


@pytest.mark.parametrize("database_type", enums.DB_TYPE_TO_SQLGLOT_DIALECT_LKUP.keys())
def test_internal_query_shapes_pass(database_type):
    """The SQL that Basejump builds itself (sampling, fuzzy filters, table pages) must keep working."""
    queries = [
        "select count(*) from sales.customers",
        "select * from sales.customers limit 50 offset 100",
        "SELECT DISTINCT LOWER(sales.customers.name) FROM sales.customers "
        "WHERE LOWER(sales.customers.name) LIKE '%acme%' LIMIT 100000",
    ]
    if database_type == enums.DatabaseType.SQL_SERVER:
        queries = [
            "select count(*) from sales.customers",
            "\nselect * from sales.customers\norder by (select null)\noffset 100 rows fetch next 50 rows only;\n",
            "SELECT DISTINCT TOP 100000 lower(sales.customers.name) from sales.customers "
            "where lower(sales.customers.name) like '%acme%'",
            "SELECT DISTINCT LOWER(sales.customers.name) FROM sales.customers LIMIT 100000",
        ]
    for sql_query in queries:
        read_only.ensure_read_only_client_sql(sql_query=sql_query, database_type=database_type)


def test_rejection_message_explains_how_to_fix():
    with pytest.raises(errors.ReadOnlySQLError) as exc_info:
        read_only.ensure_read_only_sql(sql_query="DROP TABLE t", sqlglot_dialect="postgres")
    msg = str(exc_info.value)
    assert "read-only" in msg
    assert "DROP" in msg
    assert "Rewrite it as one SELECT statement" in msg


def test_unsupported_database_type_fails_closed():
    with pytest.raises(errors.ReadOnlySQLError):
        read_only.ensure_read_only_client_sql(sql_query="SELECT 1", database_type=enums.DatabaseType.ORACLE)


# ClientQueryRunner enforcement


class _EngineMustNotBeUsed:
    def connect_db(self):
        raise AssertionError("The client database must not be connected to for rejected SQL")


def _runner(cls, sql_query: str, schemas=None, database_type=enums.DatabaseType.POSTGRES):
    runner = cls.__new__(cls)
    runner.client_conn_params = SimpleNamespace(database_type=database_type, schemas=schemas or [])
    runner.client_db = _EngineMustNotBeUsed()
    runner._sql_query = sql_query
    runner._client_engine = None
    return runner


def test_client_query_runner_returns_read_only_sql():
    runner = _runner(ClientQueryRunner, "SELECT id FROM sales.customers")
    assert runner.sql_query == "SELECT id FROM sales.customers"


def test_client_query_runner_rejects_before_connecting():
    runner = _runner(ClientQueryRunner, "DELETE FROM sales.customers")
    # run_client_query wraps most errors in SQLRunError, so accept the rejection either directly or as the cause
    with pytest.raises((errors.ReadOnlySQLError, errors.SQLRunError)) as exc_info:
        runner.run_client_query()
    error = exc_info.value
    assert isinstance(error, errors.ReadOnlySQLError) or isinstance(error.__cause__, errors.ReadOnlySQLError)


def test_client_query_recorder_rejects_before_connecting():
    recorder = _runner(ClientQueryRecorder, "SELECT 1; DROP TABLE sales.customers")
    with pytest.raises(errors.ReadOnlySQLError):
        asyncio.run(recorder.astore_query_result())


def test_client_query_runner_checks_the_rendered_jinja():
    """A jinja value can turn harmless-looking SQL into a second statement, so the rendered SQL is checked."""
    schemas = [sch.DBSchema(schema_nm="sales{{region}}", jinja_values={"region": "x; DROP TABLE sales"})]
    runner = _runner(ClientQueryRunner, "SELECT id FROM sales{{region}}.customers", schemas=schemas)
    with pytest.raises(errors.ReadOnlySQLError):
        runner.sql_query

    schemas = [sch.DBSchema(schema_nm="sales{{region}}", jinja_values={"region": "_nw"})]
    runner = _runner(ClientQueryRunner, "SELECT id FROM sales{{region}}.customers", schemas=schemas)
    assert runner.sql_query == "SELECT id FROM sales_nw.customers"


# SQL tool enforcement


def _sql_tool(schemas=None):
    tool = SQLRunnerTool.__new__(SQLRunnerTool)
    tool.sqlglot_dialect = "postgres"
    tool.schemas = schemas or []
    tool.sql_query_created = True

    async def must_not_run(*args, **kwargs):
        raise AssertionError("Rejected SQL must not be verified or run")

    tool._verify_sql_query = must_not_run
    tool._run_sql = must_not_run
    return tool


def test_sql_tool_returns_rejection_to_the_llm():
    tool = _sql_tool()
    msg = asyncio.run(tool.run_sql("WITH d AS (DELETE FROM t RETURNING *) SELECT * FROM d"))
    assert msg.startswith("Only a single read-only query can be run")
    assert tool.sql_query_created is False


def test_sql_tool_returns_parse_error_to_the_llm():
    msg = asyncio.run(_sql_tool().run_sql("SELEC id FRM t"))
    assert "could not be parsed" in msg


def test_sql_tool_checks_the_rendered_jinja():
    schemas = [sch.DBSchema(schema_nm="sales{{region}}", jinja_values={"region": "x; DROP TABLE sales"})]
    msg = asyncio.run(_sql_tool(schemas=schemas).run_sql("SELECT id FROM sales{{region}}.customers"))
    assert msg.startswith("Only a single read-only query can be run")


def test_sql_tool_passes_read_only_sql_on():
    tool = _sql_tool()
    calls = []

    async def verify(sql_query):
        calls.append(("verify", sql_query))
        return None

    async def run(sql_query):
        calls.append(("run", sql_query))
        return "ran"

    tool._verify_sql_query = verify
    tool._run_sql = run
    assert asyncio.run(tool.run_sql("SELECT id FROM t")) == "ran"
    assert calls == [("verify", "SELECT id FROM t"), ("run", "SELECT id FROM t")]


def test_sql_tool_returns_runner_rejection_to_the_llm():
    """If the deeper check in ClientQueryRunner rejects the SQL, the LLM still gets a message it can act on."""
    tool = SQLRunnerTool.__new__(SQLRunnerTool)
    tool.sql_query_created = True

    async def reject(sql_query):
        raise errors.ReadOnlySQLError("The query contains a DROP operation.")

    tool.run_ai_sql_query = reject
    msg = asyncio.run(tool._run_sql("SELECT 1"))
    assert msg.startswith("Only a single read-only query can be run")
    assert tool.sql_query_created is False


# The length limit


def _query_of_length(length: int) -> str:
    """A valid query padded with spaces to exactly the given length."""
    return "SELECT 1".ljust(length)


def test_long_query_under_the_limit_is_not_cut_or_rejected():
    values = ", ".join(f"'value_{number}'" for number in range(20_000))
    sql_query = f"SELECT id FROM sales.customers WHERE name IN ({values})"
    assert 200_000 < len(sql_query) < read_only.MAX_SQL_QUERY_CHARS
    parsed = read_only.ensure_read_only_sql(sql_query=sql_query, sqlglot_dialect="postgres")
    assert "'value_19999'" in parsed.sql(dialect="postgres")


def test_query_exactly_at_the_limit_passes():
    read_only.ensure_read_only_sql(
        sql_query=_query_of_length(read_only.MAX_SQL_QUERY_CHARS), sqlglot_dialect="postgres"
    )


def test_query_over_the_limit_is_rejected_without_being_parsed(monkeypatch):
    def must_not_parse(*args, **kwargs):
        raise AssertionError("A query over the length limit must not be parsed")

    monkeypatch.setattr(read_only.sqlglot, "parse", must_not_parse)
    monkeypatch.setattr(read_only.sqlglot, "tokenize", must_not_parse)
    with pytest.raises(errors.SQLQueryTooLongError) as exc_info:
        read_only.ensure_read_only_sql(
            sql_query=_query_of_length(read_only.MAX_SQL_QUERY_CHARS + 1), sqlglot_dialect="mysql"
        )
    message = str(exc_info.value)
    assert "1,000,001 characters long" in message
    assert "longer than 1,000,000 characters are not allowed" in message
    assert "Write a shorter query" in message
    # Not the read-only wording, which would tell the LLM to rewrite the query as one SELECT
    assert "read-only" not in message
    assert isinstance(exc_info.value, errors.ReadOnlySQLError)


def test_sql_tool_tells_the_llm_a_query_is_too_long(monkeypatch):
    monkeypatch.setattr(read_only, "MAX_SQL_QUERY_CHARS", 50)
    tool = _sql_tool()
    sql_query = _query_of_length(51)
    message = asyncio.run(tool.run_sql(sql_query))
    assert (
        message == "The SQL query is 51 characters long. Queries longer than 50 characters are not allowed, so it "
        "was not run. Write a shorter query."
    )


def test_client_query_runner_rejects_a_query_that_is_too_long_before_connecting(monkeypatch):
    monkeypatch.setattr(read_only, "MAX_SQL_QUERY_CHARS", 50)
    runner = _runner(ClientQueryRunner, sql_query=_query_of_length(51))
    with pytest.raises(errors.SQLQueryTooLongError):
        runner.run_client_query()
