"""Tests for the sample values shown to the LLM before its SQL runs.

These need no database: the client query runner is replaced with one that returns prepared results.
"""

import asyncio
import datetime
import decimal
from types import SimpleNamespace
from typing import Optional
from unittest import mock

import pytest
from sqlalchemy.engine.result import result_tuple

from basejump.core.database import utils as db_utils
from basejump.core.database.result import utils as result_utils
from basejump.core.models import schemas as sch
from basejump.core.service.agents.tools.sql import sampler as sampler_module
from basejump.core.service.agents.tools.sql.sampler import SQLSampler, format_sample_value

CUSTOMER_ROWS = [
    ("Alice Smith", "CA", 101),
    ("Bob Jones", "NY", 102),
    ("Carol White", "TX", 103),
]


def query_result_df(column_names: list[str], rows: list[tuple]) -> sch.QueryResultDF:
    """Build the result the client query runner returns for these rows."""
    row_type = result_tuple(column_names)
    return result_utils.get_output_df(query_result=[row_type(row) for row in rows], sql_query="SELECT 1")


class FakeQueryRunner:
    """Stands in for ClientQueryRunner, returning the prepared result for the table in the FROM clause."""

    def __init__(self, results: dict[str, sch.QueryResultDF], queries: list[str]):
        self.results = results
        self.queries = queries

    def __call__(self, client_conn_params, sql_query: str):
        self.queries.append(sql_query)
        table = sql_query.split(" FROM ")[1].split(" ")[0]
        result = self.results[table]

        class Runner:
            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc_val, exc_tb):
                return None

            async def arun_client_query(self):
                return result

        return Runner()


def run_samples(
    columns: list[sch.DBColumn], results: dict[str, sch.QueryResultDF], queries: Optional[list[str]] = None
) -> str:
    queries = [] if queries is None else queries
    sampler = SQLSampler(sqlglot_dialect="postgres", conn_params=SimpleNamespace())  # type: ignore[arg-type]
    with mock.patch.object(sampler_module, "ClientQueryRunner", FakeQueryRunner(results=results, queries=queries)):
        return asyncio.run(sampler.get_column_sample_values(columns=columns))


def parse_samples(sample_str: str) -> dict[str, str]:
    """Turn the prompt text back into {column: values}."""
    samples = {}
    lines = [line.strip() for line in sample_str.splitlines() if line.strip()]
    for column_line, values_line in zip(lines[::2], lines[1::2]):
        assert column_line.startswith("Column: ")
        assert values_line.startswith("Values:")
        samples[column_line.removeprefix("Column: ")] = values_line.removeprefix("Values:").strip()
    return samples


def customer_col(column_name: str) -> sch.DBColumn:
    return sch.DBColumn(column_name=column_name, table_name="customers", schema_name="sales")


def test_each_column_gets_its_own_values():
    results = {"sales.customers": query_result_df(["name", "state", "customer_id"], CUSTOMER_ROWS)}
    queries: list[str] = []
    samples = parse_samples(
        run_samples(
            columns=[customer_col("name"), customer_col("state"), customer_col("customer_id")],
            results=results,
            queries=queries,
        )
    )
    assert samples == {
        "sales.customers.name": "Alice Smith, Bob Jones, Carol White",
        "sales.customers.state": "CA, NY, TX",
        "sales.customers.customer_id": "101, 102, 103",
    }
    assert queries == ["SELECT name, state, customer_id FROM sales.customers LIMIT 5"]


def test_single_column():
    results = {"sales.customers": query_result_df(["state"], [("CA",), ("NY",)])}
    samples = parse_samples(run_samples(columns=[customer_col("state")], results=results))
    assert samples == {"sales.customers.state": "CA, NY"}


def test_columns_from_several_tables():
    results = {
        "sales.customers": query_result_df(["name", "state"], [row[:2] for row in CUSTOMER_ROWS]),
        "sales.orders": query_result_df(["status", "amount"], [("shipped", 9.5), ("returned", 12)]),
    }
    columns = [
        customer_col("name"),
        sch.DBColumn(column_name="status", table_name="orders", schema_name="sales"),
        customer_col("state"),
        sch.DBColumn(column_name="amount", table_name="orders", schema_name="sales"),
    ]
    samples = parse_samples(run_samples(columns=columns, results=results))
    assert samples == {
        "sales.customers.name": "Alice Smith, Bob Jones, Carol White",
        "sales.customers.state": "CA, NY, TX",
        "sales.orders.status": "shipped, returned",
        "sales.orders.amount": "9.5, 12.0",
    }


def test_result_column_names_in_another_case_keep_the_requested_names():
    # Snowflake returns unquoted names in upper case
    results = {"sales.customers": query_result_df(["NAME", "STATE"], [row[:2] for row in CUSTOMER_ROWS])}
    samples = parse_samples(run_samples(columns=[customer_col("name"), customer_col("state")], results=results))
    assert samples == {
        "sales.customers.name": "Alice Smith, Bob Jones, Carol White",
        "sales.customers.state": "CA, NY, TX",
    }


def test_repeated_column_is_sampled_once():
    results = {"sales.customers": query_result_df(["name", "state"], [row[:2] for row in CUSTOMER_ROWS])}
    queries: list[str] = []
    columns = [customer_col("name"), customer_col("state"), customer_col("name")]
    samples = parse_samples(run_samples(columns=columns, results=results, queries=queries))
    assert samples == {
        "sales.customers.name": "Alice Smith, Bob Jones, Carol White",
        "sales.customers.state": "CA, NY, TX",
    }
    assert queries == ["SELECT name, state FROM sales.customers LIMIT 5"]


def test_duplicate_result_column_names_are_matched_by_position():
    results = {"sales.customers": query_result_df(["state", "state"], [("CA", "California"), ("NY", "New York")])}
    columns = [customer_col("state"), customer_col("STATE")]
    samples = parse_samples(run_samples(columns=columns, results=results))
    assert samples == {
        "sales.customers.state": "CA, NY",
        "sales.customers.STATE": "California, New York",
    }


def test_empty_table_shows_nothing():
    results = {"sales.customers": query_result_df(["name", "state"], [])}
    assert run_samples(columns=[customer_col("name"), customer_col("state")], results=results) == ""


def test_result_with_unexpected_column_count_is_skipped():
    results = {"sales.customers": query_result_df(["name"], [("Alice Smith",)])}
    assert run_samples(columns=[customer_col("name"), customer_col("state")], results=results) == ""


def test_nulls_are_shown_as_null():
    rows = [("Alice Smith", None, 1.5), (None, "NY", None)]
    results = {"sales.customers": query_result_df(["name", "state", "balance"], rows)}
    columns = [customer_col("name"), customer_col("state"), customer_col("balance")]
    samples = parse_samples(run_samples(columns=columns, results=results))
    assert samples == {
        "sales.customers.name": "Alice Smith, NULL",
        "sales.customers.state": "NULL, NY",
        "sales.customers.balance": "1.5, NULL",
    }


def test_table_without_schema():
    results = {"customers": query_result_df(["name", "state"], [row[:2] for row in CUSTOMER_ROWS])}
    columns = [
        sch.DBColumn(column_name="name", table_name="customers"),
        sch.DBColumn(column_name="state", table_name="customers"),
    ]
    samples = parse_samples(run_samples(columns=columns, results=results))
    assert samples == {"customers.name": "Alice Smith, Bob Jones, Carol White", "customers.state": "CA, NY, TX"}


def test_query_errors_propagate():
    class FailingRunner(FakeQueryRunner):
        def __call__(self, client_conn_params, sql_query: str):
            raise RuntimeError("connection refused")

    sampler = SQLSampler(sqlglot_dialect="postgres", conn_params=SimpleNamespace())  # type: ignore[arg-type]
    with mock.patch.object(sampler_module, "ClientQueryRunner", FailingRunner(results={}, queries=[])):
        with pytest.raises(RuntimeError, match="connection refused"):
            asyncio.run(sampler.get_column_sample_values(columns=[customer_col("name")]))


@pytest.mark.parametrize(
    "value,expected",
    [
        (None, "NULL"),
        (float("nan"), "NULL"),
        ("None", "None"),
        ("", ""),
        (0, "0"),
        (False, "False"),
        (decimal.Decimal("1.50"), "1.50"),
        (datetime.date(2024, 1, 31), "2024-01-31"),
        ([1, 2], "[1, 2]"),
    ],
)
def test_format_sample_value(value, expected):
    assert format_sample_value(value=value) == expected


# Prompt text built from a SQL query


def test_select_sample_values_with_functions_and_aliases():
    sql_query = (
        "SELECT UPPER(c.name) AS customer_name, c.state AS st, COUNT(o.order_id) AS order_ct "
        "FROM sales.customers c JOIN sales.orders o ON o.customer_id = c.customer_id "
        "WHERE c.state = 'CA' GROUP BY UPPER(c.name), c.state"
    )
    results = {
        "sales.customers": query_result_df(["name", "state", "customer_id"], CUSTOMER_ROWS),
        "sales.orders": query_result_df(["order_id", "customer_id"], [(9001, 101), (9002, 102)]),
    }
    queries: list[str] = []
    sampler = SQLSampler(sqlglot_dialect="postgres", conn_params=SimpleNamespace())  # type: ignore[arg-type]
    with mock.patch.object(sampler_module, "ClientQueryRunner", FakeQueryRunner(results=results, queries=queries)):
        columns, sample_str = asyncio.run(sampler.get_select_sample_values(sql_query=sql_query))
    assert columns is not None and sample_str is not None
    samples = parse_samples(sample_str)
    assert set(samples) == set(columns)
    assert samples["sales.customers.name"] == "Alice Smith, Bob Jones, Carol White"
    assert samples["sales.customers.state"] == "CA, NY, TX"
    assert samples["sales.customers.customer_id"] == "101, 102, 103"
    assert samples["sales.orders.order_id"] == "9001, 9002"
    assert samples["sales.orders.customer_id"] == "101, 102"
    # The sample queries select the underlying columns, not the expressions or aliases of the original query
    for query in queries:
        assert "UPPER" not in query and "customer_name" not in query and "COUNT" not in query


def test_where_clause_sample_values():
    sql_query = "SELECT c.name FROM sales.customers c WHERE c.state = 'California'"
    results = {"sales.customers": query_result_df(["state"], [("CA",), ("NY",)])}
    sampler = SQLSampler(sqlglot_dialect="postgres", conn_params=SimpleNamespace())  # type: ignore[arg-type]
    with mock.patch.object(sampler_module, "ClientQueryRunner", FakeQueryRunner(results=results, queries=[])):
        sample_str = asyncio.run(sampler.get_where_clause_sample_values(sql_query=sql_query))
    assert sample_str is not None
    assert "Column: sales.customers.state\n    Values: CA, NY" in sample_str


# get_query_column_values with a column position


def test_column_values_default_is_first_column():
    result = query_result_df(["state"], [("CA",), ("NY",), ("CA",)])
    assert db_utils.get_query_column_values(query_result=result) == ["CA", "NY", "CA"]


def test_column_values_by_position():
    result = query_result_df(["name", "state", "customer_id"], CUSTOMER_ROWS)
    assert db_utils.get_query_column_values(query_result=result, column_index=1) == ["CA", "NY", "TX"]
    assert db_utils.get_query_column_values(query_result=result, column_index=2) == [101, 102, 103]


def test_column_values_position_past_last_column_raises():
    result = query_result_df(["name"], [("Alice Smith",)])
    with pytest.raises(IndexError):
        db_utils.get_query_column_values(query_result=result, column_index=1)


def test_column_values_empty_result_any_position():
    result = query_result_df(["name", "state"], [])
    assert db_utils.get_query_column_values(query_result=result, column_index=1) == []


# The columns a query reads


def column_strs(columns: list[sch.DBColumn]) -> list[str]:
    return [db_utils.get_column_str(column) for column in columns]


def sampler(dialect: str = "postgres") -> SQLSampler:
    return SQLSampler(sqlglot_dialect=dialect, conn_params=SimpleNamespace())  # type: ignore[arg-type]


def test_query_columns_are_traced_through_aliases_ctes_and_subqueries():
    sql_query = """
        WITH recent AS (SELECT o.customer_id, o.amount AS amt FROM sales.orders o WHERE o.status = 'open')
        SELECT c.name, SUM(r.amt) FROM sales.customers c
        JOIN recent r ON r.customer_id = c.customer_id
        WHERE c.state IN (SELECT state FROM sales.regions WHERE region = 'West')
        GROUP BY c.name
    """
    assert column_strs(sampler().get_query_columns(sql_query)) == [
        "sales.orders.customer_id",
        "sales.orders.amount",
        "sales.orders.status",
        "sales.regions.state",
        "sales.regions.region",
        "sales.customers.name",
        "sales.customers.customer_id",
        "sales.customers.state",
    ]


def test_where_clause_columns():
    sql_query = (
        "SELECT c.name FROM sales.customers c JOIN sales.orders o ON o.customer_id = c.customer_id "
        "WHERE LOWER(c.state) = 'ca' AND CAST(o.amount AS INT) > 5 AND c.state <> 'NY'"
    )
    assert column_strs(sampler().get_where_clause_columns(sql_query)) == [
        "sales.customers.state",
        "sales.orders.amount",
    ]


def test_columns_of_a_query_without_a_where_clause():
    assert sampler().get_where_clause_columns("SELECT name FROM customers") == []
    assert column_strs(sampler().get_query_columns("SELECT name FROM customers")) == ["customers.name"]


def test_columns_keep_the_spelling_of_the_query():
    assert column_strs(sampler("snowflake").get_query_columns('SELECT "Name", state FROM Sales.Customers')) == [
        "Sales.Customers.Name",
        "Sales.Customers.state",
    ]


@pytest.mark.parametrize("sql_query", ["SELEC name FRM customers", "SELECT 1; SELECT 2", ""])
def test_queries_that_cannot_be_analysed_have_no_columns(sql_query):
    assert sampler().get_query_columns(sql_query) == []
    assert sampler().get_where_clause_columns(sql_query) == []
    assert asyncio.run(sampler().get_select_sample_values(sql_query)) == (None, None)
