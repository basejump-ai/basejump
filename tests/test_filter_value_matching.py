"""WHERE clause filter values are checked against the values in the client database before the SQL runs.

The client database is replaced with prepared values, so these need no database or LLM. Run them with --noconftest.
"""

import asyncio
import datetime
from collections.abc import Callable
from types import SimpleNamespace
from typing import Optional
from unittest import mock

import pytest
from sql_guardrails import Column, Schema, Table
from sqlalchemy.engine.result import result_tuple

from basejump.core.database.result import utils as result_utils
from basejump.core.models import errors
from basejump.core.service.agents.tools.sql import guardrails as guardrails_module
from basejump.core.service.agents.tools.sql.guardrails import SQLGuardrails

JOBS = Table(
    name="jobs",
    schema="public",
    columns=(
        Column("id", "INTEGER"),
        Column("title", "VARCHAR(100)"),
        Column("level", "TEXT"),
        Column("Team", "VARCHAR(50)", case_sensitive=True),
        Column("posted", "DATE"),
        Column("status", "VARCHAR(20)", values=("open", "closed")),
        Column("note"),
    ),
)
TITLES = ["C++ (Senior)", "C# (Junior)", "Data Engineer", None]


class FakeClientDB:
    """Stands in for ClientQueryRunner: answers each query with values(sql) and records the queries."""

    def __init__(self, values: Callable[[str], list]):
        self.values = values
        self.queries: list[str] = []

    def __call__(self, client_conn_params, sql_query: str):
        self.queries.append(sql_query)
        values = self.values(sql_query)

        class Runner:
            async def __aenter__(self):
                return self

            async def __aexit__(self, exc_type, exc_val, exc_tb):
                return None

            async def arun_client_query(self):
                row_type = result_tuple(["value"])
                return result_utils.get_output_df(query_result=[row_type((v,)) for v in values], sql_query=sql_query)

        return Runner()


def like(value: str, pattern: str) -> bool:
    """What the database does for LOWER(column) LIKE pattern."""
    import re

    regex = "".join(".*" if char == "%" else "." if char == "_" else re.escape(char) for char in pattern)
    return re.fullmatch(regex, value.lower(), flags=re.DOTALL) is not None


def database(column_values: list) -> Callable[[str], list]:
    """A database whose searched column holds column_values: a LIKE search returns the matching ones."""

    def values(sql_query: str) -> list:
        patterns = [part.split("'")[1] for part in sql_query.split(" LIKE ")[1:]]
        if not patterns:
            return column_values
        return [v for v in column_values if v is not None and any(like(str(v), p) for p in patterns)]

    return values


def verify(
    sql_query: str,
    column_values: Optional[list] = None,
    dialect: str = "postgres",
    db: Optional[FakeClientDB] = None,
    notifications: Optional[list] = None,
) -> Optional[str]:
    db = db or FakeClientDB(database(TITLES if column_values is None else column_values))
    guard = SQLGuardrails(
        db=None,  # type: ignore[arg-type]
        sqlglot_dialect=dialect,
        conn_id=1,
        schemas=[],
        conn_params=SimpleNamespace(),  # type: ignore[arg-type]
    )
    guard._schema = Schema(tables=(JOBS,))

    async def before_fetch():
        if notifications is not None:
            notifications.append("Verifying query filters...")

    with mock.patch.object(guardrails_module, "ClientQueryRunner", db):
        return asyncio.run(guard.verify_filter_values(sql_query, before_fetch=before_fetch))


def title_filter(condition: str) -> str:
    return f"SELECT id FROM public.jobs WHERE {condition}"


# Matching


@pytest.mark.parametrize(
    "condition",
    [
        "title = 'C++ (Senior)'",
        "title IN ('C++ (Senior)', 'C# (Junior)')",
        "title LIKE '%Senior%'",
        "title LIKE 'C++%'",
        "title LIKE 'Data_Engineer'",
        "LOWER(title) = 'data engineer'",
        "UPPER(title) LIKE '%ENGINEER'",
        "title ILIKE '%engineer%'",
        "CAST(title AS VARCHAR) = 'Data Engineer'",
        "title <> 'C# (Junior)'",
    ],
)
def test_filter_matching_a_database_value_passes(condition):
    assert verify(title_filter(condition)) is None


@pytest.mark.parametrize("value", ["C++ (Senior)", "R&D [EMEA]", "a.b", "50* off", "what?", "a|b", "back\\slash"])
def test_filter_with_regex_characters_matches_the_same_database_value(value):
    assert verify(title_filter(f"title = '{value}'"), column_values=[value]) is None


@pytest.mark.parametrize(
    "condition, value",
    [("title = 'a.b'", "axb"), ("title = 'a|b'", "a"), ("title = 'ab*'", "abbb"), ("title = 'C++'", "CCC")],
)
def test_regex_characters_are_not_wildcards(condition, value):
    assert verify(title_filter(condition), column_values=[value]) is not None


def test_percent_in_an_equality_is_a_literal_character():
    # Only LIKE treats % as a wildcard
    assert verify(title_filter("title = 'C++%'")) is not None
    assert verify(title_filter("title LIKE 'C++%'")) is None


def test_like_pattern_still_has_to_match_the_whole_value():
    assert verify(title_filter("title LIKE 'Senior%'")) is not None


def test_matching_is_case_sensitive_in_postgres():
    assert verify(title_filter("title = 'data engineer'")) is not None


def test_matching_ignores_case_in_sql_server():
    assert verify(title_filter("title = 'data engineer'"), dialect="tsql") is None


def test_null_database_value_matches_no_filter():
    assert verify(title_filter("title = 'None'"), column_values=["None ", None, "Other"]) is not None


def test_every_value_of_an_in_list_has_to_match():
    feedback = verify(title_filter("title IN ('C++ (Senior)', 'C# (Staff)')"))
    assert feedback is not None
    assert "'C# (Staff)'" in feedback
    assert "'C++ (Senior)', which" not in feedback


# Feedback


def test_mismatch_feedback_names_the_column_and_suggests_values():
    feedback = verify(title_filter("title = 'C++ (Junior)'"))
    assert feedback is not None
    assert feedback.startswith("The SQL query has 1 problem.")
    assert "`public.jobs.title`" in feedback
    assert "'C++ (Junior)'" in feedback
    assert "did you mean 'C# (Junior)'?" in feedback


def test_when_nothing_resembles_the_filter_a_sample_of_values_is_shown():
    db = FakeClientDB(database(TITLES))
    feedback = verify(title_filter("title = 'Plumber'"), db=db)
    assert feedback is not None
    assert "'Data Engineer'" in feedback and "'C# (Junior)'" in feedback
    assert len(db.queries) == 2
    assert "LIKE" not in db.queries[1]


def test_values_stored_in_the_index_are_used_without_querying_the_database():
    db = FakeClientDB(database(TITLES))
    feedback = verify(title_filter("status = 'opne'"), db=db)
    assert feedback is not None and "'open'" in feedback
    assert db.queries == []
    assert verify(title_filter("status = 'open'"), db=db) is None


# What is not checked


@pytest.mark.parametrize(
    "condition",
    [
        "id = 5",
        "posted = '2024-01-31'",
        "CAST(id AS TEXT) = '5'",
        "CAST(title AS DATE) = '2024-01-31'",
        "DATE(title) = '2024-01-31'",
        "COALESCE(title, '') = 'x'",
        "title > 'M'",
        "title IS NULL",
        "title = level",
    ],
)
def test_comparisons_that_cannot_be_grounded_are_skipped_without_querying(condition):
    db = FakeClientDB(database(TITLES))
    notifications: list = []
    assert verify(title_filter(condition), db=db, notifications=notifications) is None
    assert db.queries == []
    assert notifications == []


def test_column_without_a_type_is_checked():
    assert verify(title_filter("note = 'x'"), column_values=["y"]) is not None


def test_too_many_matching_values_skips_the_column():
    with mock.patch.object(guardrails_module, "MAX_MATCHING_VALUES", 2):
        assert verify(title_filter("title = 'Nope'"), column_values=["Nope 1", "Nope 2", "Nope 3"]) is None


# Fetching


def test_the_thought_message_is_sent_once_before_fetching():
    notifications: list = []
    verify(title_filter("title = 'a' AND level = 'b'"), notifications=notifications)
    assert notifications == ["Verifying query filters..."]


def test_search_queries():
    db = FakeClientDB(database(TITLES))
    verify(title_filter("title IN ('C++ (Senior)', 'Acme, Inc.')"), db=db)
    assert db.queries == [
        "SELECT DISTINCT title FROM public.jobs WHERE LOWER(title) LIKE '%c%senior%' OR LOWER(title) LIKE "
        "'%acme%inc%' LIMIT 100001"
    ]


def test_search_queries_quote_case_sensitive_names_and_use_top_in_sql_server():
    db = FakeClientDB(database(["Data"]))
    verify(title_filter("\"Team\" = 'Data'"), db=db)
    assert db.queries == ['SELECT DISTINCT "Team" FROM public.jobs WHERE LOWER("Team") LIKE \'%data%\' LIMIT 100001']

    db = FakeClientDB(database(["Data"]))
    verify(title_filter("title = 'Data'"), db=db, dialect="tsql")
    assert db.queries == ["SELECT DISTINCT TOP 100001 title FROM public.jobs WHERE LOWER(title) LIKE '%data%'"]


def test_a_failed_fetch_leaves_the_columns_unverified():
    def fail(sql_query: str) -> list:
        raise RuntimeError("connection refused")

    with pytest.raises(errors.UnverifiedColumns):
        verify(title_filter("title = 'x'"), db=FakeClientDB(fail))


def test_a_column_without_values_leaves_the_columns_unverified():
    with pytest.raises(errors.UnverifiedColumns):
        verify(title_filter("title = 'x'"), column_values=[None])


def test_non_string_database_values_are_compared_as_text():
    # A text column can come back with other types, for example from a driver that converts them
    assert verify(title_filter("note = '2024-01-31'"), column_values=[datetime.date(2024, 1, 31)]) is None
