# mypy: disable-error-code="arg-type"
"""WHERE clause filter values are compared with the database values as literal text, with % as the only wildcard.

These tests need no database or LLM. Run them with --noconftest.
"""

import datetime
import decimal

import pytest

from basejump.core.models import schemas as sch
from basejump.core.service.agents.tools.sql.validator import SQLValidator

# More than 15 database values makes the validator allow % wildcards instead of requiring an exact match
FILLER_VALUES = [f"filler value {i}" for i in range(20)]


def filter_feedback(filters: list[str], db_values: list) -> str:
    """The feedback for the LLM: empty when every filter matches a database value."""
    validator = SQLValidator.__new__(SQLValidator)  # the comparison uses no validator state
    column = sch.DBColumn(column_name="title", table_name="jobs", schema_name="public", filters=filters)
    db_column = sch.DBColumn(
        column_name="title", table_name="jobs", schema_name="public", filters=db_values + FILLER_VALUES
    )
    return validator._compare_column_filters(llm_feedback="", column=column, db_column=db_column)


def matches(filter_value: str, db_value) -> bool:
    return filter_feedback(filters=[filter_value], db_values=[db_value]) == ""


@pytest.mark.parametrize(
    "value",
    ["C++ (Senior)", "R&D [EMEA]", "a.b", "50* off", "what?", "a|b", "back\\slash", "{2}", "^start$", "(unclosed"],
)
def test_filter_with_regex_characters_matches_the_same_database_value(value):
    assert matches(value, value)


@pytest.mark.parametrize(
    "filter_value, db_value",
    [("a.b", "axb"), ("a|b", "a"), ("ab*", "abbb"), ("[abc]", "a"), ("C++", "CCC"), ("a?", ""), ("\\d", "5")],
)
def test_regex_characters_in_a_filter_are_not_wildcards(filter_value, db_value):
    assert not matches(filter_value, db_value)


@pytest.mark.parametrize(
    "filter_value, db_value",
    [
        ("%Senior%", "C++ (Senior) Engineer"),
        ("C++%", "C++ (Senior)"),
        ("%(Senior)", "C++ (Senior)"),
        ("C++%(Senior)", "C++ (Senior)"),
        ("C++ (Senior)%", "C++ (Senior)"),
        ("%", "anything"),
        ("%%", ""),
        ("line%two", "line one\nline two"),
    ],
)
def test_percent_matches_any_run_of_characters(filter_value, db_value):
    assert matches(filter_value, db_value)


@pytest.mark.parametrize(
    "filter_value, db_value",
    [("%Senior", "Senior Engineer"), ("Senior%", "A Senior"), ("C++%x", "C++ (Senior)"), ("a%b", "a.c")],
)
def test_percent_filter_still_has_to_match_the_whole_value(filter_value, db_value):
    assert not matches(filter_value, db_value)


def test_matching_is_case_sensitive():
    assert not matches("c++ (senior)", "C++ (Senior)")
    assert not matches("%senior%", "C++ (Senior)")


def test_underscore_is_literal():
    assert matches("a_b", "a_b")
    assert not matches("a_b", "axb")


@pytest.mark.parametrize(
    "filter_value, db_value",
    [
        ("42", 42),
        ("4%", 42),
        ("19.99", decimal.Decimal("19.99")),
        ("2024-01-31", datetime.date(2024, 1, 31)),
        ("2024-01-%", datetime.date(2024, 1, 31)),
    ],
)
def test_non_string_database_values_are_compared_as_text(filter_value, db_value):
    assert matches(filter_value, db_value)


@pytest.mark.parametrize("filter_value", ["None", "N%e", "null", ""])
def test_null_database_value_matches_no_filter(filter_value):
    assert "did not match any values" in filter_feedback(filters=[filter_value], db_values=[None])


def test_mismatch_feedback_lists_the_database_values():
    feedback = filter_feedback(filters=["C++ (Junior)"], db_values=["C++ (Senior)", 7, None])
    assert "public.jobs.title" in feedback or "title" in feedback
    assert "'C++ (Senior)'" in feedback


def test_every_filter_of_an_in_list_has_to_match():
    db_values = ["C++ (Senior)", "C# (Junior)"]
    assert filter_feedback(filters=["C++ (Senior)", "C# (Junior)"], db_values=db_values) == ""
    assert filter_feedback(filters=["C++ (Senior)", "C# (Staff)"], db_values=db_values) != ""
