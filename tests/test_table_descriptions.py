"""Regression tests for descriptions in indexed table information."""

import pytest
from ruamel.yaml import YAML

from basejump.core.database.manager import TableManager
from basejump.core.models.schemas import SQLTable


@pytest.mark.parametrize(
    ("context", "comment", "expected"),
    [
        (None, "Database comment", "Database comment"),
        ("User context", None, "User context"),
        ("User context", "Database comment", "User context\nDatabase comment"),
        ("Same description", "Same description", "Same description"),
        (None, None, None),
    ],
)
def test_table_descriptions_in_formatted_info(context, comment, expected):
    table = SQLTable(
        table_name="orders",
        full_table_name="sales.orders",
        context_str=context,
        description=comment,
    )
    info = YAML(typ="safe").load(TableManager.format_table_info(table))
    assert info.get("description") == expected
    assert "context_str" not in info
