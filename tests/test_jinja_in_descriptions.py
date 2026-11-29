"""Table and column metadata that happens to contain jinja syntax must reach the AI unchanged.

The table retrieval tool renders the jinja in templated schema names (such as {{ env }}.orders) before showing the
tables to the AI. Descriptions, distinct values and other metadata come from users, the database's own comments,
dbt or the AI, so any of them may contain {{ or {% without being a template. These tests need no Postgres, Redis or
LLM: the vector search is replaced with fixed table info. Run them with --noconftest.
"""

import re
from types import SimpleNamespace
from typing import Optional
from unittest import mock

import pytest

from basejump.core.database.manager import TableManager
from basejump.core.models import constants
from basejump.core.models import schemas as sch
from basejump.core.service.agents.tools.sql.retriever import TableRetrieverTool


def make_table_info(schema_nm: str, description: str, distinct_value: str = "a") -> str:
    table = sch.SQLTable(
        table_name=f"{schema_nm}.orders",
        full_table_name=f"{schema_nm}.orders",
        table_schema=schema_nm,
        context_str=description,
        columns=[
            sch.SQLTableColumn(
                column_name="customer_id",
                column_type="INTEGER",
                description=description,
                foreign_key_table_name=f"{schema_nm}.customers",
                foreign_key_column_name="id",
                distinct_values=[distinct_value],
            )
        ],
    )
    return TableManager.format_table_info(table)


def make_tool(schemas: list[sch.DBSchema]) -> TableRetrieverTool:
    tool = object.__new__(TableRetrieverTool)
    tool.schemas = schemas
    tool.verbose = False
    tool.llm = mock.MagicMock()
    tool.client_conn_params = SimpleNamespace(database_type=SimpleNamespace(value="postgres"))
    tool.conn_id = 1
    tool.db_id = 1
    tool.use_docs = False
    tool.sql_retriever = None
    return tool


async def get_tables_prompt(schemas: list[sch.DBSchema], table_info: str) -> str:
    tool = make_tool(schemas)
    with (
        mock.patch.object(TableRetrieverTool, "use_sub_questions", mock.AsyncMock(return_value=[])),
        mock.patch.object(TableRetrieverTool, "get_sql_tables_helper", mock.AsyncMock(return_value=[table_info])),
        mock.patch("basejump.core.service.agents.tools.utils.update_llm_tokens", mock.AsyncMock()),
    ):
        return await tool.get_sql_tables(inquiry="How many orders are there?")


JINJA_DESCRIPTIONS = [
    'Documented in {{ doc("orders") }}',
    "Placeholder {{ customer_name }} filled in by the app",
    "Template tag {% if x %} left open",
    "A comment marker {# like this",
    "Braces {{}} with nothing inside",
]


@pytest.mark.parametrize("description", JINJA_DESCRIPTIONS)
async def test_jinja_in_description_without_templated_schema(description: str):
    table_info = make_table_info("public", description)
    prompt = await get_tables_prompt([sch.DBSchema(schema_nm="public")], table_info)
    assert table_info in prompt


@pytest.mark.parametrize("description", JINJA_DESCRIPTIONS)
async def test_jinja_in_description_with_templated_schema(description: str):
    schema = sch.DBSchema(schema_nm="{{ env }}", jinja_values={"env": "prod"})
    table_info = make_table_info("{{ env }}", description)
    prompt = await get_tables_prompt([schema], table_info)
    assert "{{ env }}" not in prompt
    assert "prod.orders" in prompt
    assert "prod.customers" in prompt
    assert table_info.replace("{{ env }}", "prod") in prompt
    assert description in prompt


async def test_jinja_in_distinct_values_is_kept():
    schema = sch.DBSchema(schema_nm="sales_{{ region }}", jinja_values={"region": "nw"})
    table_info = make_table_info("sales_{{ region }}", "Orders", distinct_value="{{ weird value }}")
    prompt = await get_tables_prompt([schema], table_info)
    assert table_info.replace("sales_{{ region }}", "sales_nw") in prompt
    assert "- '{{ weird value }}'" in prompt


async def test_markup_characters_are_not_escaped():
    schema = sch.DBSchema(schema_nm="{{ env }}", jinja_values={"env": "prod"})
    description = "Customer's orders & returns <net>"
    table_info = make_table_info("{{ env }}", description)
    prompt = await get_tables_prompt([schema], table_info)
    assert table_info.replace("{{ env }}", "prod") in prompt


async def test_schema_name_folded_over_lines_is_rendered():
    schema = sch.DBSchema(schema_nm="{{ env }}", jinja_values={"env": "prod"})
    table_info = "table_name: '{{\n    env }}.orders'\n"
    prompt = await get_tables_prompt([schema], table_info)
    assert "table_name: 'prod.orders'" in prompt


@pytest.mark.parametrize("jinja_values", [None, {}])
async def test_templated_schema_without_values_is_still_unresolved(jinja_values: Optional[dict]):
    schema = sch.DBSchema(schema_nm="{{ env }}", jinja_values=jinja_values, schema_nm_rendered="prod")
    with pytest.raises(Exception, match=re.escape(constants.UNRESOLVED_JINJA)):
        await get_tables_prompt([schema], make_table_info("{{ env }}", "Orders"))


async def test_templated_schema_missing_a_variable_is_unresolved():
    schema = sch.DBSchema(schema_nm="{{ env }}_{{ region }}", jinja_values={"env": "prod"})
    with pytest.raises(Exception, match=re.escape(constants.UNRESOLVED_JINJA)):
        await get_tables_prompt([schema], make_table_info("{{ env }}_{{ region }}", "Orders"))


async def test_several_templated_schemas_each_use_their_own_values():
    schemas = [
        sch.DBSchema(schema_nm="{{ env }}", jinja_values={"env": "prod"}),
        sch.DBSchema(schema_nm="geo{{ region }}", jinja_values={"region": "_nw"}),
    ]
    table_info = make_table_info("{{ env }}", "Orders") + make_table_info("geo{{ region }}", "Regional {{ x }}")
    prompt = await get_tables_prompt(schemas, table_info)
    assert table_info.replace("{{ env }}", "prod").replace("geo{{ region }}", "geo_nw") in prompt
    assert "Regional {{ x }}" in prompt
