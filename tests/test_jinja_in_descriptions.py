"""Table and column metadata that happens to contain jinja syntax must reach the AI unchanged.

The table retrieval tool renders the jinja in templated schema names (such as {{ env }}.orders) before showing the
tables to the AI. Descriptions, distinct values and other metadata come from users, the database's own comments,
dbt or the AI, so any of them may contain {{ or {% without being a template. These tests need no Postgres, Redis or
LLM: the vector search is replaced with fixed table info. Run them with --noconftest.
"""

import re
from types import SimpleNamespace
from typing import Optional, Union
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


async def get_tables_prompt(schemas: list[sch.DBSchema], table_info: Union[str, list[str]]) -> str:
    """The prompt for the retrieved tables, given the info of one table or of each of several"""
    tables = [table_info] if isinstance(table_info, str) else table_info
    tool = make_tool(schemas)
    with (
        mock.patch.object(TableRetrieverTool, "use_sub_questions", mock.AsyncMock(return_value=[])),
        mock.patch.object(TableRetrieverTool, "get_sql_tables_helper", mock.AsyncMock(return_value=tables)),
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
    tables = [make_table_info("{{ env }}", "Orders"), make_table_info("geo{{ region }}", "Regional {{ x }}")]
    prompt = await get_tables_prompt(schemas, tables)
    assert tables[0].replace("{{ env }}", "prod") in prompt
    assert tables[1].replace("geo{{ region }}", "geo_nw") in prompt
    assert "Regional {{ x }}" in prompt


async def test_schema_name_stored_with_other_spacing_is_rendered():
    schema = sch.DBSchema(schema_nm="{{ env }}_{{ region }}", jinja_values={"env": "prod", "region": "nw"})
    table_info = make_table_info("{{env}}_{{  region}}", "Orders")
    prompt = await get_tables_prompt([schema], table_info)
    assert "{{" not in prompt
    assert table_info.replace("{{env}}_{{  region}}", "prod_nw") in prompt


async def test_templated_table_name_of_no_schema_is_unresolved():
    schema = sch.DBSchema(schema_nm="public")
    with pytest.raises(Exception, match=re.escape(constants.UNRESOLVED_JINJA)):
        await get_tables_prompt([schema], make_table_info("{{ env }}", "Orders"))


async def test_templated_foreign_key_table_name_of_no_schema_is_unresolved():
    schema = sch.DBSchema(schema_nm="public")
    table_info = make_table_info("public", "Orders").replace("public.customers", "'{{ env }}.customers'")
    assert "foreign_key_table_name: '{{ env }}.customers'" in table_info
    with pytest.raises(Exception, match=re.escape(constants.UNRESOLVED_JINJA)):
        await get_tables_prompt([schema], table_info)


async def test_schema_templated_with_block_tags_is_rendered():
    schema_nm = "{% if prod %}p{% else %}d{% endif %}_x"
    schema = sch.DBSchema(schema_nm=schema_nm, jinja_values={"prod": "1"})
    table_info = make_table_info(schema_nm, "Orders")
    prompt = await get_tables_prompt([schema], table_info)
    assert "{%" not in prompt
    assert table_info.replace(schema_nm, "p_x") in prompt


async def test_schema_that_handles_its_missing_variable_is_rendered():
    schema_nm = "{{ env }}{{ suffix | default('_v1') }}"
    schema = sch.DBSchema(schema_nm=schema_nm, jinja_values={"env": "prod"})
    prompt = await get_tables_prompt([schema], make_table_info(schema_nm, "Orders"))
    assert "{{" not in prompt
    assert "prod_v1.orders" in prompt
    assert "prod_v1.customers" in prompt


async def test_schema_name_that_yaml_escapes_is_rendered():
    schema_nm = """{{ a | default('x') }}_{{ b | default("y") }}"""
    schema = sch.DBSchema(schema_nm=schema_nm, jinja_values={"a": "p", "b": "q"})
    table_info = make_table_info(schema_nm, "Orders")
    # The name is not in the table info as it is written in the schema
    assert schema_nm not in table_info
    prompt = await get_tables_prompt([schema], table_info)
    assert "{{" not in prompt
    assert 'table_name: "p_q.orders"' in prompt
    assert 'foreign_key_table_name: "p_q.customers"' in prompt


@pytest.mark.parametrize("schema_nm", ["raw_{{", "raw_{% if", "{{ env"])
async def test_schema_name_that_is_not_a_valid_template_is_kept(schema_nm: str):
    schema = sch.DBSchema(schema_nm=schema_nm)
    table_info = make_table_info(schema_nm, "Orders")
    prompt = await get_tables_prompt([schema], table_info)
    assert table_info in prompt


SCHEMA_MENTIONS = [
    "Copied from the {{ env }} schema every night",
    "Query it as {{ env }}.orders",
    "table_name: '{{ env }}.orders'",
    "Multiline\n  foreign_key_table_name: '{{ env }}.customers'\nend",
]


@pytest.mark.parametrize("mention", SCHEMA_MENTIONS)
async def test_templated_schema_mentioned_in_metadata_is_kept(mention: str):
    schema = sch.DBSchema(schema_nm="{{ env }}", jinja_values={"env": "prod"})
    table = sch.SQLTable(
        table_name="{{ env }}.orders",
        full_table_name="{{ env }}.orders",
        table_schema="{{ env }}",
        context_str=mention,
        columns=[
            sch.SQLTableColumn(
                column_name="customer_id",
                column_type="INTEGER",
                description=mention,
                foreign_key_table_name="{{ env }}.customers",
                foreign_key_column_name="id",
                distinct_values=[mention],
            )
        ],
    )
    table.table_name, table.full_table_name = "prod.orders", "prod.orders"
    table.columns[0].foreign_key_table_name = "prod.customers"
    expected = TableManager.format_table_info(table).replace("prod.orders", "'prod.orders'", 1)
    expected = expected.replace("foreign_key_table_name: prod.customers", "foreign_key_table_name: 'prod.customers'")
    table.table_name, table.full_table_name = "{{ env }}.orders", "{{ env }}.orders"
    table.columns[0].foreign_key_table_name = "{{ env }}.customers"
    prompt = await get_tables_prompt([schema], TableManager.format_table_info(table))
    assert expected in prompt


@pytest.mark.parametrize("mention", SCHEMA_MENTIONS)
async def test_unrendered_schema_mentioned_in_metadata_of_another_schema_is_kept(mention: str):
    schemas = [sch.DBSchema(schema_nm="public"), sch.DBSchema(schema_nm="{{ env }}")]
    table_info = make_table_info("public", mention, distinct_value=mention)
    prompt = await get_tables_prompt(schemas, table_info)
    assert table_info in prompt
