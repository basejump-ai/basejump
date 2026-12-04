"""The table tools of the AI: list the tables, search them and get their columns by name.

The tools only ever show the tables a connection is permitted to use. These tests need no Postgres, Redis or model:
the permitted tables are plain data, the vector store is an in-memory stand-in that filters as the Redis one does,
the embedding model counts words, and the table info read from Redis by name comes from a dict.
"""

import json
import math
import re
import uuid
import zlib
from types import SimpleNamespace
from typing import Any, Optional
from unittest import mock

import pytest
import redis
from llama_index.core import VectorStoreIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.callbacks import CallbackManager, TokenCountingHandler
from llama_index.core.schema import TextNode
from llama_index.core.vector_stores import FilterOperator
from llama_index.core.vector_stores.types import (
    BasePydanticVectorStore,
    VectorStoreQuery,
    VectorStoreQueryResult,
)

from basejump.core.database.manager import TableManager
from basejump.core.database.vector import utils as vector_utils
from basejump.core.models import constants, enums, errors
from basejump.core.models import schemas as sch
from basejump.core.models.ai.catalog import AICatalog
from basejump.core.service.agents import utils as agent_utils
from basejump.core.service.agents.tools.base import MAX_TOOL_DESCRIPTION_CHARS
from basejump.core.service.agents.tools.sql import retriever, table_catalog
from basejump.core.service.agents.tools.sql.retriever import TableRetrieverTool
from basejump.core.service.agents.tools.sql.table_catalog import (
    CatalogTable,
    TableFamily,
)

CONN_ID = 7
DB_UUID = uuid.uuid4()
CLIENT_UUID = uuid.uuid4()
OTHER_DB_UUID = uuid.uuid4()
VECTOR_UUID = uuid.uuid4()
FLAG = enums.RedisHashKeys.DB_INDEX_UPDATE_STATUS_KEY.value

LIST_TOOL = f"list_tables_{CONN_ID}"
SEARCH_TOOL = f"search_tables_{CONN_ID}"
SCHEMAS_TOOL = f"get_table_schemas_{CONN_ID}"

# Every table in the index of the database. The connection is only permitted to use some of them.
INDEXED = {
    "sales.orders": "Customer orders with totals",
    "sales.customers": "People who buy things",
    "sales.refunds": "Money returned to customers",
    "hr.salaries": "Employee salaries and bonuses",
    "hr.employees": "Employee names and titles",
    "web.events_20210101": "Website click events",
    "web.events_20210102": "Website click events",
    "web.events_20210103": "Website click events",
    "web.sessions_2021": "Website visitor sessions",
}
NOT_PERMITTED = ["hr.salaries", "hr.employees"]
PERMITTED = [name for name in INDEXED if name not in NOT_PERMITTED]
# The lines the permitted tables are shown as: the three events tables are one family
RESULT_LINES = len(PERMITTED) - 2
DESCRIPTIONS = {"sales.orders": "One row per order", "web.events_20210101": "Raw click events"}


# === Stand-ins ===


class WordEmbedding(BaseEmbedding):
    """Embeds text as counts of its words, so that texts sharing words are similar"""

    dims: int = 256

    def _embed(self, text: str) -> list[float]:
        vector = [0.0] * self.dims
        for word in re.findall(r"[a-z]+", text.lower()):
            vector[zlib.crc32(word.encode()) % self.dims] += 1.0
        return vector

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return self._embed(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._embed(text)


def cosine(a: list[float], b: list[float]) -> float:
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / norm if norm else 0.0


class RedisLikeVectorStore(BasePydanticVectorStore):
    """An in-memory vector store that filters as the Redis one does with legacy filters.

    The IN filters of a key are alternatives, every other filter must match, and values match in any case, as the
    tag fields of Redis do. Each query is recorded.
    """

    stores_text: bool = True
    nodes: list = []
    queries: list = []
    error: Optional[Any] = None

    @property
    def client(self) -> Any:
        return None

    def add(self, nodes, **kwargs) -> list[str]:
        self.nodes.extend(nodes)
        return [node.node_id for node in nodes]

    def delete(self, ref_doc_id: str, **kwargs) -> None:
        pass

    def query(self, query: VectorStoreQuery, **kwargs) -> VectorStoreQueryResult:
        self.queries.append(query)
        if self.error is not None:
            raise self.error
        alternatives: dict[str, set[str]] = {}
        required: dict[str, str] = {}
        for metadata_filter in query.filters.legacy_filters() if query.filters else []:
            if metadata_filter.operator == FilterOperator.IN:
                alternatives.setdefault(metadata_filter.key, set()).add(str(metadata_filter.value).lower())
            else:
                required[metadata_filter.key] = str(metadata_filter.value).lower()
        matches = []
        for node in self.nodes:
            metadata = {key: str(value).lower() for key, value in node.metadata.items()}
            if any(metadata.get(key) != value for key, value in required.items()):
                continue
            if any(metadata.get(key) not in values for key, values in alternatives.items()):
                continue
            matches.append((cosine(query.query_embedding or [], node.embedding), node))
        matches.sort(key=lambda match: match[0], reverse=True)
        top = matches[: query.similarity_top_k]
        return VectorStoreQueryResult(
            nodes=[node for _, node in top],
            similarities=[score for score, _ in top],
            ids=[node.node_id for _, node in top],
        )

    async def aquery(self, query: VectorStoreQuery, **kwargs) -> VectorStoreQueryResult:
        return self.query(query, **kwargs)


class FakeRedis:
    """Only what the index update flag uses"""

    def __init__(self):
        self.hashes: dict[str, dict[str, bytes]] = {}

    async def hget(self, name, key):
        return self.hashes.get(name, {}).get(key)


def table_info(name: str, description: str = "") -> str:
    schema_nm = name.rpartition(".")[0]
    table = sch.SQLTable(
        table_name=name,
        full_table_name=name,
        table_schema=schema_nm,
        context_str=description or None,
        columns=[
            sch.SQLTableColumn(
                column_name="customer_id",
                column_type="INTEGER",
                foreign_key_table_name=f"{schema_nm}.customers",
                foreign_key_column_name="id",
            )
        ],
    )
    return TableManager.format_table_info(table)


def index_node(name: str, text: str, embed_model: BaseEmbedding, db_uuid: uuid.UUID = DB_UUID) -> TextNode:
    return TextNode(
        text=text,
        id_=str(uuid.uuid4()),
        embedding=embed_model.get_text_embedding(text),
        metadata={
            "name": name,
            "db_uuid": str(db_uuid),
            "client_uuid": str(CLIENT_UUID),
            "vector_type": enums.VectorSourceType.TABLE.value,
            "table_info": table_info(name),
        },
    )


def catalog(names: list[str], descriptions: Optional[dict[str, str]] = None) -> list[CatalogTable]:
    descriptions = descriptions or {}
    return [CatalogTable(name=name, stored_name=name, description=descriptions.get(name)) for name in names]


class Harness:
    """A table retriever tool over the indexed tables, of which the connection is permitted to use some"""

    def __init__(
        self,
        permitted: Optional[list[str]] = None,
        schemas: Optional[list[sch.DBSchema]] = None,
        indexed: Optional[dict[str, str]] = None,
        descriptions: Optional[dict[str, str]] = None,
    ):
        self.token_counter = TokenCountingHandler()
        self.embed_model = WordEmbedding(callback_manager=CallbackManager([self.token_counter]))
        self.store = RedisLikeVectorStore(nodes=[], queries=[])
        indexed = INDEXED if indexed is None else indexed
        self.store.add([index_node(name, text, self.embed_model) for name, text in indexed.items()])
        # A table of another database in the same index, which the database filter keeps out
        self.store.add(
            [index_node("sales.orders_archive", "Customer orders", self.embed_model, db_uuid=OTHER_DB_UUID)]
        )
        # Only the embeddings made by the tools are counted
        self.token_counter.reset_counts()
        self.table_info = {name: table_info(name) for name in indexed}
        self.fetches: list[dict] = []
        self.redis = FakeRedis()

        tool: Any = object.__new__(TableRetrieverTool)
        tool.schemas = schemas or []
        tool.verbose = False
        tool.llm = mock.MagicMock()
        tool.client_conn_params = SimpleNamespace(database_type=SimpleNamespace(value="postgres"))
        tool.conn_id = CONN_ID
        tool.db_id = 1
        tool.use_docs = False
        tool.service_context = SimpleNamespace(redis_client_async=self.redis)
        tool.vector_uuid = VECTOR_UUID
        tool.vector_db_uuid = DB_UUID
        tool.vector_client_uuid = CLIENT_UUID
        tool.table_index_name = "idx"
        tool.table_index = VectorStoreIndex.from_vector_store(
            self.store, embed_model=self.embed_model, callback_manager=self.embed_model.callback_manager
        )
        descriptions = DESCRIPTIONS if descriptions is None else descriptions
        tool.catalog_tables = tool.to_catalog_tables(
            tables=[(name, descriptions.get(name)) for name in (PERMITTED if permitted is None else permitted)]
        )
        self.tool: TableRetrieverTool = tool

    async def get_table_info_by_name(self, **kwargs) -> dict[str, str]:
        self.fetches.append(kwargs)
        return {name: self.table_info[name] for name in kwargs["table_names"] if name in self.table_info}

    async def get_table_schemas(self, tables) -> str:
        with (
            mock.patch.object(retriever, "get_table_info_by_name", self.get_table_info_by_name),
            mock.patch("basejump.core.service.agents.tools.utils.update_llm_tokens", mock.AsyncMock()),
        ):
            return await self.tool.get_table_schemas(tables=tables)

    def flag_index_update_failed(self) -> None:
        self.redis.hashes[str(VECTOR_UUID)] = {FLAG: enums.RedisValues.ERROR_UPDATING_DB_INDEX.value.encode("utf-8")}


def search_sections(output: str) -> dict[str, list[str]]:
    """The result lines of each query in the output of the search tool"""
    sections: dict[str, list[str]] = {}
    for block in output.split("\n\n"):
        lines = block.split("\n")
        if lines[0].startswith("Query: "):
            sections[lines[0].removeprefix("Query: ")] = lines[1:]
    return sections


def searched_names(store: RedisLikeVectorStore) -> set[str]:
    """The table names the last query of the vector store was restricted to"""
    return {
        str(metadata_filter.value)
        for metadata_filter in store.queries[-1].filters.filters
        if metadata_filter.key == "name"
    }


# === Catalog: families ===


def test_tables_with_a_shared_prefix_and_numeric_suffix_collapse_into_a_family():
    names = [f"web.events_202101{day:02d}" for day in range(1, 32)] + ["web.pages"]
    items = table_catalog.group_tables(catalog(names))
    assert [item.name for item in items] == ["web.events_*", "web.pages"]
    family = items[0]
    assert isinstance(family, TableFamily)
    assert len(family.members) == 31
    assert table_catalog.format_catalog_item(family) == (
        "web.events_* (31 tables, events_20210101 ... events_20210131)"
    )


def test_family_members_are_ordered_by_number():
    items = table_catalog.group_tables(catalog(["s.t_10000", "s.t_9999", "s.t_100000"]))
    assert isinstance(items[0], TableFamily)
    assert [member.name for member in items[0].members] == ["s.t_9999", "s.t_10000", "s.t_100000"]


def test_family_of_two_lists_both_members():
    items = table_catalog.group_tables(catalog(["s.t_2020", "s.t_2021"]))
    assert table_catalog.format_catalog_item(items[0]) == "s.t_* (2 tables, t_2020, t_2021)"


def test_numeric_suffix_without_siblings_stays_a_table():
    items = table_catalog.group_tables(catalog(["web.sessions_2021", "web.pages"]))
    assert [item.name for item in items] == ["web.pages", "web.sessions_2021"]
    assert all(isinstance(item, CatalogTable) for item in items)


def test_tables_alike_in_different_schemas_are_not_a_family():
    items = table_catalog.group_tables(catalog(["a.events_20210101", "b.events_20210102"]))
    assert [item.name for item in items] == ["a.events_20210101", "b.events_20210102"]


@pytest.mark.parametrize("names", [["s.v1", "s.v2"], ["s.t_123", "s.t_456"], ["s.20210101", "s.20210102"]])
def test_short_numbers_and_all_digit_names_are_not_a_family(names):
    assert [item.name for item in table_catalog.group_tables(catalog(names))] == names


def test_tables_without_a_schema_form_a_family():
    items = table_catalog.group_tables(catalog(["events_20210101", "events_20210102"]))
    assert [item.name for item in items] == ["events_*"]


# === Catalog: rendering ===


def test_catalog_lists_sorted_tables_with_descriptions_on_the_same_line():
    tables = catalog(["sales.orders", "hr.staff", "sales.Customers"], {"sales.orders": "One row\n  per order.  "})
    assert table_catalog.render_catalog(tables).split("\n") == [
        "3 tables, one per line:",
        "hr.staff",
        "sales.Customers",
        "sales.orders - One row per order.",
    ]


def test_catalog_trims_long_descriptions():
    line = table_catalog.render_catalog(catalog(["s.t"], {"s.t": "word " * 100})).split("\n")[1]
    description = line.removeprefix("s.t - ")
    assert len(description) <= table_catalog.MAX_DESCRIPTION_CHARS
    assert description.endswith("...")


def test_catalog_shows_a_family_as_one_line_with_a_description():
    names = ["web.events_20210101", "web.events_20210102", "web.events_20210103"]
    lines = table_catalog.render_catalog(catalog(names, {"web.events_20210102": "Click events"})).split("\n")
    assert lines[0].startswith("3 tables, one per line (tables that differ only by a trailing number")
    assert lines[1:] == ["web.events_* (3 tables, events_20210101 ... events_20210103) - Click events"]


def test_catalog_schema_filter_is_exact_and_ignores_case():
    tables = catalog(["sales.orders", "sales_eu.orders", "hr.staff"])
    assert table_catalog.render_catalog(tables, schema_name=" SALES ").split("\n")[1:] == ["sales.orders"]


def test_catalog_name_contains_filter_ignores_case():
    tables = catalog(["sales.orders", "sales.order_items", "hr.staff"])
    lines = table_catalog.render_catalog(tables, name_contains="ORDER").split("\n")
    assert lines == ["2 tables matching name_contains=ORDER, one per line:", "sales.order_items", "sales.orders"]


def test_catalog_filters_combine():
    tables = catalog(["sales.orders", "archive.orders", "sales.customers"])
    lines = table_catalog.render_catalog(tables, schema_name="sales", name_contains="ord").split("\n")
    assert lines[1:] == ["sales.orders"]


def test_catalog_filter_leaving_one_member_of_a_family_shows_it_as_a_table():
    tables = catalog(["web.events_20210101", "web.events_20210102"])
    assert table_catalog.render_catalog(tables, name_contains="0102").split("\n")[1:] == ["web.events_20210102"]


def test_catalog_with_no_match_names_the_schemas():
    output = table_catalog.render_catalog(catalog(["sales.orders", "hr.staff"]), schema_name="nope", search_tool="s_1")
    assert output == (
        "No tables found matching schema_name=nope. The schemas are: hr, sales. "
        "Call again with other filters or use s_1 to search for tables by meaning."
    )


def test_catalog_over_the_token_budget_is_summarized_by_schema():
    tables = catalog([f"sales.table_{idx}_x" for idx in range(300)] + [f"hr.table_{idx}_x" for idx in range(200)])
    full = table_catalog.render_catalog(tables)
    assert len(full.split("\n")) == 501
    budget = table_catalog.estimate_tokens(full)
    assert table_catalog.render_catalog(tables, token_budget=budget) == full
    summary = table_catalog.render_catalog(tables, token_budget=budget - 1, search_tool="search_tables_1")
    assert summary.split("\n") == [
        "500 tables is too many to list. Here is the number of tables in each schema:",
        "hr: 200 tables",
        "sales: 300 tables",
        "Call again with schema_name and/or name_contains to list fewer tables or use search_tables_1 to search "
        "for tables by meaning.",
    ]
    # A filter that brings the catalog under the budget lists the tables
    filtered = table_catalog.render_catalog(tables, schema_name="hr", token_budget=budget - 1)
    assert len(filtered.split("\n")) == 201


def test_default_token_budget_is_about_fifteen_thousand_tokens():
    assert table_catalog.CATALOG_TOKEN_BUDGET == 15_000
    assert table_catalog.estimate_tokens("a" * 400) == 100


# === Catalog: matching names ===


def test_names_are_matched_in_any_case_in_the_order_asked_for_without_duplicates():
    tables = catalog(["Sales.Orders", "sales.customers"])
    found, not_found = table_catalog.resolve_table_names(
        ["SALES.CUSTOMERS", " sales.orders ", "Sales.Orders", "sales.nope", ""], tables
    )
    assert [item.name for item in found] == ["sales.customers", "Sales.Orders"]
    assert not_found == ["sales.nope"]


def test_a_name_in_its_exact_case_matches_that_table_when_another_differs_only_in_case():
    tables = catalog(["sales.Orders", "sales.orders", "sales.Refunds"])
    for name in ["sales.Orders", "sales.orders"]:
        found, not_found = table_catalog.resolve_table_names([name], tables)
        assert [item.name for item in found] == [name]
        assert not_found == []
    # A name in neither case reads as both tables, so it is neither
    assert table_catalog.resolve_table_names(["SALES.ORDERS", "sales.refunds"], tables) == (
        [tables[2]],
        ["SALES.ORDERS"],
    )


def test_a_family_name_in_its_exact_case_matches_that_family_when_another_differs_only_in_case():
    tables = catalog(["web.Events_2021", "web.Events_2022", "web.events_2021", "web.events_2022"])
    found, not_found = table_catalog.resolve_table_names(["web.events_*", "web.Events_*", "WEB.EVENTS_*"], tables)
    assert [item.name for item in found] == ["web.events_*", "web.Events_*"]
    assert not_found == ["WEB.EVENTS_*"]


def test_a_rendered_name_wins_over_a_stored_name_that_reads_the_same():
    rendered = CatalogTable(name="prod.orders", stored_name="{{ env }}.orders")
    stored = CatalogTable(name="other.orders", stored_name="PROD.ORDERS")
    assert table_catalog.resolve_table_names(["prod.orders"], [stored, rendered])[0] == [rendered]
    assert table_catalog.resolve_table_names(["PROD.ORDERS"], [stored, rendered])[0] == [stored]
    assert table_catalog.resolve_table_names(["Prod.Orders"], [stored, rendered])[0] == [rendered]


async def test_get_table_schemas_returns_the_table_in_the_case_asked_for():
    indexed = {"sales.Orders": "Orders", "sales.orders": "Orders"}
    harness = Harness(permitted=list(indexed), indexed=indexed, descriptions={})
    harness.table_info["sales.Orders"] = other_columns("sales.Orders", "legacy_id")
    output = await harness.get_table_schemas(["sales.Orders"])
    assert harness.fetches[0]["table_names"] == ["sales.Orders"]
    assert "column_name: legacy_id" in output and "column_name: customer_id" not in output
    output = await harness.get_table_schemas(["sales.orders"])
    assert "column_name: customer_id" in output and "column_name: legacy_id" not in output


def test_family_name_matches_the_family_and_a_made_up_wildcard_matches_nothing():
    tables = catalog(["web.events_20210101", "web.events_20210102", "web.pages"])
    found, not_found = table_catalog.resolve_table_names(["WEB.EVENTS_*", "web.*", "web.pa*"], tables)
    assert [item.name for item in found] == ["web.events_*"]
    assert isinstance(found[0], TableFamily)
    assert not_found == ["web.*", "web.pa*"]


# === List tool ===


async def test_list_tool_shows_only_permitted_tables():
    harness = Harness()
    output = await harness.tool.list_tables()
    assert output.split("\n")[1:] == [
        "sales.customers",
        "sales.orders - One row per order",
        "sales.refunds",
        "web.events_* (3 tables, events_20210101 ... events_20210103) - Raw click events",
        "web.sessions_2021",
    ]
    assert "hr" not in output


@pytest.mark.parametrize("kwargs", [{"schema_name": "hr"}, {"name_contains": "salaries"}, {"name_contains": "hr."}])
async def test_list_tool_filters_cannot_reach_a_table_that_is_not_permitted(kwargs):
    output = await Harness().tool.list_tables(**kwargs)
    assert output.startswith("No tables found")
    assert "hr" not in output.replace(str(kwargs), "").replace("schema_name=hr", "").replace("name_contains=hr.", "")
    assert "salaries" not in output.replace("name_contains=salaries", "")
    assert "employees" not in output


async def test_list_tool_summary_counts_only_permitted_tables(monkeypatch):
    monkeypatch.setattr(table_catalog, "CATALOG_TOKEN_BUDGET", 1)
    output = await Harness().tool.list_tables()
    assert output.split("\n")[:3] == [
        "7 tables is too many to list. Here is the number of tables in each schema:",
        "sales: 3 tables",
        "web: 4 tables",
    ]
    assert "hr" not in output
    assert SEARCH_TOOL in output


async def test_list_tool_renders_templated_schema_names():
    schema = sch.DBSchema(schema_nm="{{ env }}", jinja_values={"env": "prod"})
    harness = Harness(permitted=["{{ env }}.orders", "public.users"], schemas=[schema])
    output = await harness.tool.list_tables()
    assert output.split("\n")[1:] == ["prod.orders", "public.users"]
    assert (await harness.tool.list_tables(schema_name="PROD")).split("\n")[1:] == ["prod.orders"]


UNRESOLVED_NOTE = f"1 table is left out because it can't be queried. Tell the user: {constants.UNRESOLVED_JINJA}"


async def test_list_tool_leaves_out_a_table_of_a_schema_without_jinja_values_and_says_so():
    schema = sch.DBSchema(schema_nm="{{ env }}")
    harness = Harness(permitted=["{{ env }}.orders", "public.users"], schemas=[schema])
    assert (await harness.tool.list_tables()).split("\n") == [
        "1 table, one per line:",
        "public.users",
        "",
        UNRESOLVED_NOTE,
    ]
    assert "{{ env }}" not in await harness.tool.list_tables(name_contains="orders")


async def test_search_leaves_out_a_table_of_a_schema_without_jinja_values_and_says_so():
    schema = sch.DBSchema(schema_nm="{{ env }}")
    indexed = {"{{ env }}.orders": "Customer orders", "public.users": "Customer accounts"}
    harness = Harness(permitted=list(indexed), schemas=[schema], indexed=indexed, descriptions={})
    output = await harness.tool.search_tables(queries=["customer orders"])
    assert searched_names(harness.store) == {"public.users"}
    assert search_sections(output)["customer orders"] == ["1. public.users (score 0.500)"]
    assert UNRESOLVED_NOTE in output.split("\n\n")


# === Search tool ===


async def test_search_returns_ranked_tables_with_scores_for_each_query():
    harness = Harness()
    output = await harness.tool.search_tables(queries=["customer orders", "website click events"])
    sections = search_sections(output)
    assert list(sections) == ["customer orders", "website click events"]
    assert sections["customer orders"][0].startswith("1. sales.orders (score ")
    assert sections["customer orders"][0].endswith(" - One row per order")
    assert sections["website click events"][0] == (
        "1. web.events_* (score 1.000, best match events_20210101, events_20210102, events_20210103) - "
        "Raw click events"
    )
    for lines in sections.values():
        scores = [float(re.search(r"\(score (-?\d\.\d{3})", line).group(1)) for line in lines]  # type: ignore
        assert len(scores) == RESULT_LINES
        assert scores == sorted(scores, reverse=True)
    # Names and scores only: no columns
    assert "customer_id" not in output
    assert output.endswith(f"Use {SCHEMAS_TOOL} to get the columns of the tables you pick.")


async def test_search_score_is_the_similarity_rounded_to_three_decimals():
    harness = Harness()
    query = "customer orders with totals and more"
    line = search_sections(await harness.tool.search_tables(queries=[query], top_k=1))[query][0]
    expected = cosine(harness.embed_model._embed(query), harness.embed_model._embed(INDEXED["sales.orders"]))
    assert line == f"1. sales.orders (score {expected:.3f}) - One row per order"
    assert 0 < expected < 1


async def test_search_does_not_apply_the_relevance_threshold():
    harness = Harness()
    lines = search_sections(await harness.tool.search_tables(queries=["zebra"]))["zebra"]
    assert len(lines) == RESULT_LINES
    assert all("(score 0.000" in line for line in lines)


async def test_search_never_returns_a_table_that_is_not_permitted():
    harness = Harness()
    output = await harness.tool.search_tables(queries=["employee salaries and bonuses", "employee names"], top_k=30)
    assert "hr." not in output
    assert "sales.orders_archive" not in output
    assert searched_names(harness.store) == set(PERMITTED)
    for lines in search_sections(output).values():
        assert len(lines) == RESULT_LINES


async def test_search_tables_argument_cannot_widen_the_permitted_tables():
    harness = Harness()
    output = await harness.tool.search_tables(
        queries=["employee salaries and bonuses"], tables=["hr.salaries", "SALES.ORDERS", "sales.nope"]
    )
    assert searched_names(harness.store) == {"sales.orders"}
    lines = search_sections(output)["employee salaries and bonuses"]
    assert len(lines) == 1 and lines[0].startswith("1. sales.orders (score ")
    assert "Not found (unknown or not permitted): hr.salaries, sales.nope" in output.split("\n\n")
    assert "bonuses" not in output.replace("Query: employee salaries and bonuses", "")


async def test_search_with_only_tables_that_are_not_permitted_searches_nothing():
    harness = Harness()
    output = await harness.tool.search_tables(queries=["salaries"], tables=["hr.salaries", "hr.employees"])
    assert harness.store.queries == []
    assert harness.token_counter.embedding_token_counts == []
    assert output.split("\n") == [
        f"There are no tables to search with those arguments. Use {LIST_TOOL} to see them.",
        "Not found (unknown or not permitted): hr.salaries, hr.employees",
    ]


async def test_search_schema_argument_cannot_reach_a_schema_that_is_not_permitted():
    harness = Harness()
    output = await harness.tool.search_tables(queries=["salaries"], schema_name="hr")
    assert harness.store.queries == []
    assert output == f"There are no tables to search with those arguments. Use {LIST_TOOL} to see them."


async def test_search_drops_a_table_the_index_matches_in_another_case():
    indexed = {**INDEXED, "SALES.ORDERS": "Customer orders with totals"}
    harness = Harness(indexed=indexed)
    output = await harness.tool.search_tables(queries=["customer orders with totals"], top_k=30)
    assert "SALES.ORDERS" not in output
    assert "1. sales.orders" in output


async def test_get_sql_tables_drops_a_table_the_index_matches_in_another_case():
    """The existing search has the same exact-name check as the new tools."""
    indexed = {**INDEXED, "SALES.ORDERS": "Customer orders with totals"}
    harness = Harness(indexed=indexed)
    tool = harness.tool
    tool.filters = tool.build_table_metadata_filters(
        table_names=[table.stored_name for table in tool.catalog_tables], db_uuid=DB_UUID, client_uuid=CLIENT_UUID
    )
    # The index itself returns the table in the other case, since its name filter ignores case
    unchecked = await tool.table_index.as_retriever(similarity_top_k=30, filters=tool.filters).aretrieve(
        "customer orders with totals"
    )
    assert "SALES.ORDERS" in {node.node.metadata["name"] for node in unchecked}

    tables = await tool.get_sql_tables_helper(
        inquiry="customer orders with totals", sql_retriever=tool.setup_sql_retriever(top_k=30)
    )
    assert any("sales.orders" in table for table in tables)
    assert not any("SALES.ORDERS" in table for table in tables)


async def test_get_sql_tables_retrieves_the_names_passed_when_the_filters_have_no_names():
    """As the retrieval benchmark does, whose filters are of a whole database"""
    harness = Harness()
    tool = harness.tool
    tool.catalog_tables = []
    filters = tool.build_table_metadata_filters(table_names=[], db_uuid=DB_UUID, client_uuid=CLIENT_UUID)
    tool.filters = filters
    sql_retriever = tool.setup_sql_retriever(top_k=30, permitted_names=INDEXED)
    tables = await tool.get_sql_tables_helper(inquiry="customer orders with totals", sql_retriever=sql_retriever)
    assert any("sales.orders" in table for table in tables)
    # Without names, the tables of the catalog are the ones permitted, and here there are none
    with pytest.raises(errors.NoRelevantTables):
        await tool.get_sql_tables_helper(
            inquiry="customer orders with totals", sql_retriever=tool.setup_sql_retriever(top_k=30)
        )


async def test_search_schema_argument_restricts_the_search():
    harness = Harness()
    output = await harness.tool.search_tables(queries=["customer orders"], schema_name="WEB")
    assert searched_names(harness.store) == {name for name in PERMITTED if name.startswith("web.")}
    assert all(" web." in line for line in search_sections(output)["customer orders"])


async def test_search_tables_argument_with_a_family_searches_its_members():
    harness = Harness()
    await harness.tool.search_tables(queries=["click events"], tables=["web.events_*"])
    assert searched_names(harness.store) == {"web.events_20210101", "web.events_20210102", "web.events_20210103"}


@pytest.mark.parametrize("top_k, used, noted", [(0, 1, True), (-5, 1, True), (3, 3, False), (500, 30, True)])
async def test_search_clamps_top_k(top_k, used, noted):
    harness = Harness()
    output = await harness.tool.search_tables(queries=["orders"], top_k=top_k)
    # More tables than results are read from the index, since the tables of a family are one result
    assert harness.store.queries[-1].similarity_top_k == min(used * 3, len(PERMITTED))
    assert len(search_sections(output)["orders"]) == min(used, RESULT_LINES)
    assert (f"top_k must be from 1 to 30, so {used} was used." in output) is noted


async def test_search_default_top_k_is_ten():
    harness = Harness()
    names = [f"big.table_{chr(ord('a') + idx)}" for idx in range(40)]
    harness = Harness(permitted=names, indexed={name: "orders" for name in names})
    output = await harness.tool.search_tables(queries=["orders"])
    assert harness.store.queries[-1].similarity_top_k == 30
    assert len(search_sections(output)["orders"]) == 10


async def test_search_uses_the_first_five_queries_and_says_so():
    harness = Harness()
    queries = [f"query {word}" for word in ["one", "two", "three", "four", "five", "six", "seven"]]
    output = await harness.tool.search_tables(queries=queries, top_k=1)
    assert list(search_sections(output)) == queries[:5]
    assert len(harness.store.queries) == 5
    assert "Only the first 5 of the 7 queries were searched. Call again with the rest." in output


@pytest.mark.parametrize("queries", [[], ["", "  "], None])
async def test_search_without_queries_asks_for_one(queries):
    harness = Harness()
    output = await harness.tool.search_tables(queries=queries)
    assert output.startswith("No queries given.")
    assert harness.store.queries == []


async def test_search_accepts_a_single_query_that_is_not_in_a_list():
    harness = Harness()
    output = await harness.tool.search_tables(queries="customer orders", top_k=1)  # type: ignore[arg-type]
    assert list(search_sections(output)) == ["customer orders"]


async def test_search_records_an_embedding_for_each_query():
    harness = Harness()
    await harness.tool.search_tables(queries=["orders", "customers", "refunds"])
    assert len(harness.token_counter.embedding_token_counts) == 3


async def test_search_refuses_an_index_whose_last_update_failed():
    harness = Harness()
    harness.flag_index_update_failed()
    with pytest.raises(errors.SQLIndexError, match=constants.REINDEXING_DB_ERROR_MSG):
        await harness.tool.search_tables(queries=["orders"])
    assert harness.store.queries == []


@pytest.mark.parametrize(
    "error", [redis.exceptions.ResponseError("idx: no such index"), ValueError(retriever.NO_DOCS)]
)
async def test_search_asks_for_a_reindex_when_the_index_is_missing_or_empty(error):
    harness = Harness()
    harness.store.error = error
    with pytest.raises(errors.SQLIndexError, match=constants.REINDEXING_DB_ERROR_MSG):
        await harness.tool.search_tables(queries=["orders"])


async def test_search_raises_other_errors_as_they_are():
    harness = Harness()
    harness.store.error = RuntimeError("boom")
    with pytest.raises(RuntimeError, match="boom"):
        await harness.tool.search_tables(queries=["orders"])


async def test_search_renders_templated_schema_names():
    schema = sch.DBSchema(schema_nm="{{ env }}", jinja_values={"env": "prod"})
    harness = Harness(
        permitted=["{{ env }}.orders"], schemas=[schema], indexed={"{{ env }}.orders": "Customer orders"}
    )
    output = await harness.tool.search_tables(queries=["orders"], tables=["prod.orders"])
    assert searched_names(harness.store) == {"{{ env }}.orders"}
    assert search_sections(output)["orders"][0].startswith("1. prod.orders (score ")


# === Get table schemas tool ===


async def test_get_table_schemas_matches_names_in_any_case():
    harness = Harness()
    output = await harness.get_table_schemas(["SALES.ORDERS", "Sales.Customers"])
    assert harness.fetches[0]["table_names"] == ["sales.orders", "sales.customers"]
    assert harness.table_info["sales.orders"] in output
    assert harness.table_info["sales.customers"] in output
    assert output.index("table_name: sales.orders") < output.index("table_name: sales.customers")


async def test_get_table_schemas_gives_the_guidance_of_get_sql_tables():
    harness = Harness()
    output = await harness.get_table_schemas(["sales.orders"])
    assert output.startswith("Here are the SQL tables you asked for.\n")
    assert "- Pay attention to which column is in which table." in output
    assert f"Option 2: Run your SQL query using the following tool: run_sql_{CONN_ID}" in output
    assert "{" not in output.replace(harness.table_info["sales.orders"], "")


async def test_get_table_schemas_looks_tables_up_in_the_index_of_the_database():
    harness = Harness()
    await harness.get_table_schemas(["sales.orders"])
    fetch = harness.fetches[0]
    assert (fetch["index_name"], fetch["db_uuid"], fetch["client_uuid"]) == ("idx", DB_UUID, CLIENT_UUID)
    assert fetch["redis_client_async"] is harness.redis


async def test_get_table_schemas_reports_unknown_and_not_permitted_tables_as_not_found():
    harness = Harness()
    output = await harness.get_table_schemas(["hr.salaries", "sales.orders", "sales.nope", "HR.EMPLOYEES"])
    assert harness.fetches[0]["table_names"] == ["sales.orders"]
    assert output.split("\n")[0] == (
        f"Not found (unknown or not permitted): hr.salaries, sales.nope, HR.EMPLOYEES. "
        f"Use {LIST_TOOL} to see the full table names."
    )
    assert harness.table_info["sales.orders"] in output
    assert harness.table_info["hr.salaries"] not in output
    assert "table_name: hr." not in output


async def test_get_table_schemas_of_only_tables_that_are_not_permitted_reads_nothing():
    harness = Harness()
    output = await harness.get_table_schemas(["hr.salaries"])
    assert harness.fetches == []
    assert output.split("\n") == [
        "No table columns to return.",
        f"Not found (unknown or not permitted): hr.salaries. Use {LIST_TOOL} to see the full table names.",
    ]


async def test_get_table_schemas_of_a_family_returns_one_member_and_the_names_of_all():
    harness = Harness()
    output = await harness.get_table_schemas(["web.events_*"])
    # Every member is read, to compare their columns
    assert harness.fetches[0]["table_names"] == ["web.events_20210101", "web.events_20210102", "web.events_20210103"]
    assert harness.table_info["web.events_20210101"].rstrip() in output
    assert "table_name: web.events_20210102" not in output
    assert (
        "# web.events_* is 3 tables with the columns of web.events_20210101 above "
        "(events_20210101, events_20210102, events_20210103)"
    ) in output.split("\n")


async def test_get_table_schemas_of_a_large_family_names_its_first_and_last_member():
    names = [f"web.events_202101{day:02d}" for day in range(1, 32)]
    harness = Harness(permitted=names, indexed={name: "Click events" for name in names})
    output = await harness.get_table_schemas(["web.events_*"])
    assert harness.fetches[0]["table_names"] == names
    assert (
        "# web.events_* is 31 tables with the columns of web.events_20210101 above "
        "(events_20210101 ... events_20210131)"
    ) in output.split("\n")
    assert "events_20210102" not in output


def other_columns(name: str, column_name: str) -> str:
    table = sch.SQLTable(
        table_name=name,
        full_table_name=name,
        table_schema=name.rpartition(".")[0],
        columns=[sch.SQLTableColumn(column_name=column_name, column_type="TEXT")],
    )
    return TableManager.format_table_info(table)


async def test_get_table_schemas_of_a_family_shows_each_set_of_columns_its_members_have():
    names = [f"fec.contributions_{year}" for year in range(2012, 2022)]
    harness = Harness(permitted=names, indexed={name: "Contributions" for name in names})
    for name in names[5:8]:
        harness.table_info[name] = other_columns(name, "employer")
    harness.table_info[names[9]] = other_columns(names[9], "occupation")
    output = await harness.get_table_schemas(["fec.contributions_*"])
    lines = output.split("\n")
    # The largest group is first. Its members are not consecutive, so the first of them are named.
    assert (
        "# fec.contributions_* is 10 tables. 6 tables have the columns of fec.contributions_2012 above "
        "(contributions_2012, contributions_2013, contributions_2014, contributions_2015, contributions_2016 "
        "and 1 more)"
    ) in lines
    assert (
        "# fec.contributions_* is 10 tables. 3 tables have the columns of fec.contributions_2017 above "
        "(contributions_2017, contributions_2018, contributions_2019)"
    ) in lines
    assert (
        "# fec.contributions_* is 10 tables. 1 table has the columns of fec.contributions_2021 above "
        "(contributions_2021)"
    ) in lines
    assert output.index("column_name: customer_id") < output.index("column_name: employer")
    assert output.index("column_name: employer") < output.index("column_name: occupation")
    assert "with the columns of" not in output


async def test_get_table_schemas_of_a_family_shows_three_sets_of_columns_and_counts_the_rest(monkeypatch):
    names = [f"s.t_{year}" for year in range(2001, 2006)]
    harness = Harness(permitted=names, indexed={name: "T" for name in names})
    for idx, name in enumerate(names[1:]):
        harness.table_info[name] = other_columns(name, f"column_{idx}")
    output = await harness.get_table_schemas(["s.t_*"])
    assert [name for name in names if f"table_name: {name}\n" in output] == names[:3]
    assert "# 2 other tables have other columns. Ask for the tables of s.t_* by name to get their columns." in output


def test_members_of_a_family_alike_but_for_their_names_and_descriptions_have_the_same_columns():
    family = TableFamily(name="s.t_*", members=tuple(catalog(["s.t_2001", "s.t_2002", "s.t_2003"])))
    info = {"s.t_2001": table_info("s.t_2001", "First"), "s.t_2002": table_info("s.t_2002", "Second\ncolumns: none")}
    groups, missing = table_catalog.group_members_by_columns(family=family, table_info=info)
    assert [[member.name for member in group] for group in groups] == [["s.t_2001", "s.t_2002"]]
    assert [member.name for member in missing] == ["s.t_2003"]


def test_consecutive_members_of_a_family_are_named_by_their_first_and_last():
    members = catalog([f"s.t_{year}" for year in range(2001, 2021)])
    family = TableFamily(name="s.t_*", members=tuple(members))
    assert table_catalog.format_member_names(members[3:10], family) == "t_2004 ... t_2010"
    assert table_catalog.format_member_names(members[0:12:2], family) == (
        "t_2001, t_2003, t_2005, t_2007, t_2009 and 1 more"
    )


async def test_get_table_schemas_of_a_family_uses_a_member_that_is_in_the_index():
    indexed = {name: text for name, text in INDEXED.items() if name != "web.events_20210101"}
    harness = Harness(indexed=indexed)
    output = await harness.get_table_schemas(["web.events_*"])
    lines = output.split("\n")
    assert lines[0].startswith("No columns are stored for: web.events_20210101. ")
    assert harness.table_info["web.events_20210102"].rstrip() in output
    assert (
        "# web.events_* is 3 tables. 2 tables have the columns of web.events_20210102 above "
        "(events_20210102, events_20210103)"
    ) in lines


async def test_get_table_schemas_of_a_family_counts_many_members_missing_from_the_index():
    names = [f"web.events_202101{day:02d}" for day in range(1, 11)]
    harness = Harness(permitted=names, indexed={name: "Click events" for name in names[6:]})
    output = await harness.get_table_schemas(["web.events_*"])
    assert output.split("\n")[0].startswith("No columns are stored for: 6 tables of web.events_*. ")
    assert "4 tables have the columns of web.events_20210107 above" in output


async def test_get_table_schemas_of_a_family_with_no_member_in_the_index_reports_the_family():
    indexed = {name: text for name, text in INDEXED.items() if not name.startswith("web.events_")}
    harness = Harness(indexed=indexed)
    output = await harness.get_table_schemas(["web.events_*"])
    assert output.startswith("No table columns to return.\nNo columns are stored for: web.events_*. ")


@pytest.mark.parametrize(
    "tables", [["web.events_*", "web.events_20210101"], ["web.events_20210101", "web.events_*", "sales.orders"]]
)
async def test_get_table_schemas_of_a_family_and_the_member_shown_for_it_returns_its_columns_once(monkeypatch, tables):
    harness = Harness()
    # Room for the family and one more table: a second copy of the member would use it up
    family_tokens = table_catalog.estimate_tokens(harness.table_info["web.events_20210101"]) + 40
    orders_tokens = table_catalog.estimate_tokens(harness.table_info["sales.orders"])
    monkeypatch.setattr(retriever, "TABLE_SCHEMAS_TOKEN_BUDGET", family_tokens + orders_tokens)
    output = await harness.get_table_schemas(tables)
    assert output.count("table_name: web.events_20210101\n") == 1
    assert "# web.events_* is 3 tables with the columns of web.events_20210101 above" in output
    assert "Left out" not in output
    # Another member is not shown for the family, so it is returned for itself
    output = await harness.get_table_schemas(["web.events_*", "web.events_20210102"])
    assert output.count("table_name: web.events_20210102\n") == 1


def test_family_members_are_all_named_up_to_five():
    five = table_catalog.group_tables(catalog([f"s.t_202{idx}" for idx in range(5)]))[0]
    six = table_catalog.group_tables(catalog([f"s.t_202{idx}" for idx in range(6)]))[0]
    assert isinstance(five, TableFamily) and isinstance(six, TableFamily)
    assert table_catalog.format_family_members(five) == "t_2020, t_2021, t_2022, t_2023, t_2024"
    assert table_catalog.format_family_members(six) == "t_2020 ... t_2025"


# === Get table schemas tool: token budget ===


def budget_harness() -> tuple[Harness, list[str], list[int]]:
    names = [f"big.table_{chr(ord('a') + idx)}" for idx in range(6)]
    harness = Harness(permitted=names, indexed={name: "A table" for name in names})
    return harness, names, [table_catalog.estimate_tokens(harness.table_info[name]) for name in names]


async def test_get_table_schemas_returns_whole_tables_in_order_up_to_the_token_budget(monkeypatch):
    harness, names, tokens = budget_harness()
    monkeypatch.setattr(retriever, "TABLE_SCHEMAS_TOKEN_BUDGET", sum(tokens[:3]))
    asked = [names[4], names[1], names[5], names[0], names[2]]
    output = await harness.get_table_schemas(asked)
    for name in asked[:3]:
        # A table is returned whole or not at all
        assert harness.table_info[name] in output
    for name in asked[3:]:
        assert f"table_name: {name}" not in output
    assert output.index(asked[0] + "\n") < output.index(asked[1] + "\n") < output.index(asked[2] + "\n")
    assert output.split("\n")[0] == (
        f"Left out to keep this response from getting too long: {asked[3]}, {asked[4]}. "
        f"Call {SCHEMAS_TOOL} again with those names."
    )


async def test_get_table_schemas_at_the_token_budget_leaves_nothing_out(monkeypatch):
    harness, names, tokens = budget_harness()
    monkeypatch.setattr(retriever, "TABLE_SCHEMAS_TOKEN_BUDGET", sum(tokens))
    output = await harness.get_table_schemas(names)
    assert output.count("table_name: big.table_") == 6
    assert "Left out" not in output


async def test_get_table_schemas_always_returns_the_first_table(monkeypatch):
    harness, names, _ = budget_harness()
    monkeypatch.setattr(retriever, "TABLE_SCHEMAS_TOKEN_BUDGET", 1)
    output = await harness.get_table_schemas(names[:3])
    assert harness.table_info[names[0]] in output
    assert output.count("table_name: big.table_") == 1
    assert output.split("\n")[0].startswith(f"Left out to keep this response from getting too long: {names[1]}, ")


async def test_get_table_schemas_leaves_out_every_table_after_the_first_that_does_not_fit(monkeypatch):
    """A small table after a large one is left out too, so that the tables returned are the first ones asked for"""
    harness, names, tokens = budget_harness()
    harness.table_info[names[1]] = harness.table_info[names[1]] + "# padding\n" * 100
    monkeypatch.setattr(retriever, "TABLE_SCHEMAS_TOKEN_BUDGET", sum(tokens[:3]))
    output = await harness.get_table_schemas(names[:3])
    assert output.count("table_name: big.table_") == 1
    assert f"too long: {names[1]}, {names[2]}. " in output.split("\n")[0]


def test_default_table_schemas_token_budget_is_about_thirty_thousand_tokens():
    assert retriever.TABLE_SCHEMAS_TOKEN_BUDGET == 30_000


# === Search: families ===


def hits_of(tables: list[CatalogTable], scores: dict[str, float]) -> list[tuple[CatalogTable, float]]:
    return [(table, scores[table.name]) for table in tables if table.name in scores]


def test_search_hits_of_a_family_collapse_into_one_result_with_its_best_score():
    tables = catalog(
        ["fec.contributions_2016", "fec.contributions_2018", "fec.contributions_2020", "fec.committees"],
        {"fec.contributions_2018": "Money given"},
    )
    scores = {
        "fec.contributions_2018": 0.416,
        "fec.committees": 0.3,
        "fec.contributions_2016": 0.421,
        "fec.contributions_2020": 0.42,
    }
    results = table_catalog.collapse_search_hits(hits_of(tables, scores), tables, tables, top_k=5)
    assert results == [
        table_catalog.SearchResult(
            name="fec.contributions_*",
            score=0.421,
            description="Money given",
            best_matches=("contributions_2016", "contributions_2020", "contributions_2018"),
        ),
        table_catalog.SearchResult(name="fec.committees", score=0.3),
    ]


def test_search_family_result_names_at_most_three_best_matches():
    tables = catalog([f"s.t_202{idx}" for idx in range(6)])
    scores = {table.name: 0.1 * (idx + 1) for idx, table in enumerate(tables)}
    results = table_catalog.collapse_search_hits(hits_of(tables, scores), tables, tables, top_k=5)
    assert [(result.name, result.best_matches) for result in results] == [("s.t_*", ("t_2025", "t_2024", "t_2023"))]


def test_search_family_with_a_single_hit_is_still_shown_as_the_family():
    tables = catalog(["s.t_2020", "s.t_2021", "s.other"])
    results = table_catalog.collapse_search_hits(hits_of(tables, {"s.t_2021": 0.5}), tables, tables, top_k=5)
    assert [(result.name, result.best_matches) for result in results] == [("s.t_*", ("t_2021",))]


def test_search_top_k_counts_results_after_collapsing():
    tables = catalog([f"s.t_202{idx}" for idx in range(4)] + ["s.a", "s.b", "s.c"])
    scores = {"s.t_2020": 0.9, "s.t_2021": 0.8, "s.t_2022": 0.7, "s.a": 0.6, "s.t_2023": 0.5, "s.b": 0.4, "s.c": 0.3}
    results = table_catalog.collapse_search_hits(hits_of(tables, scores), tables, tables, top_k=3)
    assert [(result.name, result.score) for result in results] == [("s.t_*", 0.9), ("s.a", 0.6), ("s.b", 0.4)]


def test_search_family_is_only_collapsed_over_the_members_searched():
    tables = catalog(["s.t_2020", "s.t_2021", "s.t_2022", "s.other"])
    scores = {"s.t_2020": 0.9, "s.t_2021": 0.8}
    # Two of the three members were asked for: one result for them, which names only those
    results = table_catalog.collapse_search_hits(hits_of(tables, scores), tables, tables[:2], top_k=5)
    assert [(result.name, result.best_matches) for result in results] == [("s.t_*", ("t_2020", "t_2021"))]
    # A single member that was asked for is that table
    results = table_catalog.collapse_search_hits(hits_of(tables, {"s.t_2021": 0.8}), tables, tables[1:2], top_k=5)
    assert results == [table_catalog.SearchResult(name="s.t_2021", score=0.8)]


def test_search_singleton_with_a_numeric_suffix_stays_a_table():
    tables = catalog(["web.sessions_2021", "web.pages"])
    results = table_catalog.collapse_search_hits(hits_of(tables, {"web.sessions_2021": 0.5}), tables, tables, top_k=5)
    assert results == [table_catalog.SearchResult(name="web.sessions_2021", score=0.5)]


async def test_search_tool_top_k_counts_collapsed_lines_and_reads_more_from_the_index():
    shards = {f"web.events_202101{day:02d}": "website click events" for day in range(1, 6)}
    others = {"web.clicks": "website click totals", "web.pages": "website pages", "web.users": "people"}
    indexed = {**shards, **others}
    harness = Harness(permitted=list(indexed), indexed=indexed, descriptions={})
    output = await harness.tool.search_tables(queries=["website click events"], top_k=2)
    assert harness.store.queries[-1].similarity_top_k == 6
    assert search_sections(output)["website click events"] == [
        "1. web.events_* (score 1.000, best match events_20210101, events_20210102, events_20210103)",
        "2. web.clicks (score 0.667)",
    ]


async def test_search_reads_past_a_large_family_to_fill_the_results():
    shards = {f"web.events_2021{day:04d}": "website events" for day in range(1, 201)}
    others = {"web.sessions": "website visitor sessions", "web.pages": "website pages"}
    indexed = {**shards, **others}
    harness = Harness(permitted=list(indexed), indexed=indexed, descriptions={})
    output = await harness.tool.search_tables(queries=["website events"])
    lines = search_sections(output)["website events"]
    assert lines[0].startswith("1. web.events_* (score 1.000, best match ")
    assert sorted(line.split(" ")[1] for line in lines[1:]) == ["web.pages", "web.sessions"]
    # 30 tables are read, then 120, then all of them, with the query embedded once
    assert [query.similarity_top_k for query in harness.store.queries] == [30, 120, 202]
    assert len(harness.token_counter.embedding_token_counts) == 1


async def test_search_stops_reading_when_the_index_has_no_more_tables():
    shards = {f"web.events_2021{day:04d}": "website events" for day in range(1, 41)}
    harness = Harness(permitted=list(shards) + ["web.pages"], indexed=shards, descriptions={})
    output = await harness.tool.search_tables(queries=["website events"], top_k=2)
    assert len(search_sections(output)["website events"]) == 1
    assert [query.similarity_top_k for query in harness.store.queries] == [6, 24, 41]


async def test_search_family_result_never_shows_a_member_that_is_not_permitted():
    indexed = {**INDEXED, "web.events_20210104": "Website click events", "web.events_20201231": "Website click events"}
    harness = Harness(indexed=indexed)
    output = await harness.tool.search_tables(queries=["website click events"], top_k=30)
    assert searched_names(harness.store) == set(PERMITTED)
    assert "20210104" not in output and "20201231" not in output
    assert search_sections(output)["website click events"][0].startswith(
        "1. web.events_* (score 1.000, best match events_20210101, events_20210102, events_20210103)"
    )
    # Asking for the family or for the member by name does not reach it either
    output = await harness.tool.search_tables(
        queries=["website click events"], tables=["web.events_*", "web.events_20210104"]
    )
    assert searched_names(harness.store) == {"web.events_20210101", "web.events_20210102", "web.events_20210103"}
    assert "20210104" not in output.replace("Not found (unknown or not permitted): web.events_20210104", "")


async def test_search_restricted_to_some_members_of_a_family_collapses_only_those():
    harness = Harness()
    output = await harness.tool.search_tables(
        queries=["website click events"], tables=["web.events_20210102", "web.events_20210103"]
    )
    assert search_sections(output)["website click events"] == [
        "1. web.events_* (score 1.000, best match events_20210102, events_20210103)"
    ]
    output = await harness.tool.search_tables(queries=["website click events"], tables=["web.events_20210102"])
    assert search_sections(output)["website click events"] == ["1. web.events_20210102 (score 1.000)"]


async def test_get_table_schemas_family_name_cannot_reach_tables_that_are_not_permitted():
    indexed = {**INDEXED, "hr.pay_20210101": "Pay", "hr.pay_20210102": "Pay"}
    harness = Harness(indexed=indexed)
    output = await harness.get_table_schemas(["hr.pay_*", "hr.*", "*"])
    assert harness.fetches == []
    assert "hr.pay_2021" not in output
    assert "Not found (unknown or not permitted): hr.pay_*, hr.*, *." in output


async def test_get_table_schemas_reports_a_table_missing_from_the_index():
    indexed = {name: text for name, text in INDEXED.items() if name != "sales.refunds"}
    harness = Harness(indexed=indexed)
    output = await harness.get_table_schemas(["sales.refunds", "sales.orders"])
    assert output.split("\n")[0].startswith("No columns are stored for: sales.refunds. ")
    assert harness.table_info["sales.orders"] in output
    assert (await harness.get_table_schemas(["sales.refunds"])).startswith("No table columns to return.\n")


async def test_get_table_schemas_renders_templated_schema_names():
    schema = sch.DBSchema(schema_nm="{{ env }}", jinja_values={"env": "prod"})
    harness = Harness(
        permitted=["{{ env }}.orders"], schemas=[schema], indexed={"{{ env }}.orders": "Customer orders"}
    )
    for name in ["prod.orders", "PROD.ORDERS", "{{ env }}.orders"]:
        output = await harness.get_table_schemas([name])
        assert harness.fetches[-1]["table_names"] == ["{{ env }}.orders"]
        assert "{{ env }}" not in output
        assert harness.table_info["{{ env }}.orders"].replace("{{ env }}", "prod") in output


async def test_get_table_schemas_halts_on_a_schema_without_jinja_values():
    schema = sch.DBSchema(schema_nm="{{ env }}")
    harness = Harness(
        permitted=["{{ env }}.orders"], schemas=[schema], indexed={"{{ env }}.orders": "Customer orders"}
    )
    with pytest.raises(Exception, match=re.escape(constants.UNRESOLVED_JINJA)):
        await harness.get_table_schemas(["{{ env }}.orders"])


async def test_get_table_schemas_returns_twenty_tables_and_says_which_were_left_out():
    names = [f"big.table_{chr(ord('a') + idx)}" for idx in range(25)]
    harness = Harness(permitted=names, indexed={name: "A table" for name in names})
    output = await harness.get_table_schemas(names)
    assert harness.fetches[0]["table_names"] == names[:20]
    assert output.count("table_name: big.table_") == 20
    assert output.split("\n")[0] == "Only the first 20 of the 25 tables were looked up. Call again with the rest."


@pytest.mark.parametrize("tables", [[], [" "], None])
async def test_get_table_schemas_without_tables_asks_for_them(tables):
    harness = Harness()
    assert (await harness.get_table_schemas(tables)).startswith("No tables given.")
    assert harness.fetches == []


async def test_get_table_schemas_refuses_an_index_whose_last_update_failed():
    harness = Harness()
    harness.flag_index_update_failed()
    with pytest.raises(errors.SQLIndexError, match=constants.REINDEXING_DB_ERROR_MSG):
        await harness.get_table_schemas(["sales.orders"])
    assert harness.fetches == []


async def test_get_table_schemas_asks_for_a_reindex_when_the_index_is_missing():
    harness = Harness()
    error = redis.exceptions.ResponseError("idx: no such index")
    with (
        mock.patch.object(retriever, "get_table_info_by_name", mock.AsyncMock(side_effect=error)),
        mock.patch("basejump.core.service.agents.tools.utils.update_llm_tokens", mock.AsyncMock()),
        pytest.raises(errors.SQLIndexError, match=constants.REINDEXING_DB_ERROR_MSG),
    ):
        await harness.tool.get_table_schemas(tables=["sales.orders"])


# === Reading table info from Redis by name ===


class FakeSearchRedis:
    """Returns the stored documents a page at a time, as FT.SEARCH does"""

    def __init__(self, docs: list[dict]):
        self.docs = docs
        self.calls: list[tuple[str, str, int, int]] = []

    def ft(self, index_name: str):
        outer = self

        class Search:
            async def search(self, query):
                start, num = query._offset, query._num
                outer.calls.append((index_name, query.query_string(), start, num))
                page = outer.docs[start : start + num]
                docs = [SimpleNamespace(_node_content=json.dumps({"metadata": metadata})) for metadata in page]
                return SimpleNamespace(docs=docs, total=len(outer.docs))

        return Search()


async def get_by_name(fake: FakeSearchRedis, names: list[str]) -> dict[str, str]:
    return await vector_utils.get_table_info_by_name(
        index_name="idx", table_names=names, db_uuid=DB_UUID, client_uuid=CLIENT_UUID, redis_client_async=fake  # type: ignore[arg-type]
    )


async def test_table_info_by_name_filters_on_names_database_client_and_vector_type():
    fake = FakeSearchRedis([{"name": "sales.orders", "table_info": "orders info"}])
    assert await get_by_name(fake, ["sales.orders", "my schema.t-1"]) == {"sales.orders": "orders info"}
    index_name, query_string, start, num = fake.calls[0]
    escaped_db_uuid = str(DB_UUID).replace("-", "\\-")
    escaped_client_uuid = str(CLIENT_UUID).replace("-", "\\-")
    assert index_name == "idx"
    assert query_string == (
        "(@name:{sales\\.orders|my\\ schema\\.t\\-1}) "
        f"(@db_uuid:{{{escaped_db_uuid}}}) (@client_uuid:{{{escaped_client_uuid}}}) (@vector_type:{{TABLE}})"
    )
    assert (start, num) == (0, 10)


async def test_table_info_by_name_reads_every_page():
    names = [f"s.t{idx}" for idx in range(20)]
    # More documents than names, as when the index matches a name in another case as well
    docs = [{"name": name, "table_info": f"info {name}"} for name in names]
    docs += [{"name": name.upper(), "table_info": "other"} for name in names[:5]]
    fake = FakeSearchRedis(docs)
    assert await get_by_name(fake, names) == {name: f"info {name}" for name in names}
    # The matches have no order, so they are not paged through: all of them are read again at once
    assert [(start, num) for _, _, start, num in fake.calls] == [(0, 20), (0, 25)]


async def test_table_info_by_name_looks_many_names_up_in_several_searches(monkeypatch):
    monkeypatch.setattr(vector_utils, "TABLE_INFO_NAMES_PER_SEARCH", 2)
    names = [f"s.t{idx}" for idx in range(5)]
    fake = FakeSearchRedis([{"name": name, "table_info": f"info {name}"} for name in names])
    assert await get_by_name(fake, names) == {name: f"info {name}" for name in names}
    assert [query_string.split(" ")[0] for _, query_string, _, _ in fake.calls] == [
        "(@name:{s\\.t0|s\\.t1})",
        "(@name:{s\\.t2|s\\.t3})",
        "(@name:{s\\.t4})",
    ]


async def test_table_info_by_name_leaves_out_tables_that_were_not_asked_for():
    fake = FakeSearchRedis(
        [
            {"name": "SALES.ORDERS", "table_info": "other table"},
            {"name": "sales.orders", "table_info": "orders info"},
            {"name": "sales.empty"},
        ]
    )
    assert await get_by_name(fake, ["sales.orders", "sales.empty", "sales.missing"]) == {"sales.orders": "orders info"}


async def test_table_info_by_name_of_no_tables_does_not_search():
    fake = FakeSearchRedis([])
    assert await get_by_name(fake, []) == {}
    assert fake.calls == []


# === get_tools ===


class FakeSession:
    def __init__(self):
        self.commits = 0

    async def commit(self):
        self.commits += 1


def db_table(name: str, context: Optional[str] = None, ignore: bool = False) -> SimpleNamespace:
    return SimpleNamespace(table_name=name, tbl_uuid=uuid.uuid4(), context=context, ignore=ignore)


class ToolsHarness:
    """A table retriever tool set up by get_tools, with the database lookups replaced"""

    def __init__(self, monkeypatch, demo: Optional[SimpleNamespace] = None, index_name: Optional[str] = "idx"):
        self.conn_table_calls = 0
        self.session = FakeSession()
        self.store = RedisLikeVectorStore(nodes=[], queries=[])
        self.token_counter = TokenCountingHandler()
        callback_manager = CallbackManager([self.token_counter])
        embed_model = WordEmbedding()
        self.store.add([index_node(name, text, embed_model) for name, text in INDEXED.items()])

        async def get_vector_connection_from_id(db, vector_id):
            return SimpleNamespace(
                vector_uuid=VECTOR_UUID,
                vector_database_vendor=enums.VectorVendorType.REDIS,
                vector_datasource_type=enums.VectorSourceType.TABLE,
                index_name=index_name,
            )

        async def get_demo_tbl_info(db, vector_id):
            return demo

        async def get_conn_tables(db, conn_id):
            self.conn_table_calls += 1
            assert conn_id == CONN_ID
            return [db_table(name, DESCRIPTIONS.get(name)) for name in PERMITTED]

        monkeypatch.setattr(retriever.crud_connection, "get_vector_connection_from_id", get_vector_connection_from_id)
        monkeypatch.setattr(retriever.crud_connection, "get_demo_tbl_info", get_demo_tbl_info)
        monkeypatch.setattr(retriever.crud_table, "get_conn_tables", get_conn_tables)
        monkeypatch.setattr(
            AICatalog, "get_embedding_model", lambda self, model_info: WordEmbedding(callback_manager=callback_manager)
        )
        monkeypatch.setattr(vector_utils, "get_redis_vector_store", lambda **kwargs: self.store)
        sql_tool_context = SimpleNamespace(
            service_context=SimpleNamespace(embedding_model_info=None, redis_client_async=FakeRedis()),
            client_conn_params=SimpleNamespace(
                schemas=[], data_source_desc="The shop.", database_type=SimpleNamespace(value="postgres")
            ),
            conn_id=CONN_ID,
            db_id=1,
            vector_id=5,
            db_uuid=DB_UUID,
            verbose=False,
        )
        prompt_metadata = SimpleNamespace(client_id=3, client_uuid=CLIENT_UUID, callback_manager=callback_manager)
        self.tool = TableRetrieverTool(
            db=self.session,  # type: ignore[arg-type]
            llm=mock.MagicMock(),
            sql_tool_context=sql_tool_context,  # type: ignore[arg-type]
            prompt_metadata=prompt_metadata,  # type: ignore[arg-type]
        )


async def test_get_tools_returns_the_four_table_tools(monkeypatch):
    harness = ToolsHarness(monkeypatch)
    tools = await harness.tool.get_tools()
    assert [tool.metadata.name for tool in tools] == [
        f"get_sql_tables_{CONN_ID}",
        LIST_TOOL,
        SEARCH_TOOL,
        SCHEMAS_TOOL,
    ]
    assert [tool.metadata.name for tool in tools] == [
        constants.get_sql_tables_tool_nm(conn_id=CONN_ID),
        constants.get_list_tables_tool_nm(conn_id=CONN_ID),
        constants.get_search_tables_tool_nm(conn_id=CONN_ID),
        constants.get_table_schemas_tool_nm(conn_id=CONN_ID),
    ]
    # The permitted tables are read once, and the transaction is closed before the tools are called
    assert harness.conn_table_calls == 1
    assert harness.session.commits == 1
    assert [(table.name, table.description) for table in harness.tool.catalog_tables] == [
        (name, DESCRIPTIONS.get(name)) for name in PERMITTED
    ]
    assert str(tools[0].metadata.description).endswith(
        "Here is a description of the SQL database connection: The shop."
    )


async def test_table_tool_descriptions_are_within_the_limit_whatever_the_connection_description(monkeypatch):
    async def tools_with(data_source_desc: str):
        harness = ToolsHarness(monkeypatch)
        harness.tool.client_conn_params.data_source_desc = data_source_desc
        tools = await harness.tool.get_tools()
        for tool in tools:
            # Raises when the description is over the limit of the OpenAI models
            tool.metadata.to_openai_tool()
            assert len(str(tool.metadata.description)) <= MAX_TOOL_DESCRIPTION_CHARS
        return tools

    # A connection description of a realistic length is given whole
    realistic = ("Orders, customers, products and payments of an online shop, loaded nightly. " * 4)[:300]
    tools = await tools_with(realistic)
    assert str(tools[0].metadata.description).endswith("connection: " + realistic.strip())
    # The connection's description has no length limit, and a long one is cut to fit
    tools = await tools_with("orders " * 10_000)
    assert str(tools[0].metadata.description).endswith("orders orders...")
    # Without one, the description doesn't announce it
    tools = await tools_with("")
    assert "description of the SQL database connection" not in str(tools[0].metadata.description)


async def test_only_one_tool_name_starts_with_the_prefix_of_get_sql_tables(monkeypatch):
    """The fake AI and the parsing of thoughts find get_sql_tables by its prefix"""
    tools = await ToolsHarness(monkeypatch).tool.get_tools()
    names = [str(tool.metadata.name) for tool in tools]
    assert [name for name in names if constants.SQL_TABLES_TOOL_NM_PREFIX in name] == [f"get_sql_tables_{CONN_ID}"]
    assert not [name for name in names if constants.SQL_EXEC_TOOL_NM_PREFIX in name]
    for name in names:
        assert agent_utils.parse_message(f"I will call {name} now") == []


async def test_tool_arguments_are_lists_and_optional_filters(monkeypatch):
    tools = {tool.metadata.name: tool for tool in await ToolsHarness(monkeypatch).tool.get_tools()}
    list_params = tools[LIST_TOOL].metadata.get_parameters_dict()
    assert set(list_params["properties"]) == {"schema_name", "name_contains"}
    assert "required" not in list_params
    search_params = tools[SEARCH_TOOL].metadata.get_parameters_dict()
    assert search_params["required"] == ["queries"]
    assert search_params["properties"]["queries"] == {"items": {"type": "string"}, "title": "Queries", "type": "array"}
    assert search_params["properties"]["top_k"]["default"] == 10
    assert set(search_params["properties"]) == {"queries", "top_k", "tables", "schema_name"}
    schemas_params = tools[SCHEMAS_TOOL].metadata.get_parameters_dict()
    assert schemas_params["required"] == ["tables"]
    assert schemas_params["properties"]["tables"]["type"] == "array"


async def test_tools_from_get_tools_only_show_permitted_tables(monkeypatch):
    harness = ToolsHarness(monkeypatch)
    tools = {tool.metadata.name: tool for tool in await harness.tool.get_tools()}

    listed = str((await tools[LIST_TOOL].acall()).content)
    assert "sales.orders - One row per order" in listed and "hr." not in listed

    searched = str((await tools[SEARCH_TOOL].acall(queries=["employee salaries"], tables=["hr.salaries"])).content)
    assert "hr.salaries" not in searched.replace("Not found (unknown or not permitted): hr.salaries", "")
    searched = str((await tools[SEARCH_TOOL].acall(queries=["employee salaries and bonuses"], top_k=30)).content)
    assert "hr." not in searched and "1. " in searched
    # The query embeddings are recorded for the conversation
    assert len(harness.token_counter.embedding_token_counts) == 1

    fetched: list[dict] = []

    async def get_table_info_by_name(**kwargs):
        fetched.append(kwargs)
        return {name: table_info(name) for name in kwargs["table_names"]}

    monkeypatch.setattr(retriever, "get_table_info_by_name", get_table_info_by_name)
    monkeypatch.setattr(retriever.tool_utils, "update_llm_tokens", mock.AsyncMock())
    schemas = str((await tools[SCHEMAS_TOOL].acall(tables=["hr.salaries", "sales.orders"])).content)
    assert fetched[0]["table_names"] == ["sales.orders"]
    assert "table_name: sales.orders" in schemas and "table_name: hr." not in schemas


async def test_get_sql_tables_points_to_the_other_tools(monkeypatch):
    harness = ToolsHarness(monkeypatch)
    tools = {tool.metadata.name: tool for tool in await harness.tool.get_tools()}
    monkeypatch.setattr(retriever.tool_utils, "update_llm_tokens", mock.AsyncMock())
    output = str((await tools[f"get_sql_tables_{CONN_ID}"].acall(inquiry="customer orders with totals")).content)
    assert output.startswith("Here are the SQL tables relevant to your following inquiry")
    assert "table_name: sales.orders" in output and "table_name: hr." not in output
    assert output.endswith(
        f"If a table you need is missing, use {LIST_TOOL} to see the names of all tables or {SEARCH_TOOL} to search "
        f"for tables, then {SCHEMAS_TOOL} to get their columns."
    )


async def test_demo_connection_uses_the_demo_database_in_the_demo_clients_index(monkeypatch):
    demo_db_uuid, demo_client_uuid = uuid.uuid4(), uuid.uuid4()
    demo = SimpleNamespace(demo_db_uuid=demo_db_uuid, demo_client_id=205, demo_client_uuid=demo_client_uuid)
    harness = ToolsHarness(monkeypatch, demo=demo, index_name=None)
    tools = {tool.metadata.name: tool for tool in await harness.tool.get_tools()}

    await tools[SEARCH_TOOL].acall(queries=["orders"], tables=["sales.orders"])
    filters = {(f.key, f.value) for f in harness.store.queries[-1].filters.filters}
    assert filters == {
        ("name", "sales.orders"),
        ("db_uuid", str(demo_db_uuid)),
        ("client_uuid", str(demo_client_uuid)),
        ("vector_type", enums.VectorSourceType.TABLE.value),
    }

    fetch = mock.AsyncMock(return_value={"sales.orders": table_info("sales.orders")})
    monkeypatch.setattr(retriever, "get_table_info_by_name", fetch)
    monkeypatch.setattr(retriever.tool_utils, "update_llm_tokens", mock.AsyncMock())
    await tools[SCHEMAS_TOOL].acall(tables=["sales.orders"])
    assert fetch.await_args is not None
    kwargs = fetch.await_args.kwargs
    assert (kwargs["db_uuid"], kwargs["client_uuid"]) == (demo_db_uuid, demo_client_uuid)
    assert kwargs["index_name"] == vector_utils.get_index_name(client_id=205)
