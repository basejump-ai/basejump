import asyncio
import copy
import uuid
from typing import Callable, Iterable, NoReturn, Optional, Sequence

import redis
from llama_index.core import VectorStoreIndex
from llama_index.core.indices.struct_store.sql_retriever import SQLTableRetriever
from llama_index.core.llms.function_calling import FunctionCallingLLM
from llama_index.core.objects import SQLTableNodeMapping, base
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import NodeWithScore, QueryBundle
from llama_index.core.tools import FunctionTool
from llama_index.core.tools.function_tool import create_tool_metadata
from llama_index.core.vector_stores import (
    FilterOperator,
    MetadataFilter,
    MetadataFilters,
)
from llama_index.vector_stores.redis.base import NO_DOCS
from sqlalchemy.ext.asyncio import AsyncSession

from basejump.core.common.config.logconfig import set_logging
from basejump.core.database.client.index import index_update_failed
from basejump.core.database.crud import crud_connection, crud_table
from basejump.core.database.manager import TableManager
from basejump.core.database.vector.utils import (
    get_index_name,
    get_table_info_by_name,
    get_vector_idx,
)
from basejump.core.models import constants, enums, errors
from basejump.core.models import schemas as sch
from basejump.core.models.ai.catalog import AICatalog
from basejump.core.models.prompts import (
    requested_sql_tables_prompt,
    retrieved_sql_tables_prompt,
)
from basejump.core.service.agents.tools import utils as tool_utils
from basejump.core.service.agents.tools.base import BaseTool, describe_tool
from basejump.core.service.agents.tools.sql import table_catalog
from basejump.core.service.agents.tools.sql.table_catalog import (
    CatalogTable,
    TableFamily,
)

logger = set_logging(handler_option="stream", name=__name__)

RELEVANCE_THRESHOLD = 0.1
MAX_SEARCH_QUERIES = 5
DEFAULT_SEARCH_TOP_K = 10
MAX_SEARCH_TOP_K = 30
# Tables of one family are shown as one search result, so more tables than results are read from the index
SEARCH_FETCH_MULTIPLE = 3
# When the tables read are of too few families to fill the results, this many times more are read
SEARCH_FETCH_GROWTH = 4
# About 4 characters per token. Tables over this are left out of get_table_schemas for the AI to ask for again.
TABLE_SCHEMAS_TOKEN_BUDGET = 30_000
MAX_TABLE_SCHEMAS = 20
# Tables of a family that do not all have the same columns are shown as this many sets of columns at most
MAX_FAMILY_VARIANTS = 3
NOT_FOUND_LABEL = "Not found (unknown or not permitted)"


class PermittedTablesPostprocessor(BaseNodePostprocessor):
    """Keeps only the tables whose names are exactly ones the connection is permitted to use.

    The index matches the names of its filter in any letter case, so it can return a table whose name differs from
    a permitted one only in case.
    """

    table_names: frozenset[str]

    def _postprocess_nodes(
        self, nodes: list[NodeWithScore], query_bundle: Optional[QueryBundle] = None
    ) -> list[NodeWithScore]:
        return [node for node in nodes if node.node.metadata.get("name") in self.table_names]


class TableRetrieverTool(BaseTool):
    # 12 tables cover as many questions as the sub-question step this replaced did, without its LLM calls
    TABLES_TO_RETRIEVE: int = 12

    def __init__(
        self,
        db: AsyncSession,
        llm: FunctionCallingLLM,
        sql_tool_context: sch.SQLToolContext,
        prompt_metadata: sch.PromptMetadata,
        use_docs: bool = False,
    ):
        self.db = db
        self.llm = llm
        self.service_context = sql_tool_context.service_context
        self.client_conn_params = sql_tool_context.client_conn_params
        self.conn_id = sql_tool_context.conn_id
        self.db_id = sql_tool_context.db_id
        self.vector_id = sql_tool_context.vector_id
        self.prompt_metadata = prompt_metadata
        self.db_uuid = sql_tool_context.db_uuid
        self.schemas = sql_tool_context.client_conn_params.schemas or []
        self.verbose = sql_tool_context.verbose
        self.is_demo = False
        self.retrieved_sql_tables = False
        self.use_docs = use_docs
        # The permitted tables of the connection, loaded once in get_tools. Tools are called after its transaction
        # is closed (and may be called concurrently), so they use this plain data instead of the DB session.
        self.catalog_tables: list[CatalogTable] = []

    # TODO: This would change to 'get sql' once we have a SQL specific model and
    # would take no input args
    async def get_tools(self) -> list[FunctionTool]:
        # SQL Table Vector Index setup
        vector_conn = await crud_connection.get_vector_connection_from_id(db=self.db, vector_id=self.vector_id)
        self.vector_uuid = copy.copy(vector_conn.vector_uuid)
        self.index_name = str(copy.copy(vector_conn.index_name))
        # Check if the table is a demo table
        demo_tbl_info = await crud_connection.get_demo_tbl_info(db=self.db, vector_id=self.vector_id)
        if demo_tbl_info:
            vector_db_uuid = demo_tbl_info.demo_db_uuid
            vector_client_id = str(demo_tbl_info.demo_client_id)
            vector_client_uuid = demo_tbl_info.demo_client_uuid
            self.is_demo = True
        else:
            vector_db_uuid = self.db_uuid
            vector_client_id = str(self.prompt_metadata.client_id)
            vector_client_uuid = self.prompt_metadata.client_uuid
        # The table tools look tables up in the index of whichever client's vectors are used, as the search does
        self.vector_db_uuid = vector_db_uuid
        self.vector_client_uuid = vector_client_uuid
        self.table_index_name = vector_conn.index_name or get_index_name(client_id=int(vector_client_id))
        logger.debug(
            f"""Using the following for vector indexes:
vector_client_id: {vector_client_id}
vector_client_uuid: {str(vector_client_uuid)}
vector_db_uuid: {str(vector_db_uuid)}
        """
        )
        self.table_index = await self.setup_sql_table_vector_index(
            vector_id=self.vector_id, client_id=int(vector_client_id)
        )
        self.filters = await self.get_table_metadata_filters(
            conn_id=self.conn_id, db_uuid=vector_db_uuid, client_uuid=vector_client_uuid
        )
        # Setup the SQL Retriever
        self.sql_retriever = self.setup_sql_retriever(top_k=self.TABLES_TO_RETRIEVE)
        list_tables_nm = constants.get_list_tables_tool_nm(conn_id=self.conn_id)
        search_tables_nm = constants.get_search_tables_tool_nm(conn_id=self.conn_id)
        table_schemas_nm = constants.get_table_schemas_tool_nm(conn_id=self.conn_id)
        # TODO: See if I need varying names for different databases
        sql_tool = self.make_tool(
            func=self.get_sql_tables,
            name=constants.get_sql_tables_tool_nm(conn_id=self.conn_id),
            description=f"""This tool returns a list of database tables that are relevant \
to your prompt that can be used in SQL queries. Use it first for a quick lookup: it searches the tables by meaning \
and returns the columns of the best matches. If a table you need is not returned, use {list_tables_nm} or \
{search_tables_nm} to find it and {table_schemas_nm} to get its columns.""",
            data_source_desc=self.client_conn_params.data_source_desc,
        )
        list_tables_tool = self.make_tool(
            func=self.list_tables,
            name=list_tables_nm,
            description=f"""This tool lists every table of the SQL database connection by name, with a short \
description where one exists and without columns. Use it to see what exists when {sql_tool.metadata.name} did not \
return a table you need. Both arguments are optional: schema_name lists only the tables of that schema and \
name_contains only the tables whose names contain that text. Tables that differ only by a trailing number, such as \
one table per day, are shown as one line ending in *. Then use {table_schemas_nm} to get the columns of the tables \
you pick.""",
        )
        search_tables_tool = self.make_tool(
            func=self.search_tables,
            name=search_tables_nm,
            description=f"""This tool searches the tables of the SQL database connection by meaning and returns, \
for each query, a ranked list of table names with a similarity score (higher is more similar) and without columns. \
Use it for large databases: pass up to {MAX_SEARCH_QUERIES} queries at once in queries, each describing one thing \
you are looking for. Tables that differ only by a trailing number are one result ending in *, as in \
{list_tables_nm}. top_k is the number of results returned for each query (default {DEFAULT_SEARCH_TOP_K}, at most \
{MAX_SEARCH_TOP_K}). Optionally pass tables (full table names) to score only those tables against the queries, or \
schema_name to search only one schema. Then use {table_schemas_nm} to get the columns of the tables you pick.""",
        )
        table_schemas_tool = self.make_tool(
            func=self.get_table_schemas,
            name=table_schemas_nm,
            description=f"""This tool returns the columns of the tables you name. Use it once you know which \
tables you want, for example from {list_tables_nm} or {search_tables_nm}. Pass up to {MAX_TABLE_SCHEMAS} full table \
names (including the schema) in tables. A name ending in * from {list_tables_nm} returns the columns those \
tables have, shown once for the tables that share them, and says which tables have which columns.""",
        )
        self.retrieved_sql_tables = True
        await self.db.commit()  # NOTE: Closing transaction to avoid idle in transaction
        return [sql_tool, list_tables_tool, search_tables_tool, table_schemas_tool]

    @staticmethod
    def make_tool(func: Callable, name: str, description: str, data_source_desc: Optional[str] = None) -> FunctionTool:
        if func.__name__ not in name:
            raise errors.InvariantViolation(f"Tool name {name} should contain the function name {func.__name__}")
        tool_metadata = create_tool_metadata(
            fn=func, name=name, description=describe_tool(description, data_source_desc=data_source_desc)
        )
        return FunctionTool.from_defaults(fn=func, async_fn=func, tool_metadata=tool_metadata)

    async def setup_sql_table_vector_index(self, vector_id: int, client_id: int) -> VectorStoreIndex:
        """Load the vector index"""
        # Get the vector DB
        vector_db = await crud_connection.get_vector_connection_from_id(db=self.db, vector_id=vector_id)
        # Initialize the environment
        vector_schema = sch.VectorDBSchema.model_validate(vector_db)
        # The callback manager records the query embeddings made when retrieving tables
        ai_catalog = AICatalog(callback_manager=self.prompt_metadata.callback_manager)
        embed_model = ai_catalog.get_embedding_model(model_info=self.service_context.embedding_model_info)
        table_index = get_vector_idx(
            client_id=client_id,
            vector_schema=vector_schema,
            embed_model=embed_model,
            redis_client_async=self.service_context.redis_client_async,
        )

        return table_index

    async def get_table_metadata_filters(
        self, conn_id: int, db_uuid: uuid.UUID, client_uuid: uuid.UUID
    ) -> MetadataFilters:
        """Get the tables for the connection based on the metadata filter

        Returns
        -------
        filters
            Metadata filters for the index
        """
        tables = await crud_table.get_conn_tables(db=self.db, conn_id=conn_id)
        if not tables:
            # Check if the DB is still indexing
            running_db_index_binary = await self.service_context.redis_client_async.hget(  # type: ignore
                str(self.vector_uuid), enums.RedisHashKeys.DB_INDEX_STATUS_KEY.value
            )
            logger.warning("Here is the vector UUID to use to debug: %s", str(self.vector_uuid))
            if running_db_index_binary:
                running_db_index = running_db_index_binary.decode("utf-8")
                if running_db_index == enums.RedisValues.NO_TABLES_ERR.value:
                    logger.error(enums.RedisValues.NO_TABLES_ERR.value)
                    raise Exception(constants.NO_TABLES)
                elif running_db_index == enums.RedisValues.NO_PERMITTED_TABLES_ERR.value:
                    logger.error(enums.RedisValues.NO_PERMITTED_TABLES_ERR.value)
                    raise Exception(constants.NO_PERMITTED_TABLES)
                elif running_db_index == enums.RedisValues.ERROR_RUNNING_DB_INDEX.value:
                    logger.error(enums.RedisValues.ERROR_RUNNING_DB_INDEX.value)
                    raise Exception(enums.RedisValues.ERROR_RUNNING_DB_INDEX.value)
                elif running_db_index == enums.RedisValues.RUNNING_DB_INDEX.value:
                    raise Exception(constants.INDEX_DB_ERROR_MSG)
                else:
                    raise ValueError(constants.NO_TABLES)
            else:
                raise ValueError(constants.NO_TABLES)
        # Keep plain data instead of the ORM objects, which belong to a transaction that is closed before tool calls
        self.catalog_tables = self.to_catalog_tables(
            tables=[(table.table_name, table.context) for table in tables if not table.ignore]
        )
        return self.build_table_metadata_filters(
            table_names=[table.stored_name for table in self.catalog_tables], db_uuid=db_uuid, client_uuid=client_uuid
        )

    def to_catalog_tables(self, tables: Sequence[tuple[str, Optional[str]]]) -> list[CatalogTable]:
        """The catalog of tables from their stored names and descriptions, with templated schema names rendered"""
        catalog_tables = []
        for table_name, description in tables:
            rendered_name, problems = TableManager.render_table_name(table_name=table_name, schemas=self.schemas)
            catalog_tables.append(
                CatalogTable(
                    name=rendered_name,
                    stored_name=table_name,
                    description=description,
                    unresolved_jinja=bool(problems),
                )
            )
        return catalog_tables

    @staticmethod
    def build_table_metadata_filters(
        table_names: Sequence[str], db_uuid: uuid.UUID, client_uuid: uuid.UUID
    ) -> MetadataFilters:
        """Filters for the tables with these names in the index of this database"""
        metadata_filters = []
        for table_name in table_names:
            metadata_filters.append(MetadataFilter(key="name", value=table_name, operator=FilterOperator.IN))
        metadata_filters += [
            MetadataFilter(key="db_uuid", value=str(db_uuid), operator=FilterOperator.EQ),
            MetadataFilter(key="client_uuid", value=str(client_uuid), operator=FilterOperator.EQ),
            MetadataFilter(key="vector_type", value=enums.VectorSourceType.TABLE.value, operator=FilterOperator.EQ),
        ]
        return MetadataFilters(filters=metadata_filters)

    def setup_sql_retriever(self, top_k: int, permitted_names: Optional[Iterable[str]] = None) -> SQLTableRetriever:
        """Return the SQL engine.

        Only tables with exactly one of the permitted names are retrieved. They are the tables of the catalog unless
        other names are passed, as by a caller whose filters are not built from the catalog.
        """
        index_table_retriever = self.table_index.as_retriever(similarity_top_k=top_k, filters=self.filters)
        if permitted_names is None:
            permitted_names = [table.stored_name for table in self.catalog_tables]
        table_retriever = base.ObjectRetriever(
            retriever=index_table_retriever,
            object_node_mapping=SQLTableNodeMapping(),
            node_postprocessors=[PermittedTablesPostprocessor(table_names=frozenset(permitted_names))],
        )
        sql_retriever = SQLTableRetriever(
            table_retriever=table_retriever,
        )
        return sql_retriever

    async def get_sql_tables(self, inquiry):
        """Retrieve SQL tables to use in the SQL query"""
        # Need more tokens for large SQL queries
        logger.debug("Here is the get SQL tables inquiry: %s", inquiry)
        await tool_utils.update_llm_tokens(llm=self.llm, max_tokens=8000)
        try:
            tables = await self.get_sql_tables_helper(inquiry=inquiry, sql_retriever=self.sql_retriever)
            tables_str = "\n\n".join(tables)
        except errors.NoRelevantTables as e:
            logger.warning("The AI was unable to find any relevant tables")
            return f"{e} {self.more_tables_hint()}"
        if self.verbose:
            logger.debug("Here are the retrieved tables: %s", tables_str)
        # Resolve the jinja in the templated schema names of the table names. Descriptions and other metadata are
        # left as they are, even when they contain jinja syntax.
        rendered_tables = []
        unresolved = []
        for table_info in tables:
            rendered_table, table_unresolved = TableManager.render_table_names(
                table_info=table_info, schemas=self.schemas
            )
            rendered_tables.append(rendered_table)
            unresolved += table_unresolved
        if unresolved:
            logger.warning("These table names still have jinja in them after rendering: %s", unresolved)
            logger.warning("Here are the retrieved tables: %s", tables_str)
            # A table name the AI can't query is of no use to it, so halt and send the error to the user
            raise Exception(constants.UNRESOLVED_JINJA)
        tables_str = "\n\n".join(rendered_tables)
        logger.debug("Here are the schemas: %s", self.schemas)
        formatted_prompt = retrieved_sql_tables_prompt(
            inquiry=inquiry,
            schema=tables_str,
            db_type=self.client_conn_params.database_type.value,
            run_sql_query_tool=constants.get_sql_execution_tool_nm(conn_id=self.conn_id),
            docs_tool=constants.get_docs_tool_nm(db_id=self.db_id),
            use_docs=self.use_docs,
            more_tables_hint=self.more_tables_hint(),
        )
        # HACK: Patch for a bug where sometimes the formatted prompt may equal "None"
        # TODO: Fix so this patch is no longer necessary
        if not formatted_prompt or formatted_prompt == "None":
            logger.warning("Formatted prompt = None")
            formatted_prompt = "No tables found based on that inquiry"
        return formatted_prompt
        # TODO: Use async task group or async for here to quickly get all tables
        # (this is referring to within the _aget_table_context method)

    async def get_sql_tables_helper(self, inquiry: str, sql_retriever: SQLTableRetriever) -> list:
        query_bundle = QueryBundle(inquiry)
        await self.check_index_update()
        try:
            tables = await sql_retriever._aget_table_context(
                query_bundle=query_bundle, relevance_threshold=RELEVANCE_THRESHOLD
            )
        except Exception as e:
            self.raise_index_error(e)
        if not tables:
            raise errors.NoRelevantTables(
                """No relevant tables found for this question. Please rephrase your question and try again \
or check the underlying SQL database connection for misconfiguration."""
            )
        return tables

    async def check_index_update(self) -> None:
        # A failed write to the index stays flagged until an update, index or reindex of the database succeeds.
        # Until then the index may be missing tables, so it is not queried and a reindex is asked for instead.
        if await index_update_failed(
            redis_client_async=self.service_context.redis_client_async, vector_uuid=self.vector_uuid
        ):
            logger.warning(f"The last update of the index for vector {self.vector_uuid} failed, so it needs a reindex")
            raise errors.SQLIndexError(constants.REINDEXING_DB_ERROR_MSG)

    @staticmethod
    def raise_index_error(e: Exception) -> NoReturn:
        """Ask for a reindex when the error is from a missing or empty index, and raise the error as it is otherwise"""
        logger.error(e)
        if isinstance(e, redis.exceptions.ResponseError):
            logger.warning("Index not found: %s", str(e))
        elif NO_DOCS in str(e):
            logger.warning("No docs found in index: %s", str(e))
        else:
            raise e
        raise errors.SQLIndexError(constants.REINDEXING_DB_ERROR_MSG) from e

    def more_tables_hint(self) -> str:
        return (
            f"If a table you need is missing, use {constants.get_list_tables_tool_nm(conn_id=self.conn_id)} to see "
            f"the names of all tables or {constants.get_search_tables_tool_nm(conn_id=self.conn_id)} to search for "
            f"tables, then {constants.get_table_schemas_tool_nm(conn_id=self.conn_id)} to get their columns."
        )

    @staticmethod
    def check_resolved_jinja(tables: Sequence[CatalogTable]) -> None:
        unresolved = [table.stored_name for table in tables if table.unresolved_jinja]
        if unresolved:
            logger.warning("These table names still have jinja in them after rendering: %s", unresolved)
            # A table name the AI can't query is of no use to it, so halt and send the error to the user
            raise Exception(constants.UNRESOLVED_JINJA)

    def queryable_tables(self) -> tuple[list[CatalogTable], Optional[str]]:
        """The tables of the catalog the AI can query, and a note on the ones it can't when there are any.

        A table whose schema name still has jinja in it can't be queried. The other tables are still listed and
        searched, and the note has the AI tell the user what is wrong with the connection.
        """
        unresolved = [table.stored_name for table in self.catalog_tables if table.unresolved_jinja]
        if not unresolved:
            return self.catalog_tables, None
        logger.warning("These table names still have jinja in them after rendering: %s", unresolved)
        tables = [table for table in self.catalog_tables if not table.unresolved_jinja]
        left_out = "1 table is" if len(unresolved) == 1 else f"{len(unresolved)} tables are"
        return tables, f"{left_out} left out because it can't be queried. Tell the user: {constants.UNRESOLVED_JINJA}"

    @staticmethod
    def to_list(value: object) -> list[str]:
        """The list the AI passed, or a list of the single value it passed instead of one"""
        if value is None:
            return []
        if isinstance(value, (list, tuple, set)):
            return [str(item) for item in value]
        return [str(value)]

    @staticmethod
    def member_tables(items: Sequence[table_catalog.CatalogItem]) -> list[CatalogTable]:
        tables: list[CatalogTable] = []
        for item in items:
            tables += list(item.members) if isinstance(item, TableFamily) else [item]
        return tables

    async def list_tables(self, schema_name: Optional[str] = None, name_contains: Optional[str] = None) -> str:
        """List the names and descriptions of the tables that can be used in SQL queries"""
        logger.debug(
            "Listing tables with these filters: %s", {"schema_name": schema_name, "name_contains": name_contains}
        )
        tables, unresolved_note = self.queryable_tables()
        listed = table_catalog.render_catalog(
            tables=tables,
            schema_name=schema_name,
            name_contains=name_contains,
            token_budget=table_catalog.CATALOG_TOKEN_BUDGET,
            search_tool=constants.get_search_tables_tool_nm(conn_id=self.conn_id),
        )
        return f"{listed}\n\n{unresolved_note}" if unresolved_note else listed

    async def search_tables(
        self,
        queries: list[str],
        top_k: int = DEFAULT_SEARCH_TOP_K,
        tables: Optional[list[str]] = None,
        schema_name: Optional[str] = None,
    ) -> str:
        """Search for tables by meaning and return their names and similarity scores for each query"""
        logger.debug("Searching tables with: %s", {"queries": queries, "top_k": top_k, "tables": tables})
        notes = []
        cleaned_queries = list(dict.fromkeys(query.strip() for query in self.to_list(queries) if query.strip()))
        if not cleaned_queries:
            return "No queries given. Pass at least one query describing the tables you are looking for in queries."
        if len(cleaned_queries) > MAX_SEARCH_QUERIES:
            notes.append(
                f"Only the first {MAX_SEARCH_QUERIES} of the {len(cleaned_queries)} queries were searched. "
                "Call again with the rest."
            )
            cleaned_queries = cleaned_queries[:MAX_SEARCH_QUERIES]
        try:
            requested_top_k = int(top_k)
        except (TypeError, ValueError):
            requested_top_k = DEFAULT_SEARCH_TOP_K
        clamped_top_k = min(max(requested_top_k, 1), MAX_SEARCH_TOP_K)
        if clamped_top_k != requested_top_k:
            notes.append(f"top_k must be from 1 to {MAX_SEARCH_TOP_K}, so {clamped_top_k} was used.")
        # The tables to search are narrowed down from the permitted tables, so they are never more than those
        queryable, unresolved_note = self.queryable_tables()
        if unresolved_note:
            notes.append(unresolved_note)
        candidates = table_catalog.filter_tables(tables=queryable, schema_name=schema_name)
        not_found: list[str] = []
        table_names = self.to_list(tables)
        if table_names:
            found, not_found = table_catalog.resolve_table_names(names=table_names, tables=candidates)
            candidates = self.member_tables(found)
        if not_found:
            notes.append(f"{NOT_FOUND_LABEL}: {', '.join(not_found)}")
        if not candidates:
            list_tables_nm = constants.get_list_tables_tool_nm(conn_id=self.conn_id)
            notes.insert(0, f"There are no tables to search with those arguments. Use {list_tables_nm} to see them.")
            return "\n".join(notes)
        await self.check_index_update()
        filters = self.build_table_metadata_filters(
            table_names=[table.stored_name for table in candidates],
            db_uuid=self.vector_db_uuid,
            client_uuid=self.vector_client_uuid,
        )
        try:
            # The relevance threshold of get_sql_tables is not used: the scores are returned for the AI to judge
            results = await asyncio.gather(
                *[
                    self.search_query(query=query, candidates=candidates, filters=filters, top_k=clamped_top_k)
                    for query in cleaned_queries
                ]
            )
        except Exception as e:
            self.raise_index_error(e)
        sections = [
            self.format_search_results(query=query, search_results=search_results)
            for query, search_results in zip(cleaned_queries, results)
        ]
        sections += notes
        sections.append(
            f"Use {constants.get_table_schemas_tool_nm(conn_id=self.conn_id)} to get the columns of the tables you "
            "pick."
        )
        return "\n\n".join(sections)

    async def search_query(
        self, query: str, candidates: Sequence[CatalogTable], filters: MetadataFilters, top_k: int
    ) -> list[table_catalog.SearchResult]:
        """The best top_k results of one query, in which the tables of a family are one result"""
        by_stored_name = {table.stored_name: table for table in candidates}
        # Embedded once, as the retriever would, since the index may be read more than once
        embedding = await self.table_index._embed_model.aget_agg_embedding_from_queries([query])
        fetch_k = min(top_k * SEARCH_FETCH_MULTIPLE, len(candidates))
        while True:
            retriever = self.table_index.as_retriever(similarity_top_k=fetch_k, filters=filters)
            nodes = await retriever.aretrieve(QueryBundle(query_str=query, embedding=embedding))
            hits = []
            for node in nodes:
                table = by_stored_name.get(str(node.node.metadata.get("name")))
                if table is None:
                    # The index matches names in any case, so only an exact match is a table that may be shown
                    logger.warning("Dropping a search result that is not one of the tables searched")
                    continue
                hits.append((table, node.score or 0.0))
            # top_k counts the lines shown, in which the tables of a family are one line
            search_results = table_catalog.collapse_search_hits(
                hits=hits, catalog_tables=self.catalog_tables, searched_tables=candidates, top_k=top_k
            )
            # The tables of a large family can be all that was read, leaving the other tables unread
            if len(search_results) >= top_k or len(nodes) < fetch_k or fetch_k >= len(candidates):
                return search_results
            fetch_k = min(fetch_k * SEARCH_FETCH_GROWTH, len(candidates))

    @staticmethod
    def format_search_results(query: str, search_results: Sequence[table_catalog.SearchResult]) -> str:
        lines = [f"Query: {query}"]
        for search_result in search_results:
            line = f"{len(lines)}. {search_result.name} (score {search_result.score:.3f}"
            if search_result.best_matches:
                line += f", best match {', '.join(search_result.best_matches)}"
            line += ")"
            description = table_catalog.format_description(search_result.description)
            lines.append(f"{line} - {description}" if description else line)
        if len(lines) == 1:
            lines.append("No tables found.")
        return "\n".join(lines)

    async def get_table_schemas(self, tables: list[str]) -> str:
        """Get the columns of tables by their names to use in the SQL query"""
        logger.debug("Getting the schemas of tables: %s", tables)
        # Need more tokens for large SQL queries
        await tool_utils.update_llm_tokens(llm=self.llm, max_tokens=8000)
        list_tables_nm = constants.get_list_tables_tool_nm(conn_id=self.conn_id)
        notes = []
        table_names = list(dict.fromkeys(name.strip() for name in self.to_list(tables) if name.strip()))
        if not table_names:
            return f"No tables given. Pass full table names in tables. Use {list_tables_nm} to see the table names."
        if len(table_names) > MAX_TABLE_SCHEMAS:
            notes.append(
                f"Only the first {MAX_TABLE_SCHEMAS} of the {len(table_names)} tables were looked up. "
                "Call again with the rest."
            )
            table_names = table_names[:MAX_TABLE_SCHEMAS]
        found, not_found = table_catalog.resolve_table_names(names=table_names, tables=self.catalog_tables)
        if not_found:
            notes.append(
                f"{NOT_FOUND_LABEL}: {', '.join(not_found)}. Use {list_tables_nm} to see the full table names."
            )
        # Every member of a family is looked up: they are alike in name only, so their columns are compared
        requested = list({table.stored_name: table for table in self.member_tables(found)}.values())
        self.check_resolved_jinja(requested)
        table_info: dict[str, str] = {}
        if requested:
            await self.check_index_update()
            try:
                table_info = await get_table_info_by_name(
                    index_name=self.table_index_name,
                    table_names=[table.stored_name for table in requested],
                    db_uuid=self.vector_db_uuid,
                    client_uuid=self.vector_client_uuid,
                    redis_client_async=self.service_context.redis_client_async,
                )
            except Exception as e:
                self.raise_index_error(e)
        variants = {
            item.name: self.family_variants(family=item, table_info=table_info)
            for item in found
            if isinstance(item, TableFamily)
        }
        # A table whose columns are shown for its family is not shown a second time for itself
        shown_for_family = {table.stored_name for shown in variants.values() for table, _ in shown}
        rendered_tables: list[str] = []
        not_indexed = []
        left_out: list[str] = []
        unresolved = []
        tokens = 0
        for item in found:
            if isinstance(item, TableFamily):
                not_indexed += self.family_members_not_indexed(family=item, table_info=table_info)
                shown = variants[item.name]
            elif item.stored_name in shown_for_family:
                continue
            elif item.stored_name not in table_info:
                not_indexed.append(item.name)
                shown = []
            else:
                shown = [(item, "")]
            if not shown:
                continue
            rendered = []
            for table, note in shown:
                # Resolve the jinja in the templated schema names of the table names, as get_sql_tables does
                rendered_table, table_unresolved = TableManager.render_table_names(
                    table_info=table_info[table.stored_name], schemas=self.schemas
                )
                unresolved += table_unresolved
                rendered.append(f"{rendered_table.rstrip()}\n{note}" if note else rendered_table)
            rendered_item = "\n\n".join(rendered)
            # Whole tables are returned in the order asked for until the budget is used up, and always the first
            tokens += table_catalog.estimate_tokens(rendered_item)
            if left_out or (rendered_tables and tokens > TABLE_SCHEMAS_TOKEN_BUDGET):
                left_out.append(item.name)
                continue
            rendered_tables.append(rendered_item)
        if unresolved:
            logger.warning("These table names still have jinja in them after rendering: %s", unresolved)
            raise Exception(constants.UNRESOLVED_JINJA)
        if not_indexed:
            notes.append(
                f"No columns are stored for: {', '.join(not_indexed)}. These tables exist, but their metadata is "
                "missing from the index, so the database needs to be reindexed to use them."
            )
        if left_out:
            notes.append(
                f"Left out to keep this response from getting too long: {', '.join(left_out)}. "
                f"Call {constants.get_table_schemas_tool_nm(conn_id=self.conn_id)} again with those names."
            )
        if not rendered_tables:
            return "\n".join(["No table columns to return."] + notes)
        if self.verbose:
            logger.debug("Here are the requested tables: %s", "\n\n".join(rendered_tables))
        formatted_prompt = requested_sql_tables_prompt(
            schema="\n\n".join(rendered_tables),
            db_type=self.client_conn_params.database_type.value,
            run_sql_query_tool=constants.get_sql_execution_tool_nm(conn_id=self.conn_id),
            docs_tool=constants.get_docs_tool_nm(db_id=self.db_id),
            use_docs=self.use_docs,
        )
        return "\n".join(notes + [formatted_prompt])

    @staticmethod
    def family_variants(family: TableFamily, table_info: dict[str, str]) -> list[tuple[CatalogTable, str]]:
        """The members of a family whose columns stand for others, each with a note on which members they stand for.

        Members are grouped by the columns stored for them. One member of each of the largest groups is returned,
        and none when no member of the family is in the index.
        """
        groups, missing = table_catalog.group_members_by_columns(family=family, table_info=table_info)
        if not groups:
            return []
        if len(groups) == 1 and not missing:
            members = table_catalog.format_family_members(family)
            note = f"# {family.name} is {len(family.members)} tables with the columns of {groups[0][0].name} above"
            return [(groups[0][0], f"{note} ({members})")]
        variants = []
        for group in groups[:MAX_FAMILY_VARIANTS]:
            members = table_catalog.format_member_names(group, family)
            tables = "1 table has" if len(group) == 1 else f"{len(group)} tables have"
            note = f"# {family.name} is {len(family.members)} tables. {tables} the columns of {group[0].name} above"
            variants.append((group[0], f"{note} ({members})"))
        other_ct = sum(len(group) for group in groups[MAX_FAMILY_VARIANTS:])
        if other_ct:
            table, note = variants[-1]
            others = "1 other table has" if other_ct == 1 else f"{other_ct} other tables have"
            note += f"\n# {others} other columns. Ask for the tables of {family.name} by name to get their columns."
            variants[-1] = (table, note)
        return variants

    @staticmethod
    def family_members_not_indexed(family: TableFamily, table_info: dict[str, str]) -> list[str]:
        """What to call the members of a family that are not in the index: the family when it is all of them"""
        missing = [member for member in family.members if member.stored_name not in table_info]
        if len(missing) == len(family.members):
            return [family.name]
        if len(missing) > table_catalog.MAX_FAMILY_MEMBERS_NAMED:
            return [f"{len(missing)} tables of {family.name}"]
        return [member.name for member in missing]
