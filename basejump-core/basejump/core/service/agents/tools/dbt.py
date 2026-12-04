"""The agent tools that read and search the dbt code behind the tables of a database whose metadata source is dbt"""

import asyncio
import json
from collections import defaultdict
from typing import Iterable, Optional

from llama_index.core.tools import FunctionTool
from llama_index.core.tools.function_tool import create_tool_metadata
from sqlalchemy.ext.asyncio import AsyncSession

from basejump.core.common.config.logconfig import set_logging
from basejump.core.database import utils as db_utils
from basejump.core.database.crud import crud_dbt, crud_table
from basejump.core.database.dbt.project import DbtProject, DbtRelation
from basejump.core.database.dbt.reader import strip_identifier_quotes
from basejump.core.database.manager import TableManager
from basejump.core.models import constants, enums, errors
from basejump.core.models import schemas as sch
from basejump.core.service.agents.message import ChatMessageHandler
from basejump.core.service.agents.tools import dbt_search
from basejump.core.service.agents.tools.base import BaseTool, describe_tool

logger = set_logging(handler_option="stream", name=__name__)

# A block of code longer than this is left out and the LLM is told so. It is set far above the length of real dbt
# models so that their code is always shown whole: the end of a model (its final select, filters and
# deduplication) matters as much as its start, so a block is never shown in part
MAX_CODE_CHARS = 200_000
MAX_META_CHARS = 500
MAX_TAGS_LISTED = 50
MAX_EPHEMERAL_LISTED = 50
MAX_UPSTREAM_LISTED = 25

# Followed by the connection's description (describe_tool), so it is kept short enough to leave that room
TOOL_DESCRIPTION = """\
Returns the dbt code that builds a table: the compiled SQL if any and the SQL as written, its file, \
materialization and upstream tables. Call it with an upstream table to step upstream. The code can name \
tables that you can't query: only query the tables in the table information. Use it when the descriptions don't \
say how the data was produced: how a column is derived, which filters, joins or deduplication decide the rows, \
what a coded value means, or which of two similar tables to use. Don't use it to find tables or columns; to search \
code across models use {search_tool}. Pass the table name as the table information shows it, as schema.table."""
SEARCH_TOOL_DESCRIPTION = f"""\
Searches the dbt code of the models you can query like grep: returns matching lines with line numbers and \
context, grouped by model. Use it to find where a column, expression, filter value, macro call or convention \
appears across models, or sibling models to imitate. To read one known model whole use {{dbt_code_tool}}; to find \
tables use the table tools. pattern is plain text, case-insensitive; regex=true makes it a regular expression \
(matched per line), case_sensitive=true matches case. compiled=true searches the compiled SQL (macros and ephemeral \
models expanded) instead of the code as written. Filters: path_prefix (start of the file path), model_name (part of \
the name). context_lines: lines around each match (default {dbt_search.DEFAULT_CONTEXT_LINES}, max \
{dbt_search.MAX_CONTEXT_LINES})."""
# Where the search reply sends the LLM when it is cut
NARROW_HINT = "Narrow the search with a more specific pattern, path_prefix or model_name."


def cut_meta(meta_json: str, max_chars: int = MAX_META_CHARS) -> str:
    """Cut the JSON text of a relation's meta to a length that suits one line, and mark it as cut."""
    if len(meta_json) <= max_chars:
        return meta_json
    return meta_json[:max_chars] + f" ... [cut: {len(meta_json) - max_chars:,} more characters]"


def list_some(items: list[str], max_listed: int) -> str:
    """Join the first items with commas and say how many more there are."""
    listed = ", ".join(items[:max_listed])
    if len(items) > max_listed:
        listed += f", ... and {len(items) - max_listed} more"
    return listed


def code_block(label: str, heading: str, language: str, code: str) -> list[str]:
    """The lines that show a block of code whole, or one line saying it is too long to show."""
    if len(code) > MAX_CODE_CHARS:
        return [
            f"{label} is {len(code):,} characters long, which is over the {MAX_CODE_CHARS:,} character limit, so "
            "it is not shown."
        ]
    return [f"\n{heading}", f"```{language}\n{code}\n```"]


class PermittedTables:
    """The tables a connection may query, by their rendered schema.table name."""

    def __init__(self, names: Iterable[str]):
        self.names = set(names)
        self._ignoring_case: dict[str, list[str]] = defaultdict(list)
        for name in sorted(self.names):
            self._ignoring_case[name.casefold()].append(name)

    def named(self, schema_table: str) -> list[str]:
        """The tables a schema.table name can mean: the one spelled the same way, else those matching in any case."""
        if schema_table in self.names:
            return [schema_table]
        return list(self._ignoring_case.get(schema_table.casefold(), []))

    def named_in_any_schema(self, table: str) -> list[str]:
        """The tables a name without a schema can mean, in the same order of preference."""
        exact = sorted(name for name in self.names if db_utils.get_table_name(name) == table)
        if exact:
            return exact
        return sorted(name for name in self.names if db_utils.get_table_name(name).casefold() == table.casefold())


class DbtCodeTool(BaseTool):
    def __init__(
        self,
        db: AsyncSession,
        sql_tool_context: sch.SQLToolContext,
        prompt_metadata: sch.PromptMetadata,
        chat_metadata: sch.ChatMetadata,
    ):
        self.db = db
        self.conn_id = sql_tool_context.conn_id
        self.db_id = sql_tool_context.db_id
        self.conn_params = sql_tool_context.client_conn_params
        self.service_context = sql_tool_context.service_context
        self.schemas = sql_tool_context.client_conn_params.schemas or []
        self.prompt_metadata = prompt_metadata
        self.chat_metadata = chat_metadata

    @property
    def tool_name(self) -> str:
        return constants.get_dbt_code_tool_nm(conn_id=self.conn_id)

    @property
    def search_tool_name(self) -> str:
        return constants.get_search_dbt_code_tool_nm(conn_id=self.conn_id)

    @property
    def tool_description(self) -> str:
        return describe_tool(
            TOOL_DESCRIPTION.format(search_tool=self.search_tool_name),
            data_source_desc=self.conn_params.data_source_desc,
        )

    @property
    def search_tool_description(self) -> str:
        return describe_tool(
            SEARCH_TOOL_DESCRIPTION.format(dbt_code_tool=self.tool_name),
            data_source_desc=self.conn_params.data_source_desc,
        )

    @staticmethod
    def make_tool(func, name: str, description: str) -> FunctionTool:
        if func.__name__ not in name:
            raise errors.InvariantViolation(f"Tool name {name} should contain {func.__name__}")
        tool_metadata = create_tool_metadata(fn=func, name=name, description=description)
        return FunctionTool.from_defaults(fn=func, async_fn=func, tool_metadata=tool_metadata)

    def get_tool(self) -> FunctionTool:
        return self.make_tool(func=self.get_dbt_code, name=self.tool_name, description=self.tool_description)

    def get_search_tool(self) -> FunctionTool:
        return self.make_tool(
            func=self.search_dbt_code, name=self.search_tool_name, description=self.search_tool_description
        )

    async def get_tools(self) -> list[FunctionTool]:
        return [self.get_tool(), self.get_search_tool()]

    async def get_permitted_tables(self) -> PermittedTables:
        """The tables this connection may query, by their rendered schema.table name.

        These are the same tables the table retrieval tool offers: the tables associated with the connection that
        are not ignored, without those excluded by the connection's table filter.
        """
        tables = await crud_table.get_conn_tables(db=self.db, conn_id=self.conn_id) or []
        table_filter = self.conn_params.table_filter_string
        names = []
        for table in tables:
            rendered = table.table_name
            # Rendering is slow over thousands of tables, and most names have nothing to render
            if "{{" in rendered or "{%" in rendered:
                rendered = await TableManager.arender_query_jinja(jinja_str=rendered, schemas=self.schemas)
            if table_filter and table_filter in db_utils.get_table_name(rendered):
                continue
            names.append(rendered)
        return PermittedTables(names)

    @staticmethod
    def resolve_table_name(table_name: str, permitted: PermittedTables) -> tuple[Optional[str], list[str]]:
        """Find the permitted table a name refers to. Returns it, or None and the permitted tables it could mean.

        A table spelled the same way is preferred. Otherwise the name is matched ignoring case, which settles it
        only when a single table matches.
        """
        parts = [strip_identifier_quotes(part) for part in table_name.strip().strip(";").split(".") if part.strip()]
        if not parts:
            return None, []
        if len(parts) >= 2:
            matches = permitted.named(f"{parts[-2]}.{parts[-1]}")
        else:
            matches = permitted.named_in_any_schema(parts[0])
        if len(matches) == 1:
            return matches[0], []
        return None, matches

    async def find_relation(self, permitted_name: str) -> Optional[DbtRelation]:
        schema_name, table_name = db_utils.get_table_schema(permitted_name), db_utils.get_table_name(permitted_name)
        if not schema_name:
            return None
        relations = await crud_dbt.get_dbt_relations_by_name(
            db=self.db, db_id=self.db_id, schema_name=schema_name, identifier=table_name
        )
        project = DbtProject(manifest_schema_version=0, relations=relations)
        return project.find_relation(
            schema=schema_name,
            identifier=table_name,
            database=self.conn_params.database_name,
            database_type=self.conn_params.database_type,
        )

    def permitted_name_of(self, relation: DbtRelation, permitted: PermittedTables) -> Optional[str]:
        """The permitted table that is this relation, if there is one.

        A relation in another database than the connection's is not the permitted table with the same schema and
        name.
        """
        if not relation.is_in_database(self.conn_params.database_name, self.conn_params.database_type):
            return None
        names = [
            name
            for name in permitted.named(f"{relation.schema_name}.{relation.identifier}")
            if relation.matches_identifier(db_utils.get_table_name(name))
        ]
        return names[0] if len(names) == 1 else None

    async def format_upstream(self, relation: DbtRelation, permitted: PermittedTables) -> list[str]:
        """List the upstream tables the tool can be called with, which are the ones the connection may query.

        This is not a way to hide the others: a model's code names every table it selects from.
        """
        upstream = await crud_dbt.get_dbt_relations(db=self.db, db_id=self.db_id, unique_ids=relation.depends_on)
        listed = []
        hidden = 0
        for upstream_relation in sorted(upstream, key=lambda item: item.unique_id):
            name = self.permitted_name_of(upstream_relation, permitted)
            if name is None:
                hidden += 1
                continue
            kind = upstream_relation.resource_type
            if upstream_relation.materialization:
                kind += f", {upstream_relation.materialization}"
            listed.append(f"- {name} ({kind})")
        hidden += len(relation.depends_on) - len(upstream)
        lines = []
        if listed:
            lines.append(
                f"Upstream tables it selects from (call {self.tool_name} with one of these to step upstream):"
            )
            lines += listed[:MAX_UPSTREAM_LISTED]
            if len(listed) > MAX_UPSTREAM_LISTED:
                lines.append(f"- ... and {len(listed) - MAX_UPSTREAM_LISTED} more")
        elif not hidden:
            lines.append("It selects from no other dbt models, seeds, snapshots or sources.")
        if hidden:
            # Only the list leaves them out: the code below can still name them
            lines.append(
                f"{hidden} other upstream relation(s) are not tables you can query, so {self.tool_name} can't step "
                "into them. Their names may appear in the code below."
            )
        return lines

    async def format_relation(self, relation: DbtRelation, table_name: str, permitted: PermittedTables) -> str:
        lines = [f"dbt {relation.resource_type} for table {table_name}: {relation.name} ({relation.unique_id})"]
        if relation.materialization:
            lines.append(f"Materialization: {relation.materialization}")
        if relation.original_file_path:
            lines.append(f"File: {relation.original_file_path}")
        if relation.language and relation.language != "sql":
            lines.append(f"Language: {relation.language}")
        if relation.tags:
            lines.append(f"Tags: {list_some(relation.tags, MAX_TAGS_LISTED)}")
        if relation.meta:
            lines.append(f"Meta: {cut_meta(json.dumps(relation.meta, default=str))}")
        if relation.ephemeral_upstreams:
            lines.append(
                "Ephemeral models it uses (inlined into its compiled SQL as CTEs): "
                + list_some(relation.ephemeral_upstreams, MAX_EPHEMERAL_LISTED)
            )
        lines += await self.format_upstream(relation=relation, permitted=permitted)
        if relation.resource_type == "seed":
            lines.append("This is a dbt seed: data loaded from the CSV file above, so there is no SQL.")
        elif relation.resource_type == "source":
            lines.append("This is a dbt source: a table loaded outside dbt, so dbt has no code for it.")
        has_compiled_code = bool(relation.compiled_code and relation.compiled_code.strip())
        has_raw_code = bool(relation.raw_code and relation.raw_code.strip())
        if has_compiled_code:
            lines += code_block(
                label="The compiled SQL",
                heading="Compiled SQL (what runs in the warehouse, with table names resolved):",
                language="sql",
                code=relation.compiled_code or "",
            )
        if has_raw_code:
            lines += code_block(
                label="The dbt code as written",
                heading="dbt code as written (refs and Jinja not yet resolved):",
                language=relation.language or "sql",
                code=relation.raw_code or "",
            )
        if not has_compiled_code and not has_raw_code and relation.resource_type not in ("seed", "source"):
            lines.append("dbt has no code stored for it.")
        return "\n".join(lines)

    async def read_dbt_code(self, table_name: str) -> str:
        """The reply for a table name: its dbt code, or why there is none to show."""
        permitted = await self.get_permitted_tables()
        permitted_name, candidates = self.resolve_table_name(table_name=table_name, permitted=permitted)
        if permitted_name is None:
            if candidates:
                return (
                    f"More than one table is named {table_name}. Call {self.tool_name} again with one of: "
                    + ", ".join(candidates)
                )
            # The same answer whether the table doesn't exist or isn't permitted. The code of a permitted
            # table can still name a table that isn't, since it is shown as dbt has it
            return (
                f"There is no table named {table_name} that you can query. Use the table name exactly as the "
                "table information shows it, as schema.table."
            )
        relation = await self.find_relation(permitted_name=permitted_name)
        if relation is None:
            return f"dbt doesn't build or describe the table {permitted_name}, so there is no dbt code for it."
        return await self.format_relation(relation=relation, table_name=permitted_name, permitted=permitted)

    async def send_thought(self, content: str) -> None:
        handler = ChatMessageHandler(
            prompt_metadata=self.prompt_metadata,
            chat_metadata=self.chat_metadata,
            redis_client_async=self.service_context.redis_client_async,
        )
        await handler.create_message(
            db=self.db,
            role=sch.MessageRole.ASSISTANT,
            content=content,
            msg_type=enums.MessageType.THOUGHT,
        )
        await handler.send_api_message()

    async def get_dbt_code(self, table_name: str) -> str:
        """Read the dbt code that builds a table."""
        await self.send_thought(f"Reading the dbt code for {table_name}...")
        try:
            reply = await self.read_dbt_code(table_name=table_name)
            # Closes the transaction so the connection isn't left idle in transaction
            await self.db.commit()
            return reply
        except Exception as e:
            # The chat goes on without the code. The rollback closes the transaction, which the database would
            # otherwise refuse further statements in
            logger.error(f"Error reading the dbt code for {table_name} with connection {self.conn_id}: {e}")
            await self.rollback_after_error()
            return f"The dbt code for {table_name} couldn't be read because of an internal error. Continue without it."

    async def rollback_after_error(self) -> None:
        try:
            await self.db.rollback()
        except Exception as rollback_error:
            logger.error("Error rolling back after failing to read dbt code: %s", rollback_error)

    async def searchable_models(
        self,
        permitted: PermittedTables,
        compiled: bool,
        path_prefix: Optional[str],
        model_name: Optional[str],
    ) -> tuple[list[dbt_search.SearchableModel], int]:
        """The code the search may read, and how many relations the filters leave before those without code are
        dropped.

        A relation is searched only when it is the one get_dbt_code returns for a table the connection may query,
        so the code of any other relation is never read, let alone matched or counted.
        """
        project = await crud_dbt.get_dbt_project(db=self.db, db_id=self.db_id)
        if project is None:
            return [], 0
        chosen: dict[str, tuple[DbtRelation, str]] = {}
        for permitted_name in sorted(permitted.names):
            schema_name = db_utils.get_table_schema(permitted_name)
            if not schema_name:
                continue
            relation = project.find_relation(
                schema=schema_name,
                identifier=db_utils.get_table_name(permitted_name),
                database=self.conn_params.database_name,
                database_type=self.conn_params.database_type,
            )
            if relation is not None and relation.unique_id not in chosen:
                chosen[relation.unique_id] = (relation, permitted_name)
        prefix = (path_prefix or "").strip().lstrip("./").casefold()
        name_part = (model_name or "").strip().casefold()
        in_scope = [
            (relation, permitted_name)
            for relation, permitted_name in chosen.values()
            if (relation.original_file_path or "").casefold().startswith(prefix)
            # The model's name, or the table's, since the LLM may know the model by its table
            and (name_part in relation.name.casefold() or name_part in permitted_name.casefold())
        ]
        code = await crud_dbt.get_dbt_code_by_ids(
            db=self.db,
            db_id=self.db_id,
            unique_ids=[relation.unique_id for relation, _ in in_scope],
            compiled=compiled,
        )
        models = [
            dbt_search.SearchableModel(
                name=relation.name,
                table_name=permitted_name,
                code=code[relation.unique_id],
                file_path=relation.original_file_path,
                resource_type=relation.resource_type,
            )
            for relation, permitted_name in in_scope
            if relation.unique_id in code
        ]
        models.sort(key=lambda model: (model.file_path or "", model.name, model.table_name))
        return models, len(in_scope)

    async def run_search(
        self,
        pattern: str,
        regex: bool,
        case_sensitive: bool,
        compiled: bool,
        path_prefix: Optional[str],
        model_name: Optional[str],
        context_lines: int,
    ) -> str:
        """The reply for a search: the matching lines, or why there are none."""
        pattern = str(pattern) if pattern is not None else ""
        try:
            compiled_pattern = dbt_search.compile_pattern(pattern, is_regex=regex, case_sensitive=case_sensitive)
        except dbt_search.PatternError as e:
            return str(e)
        try:
            context_lines = int(context_lines)
        except (TypeError, ValueError):
            context_lines = dbt_search.DEFAULT_CONTEXT_LINES
        context_lines = min(max(context_lines, 0), dbt_search.MAX_CONTEXT_LINES)
        code_kind = "compiled SQL" if compiled else "dbt code as written"
        permitted = await self.get_permitted_tables()
        models, in_scope = await self.searchable_models(
            permitted=permitted, compiled=compiled, path_prefix=path_prefix, model_name=model_name
        )
        filters = []
        if path_prefix and path_prefix.strip():
            filters.append(f"a file path starting with {path_prefix.strip()!r}")
        if model_name and model_name.strip():
            filters.append(f"a name containing {model_name.strip()!r}")
        filter_text = f" with {' and '.join(filters)}" if filters else ""
        if not models:
            if filters and not in_scope:
                return (
                    f"No model you can query has {' and '.join(filters)}, so nothing was searched. Check path_prefix "
                    "and model_name, or leave them out."
                )
            other = "compiled=false" if compiled else "compiled=true"
            return f"No model you can query{filter_text} has {code_kind} stored. Try {other}."
        # Matching runs in a thread, so the chats this worker serves go on while it runs
        outcome = await asyncio.to_thread(dbt_search.search_models, models, compiled_pattern)
        search = dbt_search.describe_search(
            pattern, is_regex=regex, case_sensitive=case_sensitive, compiled_code=compiled
        )
        notes = []
        if outcome.timed_out:
            notes.append(
                f"The search stopped after {dbt_search.SEARCH_TIME_LIMIT_SECONDS:g} seconds, with {outcome.searched} "
                f"of the {len(models)} models searched. Use a simpler or more specific pattern, or narrow the "
                "search with path_prefix or model_name. Plain text with regex=false is the fastest."
            )
        if not outcome.found:
            if outcome.timed_out:
                return "\n".join(notes)
            broaden = ["a shorter or more general pattern"]
            if filters:
                broaden.append("leaving out path_prefix and model_name")
            if not compiled:
                broaden.append("compiled=true, which also searches expanded macros and ephemeral models")
            if not regex and any(token in pattern for token in ("\\", ".*", ".+", "|", "[", "^", "$")):
                broaden.append("regex=true if the pattern is a regular expression")
            if case_sensitive:
                broaden.append("case_sensitive=false")
            return (
                f"Nothing matched: no line of the {len(models)} model(s) you can query{filter_text} has the {search}. "
                f"To broaden, try {'; or '.join(broaden)}. If a broader search finds nothing either, the code doesn't "
                "have it: go on without it."
            )
        reply = dbt_search.format_results(
            outcome=outcome,
            search=f"the {search}",
            scope=filter_text,
            context_lines=context_lines,
            dbt_code_tool=self.tool_name,
            narrow_hint=NARROW_HINT,
        )
        return "\n".join(notes + [reply])

    async def search_dbt_code(
        self,
        pattern: str,
        regex: bool = False,
        case_sensitive: bool = False,
        compiled: bool = False,
        path_prefix: Optional[str] = None,
        model_name: Optional[str] = None,
        context_lines: int = dbt_search.DEFAULT_CONTEXT_LINES,
    ) -> str:
        """Search the dbt code of the models for a text or regular expression, line by line."""
        await self.send_thought(f"Searching the dbt code for {pattern}...")
        try:
            reply = await self.run_search(
                pattern=pattern,
                regex=regex,
                case_sensitive=case_sensitive,
                compiled=compiled,
                path_prefix=path_prefix,
                model_name=model_name,
                context_lines=context_lines,
            )
            # Closes the transaction so the connection isn't left idle in transaction
            await self.db.commit()
            return reply
        except Exception as e:
            logger.error(f"Error searching the dbt code with connection {self.conn_id}: {e}")
            await self.rollback_after_error()
            return "The dbt code couldn't be searched because of an internal error. Continue without it."
