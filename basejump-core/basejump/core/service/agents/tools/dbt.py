"""An agent tool that reads the dbt code behind a table of a database whose metadata source is dbt"""

import json
from typing import Optional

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
from basejump.core.service.agents.tools.base import BaseTool

logger = set_logging(handler_option="stream", name=__name__)

# Each SQL block shown to the LLM is cut to this many characters
MAX_CODE_CHARS = 5000
MAX_META_CHARS = 500
MAX_UPSTREAM_LISTED = 25

TOOL_DESCRIPTION = """\
Returns the dbt code that builds a table of this database: the compiled SQL that runs in the warehouse (when \
available) and the dbt SQL as written with its Jinja, the file path, the materialization and the upstream tables it \
selects from. Call it again with an upstream table name to step upstream. The code can name tables that you can't \
query: only query the tables in the table information. \
Use it when the table and column descriptions don't answer how the data was produced, for example: how a column is \
derived or calculated, which filters, joins or deduplication the model applies (and so which rows are in the \
table), what a coded value or flag means, or which of two similar tables to use. \
Don't use it to find tables or columns (use the table retrieval tool for that), or when the descriptions already \
answer the question. Pass the table name as it appears in the table information, preferably schema.table."""


def truncate_code(code: str, max_chars: int = MAX_CODE_CHARS) -> str:
    if len(code) <= max_chars:
        return code
    return code[:max_chars] + f"\n-- [truncated: showing the first {max_chars} of {len(code)} characters]"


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

    def get_tool(self) -> FunctionTool:
        func = self.get_dbt_code
        if func.__name__ not in self.tool_name:
            raise errors.InvariantViolation(f"Tool name {self.tool_name} should contain {func.__name__}")
        tool_metadata = create_tool_metadata(fn=func, name=self.tool_name, description=TOOL_DESCRIPTION)
        return FunctionTool.from_defaults(fn=func, async_fn=func, tool_metadata=tool_metadata)

    async def get_tools(self) -> list[FunctionTool]:
        return [self.get_tool()]

    async def get_permitted_tables(self) -> dict[str, str]:
        """The tables this connection may query, by their rendered schema.table name in lower case.

        These are the same tables the table retrieval tool offers: the tables associated with the connection that
        are not ignored, without those excluded by the connection's table filter.
        """
        tables = await crud_table.get_conn_tables(db=self.db, conn_id=self.conn_id) or []
        permitted = {}
        for table in tables:
            rendered = await TableManager.arender_query_jinja(jinja_str=table.table_name, schemas=self.schemas)
            table_filter = self.conn_params.table_filter_string
            if table_filter and table_filter in db_utils.get_table_name(rendered):
                continue
            permitted[rendered.casefold()] = rendered
        return permitted

    @staticmethod
    def resolve_table_name(table_name: str, permitted: dict[str, str]) -> tuple[Optional[str], list[str]]:
        """Find the permitted table a name refers to. Returns it, or None and the permitted tables it could mean."""
        parts = [strip_identifier_quotes(part) for part in table_name.strip().strip(";").split(".") if part.strip()]
        if not parts:
            return None, []
        if len(parts) >= 2:
            return permitted.get(f"{parts[-2]}.{parts[-1]}".casefold()), []
        matches = [name for key, name in permitted.items() if key.split(".")[-1] == parts[0].casefold()]
        if len(matches) == 1:
            return matches[0], []
        return None, sorted(matches)

    async def find_relation(self, permitted_name: str) -> Optional[DbtRelation]:
        schema_name, table_name = db_utils.get_table_schema(permitted_name), db_utils.get_table_name(permitted_name)
        if not schema_name:
            return None
        relations = await crud_dbt.get_dbt_relations_by_name(
            db=self.db, db_id=self.db_id, schema_name=schema_name, identifier=table_name
        )
        project = DbtProject(manifest_schema_version=0, relations=relations)
        return project.find_relation(
            schema=schema_name, identifier=table_name, database=self.conn_params.database_name
        )

    def permitted_name_of(self, relation: DbtRelation, permitted: dict[str, str]) -> Optional[str]:
        name = permitted.get(f"{relation.schema_name}.{relation.identifier}".casefold())
        if name is None or not relation.matches_identifier(db_utils.get_table_name(name)):
            return None
        return name

    async def format_upstream(self, relation: DbtRelation, permitted: dict[str, str]) -> list[str]:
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

    async def format_relation(self, relation: DbtRelation, table_name: str, permitted: dict[str, str]) -> str:
        lines = [f"dbt {relation.resource_type} for table {table_name}: {relation.name} ({relation.unique_id})"]
        if relation.materialization:
            lines.append(f"Materialization: {relation.materialization}")
        if relation.original_file_path:
            lines.append(f"File: {relation.original_file_path}")
        if relation.language and relation.language != "sql":
            lines.append(f"Language: {relation.language}")
        if relation.tags:
            lines.append(f"Tags: {', '.join(relation.tags)}")
        if relation.meta:
            lines.append(f"Meta: {truncate_code(json.dumps(relation.meta, default=str), MAX_META_CHARS)}")
        if relation.ephemeral_upstreams:
            lines.append(
                "Ephemeral models it uses (inlined into its compiled SQL as CTEs): "
                + ", ".join(relation.ephemeral_upstreams)
            )
        lines += await self.format_upstream(relation=relation, permitted=permitted)
        if relation.resource_type == "seed":
            lines.append("This is a dbt seed: data loaded from the CSV file above, so there is no SQL.")
        elif relation.resource_type == "source":
            lines.append("This is a dbt source: a table loaded outside dbt, so dbt has no code for it.")
        if relation.compiled_code:
            lines.append("\nCompiled SQL (what runs in the warehouse, with table names resolved):")
            lines.append(f"```sql\n{truncate_code(relation.compiled_code)}\n```")
        if relation.raw_code and relation.raw_code.strip():
            language = relation.language or "sql"
            lines.append("\ndbt code as written (refs and Jinja not yet resolved):")
            lines.append(f"```{language}\n{truncate_code(relation.raw_code)}\n```")
        elif relation.resource_type not in ("seed", "source"):
            lines.append("dbt has no code stored for it.")
        return "\n".join(lines)

    async def get_dbt_code(self, table_name: str) -> str:
        """Read the dbt code that builds a table."""
        handler = ChatMessageHandler(
            prompt_metadata=self.prompt_metadata,
            chat_metadata=self.chat_metadata,
            redis_client_async=self.service_context.redis_client_async,
        )
        await handler.create_message(
            db=self.db,
            role=sch.MessageRole.ASSISTANT,
            content=f"Reading the dbt code for {table_name}...",
            msg_type=enums.MessageType.THOUGHT,
        )
        await handler.send_api_message()
        try:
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
        finally:
            # Closes the transaction so the connection isn't left idle in transaction
            await self.db.commit()
