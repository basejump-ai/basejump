"""The harness arm: basejump-core's DataChatAgent on a Postgres mirror of the task's database, one connection per task.

Importing this module maps the repo's .env names to basejump-core's settings and applies the runner's patches to the
library (listed in the README under "Patches to basejump-core"); nothing under basejump-core/ is changed:

- every Redis index Basejump writes is named with the prefix spider2_dbt_pclient
- a tool that resets the LLM's max output tokens (run_sql sets 2000) cannot set it below the run's max output tokens
- the agent's LLM gets the run's API timeout and retry count (llama-index defaults: 60 s and 3)
- embedding token counts are read before basejump saves and resets them, and indexing's embedding calls are counted
"""

import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional

from benchmarks.spider2_dbt.common import DATA, ENV, PREP_DIR, write_json

# basejump-core reads BASEJUMP_DB_* and BASEJUMP_REDIS_*, the repo's .env names them BASEJUMP_LOCAL_*. Set them before
# anything from basejump is imported (its settings are read at import time)
for _key, _value in ENV.items():
    if _value and _key not in os.environ:
        os.environ[_key] = _value
for _local, _core in (
    ("BASEJUMP_LOCAL_DB_HOST", "BASEJUMP_DB_HOST"),
    ("BASEJUMP_LOCAL_DB_PORT", "BASEJUMP_DB_PORT"),
    ("BASEJUMP_LOCAL_DB_USER", "BASEJUMP_DB_USER"),
    ("BASEJUMP_LOCAL_DB_PASSWORD", "BASEJUMP_DB_PASSWORD"),
    ("BASEJUMP_LOCAL_REDIS_HOST", "BASEJUMP_REDIS_HOST"),
    ("BASEJUMP_LOCAL_REDIS_PORT", "BASEJUMP_REDIS_PORT"),
):
    if os.environ.get(_local) and not os.environ.get(_core):
        os.environ[_core] = os.environ[_local]
os.environ["BASEJUMP_DB_NAME"] = "spider2_dbt_meta"

from basejump.core.database.vector import utils as vector_utils  # noqa: E402

vector_utils.REDIS_PARTITION_PREFIX = "spider2_dbt_pclient"

import tiktoken  # noqa: E402
from llama_index.core.callbacks import CBEventType, EventPayload  # noqa: E402
from llama_index.core.llms import ChatMessage, MessageRole  # noqa: E402
from llama_index.vector_stores.redis import RedisVectorStore  # noqa: E402

from basejump.core.database.client import index as index_module  # noqa: E402
from basejump.core.database.client.index import index_db  # noqa: E402
from basejump.core.database.crud import crud_chat, crud_connection, crud_dbt  # noqa: E402
from basejump.core.database.dbt import read_dbt_project  # noqa: E402
from basejump.core.database.session import LocalSession  # noqa: E402
from basejump.core.models import enums  # noqa: E402
from basejump.core.models import schemas as sch  # noqa: E402
from basejump.core.models.ai import catalog as catalog_module  # noqa: E402
from basejump.core.service.agents.setup import AgentSetup  # noqa: E402
from basejump.core.service.agents.tools import utils as tool_utils  # noqa: E402
from basejump.core.service.agents.types.data_chat import DataChatAgent  # noqa: E402
from basejump.core.service.agents.utils import create_prompt_base  # noqa: E402
from basejump.core.service.database.client import utils as client_utils  # noqa: E402
from basejump.demo import service, settings  # noqa: E402

from benchmarks.spider2_dbt.models import ModelConfig, usage_dict  # noqa: E402

EMBED_ENCODING = tiktoken.get_encoding("cl100k_base")
# Embedding tokens Basejump counted per prompt, captured before save_token_counts resets the counter
_EMBEDDING_TOKENS: dict[int, int] = {}
_INDEX_EMBEDS: dict[str, dict] = {}
_PATCHED: dict = {}


def apply_patches(config: ModelConfig) -> None:
    """Configure the large model and patch the library from outside (once per process)."""
    # The large model of the agent: the run's model on its own Azure resource (GPT-6 Astra: BASEJUMP_AZURE_ASTRA_*), so
    # AICatalog.get_azure_llm takes the Responses API path for it. The small and embedding models stay as in .env
    settings.large_model_info = sch.AzureModelInfo(
        model_name=enums.AIModelSchema(config.model),
        endpoint_info=sch.AzureEndpointInfo(
            endpoint=config.endpoint, api_key=config.api_key, deployment_name=config.deployment
        ),
        api_version=settings.large_model_info.api_version,
        max_tokens=config.max_output_tokens,
    )
    if _PATCHED:
        _PATCHED["config"] = config
        return
    _PATCHED["config"] = config

    original_update = tool_utils.update_llm_tokens

    async def floored_update(llm, max_tokens: int = 500):
        await original_update(llm=llm, max_tokens=max(max_tokens, _PATCHED["config"].max_output_tokens))

    tool_utils.update_llm_tokens = floored_update

    original_get_azure_llm = catalog_module.AICatalog.get_azure_llm

    def get_azure_llm(self, model_info):
        llm = original_get_azure_llm(self, model_info=model_info)
        # Set before the first call, when llama-index builds its client from these fields
        setattr(llm, "timeout", _PATCHED["config"].timeout)
        setattr(llm, "max_retries", _PATCHED["config"].max_retries)
        return llm

    catalog_module.AICatalog.get_azure_llm = get_azure_llm  # type: ignore[method-assign]

    original_save = crud_chat.save_token_counts

    async def save_token_counts(db, prompt_metadata):
        counts = prompt_metadata.token_counter.embedding_token_counts
        _EMBEDDING_TOKENS[prompt_metadata.prompt_id] = _EMBEDDING_TOKENS.get(prompt_metadata.prompt_id, 0) + sum(
            c.total_token_count for c in counts
        )
        return await original_save(db=db, prompt_metadata=prompt_metadata)

    crud_chat.save_token_counts = save_token_counts

    original_embed = index_module.DBTableIndexer._embed_with_retry

    async def counted_embed(embed_model, text):
        task = _INDEX_EMBEDS.get("current")
        if task is not None:
            task["calls"] += 1
            task["tokens"] += len(EMBED_ENCODING.encode(text, disallowed_special=()))
        return await original_embed(embed_model=embed_model, text=text)

    index_module.DBTableIndexer._embed_with_retry = staticmethod(counted_embed)  # type: ignore[method-assign]
    # LocalResultStore writes query results to ./data/sql_results
    results = DATA / "harness_results"
    results.mkdir(parents=True, exist_ok=True)
    os.chdir(results)


@dataclass
class HarnessEnv:
    core_session: sch.CoreSession
    service_context: sch.ServiceContext
    user_info: sch.UserInfo

    @property
    def client_user(self) -> sch.ClientUserInfo:
        return sch.ClientUserInfo.model_validate(self.user_info)


class HarnessSession:
    """Opens the metadata session (client, team and user 0) for the whole run."""

    def __init__(self, config: ModelConfig):
        apply_patches(config)
        self._ctx = service.run_session()

    async def __aenter__(self) -> HarnessEnv:
        core_session, db = await self._ctx.__aenter__()
        service_context = service.create_service_context(core_session)
        user_info = await service.create_internal_user_info(db, service_context)
        await db.commit()
        return HarnessEnv(core_session=core_session, service_context=service_context, user_info=user_info)

    async def __aexit__(self, *exc):
        return await self._ctx.__aexit__(*exc)


async def open_db():
    session = LocalSession(client_id=0, engine=settings.sql_engine)
    return session, await session.open()


def conn_params_for(task: str, record: dict, database: str) -> sch.SQLDBSchema:
    schemas = sorted({t["schema"].lower() for t in record["schema"]["tables"]}) or ["main"]
    return sch.SQLDBSchema(
        database_type=enums.DatabaseType.POSTGRES,
        drivername=enums.DBDriverName.POSTGRES,
        username=os.environ["BASEJUMP_DB_USER"],
        password=os.environ["BASEJUMP_DB_PASSWORD"],
        host=os.environ["BASEJUMP_DB_HOST"],
        port=int(os.environ["BASEJUMP_DB_PORT"]),
        database_name=database,
        database_name_alias=f"{database}_{uuid.uuid4().hex[:6]}",
        query={},
        schemas=[sch.DBSchema(schema_nm=schema) for schema in schemas],
        include_default_schema=False,
        database_desc=f"Read-only Postgres mirror of the DuckDB database of Spider2-dbt task {task}.",
        # Appended to the dbt tools' descriptions, which basejump-core cuts to the room the 1,024-character limit leaves
        data_source_desc=f"dbt project data, task {task}",
        ssl=False,
    )


async def ensure_connection(env: HarnessEnv, task: str, record: dict, mirror: dict) -> dict:
    """The task's Basejump connection, created, given the dbt project and indexed once per mirror (cached on disk)."""
    cache_file = PREP_DIR / task / "harness_conn.json"
    key = {"sha": mirror.get("sha"), "manifest": mirror.get("manifest"), "row_cap": mirror.get("row_cap")}
    session, db = await open_db()
    try:
        if cache_file.exists():
            import json

            cached = json.loads(cache_file.read_text())
            if cached.get("key") == key:
                conn = await crud_connection.get_db_conn_from_id(db=db, conn_id=cached["conn_id"])
                if conn is not None:
                    return {**cached, "reused": True}
        start = time.monotonic()
        conn_params = conn_params_for(task, record, mirror["db"])
        sql_conn, indexer = await client_utils.setup_db(
            db=db,
            client_user=env.client_user,
            conn_params=conn_params,
            redis_client_async=env.service_context.redis_client_async,
            embedding_model_info=env.service_context.embedding_model_info,
        )
        dbt_info = None
        if mirror.get("manifest"):
            project = read_dbt_project(mirror["manifest"])
            await crud_dbt.save_dbt_project(
                db=db, client_id=env.user_info.client_id, db_id=sql_conn.db_id, project=project
            )
            dbt_info = {"summary": project.summary(), "stats": project.stats}
        embeds = {"calls": 0, "tokens": 0}
        _INDEX_EMBEDS["current"] = embeds  # indexing runs one task at a time (see run_benchmark)
        try:
            indexed = await index_db(
                index_db_tables=indexer,
                conn_params=conn_params,
                client_user=env.client_user,
                db_id=sql_conn.db_id,
                db_uuid=sql_conn.db_uuid,
                conn_id=sql_conn.conn_id,
                small_model_info=env.service_context.small_model_info,
                redis_client_async=env.service_context.redis_client_async,
                sql_engine=env.service_context.sql_engine,
            )
        finally:
            _INDEX_EMBEDS.pop("current", None)
        info = {
            "key": key,
            "conn_id": sql_conn.conn_id,
            "db_id": sql_conn.db_id,
            "tables_indexed": len(indexed.tables),
            "has_dbt_code": await crud_dbt.has_dbt_code(db=db, db_id=sql_conn.db_id),
            "dbt": dbt_info,
            "index_embedding_calls": embeds["calls"],
            "index_embedding_tokens": embeds["tokens"],
            "seconds": round(time.monotonic() - start, 1),
        }
        write_json(cache_file, info)
        return {**info, "reused": False}
    finally:
        await session.close()


def _seconds(start, end) -> float:
    from llama_index.core.callbacks.schema import TIMESTAMP_FORMAT

    return (
        datetime.strptime(end.time, TIMESTAMP_FORMAT) - datetime.strptime(start.time, TIMESTAMP_FORMAT)
    ).total_seconds()


@dataclass
class HarnessSolver:
    """One conversation with the agent: the system prompt, then the brief and each round's feedback as user turns."""

    env: HarnessEnv
    conn_id: int
    system: str
    max_tool_calls: int = 30
    sql_checks: str = "full"  # DataChatAgent's sql_checks: none, sql_ground or full
    history: list = field(default_factory=list)
    calls: list[dict] = field(default_factory=list)
    embedding_tokens: int = 0
    trace: list[dict] = field(default_factory=list)
    _chat: Optional[object] = None

    async def ask(self, prompt: str, round_no: int) -> str:
        session, db = await open_db()
        try:
            user_info = self.env.user_info
            if self._chat is None:
                self._chat = await service.create_chat(
                    db=db, client_id=user_info.client_id, user_id=user_info.user_id, team_id=user_info.team_id
                )
            chat = self._chat
            base = await create_prompt_base(
                db=db,
                client_user=self.env.client_user,
                prompt=prompt,
                model_name=self.env.service_context.large_model_info.model_name,
            )
            await db.commit()
        finally:
            await session.close()
        prompt_metadata = AgentSetup.load_from_prompt_metadata(prompt_metadata_base=base).prompt_metadata
        index_name = vector_utils.get_index_name(client_id=user_info.client_id)
        chat_metadata = sch.ChatMetadata(
            chat_id=chat.chat_id,  # type: ignore[attr-defined]
            chat_uuid=chat.chat_uuid,  # type: ignore[attr-defined]
            vector_id=chat.vector_id,  # type: ignore[attr-defined]
            index_name=index_name,
            team_uuid=user_info.team_uuid,
            team_id=user_info.team_id,
            parent_msg_uuid=uuid.uuid4(),
            vector_store=RedisVectorStore(
                redis_client_async=self.env.service_context.redis_client_async,
                schema=vector_utils.get_index_schema(index_name=index_name),
                legacy_filters=True,
            ),
            embedding_model_info=self.env.service_context.embedding_model_info,
        )
        history = [ChatMessage(role=MessageRole.SYSTEM, content=self.system, timestamp=datetime.now())] + self.history
        agent = DataChatAgent(
            db_conn_params=settings.conn_params,
            prompt_metadata=prompt_metadata,
            chat_metadata=chat_metadata,
            service_context=self.env.service_context,
            conn_id=self.conn_id,
            chat_history=history,
            max_iterations=self.max_tool_calls,
            sql_checks=enums.SQLChecks(self.sql_checks.upper()),
            # No verified SQL queries exist for these connections, so the lookup (the semantic cache's vectorizer,
            # which cannot load on this machine's torch build) is off in every run
            use_sql_examples=False,
        )
        # Keep the agent's own final text: _chat_base post-processes it (drops sentences with "Option 1:", removes
        # "Answer:" and "Thought:"), which could alter code
        raw: dict = {}
        setup_agent = agent.setup_agent

        async def recording_setup_agent():
            engine = await setup_agent()
            achat = engine.achat

            async def recording_achat(*args, **kwargs):
                output = await achat(*args, **kwargs)
                raw["response"] = output.response
                return output

            engine.achat = recording_achat  # type: ignore[method-assign]
            return engine

        agent.setup_agent = recording_setup_agent  # type: ignore[method-assign]
        error = None
        answer = ""
        try:
            message = await agent.prompt_agent()
            answer = raw.get("response") or message.content or ""
        except Exception as e:  # PromptingAIError (max tool calls, model errors): the round has no answer
            error = f"{type(e).__name__}: {e}"
        finally:
            self._record(prompt_metadata, round_no, error)
        self.history.append(ChatMessage(role=MessageRole.USER, content=prompt))
        if error:
            raise RuntimeError(error)
        self.history.append(ChatMessage(role=MessageRole.ASSISTANT, content=answer))
        return answer

    def note_failed_round(self, text: str) -> None:
        """Record a placeholder answer for a round that ended in an error, so the turns stay paired."""
        self.history.append(ChatMessage(role=MessageRole.ASSISTANT, content=text))

    def _record(self, prompt_metadata, round_no: int, error: Optional[str]) -> None:
        small = settings.small_model_info.model_name.value
        debug = prompt_metadata.llama_debug
        for start, end in debug.get_event_pairs(CBEventType.LLM):
            response = end.payload.get(EventPayload.RESPONSE)
            raw = getattr(response, "raw", None)
            usage = getattr(raw, "usage", None) or (raw.get("usage") if isinstance(raw, dict) else None)
            model = getattr(raw, "model", None) or (raw.get("model") if isinstance(raw, dict) else None)
            call = usage_dict(usage, model, _seconds(start, end))
            call["role"] = "small" if model and str(model).startswith(small) else "large"
            call["round"] = round_no
            self.calls.append(call)
        for start, end in debug.get_event_pairs(CBEventType.FUNCTION_CALL):
            tool = start.payload.get(EventPayload.TOOL)
            output = str(end.payload.get(EventPayload.FUNCTION_OUTPUT))
            self.trace.append(
                {
                    "round": round_no,
                    "tool": getattr(tool, "name", None),
                    "args": str(start.payload.get(EventPayload.FUNCTION_CALL))[:2000],
                    "output": output[:2000],
                    "seconds": _seconds(start, end),
                }
            )
        self.embedding_tokens += _EMBEDDING_TOKENS.pop(prompt_metadata.prompt_id, 0)
        if error:
            self.trace.append({"round": round_no, "tool": None, "error": error})


def run_sql_outcome(output: str) -> str:
    """What a run_sql call returned: ran (rows or none), or why it did not run."""
    if "results of your SQL query" in output or "query returned 0 rows" in output:
        return "ran"
    if output.startswith("The SQL query has") or "The SQL query has" in output[:200]:
        return "value_check" if "is compared with" in output else "table_column_check"
    if "Review the following sample values" in output:
        return "sample_values"
    if output.startswith("Error running SQL query"):
        return "database_error"
    if "read-only" in output[:300] or "Only a single" in output[:300]:
        return "read_only"
    return "other"


def dbt_tool_outcome(tool: str, output: str) -> str:
    if tool == "get_dbt_code":
        if output.startswith(("There is no table named", "More than one table is named")):
            return "no_such_table"
        if output.startswith("dbt doesn't build or describe"):
            return "no_dbt_code"
        if "couldn't be read because of an internal error" in output:
            return "internal_error"
        return "code"
    if output.startswith("Nothing matched"):
        return "no_match"
    if output.startswith("No model you can query"):
        return "nothing_searchable"
    if "couldn't be searched because of an internal error" in output:
        return "internal_error"
    return "matches"


def tool_name(call: dict) -> str:
    """A trace entry's tool name without the connection suffix (run_sql_12 -> run_sql)."""
    name = call["tool"]
    return name.rsplit("_", 1)[0] if name.rsplit("_", 1)[-1].isdigit() else name


def trace_summary(trace: list[dict]) -> dict:
    """Counts of the agent's tool calls by tool (connection suffix removed), run_sql outcomes (and whether each
    distinct query ran on its first call), and the dbt tools' outcomes."""
    by_tool: dict[str, int] = {}
    run_sql: dict = {"calls": 0, "outcomes": {}, "distinct_queries": 0, "ran_first_call": 0, "order_by": 0}
    dbt: dict[str, dict[str, int]] = {}
    seen: set[str] = set()
    for call in trace:
        if not call.get("tool"):
            continue
        name = tool_name(call)
        by_tool[name] = by_tool.get(name, 0) + 1
        if name == "run_sql":
            outcome = run_sql_outcome(call["output"])
            run_sql["calls"] += 1
            run_sql["outcomes"][outcome] = run_sql["outcomes"].get(outcome, 0) + 1
            run_sql["order_by"] += "order by" in call["args"].lower()
            query = " ".join(call["args"].split())
            if query not in seen:
                seen.add(query)
                run_sql["distinct_queries"] += 1
                run_sql["ran_first_call"] += outcome == "ran"
        elif name in ("get_dbt_code", "search_dbt_code"):
            outcome = dbt_tool_outcome(name, call["output"])
            dbt.setdefault(name, {})[outcome] = dbt.setdefault(name, {}).get(outcome, 0) + 1
    return {"tool_calls": sum(by_tool.values()), "by_tool": by_tool, "run_sql": run_sql, "dbt_tools": dbt}
