"""Context added to the user's question before it reaches the LLM, without a tool call.

The supplement goes to the LLM only. The user's message is stored, shown, embedded into chat memory and used as the
initial prompt elsewhere as the user wrote it.
"""

from typing import Optional

from basejump.core.common.config.logconfig import set_logging
from basejump.core.models import constants
from basejump.core.models import schemas as sch
from basejump.core.service.agents.memory.semantic import SemanticMemory

logger = set_logging(handler_option="stream", name=__name__)

SUPPLEMENT_HEADER = "Context added by Basejump to help with the question above. The user did not write it:"
SQL_EXAMPLES_INTRO = """Here are some examples of prior prompts and the SQL queries that were used previously and \
that users marked as correct. If you reuse one of these, make sure to update the schemas to be correct:"""


def supplement_prompt(prompt: str, sections: list[str], max_chars: int = constants.PROMPT_CONTEXT_MAX_CHARS) -> str:
    """The user's question followed by the context sections that fit in max_chars, or the question unchanged
    when there are none"""
    included: list[str] = []
    size = 0
    for section in sections:
        if not section:
            continue
        if size + len(section) > max_chars:
            logger.warning("Left out %s characters of context for the question: over the limit", len(section))
            continue
        included.append(section)
        size += len(section)
    if not included:
        return prompt
    return "\n\n".join([prompt, SUPPLEMENT_HEADER, *included])


def _database_label(sql_tool_contexts: list[sch.SQLToolContext]) -> str:
    conn_params = sql_tool_contexts[0].client_conn_params
    name = conn_params.database_name_alias or conn_params.database_name
    tool_names = ", ".join(
        constants.get_sql_execution_tool_nm(conn_id=sql_tool_context.conn_id) for sql_tool_context in sql_tool_contexts
    )
    return f"Database: {name} (run its queries with {tool_names})"


async def get_sql_examples(
    prompt: str,
    client_id: int,
    sql_tool_contexts: list[sch.SQLToolContext],
    semantic_memory: SemanticMemory,
    max_chars: Optional[int] = None,
) -> str:
    """Verified SQL queries of earlier prompts similar to this one, for each database the agent can query.

    The semantic cache holds the queries users marked as correct, kept per client and database, so a database is
    only searched when the agent has a connection to it, as with the SQL tools.
    """
    contexts_by_db: dict[str, list[sch.SQLToolContext]] = {}
    for sql_tool_context in sql_tool_contexts:
        contexts_by_db.setdefault(str(sql_tool_context.db_uuid), []).append(sql_tool_context)
    label_databases = len(contexts_by_db) > 1
    examples: list[str] = []
    for db_uuid, db_contexts in contexts_by_db.items():
        semcache_responses = await semantic_memory.get_cached_prompts(
            prompt=prompt,
            client_id=client_id,
            distance_threshold=constants.REDIS_SEMCACHE_SIMILAR_DISTANCE,
            db_uuid=db_uuid,
            num_results=constants.SQL_QUERY_EXAMPLE_CT,
        )
        for semcache_response in semcache_responses:
            example = f"Prompt: {semcache_response.prompt}\nSQL Query Answer: {semcache_response.sql_query}"
            if label_databases:
                example = f"{_database_label(db_contexts)}\n{example}"
            examples.append(example)
    if not examples:
        logger.debug("No semantically similar verified SQL queries found")
        return ""
    sql_examples = SQL_EXAMPLES_INTRO
    included = 0
    for example in examples:
        if max_chars is not None and len(sql_examples) + len(example) + 2 > max_chars:
            logger.warning("Left out %s verified SQL query examples over the context limit", len(examples) - included)
            break
        sql_examples += "\n\n" + example
        included += 1
    return sql_examples if included else ""
