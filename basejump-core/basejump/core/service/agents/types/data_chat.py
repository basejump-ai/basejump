"""Defines the AI models and routers to use for text to SQL"""

import asyncio
import uuid
from datetime import datetime, timedelta
from random import choice
from typing import Optional, Sequence

from llama_index.core.base.llms.types import ChatMessage
from llama_index.core.llms import MessageRole
from llama_index.core.llms.function_calling import FunctionCallingLLM
from llama_index.core.tools.types import AsyncBaseTool

from basejump.core.common.config.logconfig import set_logging
from basejump.core.database import auth
from basejump.core.database.client import read_only
from basejump.core.database.crud import (
    crud_chat,
    crud_connection,
    crud_dbt,
    crud_result,
)
from basejump.core.database.result import store
from basejump.core.models import constants, enums, errors, models, prompts
from basejump.core.models import schemas as sch
from basejump.core.service.agents.context import supplement
from basejump.core.service.agents.memory.agent import AgentMemory
from basejump.core.service.agents.message import ChatMessageHandler
from basejump.core.service.agents.setup import ChatAgentSetup
from basejump.core.service.agents.tools import utils as tool_utils
from basejump.core.service.agents.tools.dbt import DbtCodeTool
from basejump.core.service.agents.tools.docs import DocsTool
from basejump.core.service.agents.tools.sql import SQLTool
from basejump.core.service.agents.tools.visualize import VisTool
from basejump.core.service.agents.types.chat import ChatAgent
from basejump.core.service.agents.types.utils import refresh_results

logger = set_logging(handler_option="stream", name=__name__)


class DataChatAgent(ChatAgent):
    """
    An AI Agent used for chatting with data in relational or unstructured formats
    """

    # What the agent's SQL may do on the client databases; read-only unless the calling code passes otherwise
    sql_access: enums.SQLAccess = enums.SQLAccess.READ_ONLY
    # The longest SQL query the agent may run, in characters; None is read_only.MAX_SQL_QUERY_CHARS
    max_sql_query_chars: Optional[int] = None

    def __init__(
        self,
        db_conn_params: sch.SQLDBSchema,
        prompt_metadata: sch.PromptMetadata,
        chat_metadata: sch.ChatMetadata,
        service_context: sch.ServiceContext,
        chat_history: Optional[list[ChatMessage]] = None,
        memory: Optional[AgentMemory] = None,
        max_iterations: int = constants.MAX_ITERATIONS,
        llm: Optional[FunctionCallingLLM] = None,
        select_sample_values: bool = False,
        use_semantic_cache: bool = False,
        result_store: Optional[store.ResultStore] = None,
        conn_id: Optional[int] = None,
        verbose: bool = False,
        use_docs_tool: bool = False,
        use_sql_examples: bool = True,
        sql_checks: enums.SQLChecks = enums.SQLChecks.FULL,
        sql_access: enums.SQLAccess = enums.SQLAccess.READ_ONLY,
        max_sql_query_chars: Optional[int] = None,
    ):
        """sql_access is what the agent's SQL may do on the client databases. Leave it at READ_ONLY unless the
        connections' database users only have the privileges the agent should use: UNRESTRICTED lets the agent run
        any single statement those users may run, and commits it. See enums.SQLAccess.

        max_sql_query_chars is the longest SQL query, in characters, the agent may run: a positive integer, or None
        for read_only.MAX_SQL_QUERY_CHARS (1,000,000). It applies with either access."""
        if not isinstance(sql_access, enums.SQLAccess):
            raise TypeError(f"sql_access must be an enums.SQLAccess member, not {sql_access!r}")
        read_only.resolve_max_sql_query_chars(max_sql_query_chars)  # Raises ValueError for an invalid limit
        if sql_access is enums.SQLAccess.UNRESTRICTED:
            logger.warning(
                "The data agent was built with the read-only protection off (SQLAccess.UNRESTRICTED): it can change "
                "or delete data with whatever rights the database user of each connection has"
            )
        if memory and chat_history:
            logger.warning(
                """Both 'memory' and 'chat_history' were provided. The 'chat_history' parameter \
will be ignored; using memory's chat history instead."""
            )
        if not memory:
            memory = AgentMemory(
                service_context=service_context,
                prompt_metadata=prompt_metadata,
                chat_metadata=chat_metadata,
                chat_history=chat_history,
            )
        super().__init__(
            prompt_metadata=prompt_metadata,
            chat_metadata=chat_metadata,
            memory=memory,
            max_iterations=max_iterations,
            llm=llm,
            service_context=service_context,
            verbose=verbose,
            result_store=result_store,
        )
        self.service_context = service_context
        # The SQL examples and the cached answers share it, so the cache is set up once per chat
        self.semantic_memory = memory.semantic_memory
        self.db_conn_params = db_conn_params
        self.select_sample_values = select_sample_values
        self.use_semantic_cache = use_semantic_cache
        self.use_sql_examples = use_sql_examples
        self.sql_checks = sql_checks
        self.sql_access = sql_access
        self.max_sql_query_chars = max_sql_query_chars
        self.conn_id = conn_id
        self.use_docs_tool = use_docs_tool
        if self.verbose:
            logger.debug("Chat history: %s", self.memory.chat_history)

    @staticmethod
    def get_llm_type() -> enums.LLMType:
        return enums.LLMType.DATA_AGENT

    async def setup_tools(self) -> Sequence[AsyncBaseTool]:
        """Setup tools for the AI Agent to use"""
        tools = []
        # Loop over the available connections and setup the various tools
        if self.conn_id:
            db_connection = await crud_connection.get_db_conn_from_id(db=self.db, conn_id=self.conn_id)
            if not db_connection:
                msg = "The connection does not exist based on the provided connection ID."
                logger.error(msg)
                raise errors.NotFoundError(msg)
            connections: list[models.Connection] = [db_connection]
        else:
            connections = await ChatAgentSetup.get_connections(
                db=self.db,
                team_id=self.chat_metadata.team_id,
                user_id=self.prompt_metadata.user_id,
            )
        if not connections:
            raise errors.NotFoundError("No connections found")
        self.sql_tool_contexts = []
        for conn in connections:
            if not isinstance(conn, models.DBConn):
                raise errors.InvariantViolation(f"Expected a DBConn, got {type(conn).__name__}")
            sql_tool_context = await tool_utils.get_sql_tool_context(service_context=self.service_context, conn=conn)
            self.sql_tool_contexts.append(sql_tool_context)
        await self.db.commit()  # NOTE: Closing transaction to avoid idle in transaction
        # The databases whose dbt project has code stored, which also get the dbt code tool. A database indexed from
        # the database itself has no dbt project, and a project without any code has nothing for the tool to show.
        # These are looked up after the connections have been read and committed, since a rollback expires the
        # connection objects
        dbt_code_db_ids = set()
        for db_id in sorted({sql_tool_context.db_id for sql_tool_context in self.sql_tool_contexts}):
            try:
                if await crud_dbt.has_dbt_code(db=self.db, db_id=db_id):
                    dbt_code_db_ids.add(db_id)
            except Exception as e:
                # Chat works without the dbt code tool, so a failed lookup only leaves the tool out. The rollback
                # closes the failed transaction, which the database would otherwise refuse further statements in
                logger.error(f"Error checking whether the database with db_id {db_id} has dbt code: {e}")
                await self.db.rollback()
        await self.db.commit()  # NOTE: Closing transaction to avoid idle in transaction
        for sql_tool_context in self.sql_tool_contexts:
            self._sql_tool = SQLTool(
                llm=self.llm,
                db=self.db,
                db_conn_params=self.db_conn_params,
                sql_tool_context=sql_tool_context,
                select_sample_values=self.select_sample_values,
                result_store=self.result_store,
                prompt_metadata=self.prompt_metadata,
                chat_metadata=self.chat_metadata,
                query_result=self.memory.query_result,
                use_docs=self.use_docs_tool,
                sql_checks=self.sql_checks,
                sql_access=self.sql_access,
                max_sql_query_chars=self.max_sql_query_chars,
            )
            tools += await self._sql_tool.get_tools()
            if sql_tool_context.db_id in dbt_code_db_ids:
                dbt_code_tool = DbtCodeTool(
                    db=self.db,
                    sql_tool_context=sql_tool_context,
                    prompt_metadata=self.prompt_metadata,
                    chat_metadata=self.chat_metadata,
                )
                tools += await dbt_code_tool.get_tools()

        # Set up the docs tool for each database
        if self.use_docs_tool:
            # NOTE: This tool requires that an index was already loaded for each of the databases with the correct name
            db_pairs = {
                (sql_tool_context.db_uuid, sql_tool_context.db_id) for sql_tool_context in self.sql_tool_contexts
            }
            for db_uuid, db_id in db_pairs:
                docs_tool = DocsTool(
                    db=self.db,
                    client_id=self.prompt_metadata.client_id,
                    db_uuid=db_uuid,
                    db_id=db_id,
                    llm=self.llm,
                    service_context=self.service_context,
                    prompt_metadata=self.prompt_metadata,
                    chat_metadata=self.chat_metadata,
                )
                tools += await docs_tool.get_tools()

        # Set up visualization tool
        vis_tool = VisTool(
            llm=self.llm,
            db=self.db,
            query_result=self.memory.query_result,
            service_context=self.service_context,
            user_uuid=self.prompt_metadata.user_uuid,
            parent_msg_uuid=self.chat_metadata.parent_msg_uuid,
            result_store=self.result_store,
        )
        tools += await vis_tool.get_tools()
        return tools

    async def _chat(self, prompt: str) -> sch.Message:
        """Prompt the AI"""
        intros = [
            "Thanks for your request, I'm on it!",
            "Let me dig up an answer. Searching company knowledge...",
            "Hmmm - let me think about this...",
            "I'm on it! Just a moment...",
            "Searching...",
            "You've come to the right place. Let me get an answer for you...",
        ]
        handler = ChatMessageHandler(
            prompt_metadata=self.prompt_metadata,
            chat_metadata=self.chat_metadata,
            redis_client_async=self.redis_client_async,
            verbose=self.verbose,
        )
        if self.memory.chat_history:
            await handler.create_message(
                db=self.db, role=MessageRole.ASSISTANT, content=choice(intros), msg_type=enums.MessageType.THOUGHT
            )
            await handler.send_api_message()
        # Save the prompt right away in case the user asks another question before the AI answers the first question
        await handler.create_message(
            db=self.db,
            role=MessageRole.USER,
            content=prompt,
            msg_uuid=self.chat_metadata.parent_msg_uuid,
            initial_prompt=True,
        )
        await handler.save_message(message=handler.message)
        # Prompt the AI
        # Modify the prompt if needed
        if not self.sql_tool_contexts:
            return await self._chat_base(prompt=prompts.NO_DB_ACCESS_PROMPT.format(prompt=prompt))
        if self.use_semantic_cache:
            if message_pair := await self.check_semantic_memory(prompt=prompt):
                if message_pair.response:
                    return await self._get_message(response=message_pair.response.response)
                return await self._chat_base(prompt=message_pair.prompt.prompt)
        llm_prompt = supplement.supplement_prompt(prompt=prompt, sections=await self.get_prompt_context(prompt=prompt))
        try:
            return await self._chat_base(prompt=llm_prompt)
        finally:
            if llm_prompt != prompt:
                self._restore_prompt_in_history(llm_prompt=llm_prompt, prompt=prompt)

    async def get_prompt_context(self, prompt: str) -> list[str]:
        """Context for the LLM to read with the user's question, looked up again for each question.

        Each source is bounded by a timeout and its failures are logged, so a source that is slow or broken leaves
        its context out instead of failing or holding up the chat.
        """
        sections = []
        if self.use_sql_examples:
            try:
                async with asyncio.timeout(constants.PROMPT_CONTEXT_TIMEOUT):
                    sections.append(
                        await supplement.get_sql_examples(
                            prompt=prompt,
                            client_id=self.prompt_metadata.client_id,
                            sql_tool_contexts=self.sql_tool_contexts,
                            semantic_memory=self.semantic_memory,
                            max_chars=constants.PROMPT_CONTEXT_MAX_CHARS,
                        )
                    )
            except TimeoutError:
                logger.warning(
                    "Left out the verified SQL query examples: the lookup took over %s seconds",
                    constants.PROMPT_CONTEXT_TIMEOUT,
                )
            except Exception as e:
                logger.error("Left out the verified SQL query examples: the lookup failed: %s", str(e))
        return [section for section in sections if section]

    def _restore_prompt_in_history(self, llm_prompt: str, prompt: str) -> None:
        """The agent adds the message it sent to the chat history it was given, so put the user's own words back
        there: context is looked up again for each question and must not pile up in the history"""
        for message in self.memory.chat_history:
            if message.role == MessageRole.USER and message.content == llm_prompt:
                message.content = prompt

    async def check_semantic_memory(self, prompt: str) -> Optional[sch.MessagePair]:
        conn_uuids = {str(conn_context.conn_uuid) for conn_context in self.sql_tool_contexts}
        db_uuids = {str(conn_context.db_uuid) for conn_context in self.sql_tool_contexts}
        if message_pair := await self.check_cache(
            prompt=prompt,
            conn_uuids=conn_uuids,
            db_uuids=db_uuids,
        ):
            if message_pair.response:
                # Update the prompt ID for token cost calcs to just use previous cost
                if not message_pair.response.metadata:
                    raise errors.InvariantViolation("Missing ChatResponse metadata")
                prompt_hist = await crud_chat.get_prompt_history(
                    db=self.db, prompt_uuid=uuid.UUID(message_pair.response.metadata.prompt_uuid)
                )
                if not prompt_hist:
                    raise errors.NotFoundError(
                        f"Prompt history not found for prompt_uuid {message_pair.response.metadata.prompt_uuid}"
                    )
                self.prompt_metadata.prompt_id = prompt_hist.prompt_id
        return message_pair

    async def _get_cached_response(self, semcache_response: sch.SemCacheResponse) -> Optional[sch.MessagePair]:
        # Get query result
        result = await crud_result.get_result(db=self.db, result_uuid=uuid.UUID(semcache_response.result_uuid))
        visual_result = await crud_result.get_visual_result_from_result(db=self.db, result_id=result.result_id)
        self.memory.query_result = sch.MessageQueryResult.from_orm(result)
        if visual_result:
            self.memory.query_result.visual_result_uuid = visual_result.visual_result_uuid
            self.memory.query_result.visual_json = visual_result.visual_json
            self.memory.query_result.visual_explanation = visual_result.visual_explanation

        # Return recent response
        cached_response_timestamp = datetime.strptime(semcache_response.timestamp, "%Y-%m-%d %H:%M:%S.%f%z")
        refresh_not_needed = datetime.now(cached_response_timestamp.tzinfo) - cached_response_timestamp < timedelta(
            days=1
        )
        if refresh_not_needed:
            # Create a message to return
            logger.info("Cached message found - returning cached message.")
            return sch.MessagePair(
                prompt=sch.ChatPrompt(prompt=semcache_response.prompt),
                response=sch.ChatResponse(
                    response=semcache_response.response,
                    query_result=self.memory.query_result,
                    metadata=sch.ResponseMetadata.parse_obj(semcache_response),
                ),
            )
        else:
            # Refresh the results
            client_user = sch.ClientUserInfo.model_validate(self.prompt_metadata)
            try:
                query_result = await refresh_results(
                    db=self.db,
                    llm=self.llm,
                    result=result,
                    result_store=self.result_store,
                    service_context=self.service_context,
                    client_user=client_user,
                    visual_result=visual_result,
                    callback_manager=self.prompt_metadata.callback_manager,
                    max_sql_query_chars=self.max_sql_query_chars,
                )
            except errors.ReadOnlySQLError as e:
                # Refreshes only re-run read-only queries, even for an agent allowed to change data, so a stored
                # statement that changes data is never repeated: answer the question without the cache instead
                logger.warning("Not refreshing the cached result, its SQL is not a read-only query: %s", str(e))
                return None
            if not query_result.message_query_result:
                raise errors.InvariantViolation("Need query result")
            self.memory.query_result = query_result.message_query_result
            # Get the response using SQL query results
            new_prompt_base = prompts.sql_result_prompt_basic(query_result=query_result)
            prompt = (
                f"""The user asked this question: {self.prompt_metadata.initial_prompt}. \
    This SQL query has been ran for you: {self.memory.query_result.sql_query}. """
                + new_prompt_base
            )
            return sch.MessagePair(prompt=sch.ChatPrompt(prompt=prompt))

    async def check_cache(self, prompt, conn_uuids: set[str], db_uuids: set[str]) -> Optional[sch.MessagePair]:
        # See if a similar prompt has been cached
        semantic_memory = self.semantic_memory
        semcache_responses = []
        for db_uuid in db_uuids:
            semcache_responses += await semantic_memory.get_cached_prompts(
                prompt=prompt,
                client_id=self.prompt_metadata.client_id,
                distance_threshold=constants.REDIS_SEMCACHE_EXACT_DISTANCE,
                db_uuid=db_uuid,
            )

        if not semcache_responses:
            return None

        # Load cached response
        semcache_response = semcache_responses[0]  # HACK: Choose the lowest instead of the initial one
        logger.info("Semantic similarity distance: %s", semcache_response.vector_dist)
        can_verify = auth.check_can_verify(
            required_role=enums.UserRoles(semcache_response.verified_user_role),
            user_role=enums.UserRoles(self.prompt_metadata.user_role),
        )
        semcache_response.can_verify = can_verify
        self.chat_metadata.semcache_response = semcache_response  # save for later use in SQL query tool

        # Confirm permissions
        if semcache_response.conn_uuid not in conn_uuids:
            return None

        # Get the response
        return await self._get_cached_response(semcache_response=semcache_response)
