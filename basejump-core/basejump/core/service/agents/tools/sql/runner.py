import asyncio
from typing import Optional

from llama_index.core.llms.function_calling import FunctionCallingLLM
from llama_index.core.tools import FunctionTool
from llama_index.core.tools.function_tool import create_tool_metadata
from sql_ground import QuerySimilarity, SQLGuardrailsError, compare_queries
from sqlalchemy.ext.asyncio import AsyncSession

from basejump.core.common.config.logconfig import set_logging
from basejump.core.database.client import read_only
from basejump.core.database.client.query import ClientQueryRecorder
from basejump.core.database.connector import POOL_TIMEOUT
from basejump.core.database.crud import crud_result
from basejump.core.database.manager import TableManager
from basejump.core.database.result import store
from basejump.core.models import constants, enums, errors
from basejump.core.models import schemas as sch
from basejump.core.models.prompts import CREATE_SQL_QUERY_PROMPT, get_sql_result_prompt
from basejump.core.service.agents.memory.semantic import SemanticMemory
from basejump.core.service.agents.message import ChatMessageHandler
from basejump.core.service.agents.tools import utils as tool_utils
from basejump.core.service.agents.tools.base import BaseTool, describe_tool
from basejump.core.service.agents.tools.sql.guardrails import SQLGuardrails
from basejump.core.service.agents.tools.sql.sampler import SQLSampler
from basejump.core.service.agents.utils import get_title_description

logger = set_logging(handler_option="stream", name=__name__)

STUCK_IN_LOOP_MAX_CT = 3


class SQLRunnerTool(BaseTool):
    # The last query that passed the checks, and the query to run for it: the same query, with the names the
    # database only finds spelled exactly quoted
    checked_sql_query: Optional[tuple[str, str]] = None

    def __init__(
        self,
        db: AsyncSession,
        llm: FunctionCallingLLM,
        query_result: sch.MessageQueryResult,
        sql_tool_context: sch.SQLToolContext,
        result_store: store.ResultStore,
        db_conn_params: sch.SQLDBSchema,
        prompt_metadata: sch.PromptMetadata,
        chat_metadata: sch.ChatMetadata,
        select_sample_values: bool = False,
        use_sql_examples: bool = True,
        use_docs: bool = False,
    ):
        # Set passed variables
        self.db = db
        self.service_context = sql_tool_context.service_context
        self.result_store = result_store
        self.llm = llm
        self.client_conn_params = sql_tool_context.client_conn_params
        self.db_conn_params = db_conn_params
        self.conn_id = sql_tool_context.conn_id
        self.db_id = sql_tool_context.db_id
        self.db_uuid = sql_tool_context.db_uuid
        self.select_sample_values = select_sample_values
        self.use_sql_examples = use_sql_examples
        self.verbose = sql_tool_context.verbose
        self.chat_metadata = chat_metadata
        self.prompt_metadata = prompt_metadata
        self.query_result = query_result
        self.use_docs = use_docs

        # Set variables
        self.sqlglot_dialect = enums.DB_TYPE_TO_SQLGLOT_DIALECT_LKUP[self.client_conn_params.database_type]
        self.schemas = self.client_conn_params.schemas or []
        self.sql_query_created = False
        self.prior_sql_query: Optional[str] = None
        self.stuck_in_loop_ct = 0
        self.col_check_ct = 0
        self.provided_sample_vals = False
        self.guardrails = SQLGuardrails(
            db=self.db,
            sqlglot_dialect=self.sqlglot_dialect,
            conn_id=self.conn_id,
            schemas=self.schemas,
            conn_params=self.client_conn_params,
            verbose=self.verbose,
        )

    async def get_tools(self) -> list[FunctionTool]:
        func = self.run_sql

        name = constants.get_sql_execution_tool_nm(conn_id=self.conn_id)
        if func.__name__ not in name:
            raise errors.InvariantViolation(f"SQL execution tool name {name} must contain {func.__name__}")
        tool_metadata = create_tool_metadata(
            fn=func,
            name=name,
            description=describe_tool("Run this function to execute a SQL query"),
        )
        sql_exec_tool = FunctionTool.from_defaults(fn=func, async_fn=func, tool_metadata=tool_metadata)

        return [sql_exec_tool]

    def check_strict_mode(self):
        user_role = enums.USER_ROLES_LVL_LKUP[self.prompt_metadata.user_role]
        admin_role = enums.USER_ROLES_LVL_LKUP[enums.UserRoles.ADMIN.value]
        if self.chat_metadata.verify_mode == enums.VerifyMode.STRICT and user_role < admin_role:
            raise errors.StrictModeFlagged

    async def _get_sql_examples(self) -> str:
        semantic_memory = SemanticMemory(
            redis_client_async=self.service_context.redis_client_async, client_id=self.prompt_metadata.client_id
        )
        semcache_responses = await semantic_memory.get_cached_prompts(
            prompt=self.prompt_metadata.initial_prompt,
            client_id=self.prompt_metadata.client_id,
            distance_threshold=constants.REDIS_SEMCACHE_SIMILAR_DISTANCE,
            db_uuid=str(self.db_uuid),
            num_results=constants.SQL_QUERY_EXAMPLE_CT,
        )
        if not semcache_responses:
            logger.debug("No semantically similar response found")
            return ""
        else:
            # TODO: Update schemas to the correct connection in the SQL query examples if not the current connection
            sql_query_example_prompt = """Here are some examples of prior prompts and the SQL queries that were \
used previously and that users marked as correct. If you reuse one of these, make sure to update the schemas to \
be correct:"""
            single_sql_query_example = """\
\nPrompt: {prompt}
SQL Query Answer: {sql_query}\n
                """
            for semcache_response in semcache_responses:
                sql_query_example_prompt += single_sql_query_example.format(
                    prompt=semcache_response.prompt, sql_query=semcache_response.sql_query
                )
            return sql_query_example_prompt

    async def create_sql_query(self, initial_sql_query: str):
        """This function is used to create a plan to create a correct SQL query."""
        logger.info("Here is the initial SQL query: %s", initial_sql_query)
        self.sql_query_created = True

        # Set variables
        sql_query_example_prompt = ""
        intermediate_instructions = ""

        # Get initial instructions
        initial_instructions = CREATE_SQL_QUERY_PROMPT.format(prompt=self.prompt_metadata.initial_prompt)

        # Get SQL examples
        if self.use_sql_examples:
            sql_query_example_prompt = await self._get_sql_examples()
            if sql_query_example_prompt:
                logger.debug("Found the following SQL examples: %s", sql_query_example_prompt)
        # Get sample values
        if self.select_sample_values:
            sampler = SQLSampler(sqlglot_dialect=self.sqlglot_dialect, conn_params=self.client_conn_params)
            columns, sample_values = await sampler.get_select_sample_values(sql_query=initial_sql_query)
            if sample_values and columns:
                intermediate_instructions = f"""\n- Here are some sample values for the columns selected \
in your query: {sample_values}\n"""
        # Get final instructions
        final_instructions = """\n
After stating your plan, do one of the following:
- Option 1: Ask the user a clarifying question.
- Option 2: Run this tool again to run your original or updated SQL query.
"""
        return sql_query_example_prompt + initial_instructions + intermediate_instructions + final_instructions

    def _sql_query_to_run(self, sql_query: str) -> str:
        """The checked version of the query: with the names the database only finds spelled exactly quoted"""
        if self.checked_sql_query and self.checked_sql_query[0] == sql_query:
            return self.checked_sql_query[1]
        return sql_query

    async def _check_hallucinations(self, sql_query: str) -> Optional[str]:
        """Return feedback for the LLM if the query uses tables or columns that do not exist or selects *"""
        self.checked_sql_query = None
        try:
            result = await self.guardrails.check(sql_query)
        except Exception as e:
            logger.error("Checking the tables and columns of the SQL query failed: %s", str(e))
            return str(e)
        if not result.ok:
            feedback = result.feedback(include_warnings=False)
            logger.warning("The SQL query did not pass the table and column checks: %s", feedback)
            return feedback
        corrected_sql_query = result.corrected_sql or sql_query
        if corrected_sql_query != sql_query:
            logger.info("Quoted the names that must be spelled exactly: %s", corrected_sql_query)
        self.checked_sql_query = (sql_query, corrected_sql_query)
        logger.info("No hallucinated tables or columns")
        return None

    async def _check_prior_sql(self, sql_query: str):
        if self.prior_sql_query:
            if self.prior_sql_query == sql_query:
                self.stuck_in_loop_ct += 1
                if self.stuck_in_loop_ct > STUCK_IN_LOOP_MAX_CT:
                    raise Exception("Reached max iterations.")
            else:
                self.stuck_in_loop_ct = 0
            logger.warning("Stuck in loop ct: %s", self.stuck_in_loop_ct)
            try:
                sql_similarity = compare_queries(self.prior_sql_query, sql_query, self.sqlglot_dialect)
                if sql_similarity not in [QuerySimilarity.IDENTICAL, QuerySimilarity.EQUIVALENT]:
                    self.sql_query_created = False  # Check query again if using different tables
                    self.prior_sql_query = sql_query
            except Exception as e:
                logger.warning("Failed comparing sql queries: %s", str(e))

    async def _handle_unverified_columns(self, sql_query: str):
        # Sampling the client database is opt-in, here as for the SELECT sample values
        if self.select_sample_values and not self.provided_sample_vals:
            # Get where clause sample values as a backup if column check fails
            try:
                sampler = SQLSampler(sqlglot_dialect=self.sqlglot_dialect, conn_params=self.client_conn_params)
                where_clause_sample_vals = await sampler.get_where_clause_sample_values(sql_query=sql_query)
                if where_clause_sample_vals:
                    self.provided_sample_vals = True
                    return f"""Review the following sample values and adjust your query WHERE clause if \
needed based on examples from the database. An example of needing to update would be if you are using an \
incorrect \
format (for example, instead of abbreviations using the full spelling or vice-versa). You can update your query \
to either fuzzy match using LIKE or exact matches. Here are the WHERE clause \
columns with sample values from the database - review and update your SQL query if necessary:

{where_clause_sample_vals}

After reviewing, run this tool again to run your original or updated SQL query."""
            except Exception as e:
                logger.warning("where clause sample values failed with this error: %s", str(e))

    async def _check_semantic_cache(self, sql_query: str):
        if self.chat_metadata.semcache_response:
            # A query that differs from the semantically cached one only in its WHERE clause is still verified
            try:
                comparison = compare_queries(
                    self.chat_metadata.semcache_response.sql_query, sql_query, self.sqlglot_dialect, ignore_where=True
                )
            except SQLGuardrailsError as e:
                logger.warning("Failed comparing the SQL query with the semantically cached one: %s", str(e))
                comparison = None
            if comparison is QuerySimilarity.IDENTICAL:
                logger.info("Found verified similar SQL Query from semantic cache")
            else:
                self.chat_metadata.semcache_response.verified = False
            if self.chat_metadata.semcache_response:  # check again after checking the query where clause
                self.check_strict_mode()
        else:
            self.check_strict_mode()

    async def _send_verifying_filters_message(self) -> None:
        handler = ChatMessageHandler(
            prompt_metadata=self.prompt_metadata,
            chat_metadata=self.chat_metadata,
            redis_client_async=self.service_context.redis_client_async,
            verbose=self.verbose,
        )
        await handler.create_message(
            db=self.db,
            role=sch.MessageRole.ASSISTANT,
            content="Verifying query filters...",
            msg_type=enums.MessageType.THOUGHT,
        )
        await handler.send_api_message()

    async def _verify_sql_query(self, sql_query: str) -> Optional[str]:
        # Check for hallucinations
        msg = await self._check_hallucinations(sql_query)
        if msg:
            return msg
        await tool_utils.update_llm_tokens(llm=self.llm, max_tokens=2000)

        # Check if SQL query has been previously used
        await self._check_prior_sql(sql_query)

        # Create the SQL query
        if not self.sql_query_created:
            logger.info("Planning SQL query")
            llm_prompt = await self.create_sql_query(initial_sql_query=sql_query)
            if self.verbose:
                logger.info(
                    "Causing the AI to self-reflect on the SQL query with the following prompt: \n\n %s", llm_prompt
                )
            return llm_prompt
        logger.info("SQL query plan made and SQL query created")

        # Verify the where clause
        logger.info("Verifying column values")
        try:
            llm_feedback = await self.guardrails.verify_filter_values(
                sql_query=self._sql_query_to_run(sql_query), before_fetch=self._send_verifying_filters_message
            )
            if llm_feedback:
                logger.info("Here is the llm feedback for the where clause: %s", llm_feedback)
                self.col_check_ct += 1
                logger.info("Column check run number: %s", self.col_check_ct)
                return llm_feedback
        except errors.UnverifiedColumns as e:
            logger.error(str(e))
            msg = await self._handle_unverified_columns(sql_query)
            if msg:
                return msg
        logger.info("Column filter values successfully verified")

        # Check semantic cache response
        await self._check_semantic_cache(sql_query)
        return None

    def _check_read_only(self, sql_query: str) -> Optional[str]:
        """Return a message for the LLM if the SQL, once its jinja is rendered, is not a single read-only query.

        ClientQueryRunner enforces the same check before anything is run, so this is not the only guard. Running
        it first keeps the SQL checks from running their own queries for SQL that will be rejected anyway.
        """
        try:
            rendered_sql_query = TableManager.render_query_jinja(jinja_str=sql_query, schemas=self.schemas)
        except Exception as e:
            # ClientQueryRunner renders and checks again, and a render error is reported to the LLM from there
            logger.warning("Could not render the SQL query jinja before the read-only check: %s", str(e))
            return None
        try:
            read_only.ensure_read_only_sql(sql_query=rendered_sql_query, sqlglot_dialect=self.sqlglot_dialect)
        except errors.ReadOnlySQLError as e:
            logger.error("Rejected SQL query that is not read-only: %s", str(e))
            self.sql_query_created = False
            return str(e)
        return None

    async def _run_sql(self, sql_query: str) -> str:
        # NOTE: Need to save the chat history at this point so the report history has a reference

        try:
            sql_query_to_run = self._sql_query_to_run(sql_query)
            logger.info("Running AI SQL query: %s", sql_query_to_run)
            query_result_str = await self.run_ai_sql_query(sql_query=sql_query_to_run)
        except sch.SQLTimeoutError as e:
            # The query's own time limit, which has already cancelled the statement on the client database
            logger.error(str(e))
            await self.db.rollback()
            raise
        except errors.AbortMultipartUpload as e:
            return str(e)
        except errors.ReadOnlySQLError as e:
            logger.error("Rejected SQL query that is not read-only: %s", str(e))
            self.sql_query_created = False
            return str(e)
        except Exception as e:
            # TODO: Improve the debugging
            # TODO: Use a manual retriever and then pass that to the AI only after filling in with the prompt template
            if constants.SQLALCHEMY_TIMEOUT in str(e):
                error_msg = f"""Failed to connect to the database after {POOL_TIMEOUT/60} minutes. \
Connection timed out. Please try again."""
                raise sch.SQLTimeoutError(error_msg)
            # HACK: trimming error response instead of counting tokens
            msg = f"Error running SQL query. Let's verify step by step. Try rewriting your SQL query using only the tables in the provided context. Here was the error: {str(e)[0:4000]}"  # noqa
            logger.error(msg)
            await self.db.rollback()
            self.sql_query_created = False  # Reset so it checks it again
            return msg
        self.prior_sql_query = sql_query
        if self.verbose:
            logger.info("Message sent to LLM: %s", query_result_str)
        return query_result_str

    async def run_sql(self, sql_query: str) -> str:
        logger.info("Here is the SQL query trying to be ran: %s", sql_query)

        # Only a single read-only query may reach the client database
        msg = self._check_read_only(sql_query)
        if msg:
            return msg

        # Verify the SQL query is correct
        msg = await self._verify_sql_query(sql_query)
        if msg:
            return msg

        # Run the SQL query
        response = await self._run_sql(sql_query)
        return response

    async def run_ai_sql_query(self, sql_query: str) -> str:
        handler = ChatMessageHandler(
            prompt_metadata=self.prompt_metadata,
            chat_metadata=self.chat_metadata,
            redis_client_async=self.service_context.redis_client_async,
            verbose=self.verbose,
        )
        # TODO: Find a way to start running the query right away, but then still send the running sql query
        # in the correct order
        await asyncio.sleep(1.5)  # Adding so thoughts have time to come in from response hook
        running_query_msg = "Running SQL Query..."
        await handler.create_message(
            db=self.db,
            role=sch.MessageRole.ASSISTANT,
            content=running_query_msg,
            msg_type=enums.MessageType.THOUGHT,
        )
        await handler.send_api_message()
        if self.chat_metadata.return_sql_in_thoughts:
            await handler.create_message(
                db=self.db,
                role=sch.MessageRole.ASSISTANT,
                content=f"```sql\n{sql_query}\n```",
                msg_type=enums.MessageType.THOUGHT,
            )
            await handler.send_api_message()
        async with ClientQueryRecorder(
            client_conn_params=self.client_conn_params,
            sql_query=sql_query,
            initial_prompt=self.prompt_metadata.initial_prompt,
            client_id=self.prompt_metadata.client_id,
            small_model_info=self.service_context.small_model_info,
            result_store=self.result_store,
            callback_manager=self.prompt_metadata.callback_manager,
        ) as query_recorder:
            logger.info(running_query_msg)
            query_result = await query_recorder.astore_query_result()
        await handler.create_message(
            db=self.db,
            role=sch.MessageRole.ASSISTANT,
            content="The SQL query executed successfully",
            msg_type=enums.MessageType.THOUGHT,
        )
        await handler.send_api_message()
        logger.info("Completed running the SQL query")
        # TODO: Consider creating a class with these result handling functions
        if not isinstance(query_result, sch.QueryResult):
            raise errors.InvariantViolation(f"Expected a QueryResult, got {type(query_result)}")
        query_result_str = get_sql_result_prompt(
            db_id=self.db_id, conn_id=self.conn_id, query_result=query_result, use_docs=self.use_docs
        )
        # If no result, then don't save a report
        if not query_result:
            self.query_result = sch.MessageQueryResult(sql_query=sql_query)
        else:
            await self.save_query_results(
                query_result=query_result,
                sql_query=sql_query,
                query_result_str=query_result_str,
            )
        return query_result_str

    async def save_query_results(
        self,
        query_result: sch.QueryResult,
        sql_query: str,
        query_result_str: str,
    ) -> None:
        # Get the title
        extract = await get_title_description(
            db=self.db,
            prompt_metadata=self.prompt_metadata,
            sql_query=sql_query,
            query_result=query_result_str,
            small_model_info=self.service_context.small_model_info,
        )
        # Save to the DB
        result_history = await crud_result.save_result_history(
            db=self.db,
            chat_id=self.chat_metadata.chat_id,
            query_result=query_result,
            title=extract.title,
            subtitle=extract.subtitle,
            description=extract.description,
            conn_id=self.conn_id,
            prompt_metadata=self.prompt_metadata,
            chat_metadata=self.chat_metadata,
        )
        # Get the new values
        new_values = sch.MessageQueryResult.from_orm(result_history)

        # Update existing object fields in-place
        await self.db.commit()  # NOTE: Calling commit again to avoid idle in transaction
        for field_name in new_values.__fields__:
            setattr(self.query_result, field_name, getattr(new_values, field_name))
