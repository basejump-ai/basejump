import asyncio
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import cached_property
from typing import Callable, Iterator, Optional, TypeVar, cast

import sqlalchemy as sa
from llama_index.core.callbacks import CallbackManager

from basejump.core.common.config.logconfig import set_logging
from basejump.core.database.client import read_only
from basejump.core.database.client.statement import RunningStatement, StatementStopped
from basejump.core.database.connector import POOL_TIMEOUT, Connector
from basejump.core.database.manager import TableManager
from basejump.core.database.result import store
from basejump.core.database.result import utils as result_utils
from basejump.core.database.ssl import SSLEngine
from basejump.core.models import constants, errors
from basejump.core.models import schemas as sch

logger = set_logging(handler_option="stream", name=__name__)

TIMEOUT = 60 * 30
# After asking a statement to stop, how long to wait for its worker thread to finish before giving up on it,
# and how often to repeat the cancel in case it reached the driver before the statement started
CANCEL_GRACE_SECONDS = 30
CANCEL_RETRY_SECONDS = 2

# Cancels run on their own threads, since the default executor may be full of the statements being cancelled
_CANCEL_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="sql-cancel")

T = TypeVar("T")


def timeout_message(timeout: float) -> str:
    return f"SQL query took longer to execute than the max {timeout/60} minute time out limit."


@contextmanager
def _stopped_as_timeout(statement: RunningStatement) -> Iterator[None]:
    """Report an error caused by the statement being stopped, or by its time limit, as a SQLTimeoutError."""
    try:
        yield
    except sch.SQLTimeoutError:
        raise
    except Exception as e:
        if isinstance(e, StatementStopped) or statement.stop_requested or statement.deadline_passed:
            raise sch.SQLTimeoutError(timeout_message(statement.timeout)) from e
        raise


def _log_stopped_worker(worker: "asyncio.Future") -> None:
    """Retrieve the outcome of a worker whose statement was stopped, so it is not reported as unhandled."""
    if worker.cancelled():
        return
    if exc := worker.exception():
        logger.info("Stopped SQL statement ended with: %s", str(exc))


async def _stop_statement(statement: RunningStatement, worker: "asyncio.Future") -> None:
    """Cancel the statement on the database and wait, for a bounded time, for its worker thread to finish."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + CANCEL_GRACE_SECONDS
    pending_cancel: Optional[asyncio.Future] = None
    while not worker.done():
        remaining = deadline - loop.time()
        if remaining <= 0:
            logger.warning(
                "The SQL statement did not stop within %s seconds of being cancelled, leaving its thread to finish",
                CANCEL_GRACE_SECONDS,
            )
            break
        if pending_cancel is None or pending_cancel.done():
            pending_cancel = loop.run_in_executor(_CANCEL_EXECUTOR, statement.cancel)
        await asyncio.wait({worker}, timeout=min(CANCEL_RETRY_SECONDS, remaining))
    worker.add_done_callback(_log_stopped_worker)


async def run_stoppable(run: Callable[[RunningStatement], T], timeout: float) -> T:
    """Run a client query in a worker thread with a time limit that stops the statement on the database.

    When the limit is reached a SQLTimeoutError is raised; when the awaiting task is cancelled, CancelledError
    is raised. In both cases the statement is cancelled through its driver first.
    """
    statement = RunningStatement(timeout=timeout)
    worker = asyncio.ensure_future(asyncio.to_thread(run, statement))
    timer = asyncio.timeout(timeout)
    try:
        async with timer:
            # Shielded so the worker can still be awaited after the timer or a cancel interrupts the wait
            return await asyncio.shield(worker)
    except TimeoutError:
        if not timer.expired():
            raise  # Raised by the worker
        await _stop_statement(statement=statement, worker=worker)
        error_msg = timeout_message(timeout)
        logger.error(error_msg)
        raise sch.SQLTimeoutError(error_msg) from None
    except asyncio.CancelledError:
        logger.info("Cancelling the running SQL statement")
        await _stop_statement(statement=statement, worker=worker)
        raise


class ClientQueryRunner:
    def __init__(
        self,
        client_conn_params: sch.SQLDBSchema,
        sql_query: str,
    ):
        self.client_db = Connector.get_database_to_connect(conn_params=client_conn_params)
        self.client_conn_params = client_conn_params
        self._sql_query = sql_query
        self._client_engine: Optional[SSLEngine] = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self._dispose_engine()

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        await self.close()

    @cached_property
    def sql_query(self):
        """Render the SQL query if any jinja is included, and reject it unless it is a single read-only query.

        Every execution path reads the SQL from here, so the text that is checked is the text that is run.
        """
        rendered = TableManager.render_query_jinja(jinja_str=self._sql_query, schemas=self.client_conn_params.schemas)
        read_only.ensure_read_only_client_sql(sql_query=rendered, database_type=self.client_conn_params.database_type)
        return rendered

    @property
    def client_engine(self) -> SSLEngine:
        """Lazily create and reuse the engine."""
        if self._client_engine is None:
            self._client_engine = self.client_db.connect_db()
        return self._client_engine

    async def close(self):
        """Call this when done with the manager."""
        self._dispose_engine()

    def _dispose_engine(self) -> None:
        if self._client_engine:
            self._client_engine.dispose()
            self._client_engine = None

    # NOTE: run_client_query needs to use a synchronous engine
    # since not all drivers support SQLAlchemy 2 or async drivers
    def run_client_query(self, timeout: float = TIMEOUT) -> sch.QueryResultDF:
        """Run a SQL query against the client database.

        The time limit is set on the database where the dialect supports it (see the statement module), so the
        database stops the statement. Awaiting arun_client_query also cancels it when the limit is reached.
        """
        return self._run_client_query(statement=RunningStatement(timeout=timeout))

    def _run_client_query(self, statement: RunningStatement) -> sch.QueryResultDF:
        try:
            logger.debug("Running client query: %s", self.sql_query)
            # NOTE: self.sql_query only returns SQL that passed the read-only check, which is what protects
            # the client database. connect() never commits, but that does not undo DDL on databases that
            # auto-commit it (MySQL, Snowflake, Athena), so it is not a safeguard on its own.
            with self.client_engine.connect() as client_db, statement.track(client_db):
                try:
                    result = client_db.execute(sa.text(self.sql_query))
                except Exception as e:
                    client_db.rollback()
                    raise e
                query_result = result.all()
            query_result_df = result_utils.get_output_df(query_result=list(query_result), sql_query=self.sql_query)
            return query_result_df
        except errors.ReadOnlySQLError:
            # Nothing was run. Callers need the rejection itself, not a generic run error.
            raise
        except Exception as e:
            if isinstance(e, StatementStopped) or statement.stop_requested or statement.deadline_passed:
                raise sch.SQLTimeoutError(timeout_message(statement.timeout)) from e
            # TODO: Improve the debugging
            if constants.SQLALCHEMY_TIMEOUT in str(e):
                error_msg = f"""Failed to connect to the database after {POOL_TIMEOUT/60} minutes. \
Connection timed out. Please try again."""
                raise sch.SQLTimeoutError(error_msg)
            logger.warning("Error running this SQL query: %s", self.sql_query)
            logger.warning("Here is the error: %s", str(e))
            raise errors.SQLRunError("Error running SQL query") from e
        logger.info("Completed running client query")
        return query_result_df

    async def arun_client_query(self, timeout: float = TIMEOUT) -> sch.QueryResultDF:
        """Function to run queries against the client database.

        Raises SQLTimeoutError after `timeout` seconds. The statement is cancelled on the database at that point,
        and also when the awaiting task is cancelled.
        """
        return await run_stoppable(self._run_client_query, timeout=timeout)


class ClientQueryRecorder(ClientQueryRunner):
    def __init__(
        self,
        client_id: int,
        initial_prompt: str,
        small_model_info: sch.ModelInfo,
        result_store: store.ResultStore,
        client_conn_params: sch.SQLDBSchema,
        sql_query: str,
        callback_manager: Optional[CallbackManager] = None,
    ):
        super().__init__(sql_query=sql_query, client_conn_params=client_conn_params)
        # The conversation's callback manager, so the metric formatting LLM call is recorded
        self.callback_manager = callback_manager
        self.client_id = client_id
        self.initial_prompt = initial_prompt
        self.small_model_info = small_model_info
        self.result_store = result_store

    def store_query_result(self, timeout: float = TIMEOUT) -> sch.QueryResult:
        """Run a SQL query against a client database and store the results.

        The time limit is set on the database where the dialect supports it, and storing stops between rows once
        it has passed. Awaiting astore_query_result also cancels the statement when the limit is reached.
        """
        return self._store_query_result(statement=RunningStatement(timeout=timeout))

    def _store_query_result(self, statement: RunningStatement) -> sch.QueryResult:
        logger.debug("Running client query and storing results for SQL query: \n\n%s", self.sql_query)
        # TODO: Parse and parameterize this SQL query
        # NOTE: self.sql_query only returns SQL that passed the read-only check, which is what protects
        # the client database. connect() never commits, but that does not undo DDL on databases that
        # auto-commit it (MySQL, Snowflake, Athena), so it is not a safeguard on its own.

        result_uuid = uuid.uuid4()
        start = time.perf_counter()
        with _stopped_as_timeout(statement), self.client_engine.connect() as client_db, statement.track(client_db):
            connected = time.perf_counter()
            try:
                # Most drivers fetch every row during execute, so the execute time usually includes the fetch.
                # Drivers that stream rows fetch them during store instead.
                with client_db.execute(sa.text(self.sql_query)) as result:
                    executed = time.perf_counter()
                    query_result = self.result_store.store(
                        # Stops between rows once the statement is told to stop, so a stopped query does not
                        # keep writing out rows the driver already fetched
                        result=cast(sa.CursorResult, statement.rows(result)),
                        small_model_info=self.small_model_info,
                        initial_prompt=self.initial_prompt,
                        sql_query=self.sql_query,
                        file_info=self.result_store.get_file_info(result_uuid=result_uuid),
                        callback_manager=self.callback_manager,
                    )
                    stored = time.perf_counter()
            except Exception as e:
                logger.error("Error running client sql query and storing results: %s", str(e))
                client_db.rollback()
                raise e
        logger.info(
            f"Client query {result_uuid} timing: connect {connected - start:.2f}s, "
            f"execute {executed - connected:.2f}s, store {stored - executed:.2f}s, "
            f"total {time.perf_counter() - start:.2f}s"
        )
        return query_result

    async def astore_query_result(self, timeout: float = TIMEOUT) -> sch.QueryResult:
        """Function to run queries against client databases.
        Needs to be synchronous queries since not all drivers
        support async

        Raises SQLTimeoutError after `timeout` seconds. The statement is cancelled on the database at that point,
        and also when the awaiting task is cancelled; an S3 upload in progress is aborted.
        """
        return await run_stoppable(self._store_query_result, timeout=timeout)
