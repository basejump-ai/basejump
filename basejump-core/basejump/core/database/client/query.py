import asyncio
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import cached_property, partial
from typing import Callable, Iterator, Optional, TypeVar, Union, cast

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
from basejump.core.models import constants, enums, errors
from basejump.core.models import schemas as sch

logger = set_logging(handler_option="stream", name=__name__)

TIMEOUT = 60 * 30
# After asking a statement to stop, how long to wait for its worker thread to finish before giving up on it,
# and how often to repeat the cancel in case it reached the driver before the statement started
CANCEL_GRACE_SECONDS = 30
CANCEL_RETRY_SECONDS = 2

# Cancels run on their own threads, since the default executor may be full of the statements being cancelled
_CANCEL_EXECUTOR = ThreadPoolExecutor(max_workers=4, thread_name_prefix="sql-cancel")
# Tasks that keep stopping a statement after its caller was cancelled, held here so they are not garbage collected
_BACKGROUND_STOPS: set[asyncio.Task] = set()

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


def _discard_result(discard: Callable[[T], None], result: T) -> None:
    try:
        discard(result)
    except Exception as e:
        logger.warning("Error discarding the result of a stopped SQL statement: %s", str(e))


def _log_stopped_worker(worker: "asyncio.Future", discard: Optional[Callable] = None) -> None:
    """Retrieve the outcome of a worker whose statement was stopped, so it is not reported as unhandled.

    A worker that finished anyway has a result that no caller is waiting for, which is handed to `discard`.
    """
    if worker.cancelled():
        return
    if exc := worker.exception():
        logger.info("Stopped SQL statement ended with: %s", str(exc))
        return
    if discard is None:
        return
    logger.info("Stopped SQL statement finished anyway, discarding its result")
    try:
        # On a thread, since discarding may call S3 and this runs on the event loop
        _CANCEL_EXECUTOR.submit(_discard_result, discard, worker.result())
    except RuntimeError as e:
        # The executor no longer takes work once the interpreter is shutting down
        logger.warning("Unable to discard the result of a stopped SQL statement: %s", str(e))


async def _stop_statement(
    statement: RunningStatement, worker: "asyncio.Future", pending_cancel: Optional[asyncio.Future] = None
) -> None:
    """Cancel the statement on the database and wait, for a bounded time, for its worker thread to finish.

    `pending_cancel` is a cancel the caller has already sent.
    """
    loop = asyncio.get_running_loop()
    deadline = loop.time() + CANCEL_GRACE_SECONDS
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


def _stop_statement_in_background(
    statement: RunningStatement, worker: "asyncio.Future", discard: Optional[Callable] = None
) -> None:
    """Cancel the statement on the database without waiting for its worker thread, for a caller that was cancelled.

    Nothing is awaited here, so a cancelled caller is not held up by a worker that cannot be interrupted yet (still
    connecting, or in an upload) and a second cancel cannot skip any of it.
    """
    worker.add_done_callback(partial(_log_stopped_worker, discard=discard))
    if worker.done():
        return
    loop = asyncio.get_running_loop()
    try:
        first_cancel = loop.run_in_executor(_CANCEL_EXECUTOR, statement.cancel)
    except RuntimeError as e:
        # The executor no longer takes work once the interpreter is shutting down
        logger.warning("Unable to cancel the SQL statement: %s", str(e))
        return
    # Repeats the cancel until the worker finishes, in case the first one arrived before the statement started
    stop_task = loop.create_task(_stop_statement(statement=statement, worker=worker, pending_cancel=first_cancel))
    _BACKGROUND_STOPS.add(stop_task)
    stop_task.add_done_callback(_BACKGROUND_STOPS.discard)


async def run_stoppable(
    run: Callable[[RunningStatement], T], timeout: float, discard: Optional[Callable[[T], None]] = None
) -> T:
    """Run a client query in a worker thread with a time limit that stops the statement on the database.

    When the limit is reached the statement is cancelled through its driver and its worker is given a bounded time
    to finish; a SQLTimeoutError is then raised, unless the worker finished successfully in that time, in which
    case its result is returned. When the awaiting task is cancelled, the cancel is sent to the driver and
    CancelledError is raised at once, without waiting for the worker.

    `discard` is called, on another thread, with the result of a worker that finished after its caller had been
    given an error, so that anything the worker stored can be deleted.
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
        try:
            await _stop_statement(statement=statement, worker=worker)
        except asyncio.CancelledError:
            logger.info("Cancelled while stopping the SQL statement that reached its time limit")
            _stop_statement_in_background(statement=statement, worker=worker, discard=discard)
            raise
        if worker.done() and not worker.cancelled() and worker.exception() is None:
            # The worker was past the point where it can be stopped and has finished its work, so use it
            logger.info("The SQL statement finished while it was being stopped for its time limit")
            return worker.result()
        worker.add_done_callback(partial(_log_stopped_worker, discard=discard))
        error_msg = timeout_message(timeout)
        logger.error(error_msg)
        raise sch.SQLTimeoutError(error_msg) from None
    except asyncio.CancelledError:
        logger.info("Cancelling the running SQL statement")
        _stop_statement_in_background(statement=statement, worker=worker, discard=discard)
        raise


def _rows_affected(result: sa.CursorResult) -> Optional[int]:
    try:
        rowcount = result.rowcount
    except Exception:
        return None
    return rowcount if isinstance(rowcount, int) and rowcount >= 0 else None


class ClientQueryRunner:
    # What the SQL may do. READ_ONLY (the default) runs one read-only query and never commits. UNRESTRICTED, which
    # only the calling code can choose, runs one statement of any kind and commits it when it succeeds.
    sql_access: enums.SQLAccess = enums.SQLAccess.READ_ONLY
    # The query length limit; None is read_only.MAX_SQL_QUERY_CHARS
    max_sql_query_chars: Optional[int] = None

    def __init__(
        self,
        client_conn_params: sch.SQLDBSchema,
        sql_query: str,
        sql_access: enums.SQLAccess = enums.SQLAccess.READ_ONLY,
        max_sql_query_chars: Optional[int] = None,
    ):
        self.client_db = Connector.get_database_to_connect(conn_params=client_conn_params)
        self.client_conn_params = client_conn_params
        self._sql_query = sql_query
        self._client_engine: Optional[SSLEngine] = None
        if not isinstance(sql_access, enums.SQLAccess):
            raise TypeError(f"sql_access must be an enums.SQLAccess member, not {sql_access!r}")
        self.sql_access = sql_access
        read_only.resolve_max_sql_query_chars(max_sql_query_chars)  # Raises ValueError for an invalid limit
        self.max_sql_query_chars = max_sql_query_chars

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
        """Render the SQL query if any jinja is included, and reject it unless it is a single read-only query (or,
        with the read-only protection turned off, a single statement) within the length limit.

        Every execution path reads the SQL from here, so the text that is checked is the text that is run.
        """
        rendered = TableManager.render_query_jinja(jinja_str=self._sql_query, schemas=self.client_conn_params.schemas)
        read_only.ensure_allowed_client_sql(
            sql_query=rendered,
            database_type=self.client_conn_params.database_type,
            sql_access=self.sql_access,
            max_sql_query_chars=self.max_sql_query_chars,
        )
        return rendered

    def _commit_if_unrestricted(self, client_db: sa.Connection, statement: RunningStatement) -> None:
        """Commit the statement when the read-only protection is off, unless it was told to stop or is out of time.

        With the protection on nothing is ever committed. The connection is closed without a commit, which rolls
        back on the databases that have transactions.
        """
        if self.sql_access is not enums.SQLAccess.UNRESTRICTED:
            return
        statement.raise_if_stopped()
        client_db.commit()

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
            # the client database. In read-only mode connect() never commits, but that does not undo DDL on
            # databases that auto-commit it (MySQL, Snowflake, Athena), so it is not a safeguard on its own.
            with self.client_engine.connect() as client_db, statement.track(client_db):
                try:
                    result = client_db.execute(sa.text(self.sql_query))
                except Exception as e:
                    client_db.rollback()
                    raise e
                # A statement that returns no rows can only have passed the check with the protection off
                query_result = result.all() if result.returns_rows else []
                self._commit_if_unrestricted(client_db=client_db, statement=statement)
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
        sql_access: enums.SQLAccess = enums.SQLAccess.READ_ONLY,
        max_sql_query_chars: Optional[int] = None,
    ):
        super().__init__(
            sql_query=sql_query,
            client_conn_params=client_conn_params,
            sql_access=sql_access,
            max_sql_query_chars=max_sql_query_chars,
        )
        # The conversation's callback manager, so the metric formatting LLM call is recorded
        self.callback_manager = callback_manager
        self.client_id = client_id
        self.initial_prompt = initial_prompt
        self.small_model_info = small_model_info
        self.result_store = result_store

    def store_query_result(self, timeout: float = TIMEOUT) -> Union[sch.QueryResult, sch.StatementResult]:
        """Run a SQL query against a client database and store the results.

        A statement that returns no rows, which can only run with the read-only protection off, stores nothing and
        gives a StatementResult. The time limit is set on the database where the dialect supports it, and storing
        stops between rows once it has passed. Awaiting astore_query_result also cancels the statement when the limit
        is reached.
        """
        return self._store_query_result(statement=RunningStatement(timeout=timeout))

    def _store_query_result(self, statement: RunningStatement) -> Union[sch.QueryResult, sch.StatementResult]:
        logger.debug("Running client query and storing results for SQL query: \n\n%s", self.sql_query)
        # TODO: Parse and parameterize this SQL query
        # NOTE: self.sql_query only returns SQL that passed the read-only check, which is what protects
        # the client database. In read-only mode connect() never commits, but that does not undo DDL on
        # databases that auto-commit it (MySQL, Snowflake, Athena), so it is not a safeguard on its own.

        query_result: Union[sch.QueryResult, sch.StatementResult]
        result_uuid = uuid.uuid4()
        start = time.perf_counter()
        with _stopped_as_timeout(statement), self.client_engine.connect() as client_db, statement.track(client_db):
            connected = time.perf_counter()
            try:
                # Most drivers fetch every row during execute, so the execute time usually includes the fetch.
                # Drivers that stream rows fetch them during store instead.
                with client_db.execute(sa.text(self.sql_query)) as result:
                    executed = time.perf_counter()
                    if not result.returns_rows:
                        # Only possible with the read-only protection off: there are no rows to store
                        query_result = sch.StatementResult(
                            sql_query=self.sql_query, rows_affected=_rows_affected(result)
                        )
                    else:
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
                try:
                    self._commit_if_unrestricted(client_db=client_db, statement=statement)
                except Exception:
                    # Not committed, so the rows stored for it (from a RETURNING clause) are not kept either
                    _discard_result(self._discard_stored, query_result)
                    raise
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

    async def astore_query_result(self, timeout: float = TIMEOUT) -> Union[sch.QueryResult, sch.StatementResult]:
        """Function to run queries against client databases.
        Needs to be synchronous queries since not all drivers
        support async

        Raises SQLTimeoutError after `timeout` seconds. The statement is cancelled on the database at that point,
        and also when the awaiting task is cancelled; an S3 upload in progress is aborted, and a result that is
        stored after the caller was given an error is deleted.
        """
        return await run_stoppable(self._store_query_result, timeout=timeout, discard=self._discard_stored)

    def _discard_stored(self, query_result: Union[sch.QueryResult, sch.StatementResult]) -> None:
        if isinstance(query_result, sch.QueryResult):
            self.result_store.discard(query_result)
