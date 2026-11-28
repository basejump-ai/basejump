"""Time limits for SQL statements run on client databases, and stopping them from another thread.

Client queries run on synchronous engines in worker threads. A thread cannot be cancelled from Python, so each
query is tracked by a RunningStatement, which gives another thread what it needs to stop the statement on the
database: the DBAPI connection and the cursor that is executing. Each dialect supplies two things:

- a server-side or driver-side time limit set on the connection before the query runs, which stops the statement
  even if nothing else does (for example if the process dies)
- a way to cancel the statement that is executing, called from another thread when the caller's time limit is
  reached or the awaiting task is cancelled

Dialects that support neither are run as before, with no limit on the database side.
"""

import math
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Iterator, Optional

import sqlalchemy as sa
from sqlalchemy import event

from basejump.core.common.config.logconfig import set_logging

logger = set_logging(handler_option="stream", name=__name__)


class StatementStopped(Exception):
    """Raised in the worker thread when its statement was told to stop or ran past its time limit."""


@dataclass
class _Running:
    """What another thread needs to stop the statement that is executing."""

    connection: sa.Connection
    dbapi_connection: Any
    cursor: Any = None
    statement: Optional[str] = None
    server_thread_id: Optional[int] = None


# Per-dialect hooks, keyed by SQLAlchemy dialect name
SetTimeout = Callable[[sa.Connection, float], None]
Cancel = Callable[[_Running], None]


def _set_postgres_timeout(conn: sa.Connection, seconds: float) -> None:
    # Postgres and Redshift (both use psycopg2 here). The server cancels the statement once it runs this long.
    conn.exec_driver_sql(f"SET statement_timeout = {max(1, math.ceil(seconds * 1000))}")


def _cancel_postgres(running: _Running) -> None:
    # psycopg2 connection.cancel() sends a cancel request on a separate socket and may be called from another
    # thread while the connection is executing.
    running.dbapi_connection.cancel()


def _set_mysql_timeout(conn: sa.Connection, seconds: float) -> None:
    # MySQL applies max_execution_time (milliseconds) to SELECT statements only; MariaDB names it
    # max_statement_time (seconds).
    if getattr(conn.dialect, "is_mariadb", False):
        conn.exec_driver_sql(f"SET SESSION max_statement_time = {max(1, math.ceil(seconds))}")
    else:
        conn.exec_driver_sql(f"SET SESSION max_execution_time = {max(1, math.ceil(seconds * 1000))}")


def _cancel_mysql(running: _Running) -> None:
    # MySQL drivers cannot cancel from the connection that is executing, and the connection is not safe to share
    # across threads, so the query is killed from a second connection by the first connection's id.
    if running.server_thread_id is None:
        return
    with running.connection.engine.connect() as killer:
        killer.exec_driver_sql(f"KILL QUERY {int(running.server_thread_id)}")


def _set_mssql_timeout(conn: sa.Connection, seconds: float) -> None:
    # pyodbc applies Connection.timeout as SQL_ATTR_QUERY_TIMEOUT to each cursor it creates afterwards, and the
    # ODBC driver cancels the statement on the server when it expires. The cursor for the query is created later.
    if conn.dialect.driver != "pyodbc":
        return
    conn.connection.dbapi_connection.timeout = max(1, math.ceil(seconds))  # type: ignore[union-attr]


def _cancel_cursor(running: _Running) -> None:
    # pyodbc Cursor.cancel() calls SQLCancel and is meant to be called from another thread. PyAthena
    # Cursor.cancel() stops the query execution in Athena, after which the polling execute raises.
    if running.cursor is not None:
        running.cursor.cancel()


def _set_snowflake_timeout(conn: sa.Connection, seconds: float) -> None:
    conn.exec_driver_sql(f"ALTER SESSION SET STATEMENT_TIMEOUT_IN_SECONDS = {max(1, math.ceil(seconds))}")


def _cancel_snowflake(running: _Running) -> None:
    # The Snowflake connector cancels a query by its request id with the same private method its own execute
    # timeout uses from a timer thread. It does nothing if the cursor has finished or closed.
    cancel_query = getattr(running.cursor, "_SnowflakeCursor__cancel_query", None)
    if cancel_query is None or running.statement is None:
        logger.warning("This Snowflake connector has no query cancel method, relying on the statement timeout")
        return
    cancel_query(running.statement.strip(" \t\n\r"))


def _cancel_sqlite(running: _Running) -> None:
    # sqlite3 Connection.interrupt() is meant to be called from another thread
    running.dbapi_connection.interrupt()


SET_TIMEOUT: dict[str, SetTimeout] = {
    "postgresql": _set_postgres_timeout,
    "mysql": _set_mysql_timeout,
    "mssql": _set_mssql_timeout,
    "snowflake": _set_snowflake_timeout,
}

CANCEL: dict[str, Cancel] = {
    "postgresql": _cancel_postgres,
    "mysql": _cancel_mysql,
    "mssql": _cancel_cursor,
    "snowflake": _cancel_snowflake,
    "awsathena": _cancel_cursor,
    "sqlite": _cancel_sqlite,
}


class RunningStatement:
    """One client query run in a worker thread, with what another thread needs to stop it.

    The worker wraps its connection in track() and reads rows through rows(); any other thread may call cancel().
    """

    def __init__(self, timeout: float):
        self.timeout = timeout
        self._started = time.monotonic()
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._running: Optional[_Running] = None

    @property
    def stop_requested(self) -> bool:
        return self._stop.is_set()

    @property
    def deadline_passed(self) -> bool:
        return time.monotonic() - self._started >= self.timeout

    @property
    def remaining(self) -> float:
        return self.timeout - (time.monotonic() - self._started)

    def raise_if_stopped(self) -> None:
        if self.stop_requested:
            raise StatementStopped("The SQL statement was cancelled")
        if self.deadline_passed:
            raise StatementStopped(f"The SQL statement ran past its {self.timeout} second limit")

    @contextmanager
    def track(self, conn: sa.Connection) -> Iterator[None]:
        """Set the time limit on the connection and make its statements cancellable until the block exits."""
        self.raise_if_stopped()
        dialect_name = conn.dialect.name
        dbapi_connection = conn.connection.dbapi_connection
        server_thread_id = None
        get_thread_id = getattr(dbapi_connection, "thread_id", None)
        if dialect_name == "mysql" and get_thread_id is not None:
            server_thread_id = get_thread_id()
        with self._lock:
            self._running = _Running(
                connection=conn, dbapi_connection=dbapi_connection, server_thread_id=server_thread_id
            )
        event.listen(conn, "before_cursor_execute", self._before_cursor_execute)
        try:
            self._set_timeout(conn)
            yield
        finally:
            event.remove(conn, "before_cursor_execute", self._before_cursor_execute)
            with self._lock:
                self._running = None

    def _set_timeout(self, conn: sa.Connection) -> None:
        set_timeout = SET_TIMEOUT.get(conn.dialect.name)
        if set_timeout is None:
            logger.debug("No statement timeout is available for the %s dialect", conn.dialect.name)
            return
        try:
            set_timeout(conn, max(self.remaining, 1))
        except Exception as e:
            # The cancel from the awaiting side still applies; roll back so a failed SET leaves no aborted
            # transaction behind for the query
            logger.warning("Unable to set a statement timeout for the %s dialect: %s", conn.dialect.name, str(e))
            conn.rollback()

    def _before_cursor_execute(self, conn, cursor, statement, parameters, context, executemany) -> None:
        with self._lock:
            if self._running is not None:
                self._running.cursor = cursor
                self._running.statement = statement
        # Checked after recording the cursor, so a cancel that arrives from here on reaches the statement
        self.raise_if_stopped()

    def rows(self, result: sa.CursorResult) -> "StoppableResult":
        return StoppableResult(result=result, statement=self)

    def cancel(self) -> None:
        """Tell the worker to stop and cancel the statement executing on the database, if any.

        Safe to call more than once and from any thread. Driver errors are logged, not raised.
        """
        self._stop.set()
        with self._lock:
            running = self._running
        if running is None:
            return
        cancel = CANCEL.get(running.connection.dialect.name)
        if cancel is None:
            logger.warning(
                "SQL statements cannot be cancelled for the %s dialect, it will run until it finishes",
                running.connection.dialect.name,
            )
            return
        try:
            cancel(running)
        except Exception as e:
            logger.warning("Error cancelling the SQL statement: %s", str(e))


class StoppableResult:
    """Read-through wrapper of a CursorResult that stops between rows once its statement is told to stop.

    Most drivers fetch every row during execute, so after the statement finishes on the database this is what
    stops a worker that is still writing rows out.
    """

    def __init__(self, result: sa.CursorResult, statement: RunningStatement):
        self._result = result
        self._statement = statement

    def keys(self):
        return self._result.keys()

    def __iter__(self):
        for row in self._result:
            self._statement.raise_if_stopped()
            yield row

    def __getattr__(self, name: str):
        return getattr(self._result, name)
