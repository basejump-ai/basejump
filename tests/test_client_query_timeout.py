# mypy: disable-error-code="arg-type,assignment,attr-defined"
# (the tests build runners without connection parameters and pass small fakes where SQLAlchemy objects are expected)
"""Client query time limits stop the statement on the database, not just the coroutine awaiting it.

Most tests need no database, Redis or network: they run endless recursive queries on SQLite, whose connections can
be interrupted from another thread, and replace S3 with an in-memory fake. Run them with --noconftest.

The Postgres tests at the end run only when the BASEJUMP_LOCAL_DB_* variables point at a reachable Postgres, and
are skipped otherwise.
"""

import asyncio
import os
import sqlite3
import threading
import time
import uuid
from types import SimpleNamespace

import pytest
import sqlalchemy as sa
from sqlalchemy.pool import NullPool

from basejump.core.database.client import query as query_module
from basejump.core.database.client import statement as statement_module
from basejump.core.database.client.query import ClientQueryRecorder, ClientQueryRunner
from basejump.core.database.result.store import S3ResultStore
from basejump.core.models import schemas as sch

# Counts forever; only an interrupt stops it
ENDLESS_QUERY = (
    "WITH RECURSIVE counter(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM counter) SELECT count(*) FROM counter"
)


class TrackedSQLite:
    """Creates SQLite connections and remembers them, so tests can check they were closed."""

    def __init__(self):
        self.connections: list[sqlite3.Connection] = []

    def __call__(self) -> sqlite3.Connection:
        conn = sqlite3.connect(":memory:")
        self.connections.append(conn)
        return conn

    def all_closed(self) -> bool:
        for conn in self.connections:
            try:
                conn.execute("SELECT 1")
            except sqlite3.ProgrammingError:
                continue
            return False
        return True


@pytest.fixture
def sqlite_connections() -> TrackedSQLite:
    return TrackedSQLite()


@pytest.fixture
def engine(sqlite_connections):
    return sa.create_engine("sqlite://", creator=sqlite_connections, poolclass=NullPool)


@pytest.fixture(autouse=True)
def quick_cancel_retry(monkeypatch):
    monkeypatch.setattr(query_module, "CANCEL_RETRY_SECONDS", 0.1)


async def stopped_in_background() -> None:
    """Wait for the statements that cancelled tasks left stopping in the background."""
    while query_module._BACKGROUND_STOPS:
        await asyncio.gather(*query_module._BACKGROUND_STOPS)


def make_runner(engine, sql_query: str) -> ClientQueryRunner:
    runner = ClientQueryRunner.__new__(ClientQueryRunner)
    runner.__dict__["sql_query"] = sql_query
    runner._client_engine = engine
    return runner


class FakeS3:
    """Keeps multipart parts in memory; each part upload takes a little time, like a real upload."""

    def __init__(self, part_seconds: float = 0.0):
        self.part_seconds = part_seconds
        self.objects: dict[str, bytes] = {}
        self.parts: dict[str, dict[int, bytes]] = {}
        self.aborted: list[str] = []

    def upload_fileobj(self, fileobj, bucket, key):
        self.objects[key] = fileobj.read()

    def create_multipart_upload(self, Bucket, Key, ContentType):
        upload_id = str(uuid.uuid4())
        self.parts[upload_id] = {}
        return {"UploadId": upload_id}

    def upload_part(self, Bucket, Key, PartNumber, UploadId, Body):
        time.sleep(self.part_seconds)
        self.parts[UploadId][PartNumber] = Body
        return {"ETag": f"etag-{PartNumber}"}

    def complete_multipart_upload(self, Bucket, Key, UploadId, MultipartUpload):
        self.objects[Key] = b"".join(self.parts[UploadId].values())

    def abort_multipart_upload(self, Bucket, Key, UploadId):
        self.aborted.append(UploadId)
        self.parts[UploadId] = {}

    def list_parts(self, Bucket, Key, UploadId):
        return {"Parts": list(self.parts[UploadId])}

    def delete_object(self, Bucket, Key):
        self.objects.pop(Key, None)
        return {}


def make_recorder(engine, sql_query: str, fake_s3: FakeS3) -> ClientQueryRecorder:
    result_store = S3ResultStore(
        client_id=1, aws_s3_config=sch.AWSS3Config(prefix="results/", bucket_name="bucket", region="us-east-1")
    )
    result_store.s3_client = fake_s3
    result_store.upload_size = 1024  # Start a multipart upload after a few rows
    recorder = ClientQueryRecorder.__new__(ClientQueryRecorder)
    recorder.__dict__["sql_query"] = sql_query
    recorder._client_engine = engine
    recorder.result_store = result_store
    recorder.small_model_info = None
    recorder.initial_prompt = ""
    recorder.callback_manager = None
    return recorder


# Many rows quickly, so the time limit is reached while they are being uploaded
MANY_ROWS_QUERY = (
    "WITH RECURSIVE counter(n) AS (SELECT 1 UNION ALL SELECT n + 1 FROM counter WHERE n < 200000) "
    "SELECT n, 'row number ' || n AS name FROM counter"
)


async def test_timeout_interrupts_the_statement_and_raises_sql_timeout_error(engine, sqlite_connections):
    runner = make_runner(engine, ENDLESS_QUERY)
    start = time.monotonic()
    with pytest.raises(sch.SQLTimeoutError, match="minute time out limit"):
        await runner.arun_client_query(timeout=0.5)
    elapsed = time.monotonic() - start
    # Returns once the worker has unwound, not after the endless query
    assert elapsed < 5
    assert sqlite_connections.connections
    assert sqlite_connections.all_closed()


async def test_cancelling_the_task_interrupts_the_statement_and_propagates(engine, sqlite_connections):
    runner = make_runner(engine, ENDLESS_QUERY)
    task = asyncio.create_task(runner.arun_client_query(timeout=60))
    await asyncio.sleep(0.3)
    start = time.monotonic()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert time.monotonic() - start < 5
    await stopped_in_background()
    assert sqlite_connections.all_closed()


async def test_cancelling_the_task_does_not_wait_for_a_worker_that_cannot_be_stopped(monkeypatch):
    """A worker that is still connecting has nothing to cancel on the driver; the task is cancelled regardless."""
    monkeypatch.setattr(query_module, "CANCEL_GRACE_SECONDS", 3)
    connecting = threading.Event()
    release = threading.Event()
    statements: list[statement_module.RunningStatement] = []

    def blocked_connecting(statement):
        statements.append(statement)
        connecting.set()
        assert release.wait(timeout=10)
        raise RuntimeError("could not connect")

    task = asyncio.create_task(query_module.run_stoppable(blocked_connecting, timeout=60))
    while not connecting.is_set():
        await asyncio.sleep(0.01)
    start = time.monotonic()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert time.monotonic() - start < 1
    # The stop is still sent and repeated in the background, and held on to until the worker ends
    assert len(query_module._BACKGROUND_STOPS) == 1
    await asyncio.sleep(0.3)
    assert statements[0].stop_requested
    release.set()
    await stopped_in_background()
    assert not query_module._BACKGROUND_STOPS


async def test_cancelling_during_the_wait_after_a_timeout_propagates_at_once(monkeypatch):
    monkeypatch.setattr(query_module, "CANCEL_GRACE_SECONDS", 3)
    release = threading.Event()
    discarded: list[str] = []

    def uninterruptible(statement):
        assert release.wait(timeout=10)
        return "stored"

    task = asyncio.create_task(query_module.run_stoppable(uninterruptible, timeout=0.2, discard=discarded.append))
    await asyncio.sleep(0.5)  # Past the time limit, waiting for the worker
    assert not task.done()
    start = time.monotonic()
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert time.monotonic() - start < 1
    release.set()
    await stopped_in_background()
    # The worker's outcome is still collected: nobody is waiting for its result, so it is discarded
    for _ in range(100):
        if discarded:
            break
        await asyncio.sleep(0.02)
    assert discarded == ["stored"]


async def test_cancel_inside_an_outer_timeout_becomes_that_timeout(engine, sqlite_connections):
    runner = make_runner(engine, ENDLESS_QUERY)
    with pytest.raises(TimeoutError):
        async with asyncio.timeout(0.3):
            await runner.arun_client_query(timeout=60)
    await stopped_in_background()
    assert sqlite_connections.all_closed()


async def test_query_within_the_limit_returns_its_rows(engine, sqlite_connections):
    runner = make_runner(engine, "SELECT 1 AS a UNION ALL SELECT 2")
    result = await runner.arun_client_query(timeout=5)
    assert [row[0] for row in result.query_result] == [1, 2]
    assert sqlite_connections.all_closed()


async def test_sql_errors_are_not_reported_as_timeouts(engine):
    runner = make_runner(engine, "SELECT * FROM missing_table")
    with pytest.raises(query_module.errors.SQLRunError):
        await runner.arun_client_query(timeout=5)


async def test_a_timeout_error_raised_by_the_worker_is_passed_through(engine, monkeypatch):
    runner = make_runner(engine, "SELECT 1")

    def pool_timeout(statement):
        raise sch.SQLTimeoutError("Failed to connect to the database")

    monkeypatch.setattr(runner, "_run_client_query", pool_timeout)
    with pytest.raises(sch.SQLTimeoutError, match="Failed to connect"):
        await runner.arun_client_query(timeout=5)


async def test_timeout_while_storing_aborts_the_multipart_upload(engine, sqlite_connections):
    fake_s3 = FakeS3(part_seconds=0.05)
    recorder = make_recorder(engine, MANY_ROWS_QUERY, fake_s3)
    start = time.monotonic()
    with pytest.raises(sch.SQLTimeoutError):
        await recorder.astore_query_result(timeout=0.5)
    assert time.monotonic() - start < 5
    assert fake_s3.aborted, "the open multipart upload should have been aborted"
    assert all(not parts for parts in fake_s3.parts.values())
    # Neither the result nor the preview saved at row 100 is left behind
    assert fake_s3.objects == {}
    assert sqlite_connections.all_closed()


async def test_cancel_while_storing_aborts_the_multipart_upload(engine, sqlite_connections):
    fake_s3 = FakeS3(part_seconds=0.05)
    recorder = make_recorder(engine, MANY_ROWS_QUERY, fake_s3)
    task = asyncio.create_task(recorder.astore_query_result(timeout=60))
    await asyncio.sleep(0.5)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await stopped_in_background()
    assert fake_s3.aborted
    assert fake_s3.objects == {}
    assert sqlite_connections.all_closed()


def test_sync_store_stops_at_its_limit_and_aborts_the_upload(engine, sqlite_connections):
    fake_s3 = FakeS3(part_seconds=0.05)
    recorder = make_recorder(engine, MANY_ROWS_QUERY, fake_s3)
    with pytest.raises(sch.SQLTimeoutError):
        recorder.store_query_result(timeout=0.5)
    assert fake_s3.aborted
    assert sqlite_connections.all_closed()


async def test_store_within_the_limit_completes(engine):
    fake_s3 = FakeS3()
    # Two rows, since a single row is sent to a model for metric formatting
    recorder = make_recorder(engine, "SELECT 1 AS a, 'x' AS b UNION ALL SELECT 2, 'y'", fake_s3)
    result = await recorder.astore_query_result(timeout=5)
    assert result.num_rows == 2
    assert not fake_s3.aborted


def test_sync_context_manager_disposes_the_engine(engine):
    runner = make_runner(engine, "SELECT 1")
    with runner:
        pass
    assert runner._client_engine is None


# Per-dialect statement timeouts and cancels, checked against small fakes


class FakeConnection:
    def __init__(self, dialect_name: str, is_mariadb: bool = False, driver: str = ""):
        self.dialect = SimpleNamespace(name=dialect_name, is_mariadb=is_mariadb, driver=driver)
        self.statements: list[str] = []
        self.connection = SimpleNamespace(dbapi_connection=SimpleNamespace(timeout=0))

    def exec_driver_sql(self, sql: str):
        self.statements.append(sql)


@pytest.mark.parametrize(
    "dialect_name,is_mariadb,expected",
    [
        ("postgresql", False, "SET statement_timeout = 90000"),
        ("mysql", False, "SET SESSION max_execution_time = 90000"),
        ("mysql", True, "SET SESSION max_statement_time = 90"),
        ("snowflake", False, "ALTER SESSION SET STATEMENT_TIMEOUT_IN_SECONDS = 90"),
    ],
)
def test_statement_timeout_sql(dialect_name, is_mariadb, expected):
    conn = FakeConnection(dialect_name, is_mariadb=is_mariadb)
    statement_module.SET_TIMEOUT[dialect_name](conn, 90)
    assert conn.statements == [expected]


def test_sql_server_timeout_is_set_on_the_pyodbc_connection():
    conn = FakeConnection("mssql", driver="pyodbc")
    statement_module.SET_TIMEOUT["mssql"](conn, 89.2)
    assert conn.connection.dbapi_connection.timeout == 90


def test_athena_has_no_statement_timeout_but_cancels_its_cursor():
    assert "awsathena" not in statement_module.SET_TIMEOUT
    cursor = SimpleNamespace(cancelled=False)
    cursor.cancel = lambda: setattr(cursor, "cancelled", True)
    running = statement_module._Running(connection=None, dbapi_connection=None, cursor=cursor)
    statement_module.CANCEL["awsathena"](running)
    assert cursor.cancelled


def test_mysql_cancel_kills_the_query_from_a_second_connection():
    killed: list[str] = []

    class Killer:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def exec_driver_sql(self, sql):
            killed.append(sql)

    conn = SimpleNamespace(engine=SimpleNamespace(connect=Killer))
    statement_module.CANCEL["mysql"](
        statement_module._Running(connection=conn, dbapi_connection=None, server_thread_id=42)
    )
    assert killed == ["KILL QUERY 42"]


def test_cancel_before_the_statement_starts_stops_it_from_starting(engine):
    statement = statement_module.RunningStatement(timeout=60)
    statement.cancel()
    runner = make_runner(engine, "SELECT 1")
    with pytest.raises(sch.SQLTimeoutError):
        runner._run_client_query(statement=statement)


# Postgres, when a local server is configured


def postgres_url():
    keys = ["BASEJUMP_LOCAL_DB_HOST", "BASEJUMP_LOCAL_DB_USER", "BASEJUMP_LOCAL_DB_PASSWORD", "BASEJUMP_LOCAL_DB_NAME"]
    if not all(os.getenv(key) for key in keys):
        return None
    return sa.URL.create(
        "postgresql+psycopg2",
        host=os.environ["BASEJUMP_LOCAL_DB_HOST"],
        port=int(os.getenv("BASEJUMP_LOCAL_DB_PORT") or 5432),
        username=os.environ["BASEJUMP_LOCAL_DB_USER"],
        password=os.environ["BASEJUMP_LOCAL_DB_PASSWORD"],
        database=os.environ["BASEJUMP_LOCAL_DB_NAME"],
    )


@pytest.fixture
def postgres_engine():
    url = postgres_url()
    if url is None:
        pytest.skip("Set the BASEJUMP_LOCAL_DB_* variables to run the Postgres timeout tests")
    engine = sa.create_engine(url, poolclass=NullPool, connect_args={"connect_timeout": 3})
    try:
        with engine.connect() as conn:
            conn.execute(sa.text("SELECT 1"))
    except sa.exc.OperationalError as e:
        pytest.skip(f"Postgres is not reachable: {e}")
    yield engine
    engine.dispose()


def running_sleeps(engine, marker: str) -> int:
    with engine.connect() as conn:
        return conn.execute(
            sa.text(
                "SELECT count(*) FROM pg_stat_activity WHERE state = 'active' AND query LIKE :marker "
                "AND pid <> pg_backend_pid()"
            ),
            {"marker": f"%{marker}%"},
        ).scalar_one()


async def test_postgres_timeout_cancels_pg_sleep_on_the_server(postgres_engine):
    marker = f"timeout_{uuid.uuid4().hex}"
    runner = make_runner(postgres_engine, f"SELECT pg_sleep(30) AS {marker}")
    task = asyncio.create_task(runner.arun_client_query(timeout=1.5))
    await asyncio.sleep(0.75)
    assert running_sleeps(postgres_engine, marker) == 1
    start = time.monotonic()
    with pytest.raises(sch.SQLTimeoutError):
        await task
    assert time.monotonic() - start < 5
    assert running_sleeps(postgres_engine, marker) == 0


async def test_postgres_task_cancel_cancels_pg_sleep_on_the_server(postgres_engine):
    marker = f"cancel_{uuid.uuid4().hex}"
    runner = make_runner(postgres_engine, f"SELECT pg_sleep(30) AS {marker}")
    task = asyncio.create_task(runner.arun_client_query(timeout=60))
    await asyncio.sleep(0.75)
    assert running_sleeps(postgres_engine, marker) == 1
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await stopped_in_background()
    assert running_sleeps(postgres_engine, marker) == 0


def test_postgres_sync_query_is_stopped_by_statement_timeout(postgres_engine):
    runner = make_runner(postgres_engine, "SELECT pg_sleep(30)")
    start = time.monotonic()
    with pytest.raises(sch.SQLTimeoutError):
        runner.run_client_query(timeout=1)
    assert time.monotonic() - start < 5


def test_query_still_runs_when_the_time_limit_cannot_be_set(monkeypatch):
    """A dialect whose time limit setting fails still runs the query; the failure is only logged."""
    import sqlalchemy as sa

    from basejump.core.database.client import statement as statement_module

    def failing_set_timeout(conn, seconds):
        raise RuntimeError("SET is not allowed")

    monkeypatch.setitem(statement_module.SET_TIMEOUT, "sqlite", failing_set_timeout)
    engine = sa.create_engine("sqlite://")
    running = statement_module.RunningStatement(timeout=30)
    with engine.connect() as conn, running.track(conn):
        assert conn.execute(sa.text("SELECT 1")).scalar() == 1
    engine.dispose()
