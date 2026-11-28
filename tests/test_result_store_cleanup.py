# mypy: disable-error-code="arg-type,assignment,attr-defined,call-arg"
# (the tests swap the boto3 S3 client for a small in-memory fake, pass small fakes where SQLAlchemy objects are
# expected and build a query result from its file paths alone)
"""A result that is not handed to the caller leaves nothing behind in S3.

Covers storing that stops with an error after the preview was saved, and a query that is stopped (time limit or
task cancel) while its worker thread goes on to finish storing.

These tests need no database, Redis or network: queries run against in-memory SQLite and the S3 client is replaced by
an in-memory fake. Run them with --noconftest.
"""

import asyncio
import threading
import time
import uuid
from typing import Optional

import pytest
import sqlalchemy as sa
from botocore.exceptions import ClientError
from sqlalchemy.pool import NullPool

from basejump.core.database.client import query as query_module
from basejump.core.database.client.query import ClientQueryRecorder
from basejump.core.database.result.store import LocalResultStore, S3ResultStore
from basejump.core.models import errors
from basejump.core.models import schemas as sch


class FakeS3:
    """Keeps objects and multipart parts in memory.

    With `hold_result`, the upload of the full result waits until `release` is set, like a slow upload that a
    cancel cannot interrupt.
    """

    def __init__(self, hold_result: bool = False, delete_error: Optional[Exception] = None):
        self.objects: dict[str, bytes] = {}
        self.parts: dict[str, dict[int, bytes]] = {}
        self.aborted: list[str] = []
        self.deleted: list[str] = []
        self.delete_error = delete_error
        self.hold_result = hold_result
        self.result_upload_started = threading.Event()
        self.release = threading.Event()

    def upload_fileobj(self, fileobj, bucket, key):
        if self.hold_result and "preview" not in key:
            self.result_upload_started.set()
            assert self.release.wait(timeout=10)
        self.objects[key] = fileobj.read()

    def create_multipart_upload(self, Bucket, Key, ContentType):
        upload_id = str(uuid.uuid4())
        self.parts[upload_id] = {}
        return {"UploadId": upload_id}

    def upload_part(self, Bucket, Key, PartNumber, UploadId, Body):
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
        self.deleted.append(Key)
        if self.delete_error is not None:
            raise self.delete_error
        self.objects.pop(Key, None)
        return {}


class QueryStopped(Exception):
    """Stands in for the error a stopped query raises while its rows are read."""


class FailingRows:
    """A query result that raises after yielding some rows, like one whose query is stopped part way."""

    def __init__(self, rows_before_error: int):
        self.rows_before_error = rows_before_error

    def keys(self):
        return ["id", "name"]

    def __iter__(self):
        for i in range(self.rows_before_error):
            yield (i, f"row number {i}")
        raise QueryStopped("stopped while reading rows")


def make_store(fake_s3: FakeS3, upload_size: int = 5 * 1024 * 1024) -> S3ResultStore:
    store = S3ResultStore(
        client_id=1, aws_s3_config=sch.AWSS3Config(prefix="results/", bucket_name="bucket", region="us-east-1")
    )
    store.s3_client = fake_s3
    store.upload_size = upload_size
    return store


def store_rows(store: S3ResultStore, result) -> tuple[sch.QueryResult, sch.ResultFileInfo]:
    file_info = store.get_file_info(result_uuid=uuid.uuid4())
    query_result = store.store(
        file_info=file_info, result=result, small_model_info=None, initial_prompt="", sql_query=""
    )
    return query_result, file_info


# Storing that stops with an error


def test_error_after_the_preview_was_saved_deletes_the_preview():
    fake_s3 = FakeS3()
    store = make_store(fake_s3)
    with pytest.raises(QueryStopped):
        store_rows(store, FailingRows(rows_before_error=150))
    assert len(fake_s3.deleted) == 1 and fake_s3.deleted[0].endswith("_preview.csv")
    assert fake_s3.objects == {}


def test_error_during_a_multipart_upload_aborts_it_and_deletes_the_preview():
    fake_s3 = FakeS3()
    store = make_store(fake_s3, upload_size=1024)
    with pytest.raises(QueryStopped):
        store_rows(store, FailingRows(rows_before_error=150))
    assert len(fake_s3.aborted) == 1
    assert all(not parts for parts in fake_s3.parts.values())
    assert fake_s3.objects == {}


def test_error_before_the_preview_was_saved_deletes_nothing():
    fake_s3 = FakeS3()
    store = make_store(fake_s3)
    with pytest.raises(QueryStopped):
        store_rows(store, FailingRows(rows_before_error=50))
    assert fake_s3.deleted == []
    assert fake_s3.objects == {}


@pytest.mark.parametrize(
    "delete_error",
    [
        ClientError({"Error": {"Code": "AccessDenied", "Message": "AccessDenied"}}, "DeleteObject"),
        RuntimeError("connection lost"),
    ],
)
def test_a_failed_preview_delete_does_not_mask_the_original_error(delete_error):
    fake_s3 = FakeS3(delete_error=delete_error)
    store = make_store(fake_s3, upload_size=1024)
    with pytest.raises(QueryStopped):
        store_rows(store, FailingRows(rows_before_error=150))
    assert len(fake_s3.deleted) == 1
    assert len(fake_s3.aborted) == 1


def test_result_over_the_size_limit_deletes_the_preview():
    fake_s3 = FakeS3()
    store = make_store(fake_s3, upload_size=1024)
    store.upload_limit_in_mb = 0.005  # About 5 KB, reached after the preview is saved at row 100
    with pytest.raises(errors.AbortMultipartUpload):
        store_rows(store, FailingRows(rows_before_error=5000))
    assert store.aborted_upload
    assert len(fake_s3.aborted) == 1
    assert fake_s3.objects == {}


def test_error_formatting_the_metric_deletes_the_stored_result(monkeypatch):
    fake_s3 = FakeS3()
    store = make_store(fake_s3)

    def failing_metric(**kwargs):
        raise RuntimeError("model unavailable")

    monkeypatch.setattr(store, "get_metric_value", failing_metric)
    engine = sa.create_engine("sqlite://")
    with engine.connect() as conn, conn.execute(sa.text("SELECT 4000 AS revenue")) as result:
        with pytest.raises(RuntimeError, match="model unavailable"):
            store_rows(store, result)
    assert len(fake_s3.deleted) == 2
    assert fake_s3.objects == {}


def test_a_stored_result_keeps_its_files():
    fake_s3 = FakeS3()
    store = make_store(fake_s3)
    engine = sa.create_engine("sqlite://")
    with engine.connect() as conn, conn.execute(sa.text("SELECT 1 AS a UNION ALL SELECT 2")) as result:
        _, file_info = store_rows(store, result)
    assert set(fake_s3.objects) == {file_info.file_name, file_info.preview_file_name}
    assert fake_s3.deleted == []


# Discarding a stored result


def test_discard_deletes_the_result_and_its_preview():
    fake_s3 = FakeS3()
    store = make_store(fake_s3)
    engine = sa.create_engine("sqlite://")
    with engine.connect() as conn, conn.execute(sa.text("SELECT 1 AS a UNION ALL SELECT 2")) as result:
        query_result, file_info = store_rows(store, result)
    store.discard(query_result)
    assert sorted(fake_s3.deleted) == sorted([file_info.file_name, file_info.preview_file_name])
    assert fake_s3.objects == {}


def test_discard_logs_s3_errors_instead_of_raising():
    fake_s3 = FakeS3()
    store = make_store(fake_s3)
    engine = sa.create_engine("sqlite://")
    with engine.connect() as conn, conn.execute(sa.text("SELECT 1 AS a UNION ALL SELECT 2")) as result:
        query_result, _ = store_rows(store, result)
    fake_s3.delete_error = RuntimeError("connection lost")
    store.discard(query_result)
    assert len(fake_s3.deleted) == 2


def test_local_discard_deletes_the_result_and_its_preview(tmp_path):
    result_path = tmp_path / "result.csv"
    preview_path = tmp_path / "result_preview.csv"
    result_path.write_text("a\n1\n")
    preview_path.write_text("a\n1\n")
    query_result = sch.QueryResult.model_construct(
        result_file_path=str(result_path), preview_file_path=str(preview_path)
    )
    store = LocalResultStore(client_id=1)
    store.discard(query_result)
    store.discard(query_result)  # Already gone
    assert not result_path.exists() and not preview_path.exists()


# A query stopped while its worker goes on to finish storing

TWO_ROWS_QUERY = "SELECT 1 AS a, 'x' AS b UNION ALL SELECT 2, 'y'"


@pytest.fixture(autouse=True)
def quick_cancel_retry(monkeypatch):
    monkeypatch.setattr(query_module, "CANCEL_RETRY_SECONDS", 0.05)


def make_recorder(fake_s3: FakeS3) -> ClientQueryRecorder:
    recorder = ClientQueryRecorder.__new__(ClientQueryRecorder)
    recorder.__dict__["sql_query"] = TWO_ROWS_QUERY
    recorder._client_engine = sa.create_engine("sqlite://", poolclass=NullPool)
    recorder.result_store = make_store(fake_s3)
    recorder.small_model_info = None
    recorder.initial_prompt = ""
    recorder.callback_manager = None
    return recorder


async def wait_until(condition, seconds: float = 5) -> None:
    deadline = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < deadline, "condition was not met in time"
        await asyncio.sleep(0.02)


async def test_result_stored_while_the_timeout_waits_for_the_worker_is_returned():
    fake_s3 = FakeS3(hold_result=True)
    recorder = make_recorder(fake_s3)
    task = asyncio.create_task(recorder.astore_query_result(timeout=0.2))
    # Past the time limit, with the upload still going
    await asyncio.sleep(0.5)
    assert not task.done()
    fake_s3.release.set()
    query_result = await task
    assert query_result.num_rows == 2
    assert len(fake_s3.objects) == 2
    assert fake_s3.deleted == []


async def test_result_stored_after_the_timeout_gave_up_on_the_worker_is_deleted(monkeypatch):
    monkeypatch.setattr(query_module, "CANCEL_GRACE_SECONDS", 0.3)
    fake_s3 = FakeS3(hold_result=True)
    recorder = make_recorder(fake_s3)
    with pytest.raises(sch.SQLTimeoutError):
        await recorder.astore_query_result(timeout=0.2)
    fake_s3.release.set()
    await wait_until(lambda: len(fake_s3.deleted) == 2)
    assert fake_s3.objects == {}


async def test_result_stored_after_the_task_was_cancelled_is_deleted():
    fake_s3 = FakeS3(hold_result=True)
    recorder = make_recorder(fake_s3)
    task = asyncio.create_task(recorder.astore_query_result(timeout=60))
    await wait_until(fake_s3.result_upload_started.is_set)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    fake_s3.release.set()
    await wait_until(lambda: len(fake_s3.deleted) == 2)
    assert fake_s3.objects == {}
