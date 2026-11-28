# mypy: disable-error-code="arg-type,assignment"
# (the tests swap the boto3 S3 client for a small in-memory fake and pass no model info)
"""S3ResultStore uploads the full CSV, enforces its size limit in bytes, and resets its state between queries.

These tests need no database, Redis or network: queries run against in-memory SQLite and the S3 client is replaced by
an in-memory fake. Run them with --noconftest.
"""

import csv
import io
import uuid

import pytest
import sqlalchemy as sa

from basejump.core.database.result.store import S3ResultStore
from basejump.core.models import errors
from basejump.core.models import schemas as sch


class FakeS3:
    """Keeps uploaded objects and multipart parts in memory"""

    def __init__(self, fail_part_numbers: tuple[int, ...] = ()):
        self.objects: dict[str, bytes] = {}
        self.parts: dict[str, dict[int, bytes]] = {}
        self.aborted: list[str] = []
        self.fail_part_numbers = set(fail_part_numbers)
        self.part_attempts = 0
        self.attempt_sizes: list[int] = []

    def upload_fileobj(self, fileobj, bucket, key):
        self.objects[key] = fileobj.read()

    def create_multipart_upload(self, Bucket, Key, ContentType):
        upload_id = str(uuid.uuid4())
        self.parts[upload_id] = {}
        return {"UploadId": upload_id}

    def upload_part(self, Bucket, Key, PartNumber, UploadId, Body):
        self.part_attempts += 1
        self.attempt_sizes.append(len(Body))
        if self.part_attempts in self.fail_part_numbers:
            raise RuntimeError("simulated upload failure")
        self.parts[UploadId][PartNumber] = Body
        return {"ETag": f"etag-{PartNumber}"}

    def complete_multipart_upload(self, Bucket, Key, UploadId, MultipartUpload):
        numbers = [part["PartNumber"] for part in MultipartUpload["Parts"]]
        self.objects[Key] = b"".join(self.parts[UploadId][number] for number in numbers)

    def abort_multipart_upload(self, Bucket, Key, UploadId):
        self.aborted.append(UploadId)
        self.parts[UploadId] = {}

    def list_parts(self, Bucket, Key, UploadId):
        return {"Parts": list(self.parts[UploadId])}


@pytest.fixture
def engine():
    engine = sa.create_engine("sqlite://")
    with engine.begin() as conn:
        conn.execute(sa.text("CREATE TABLE items (id INTEGER, name TEXT)"))
        conn.execute(
            sa.text("INSERT INTO items VALUES (:id, :name)"),
            [{"id": i, "name": f"item number {i}"} for i in range(5000)],
        )
    return engine


def make_store(fake_s3: FakeS3, upload_size: int, upload_limit_in_mb: float) -> S3ResultStore:
    store = S3ResultStore(
        client_id=1, aws_s3_config=sch.AWSS3Config(prefix="results/", bucket_name="bucket", region="us-east-1")
    )
    store.s3_client = fake_s3
    store.upload_size = upload_size
    store.upload_limit_in_mb = upload_limit_in_mb
    return store


def run_query(store: S3ResultStore, engine, limit: int) -> tuple[sch.QueryResult, sch.ResultFileInfo]:
    file_info = store.get_file_info(result_uuid=uuid.uuid4())
    with engine.connect() as conn:
        with conn.execute(sa.text(f"SELECT id, name FROM items ORDER BY id LIMIT {limit}")) as result:
            query_result = store.store(
                file_info=file_info,
                result=result,
                small_model_info=None,
                initial_prompt="",
                sql_query="",
            )
    return query_result, file_info


def read_rows(data: bytes) -> list[list[str]]:
    return list(csv.reader(io.StringIO(data.decode())))


def test_small_result_is_one_upload(engine):
    fake_s3 = FakeS3()
    store = make_store(fake_s3, upload_size=5 * 1024 * 1024, upload_limit_in_mb=50)
    query_result, file_info = run_query(store, engine, limit=50)

    rows = read_rows(fake_s3.objects[file_info.file_name])
    assert rows[0] == ["id", "name"]
    assert len(rows) == 51
    assert file_info.preview_file_name in fake_s3.objects
    assert fake_s3.parts == {}
    assert query_result.num_rows == 50
    assert not query_result.aborted_upload


def test_large_result_is_uploaded_in_parts_without_losing_rows(engine):
    fake_s3 = FakeS3()
    store = make_store(fake_s3, upload_size=10 * 1024, upload_limit_in_mb=50)
    query_result, file_info = run_query(store, engine, limit=5000)

    rows = read_rows(fake_s3.objects[file_info.file_name])
    assert len(rows) == 5001
    assert rows[-1] == ["4999", "item number 4999"]
    assert len(fake_s3.parts) == 1
    assert len(next(iter(fake_s3.parts.values()))) > 1
    assert query_result.num_rows == 5000
    assert query_result.preview_row_ct == 100
    assert len(query_result.query_result) == 10


def test_failed_part_is_resent_with_the_next_part(engine):
    fake_s3 = FakeS3(fail_part_numbers=(2, 3))
    store = make_store(fake_s3, upload_size=10 * 1024, upload_limit_in_mb=50)
    _, file_info = run_query(store, engine, limit=5000)

    rows = read_rows(fake_s3.objects[file_info.file_name])
    assert [int(row[0]) for row in rows[1:]] == list(range(5000))
    # A failed part is retried once another full part has built up, not on the next row
    _, second_attempt, third_attempt = fake_s3.attempt_sizes[1:4]
    assert second_attempt >= 2 * 10 * 1024
    assert third_attempt >= 3 * 10 * 1024


def test_result_over_the_limit_is_aborted(engine):
    fake_s3 = FakeS3()
    # About 20 KB: the 5,000 row result is roughly 110 KB
    store = make_store(fake_s3, upload_size=5 * 1024, upload_limit_in_mb=0.02)
    with pytest.raises(errors.AbortMultipartUpload, match="0.02 MB"):
        run_query(store, engine, limit=5000)

    assert len(fake_s3.aborted) == 1
    assert store.aborted_upload


def test_result_over_the_limit_before_any_part_is_aborted(engine):
    fake_s3 = FakeS3()
    store = make_store(fake_s3, upload_size=5 * 1024 * 1024, upload_limit_in_mb=0.02)
    with pytest.raises(errors.AbortMultipartUpload):
        run_query(store, engine, limit=5000)

    assert fake_s3.parts == {}
    assert fake_s3.aborted == []


def test_store_can_be_reused_after_a_multipart_upload(engine):
    fake_s3 = FakeS3()
    store = make_store(fake_s3, upload_size=10 * 1024, upload_limit_in_mb=50)
    run_query(store, engine, limit=5000)
    query_result, file_info = run_query(store, engine, limit=50)

    rows = read_rows(fake_s3.objects[file_info.file_name])
    assert len(rows) == 51
    assert query_result.num_rows == 50
    assert store.etags == []
