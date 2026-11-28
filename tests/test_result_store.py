# mypy: disable-error-code="arg-type,assignment"
# (the tests swap the boto3 S3 client for a small in-memory fake and pass no model info)
"""S3ResultStore uploads the full CSV and its preview, enforces its size limit in bytes, and resets between queries.

These tests need no database, Redis or network: queries run against in-memory SQLite and the S3 client is replaced by
an in-memory fake. Run them with --noconftest.
"""

import asyncio
import csv
import io
import uuid

import pytest
import sqlalchemy as sa

from basejump.core.database.client.upload import S3TableUploader
from basejump.core.database.result.store import S3ResultStore
from basejump.core.models import errors
from basejump.core.models import schemas as sch


class FakeS3:
    """Keeps uploaded objects and multipart parts in memory"""

    def __init__(self, fail_attempts: tuple[int, ...] = ()):
        self.objects: dict[str, bytes] = {}
        self.parts: dict[str, dict[int, bytes]] = {}
        self.aborted: list[str] = []
        self.fail_attempts = set(fail_attempts)  # counted across every upload_part call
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
        if self.part_attempts in self.fail_attempts:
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
        # Rows of about 1 KB, so a part fills up long before the preview is saved at row 100
        conn.execute(sa.text("CREATE TABLE wide_items (id INTEGER, name TEXT)"))
        conn.execute(
            sa.text("INSERT INTO wide_items VALUES (:id, :name)"),
            [{"id": i, "name": "x" * 1000} for i in range(300)],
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


def run_query(
    store: S3ResultStore, engine, limit: int, table: str = "items"
) -> tuple[sch.QueryResult, sch.ResultFileInfo]:
    file_info = store.get_file_info(result_uuid=uuid.uuid4())
    with engine.connect() as conn:
        with conn.execute(sa.text(f"SELECT id, name FROM {table} ORDER BY id LIMIT {limit}")) as result:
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
    store = make_store(fake_s3, upload_size=5 * 1024 * 1024, upload_limit_in_mb=10)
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
    store = make_store(fake_s3, upload_size=10 * 1024, upload_limit_in_mb=10)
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
    fake_s3 = FakeS3(fail_attempts=(2, 3))
    store = make_store(fake_s3, upload_size=10 * 1024, upload_limit_in_mb=10)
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
    store = make_store(fake_s3, upload_size=10 * 1024, upload_limit_in_mb=10)
    run_query(store, engine, limit=5000)
    query_result, file_info = run_query(store, engine, limit=50)

    rows = read_rows(fake_s3.objects[file_info.file_name])
    assert len(rows) == 51
    assert query_result.num_rows == 50
    assert store.etags == []


def test_wide_rows_keep_the_header_and_first_rows_in_the_preview(engine):
    fake_s3 = FakeS3()
    store = make_store(fake_s3, upload_size=10 * 1024, upload_limit_in_mb=10)
    query_result, file_info = run_query(store, engine, limit=300, table="wide_items")

    preview = read_rows(fake_s3.objects[file_info.preview_file_name])
    assert preview[0] == ["id", "name"]
    assert [int(row[0]) for row in preview[1:]] == list(range(100))
    rows = read_rows(fake_s3.objects[file_info.file_name])
    assert [int(row[0]) for row in rows[1:]] == list(range(300))
    assert len(next(iter(fake_s3.parts.values()))) > 1
    assert query_result.preview_row_ct == 100


def test_wide_rows_under_100_rows_still_get_a_preview(engine):
    fake_s3 = FakeS3()
    # 80 rows is about 80 KB, well past the part size, but the preview is only saved at row 100
    store = make_store(fake_s3, upload_size=10 * 1024, upload_limit_in_mb=10)
    query_result, file_info = run_query(store, engine, limit=80, table="wide_items")

    preview = read_rows(fake_s3.objects[file_info.preview_file_name])
    assert preview[0] == ["id", "name"]
    assert len(preview) == 81
    assert len(read_rows(fake_s3.objects[file_info.file_name])) == 81
    assert query_result.preview_row_ct == 80


class FakeUploadFile:
    """The part of fastapi's UploadFile that the table uploader uses"""

    def __init__(self, data: bytes):
        self.stream = io.BytesIO(data)

    async def read(self, size: int) -> bytes:
        return self.stream.read(size)


def test_table_upload_keeps_every_row():
    fake_s3 = FakeS3()
    store = make_store(fake_s3, upload_size=10 * 1024, upload_limit_in_mb=10)
    uploader = S3TableUploader(result_store=store)
    uploader.chunk_size = 4096
    # Fixed-width rows that divide the read size, so no row is split between two reads
    lines = ["id,name"] + [f"{i:07d},{'x' * 7}" for i in range(4000)]
    lines = [line.ljust(15, "x") + "\n" for line in lines]
    data = "".join(lines).encode()

    headers, table_location = asyncio.run(uploader.upload_file(file=FakeUploadFile(data)))

    key = store.get_file_name(uuid=uploader.upload_uuid)
    rows = read_rows(fake_s3.objects[key])
    assert len(rows) == 4001
    assert [int(row[0]) for row in rows[1:]] == list(range(4000))
    assert list(headers.columns) == rows[0]
    assert table_location == f"s3://bucket/results/{uploader.upload_uuid}/"
    assert len(next(iter(fake_s3.parts.values()))) > 1


def table_upload_data(rows: int) -> bytes:
    """Fixed-width rows that divide the read size, so no row is split between two reads"""
    lines = ["id,name"] + [f"{i:07d},{'x' * 7}" for i in range(rows)]
    return "".join(line.ljust(15, "x") + "\n" for line in lines).encode()


def test_table_upload_resends_a_failed_part():
    fake_s3 = FakeS3(fail_attempts=(2, 3))
    store = make_store(fake_s3, upload_size=10 * 1024, upload_limit_in_mb=10)
    uploader = S3TableUploader(result_store=store)
    uploader.chunk_size = 4096

    asyncio.run(uploader.upload_file(file=FakeUploadFile(table_upload_data(rows=4000))))

    rows = read_rows(fake_s3.objects[store.get_file_name(uuid=uploader.upload_uuid)])
    assert [int(row[0]) for row in rows[1:]] == list(range(4000))


def test_table_upload_after_a_query_on_the_same_store(engine):
    fake_s3 = FakeS3()
    store = make_store(fake_s3, upload_size=10 * 1024, upload_limit_in_mb=10)
    run_query(store, engine, limit=5000)
    uploader = S3TableUploader(result_store=store)
    uploader.chunk_size = 4096

    asyncio.run(uploader.upload_file(file=FakeUploadFile(table_upload_data(rows=4000))))

    rows = read_rows(fake_s3.objects[store.get_file_name(uuid=uploader.upload_uuid)])
    assert [int(row[0]) for row in rows[1:]] == list(range(4000))


def test_table_upload_over_the_limit_is_aborted():
    fake_s3 = FakeS3()
    store = make_store(fake_s3, upload_size=10 * 1024, upload_limit_in_mb=10)
    uploader = S3TableUploader(result_store=store)
    uploader.chunk_size = 4096
    uploader.upload_limit_in_mb = 0.02  # About 20 KB
    data = "".join(f"{i:07d},xxxxxx\n" for i in range(4000)).encode()  # 60 KB

    with pytest.raises(errors.UploadFileTooLarge, match="0.02 MB"):
        asyncio.run(uploader.upload_file(file=FakeUploadFile(data)))

    assert len(fake_s3.aborted) == 1
    assert fake_s3.objects == {}


def test_default_limits():
    assert S3ResultStore.upload_limit_in_mb == 10
    assert S3TableUploader.upload_limit_in_mb == 100
