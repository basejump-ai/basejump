"""S3ResultManager downloads and deletes result files through an aiobotocore S3 client.

These tests need no database, Redis or network: the aiobotocore session is replaced by an in-memory fake. Run them
with --noconftest.
"""

import pytest

from basejump.core.database.result import manager
from basejump.core.models import errors
from basejump.core.models import schemas as sch

BUCKET = "test-bucket"
KEY = "clients/1/results/result.csv"
RESULT_PATH = f"s3://{BUCKET}/{KEY}"


class FakeBody:
    def __init__(self, data: bytes):
        self.data = data
        self.chunk_sizes: list[int] = []
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        self.closed = True

    async def iter_chunks(self, chunk_size: int):
        self.chunk_sizes.append(chunk_size)
        for start in range(0, len(self.data), chunk_size):
            yield self.data[start : start + chunk_size]


class FakeS3Client:
    def __init__(self, objects: dict[tuple[str, str], bytes]):
        self.objects = objects
        self.calls: list[str] = []
        self.bodies: list[FakeBody] = []

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass

    async def head_object(self, Bucket, Key):
        self.calls.append("head_object")
        return {"ContentLength": len(self.objects[(Bucket, Key)])}

    async def get_object(self, Bucket, Key):
        self.calls.append("get_object")
        body = FakeBody(self.objects[(Bucket, Key)])
        self.bodies.append(body)
        return {"Body": body}

    async def delete_object(self, Bucket, Key):
        self.calls.append("delete_object")
        del self.objects[(Bucket, Key)]
        return {"ResponseMetadata": {"HTTPStatusCode": 204}}


class FakeSession:
    def __init__(self, client: FakeS3Client):
        self.client = client
        self.create_client_calls: list[tuple[tuple, dict]] = []

    def create_client(self, *args, **kwargs):
        self.create_client_calls.append((args, kwargs))
        return self.client


@pytest.fixture
def csv_bytes() -> bytes:
    rows = "".join(f"{i},name-{i}\n" for i in range(5000))
    return ("id,name\n" + rows).encode()


@pytest.fixture
def fake_session(monkeypatch, csv_bytes) -> FakeSession:
    session = FakeSession(FakeS3Client({(BUCKET, KEY): csv_bytes}))
    monkeypatch.setattr(manager, "get_session", lambda: session)
    return session


def make_manager(access_key=None, secret_access_key=None) -> manager.S3ResultManager:
    config = sch.AWSS3Config(
        prefix="clients/1",
        bucket_name=BUCKET,
        region="eu-west-1",
        access_key=access_key,
        secret_access_key=secret_access_key,
    )
    return manager.S3ResultManager(result_file_path=RESULT_PATH, aws_s3_config=config)


async def test_aget_result_downloads_the_whole_file_in_chunks(fake_session, monkeypatch):
    monkeypatch.setattr(manager, "STREAM_CHUNK_SIZE", 1000)  # smaller than the file, so several chunks
    df = await make_manager().aget_result()
    assert list(df.columns) == ["id", "name"]
    assert len(df) == 5000
    assert df.iloc[-1].to_dict() == {"id": 4999, "name": "name-4999"}
    assert fake_session.client.calls == ["head_object", "get_object"]
    body = fake_session.client.bodies[0]
    assert body.chunk_sizes == [1000]
    assert body.closed


async def test_aget_result_uses_the_default_credential_chain_without_keys(fake_session):
    await make_manager().aget_result()
    args, kwargs = fake_session.create_client_calls[0]
    assert args == ("s3",)
    assert kwargs == {"aws_access_key_id": None, "aws_secret_access_key": None, "region_name": "eu-west-1"}


async def test_aget_result_refuses_a_file_over_the_limit_before_downloading(fake_session, csv_bytes):
    fake_session.client.objects[(BUCKET, KEY)] = csv_bytes * 20  # about 1.5 MB
    with pytest.raises(errors.FileSizeError):
        await make_manager().aget_result(max_file_size=1)
    assert fake_session.client.calls == ["head_object"]


async def test_adelete_result_deletes_the_object_with_the_storage_connection_settings(fake_session):
    response = await make_manager(access_key="conn-access-key", secret_access_key="conn-secret-key").adelete_result()
    assert response == {"ResponseMetadata": {"HTTPStatusCode": 204}}
    assert (BUCKET, KEY) not in fake_session.client.objects
    args, kwargs = fake_session.create_client_calls[0]
    assert args == ("s3",)
    assert kwargs == {
        "aws_access_key_id": "conn-access-key",
        "aws_secret_access_key": "conn-secret-key",
        "region_name": "eu-west-1",
    }
