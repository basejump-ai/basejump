# mypy: disable-error-code="arg-type,attr-defined"
# (the tests pass simple stand-ins for query results, sessions and S3 clients)
"""Failures in result streaming, result deletion, reindexing and column value lookups reach the caller.

These tests need no database, Redis, LLM or AWS: S3 clients and database sessions are replaced with mocks. Run them
with --noconftest.
"""

import asyncio
import uuid
from types import SimpleNamespace
from unittest import mock

import pandas as pd
import pytest
from botocore.exceptions import ClientError, EndpointConnectionError

from basejump.core.database import utils as db_utils
from basejump.core.database.client import index
from basejump.core.database.result import manager
from basejump.core.models import errors
from basejump.core.models import schemas as sch
from basejump.core.service.agents.types import utils as agent_utils

S3_PATH = "s3://my-bucket/prefix/result.csv"


def client_error(code: str, operation: str = "GetObject") -> ClientError:
    return ClientError({"Error": {"Code": code, "Message": code}}, operation)


def s3_manager() -> manager.S3ResultManager:
    return manager.S3ResultManager(
        result_file_path=S3_PATH,
        aws_s3_config=sch.AWSS3Config(prefix="prefix", bucket_name="my-bucket", region="us-east-1"),
    )


def patch_boto3_client(s3_client):
    return mock.patch.object(manager.boto3, "client", return_value=s3_client)


def patch_aiobotocore_session(s3_client):
    session = mock.MagicMock()
    session.create_client.return_value.__aenter__.return_value = s3_client
    return mock.patch.object(manager, "get_session", return_value=session)


# Local streaming


def test_local_stream_yields_file(tmp_path):
    file_path = tmp_path / "result.csv"
    file_path.write_bytes(b"a,b\n1,2\n")
    result_manager = manager.LocalResultManager(result_file_path=str(file_path))
    assert b"".join(result_manager.get_stream_result_generator()()) == b"a,b\n1,2\n"


def test_local_stream_missing_file_raises_not_found(tmp_path):
    result_manager = manager.LocalResultManager(result_file_path=str(tmp_path / "missing.csv"))
    stream_gen = result_manager.stream_result()
    with pytest.raises(errors.ResultNotFoundError) as exc_info:
        next(stream_gen)
    assert isinstance(exc_info.value.__cause__, FileNotFoundError)


def test_local_stream_other_error_raises_stream_error(tmp_path):
    # Opening a directory as a file fails with an error other than FileNotFoundError
    result_manager = manager.LocalResultManager(result_file_path=str(tmp_path))
    with pytest.raises(errors.ResultStreamError) as exc_info:
        next(result_manager.stream_result())
    assert isinstance(exc_info.value.__cause__, OSError)
    assert not isinstance(exc_info.value, errors.ResultNotFoundError)


# S3 streaming


def test_s3_stream_yields_chunks():
    s3_client = mock.Mock()
    body = mock.Mock()
    body.read.side_effect = [b"a,b\n", b"1,2\n", b""]
    s3_client.get_object.return_value = {"Body": body}
    with patch_boto3_client(s3_client):
        assert list(s3_manager().stream_result()) == [b"a,b\n", b"1,2\n"]
    s3_client.get_object.assert_called_once_with(Bucket="my-bucket", Key="prefix/result.csv")


def test_s3_stream_missing_object_raises_not_found():
    s3_client = mock.Mock()
    error = client_error("NoSuchKey")
    s3_client.get_object.side_effect = error
    with patch_boto3_client(s3_client):
        with pytest.raises(errors.ResultNotFoundError) as exc_info:
            next(s3_manager().stream_result())
    assert exc_info.value.__cause__ is error


@pytest.mark.parametrize(
    "error",
    [client_error("AccessDenied"), client_error("InvalidAccessKeyId"), EndpointConnectionError(endpoint_url="x")],
)
def test_s3_stream_other_error_raises_stream_error(error):
    s3_client = mock.Mock()
    s3_client.get_object.side_effect = error
    with patch_boto3_client(s3_client):
        with pytest.raises(errors.ResultStreamError) as exc_info:
            next(s3_manager().stream_result())
    assert exc_info.value.__cause__ is error


def test_s3_stream_error_while_reading_raises_stream_error():
    s3_client = mock.Mock()
    body = mock.Mock()
    body.read.side_effect = [b"a,b\n", ConnectionResetError("reset")]
    s3_client.get_object.return_value = {"Body": body}
    with patch_boto3_client(s3_client):
        stream_gen = s3_manager().stream_result()
        assert next(stream_gen) == b"a,b\n"
        with pytest.raises(errors.ResultStreamError):
            next(stream_gen)


# Local delete


def test_local_delete_removes_file(tmp_path):
    file_path = tmp_path / "result.csv"
    file_path.write_bytes(b"a\n")
    manager.LocalResultManager(result_file_path=str(file_path)).delete_result()
    assert not file_path.exists()


def test_local_delete_missing_file_is_success(tmp_path):
    result_manager = manager.LocalResultManager(result_file_path=str(tmp_path / "missing.csv"))
    result_manager.delete_result()
    asyncio.run(result_manager.adelete_result())


def test_local_delete_other_error_raises_delete_error(tmp_path):
    result_manager = manager.LocalResultManager(result_file_path=str(tmp_path / "result.csv"))
    with mock.patch.object(manager.os, "remove", side_effect=PermissionError("denied")):
        with pytest.raises(errors.ResultDeleteError) as exc_info:
            result_manager.delete_result()
        assert isinstance(exc_info.value.__cause__, PermissionError)
        with pytest.raises(errors.ResultDeleteError):
            asyncio.run(result_manager.adelete_result())


# S3 delete


def test_s3_delete_success_returns_response():
    s3_client = mock.Mock()
    s3_client.delete_object.return_value = {"DeleteMarker": False}
    with patch_boto3_client(s3_client):
        assert s3_manager().delete_result() == {"DeleteMarker": False}
    s3_client.delete_object.assert_called_once_with(Bucket="my-bucket", Key="prefix/result.csv")


@pytest.mark.parametrize("code", ["NoSuchKey", "404", "NotFound"])
def test_s3_delete_missing_object_is_success(code):
    s3_client = mock.Mock()
    s3_client.delete_object.side_effect = client_error(code, operation="DeleteObject")
    with patch_boto3_client(s3_client):
        assert s3_manager().delete_result() is None


def test_s3_delete_other_error_raises_delete_error():
    s3_client = mock.Mock()
    error = client_error("AccessDenied", operation="DeleteObject")
    s3_client.delete_object.side_effect = error
    with patch_boto3_client(s3_client):
        with pytest.raises(errors.ResultDeleteError) as exc_info:
            s3_manager().delete_result()
    assert exc_info.value.__cause__ is error


def test_s3_delete_bad_path_raises_delete_error():
    result_manager = manager.S3ResultManager(
        result_file_path=None,
        aws_s3_config=sch.AWSS3Config(prefix="prefix", bucket_name="my-bucket", region="us-east-1"),
    )
    with pytest.raises(errors.ResultDeleteError):
        result_manager.delete_result()
    with pytest.raises(errors.ResultDeleteError):
        asyncio.run(result_manager.adelete_result())


def test_s3_adelete_success_returns_response():
    s3_client = mock.Mock()
    s3_client.delete_object = mock.AsyncMock(return_value={"DeleteMarker": False})
    with patch_aiobotocore_session(s3_client):
        assert asyncio.run(s3_manager().adelete_result()) == {"DeleteMarker": False}
    s3_client.delete_object.assert_awaited_once_with(Bucket="my-bucket", Key="prefix/result.csv")


def test_s3_adelete_missing_object_is_success():
    s3_client = mock.Mock()
    s3_client.delete_object = mock.AsyncMock(side_effect=client_error("NoSuchKey", operation="DeleteObject"))
    with patch_aiobotocore_session(s3_client):
        assert asyncio.run(s3_manager().adelete_result()) is None


def test_s3_adelete_other_error_raises_delete_error():
    s3_client = mock.Mock()
    error = client_error("AccessDenied", operation="DeleteObject")
    s3_client.delete_object = mock.AsyncMock(side_effect=error)
    with patch_aiobotocore_session(s3_client):
        with pytest.raises(errors.ResultDeleteError) as exc_info:
            asyncio.run(s3_manager().adelete_result())
    assert exc_info.value.__cause__ is error


# refresh_results reading the refreshed file


class FakeResultManager:
    def __init__(self, chunks=(), error=None):
        self.chunks = chunks
        self.error = error
        self.closed = False

    def get_stream_result_generator(self):
        return self.stream_result

    def stream_result(self):
        try:
            if self.error:
                raise self.error
            yield from self.chunks
        finally:
            self.closed = True


def run_refresh_results(result_manager: FakeResultManager):
    result = mock.Mock(result_file_path="result.csv")
    result_store = mock.Mock()
    result_store.get_result_manager.return_value = result_manager
    with mock.patch.object(agent_utils, "refresh_result", mock.AsyncMock()):
        return asyncio.run(
            agent_utils.refresh_results(
                db=mock.Mock(),
                llm=mock.Mock(),
                result=result,
                result_store=result_store,
                service_context=mock.Mock(),
                client_user=mock.Mock(),
            )
        )


@pytest.mark.parametrize("error", [errors.ResultNotFoundError("gone"), errors.ResultStreamError("bad credentials")])
def test_refresh_results_propagates_stream_errors(error):
    with mock.patch.object(agent_utils.sch.MessageQueryResult, "from_orm"):
        with pytest.raises(type(error)):
            run_refresh_results(FakeResultManager(error=error))


def test_refresh_results_reads_rows_across_chunks_and_closes_stream():
    result_manager = FakeResultManager(chunks=[b"a,b\n1,2\n", b"3,4\n"])
    with (
        mock.patch.object(agent_utils.sch.MessageQueryResult, "from_orm"),
        mock.patch.object(agent_utils.sch, "QueryResult") as query_result_cls,
    ):
        run_refresh_results(result_manager)
    assert query_result_cls.call_args.kwargs["query_result"] == [("a", "b"), ("1", "2"), ("3", "4")]
    assert result_manager.closed


def test_refresh_results_empty_file_gives_no_rows():
    with (
        mock.patch.object(agent_utils.sch.MessageQueryResult, "from_orm"),
        mock.patch.object(agent_utils.sch, "QueryResult") as query_result_cls,
    ):
        run_refresh_results(FakeResultManager(chunks=[]))
    assert query_result_cls.call_args.kwargs["query_result"] == []


# reindex_db


class FakeSession:
    def __init__(self, *args, **kwargs):
        self.closed = False

    async def open(self):
        return mock.AsyncMock()

    async def close(self):
        self.closed = True


def run_reindex_db():
    return asyncio.run(
        index.reindex_db(
            client_user=mock.Mock(client_id=1, client_uuid=uuid.uuid4()),
            conn_params=mock.Mock(),
            vector_uuid=uuid.uuid4(),
            db_id=1,
            db_uuid=uuid.uuid4(),
            conn_id=1,
            index_name="index",
            redis_client_async=mock.Mock(),
            small_model_info=mock.Mock(),
            embedding_model_info=mock.Mock(),
            sql_engine=mock.Mock(),
        )
    )


def test_reindex_db_raises_when_reading_tables_fails():
    sessions: list[FakeSession] = []

    def make_session(*args, **kwargs):
        sessions.append(FakeSession())
        return sessions[-1]

    error = RuntimeError("database unavailable")
    with (
        mock.patch.object(index, "LocalSession", side_effect=make_session),
        mock.patch.object(index.crud_table, "get_tables_using_db_id", mock.AsyncMock(side_effect=error)),
    ):
        with pytest.raises(RuntimeError) as exc_info:
            run_reindex_db()
    assert exc_info.value is error
    assert sessions[0].closed


def test_reindex_db_raises_when_indexing_fails():
    sessions: list[FakeSession] = []

    def make_session(*args, **kwargs):
        sessions.append(FakeSession())
        return sessions[-1]

    indexer = mock.Mock()
    indexer.create_index = mock.AsyncMock(side_effect=ConnectionError("redis unavailable"))
    with (
        mock.patch.object(index, "LocalSession", side_effect=make_session),
        mock.patch.object(index.crud_table, "get_tables_using_db_id", mock.AsyncMock(return_value=[mock.Mock()])),
        mock.patch.object(index.sch.GetSQLTable, "from_orm"),
        mock.patch.object(index.db_utils, "process_db_tables", mock.AsyncMock(return_value=[])),
        mock.patch.object(index, "DBTableIndexer", return_value=indexer),
    ):
        with pytest.raises(ConnectionError):
            run_reindex_db()
    assert sessions[0].closed


def test_reindex_db_raises_when_index_db_fails():
    error = errors.NoTablesFound("no tables")
    with (
        mock.patch.object(index, "LocalSession", FakeSession),
        mock.patch.object(index.crud_table, "get_tables_using_db_id", mock.AsyncMock(return_value=[])),
        mock.patch.object(index, "DBTableIndexer"),
        mock.patch.object(index, "index_db", mock.AsyncMock(side_effect=error)),
    ):
        with pytest.raises(errors.NoTablesFound):
            run_reindex_db()


# get_query_column_values


def query_result(output_df) -> SimpleNamespace:
    return SimpleNamespace(output_df=output_df)


def test_column_values_returns_first_column():
    df = pd.DataFrame({"a": ["x", "y"], "b": [1, 2]})
    assert db_utils.get_query_column_values(query_result=query_result(df)) == ["x", "y"]


def test_column_values_no_rows_is_empty():
    df = pd.DataFrame({"a": pd.Series([], dtype="object")})
    assert db_utils.get_query_column_values(query_result=query_result(df)) == []


def test_column_values_no_columns_is_empty():
    assert db_utils.get_query_column_values(query_result=query_result(pd.DataFrame())) == []


def test_column_values_real_error_propagates():
    with pytest.raises(AttributeError):
        db_utils.get_query_column_values(query_result=query_result(None))


# S3 clients use the storage config's identity and region

CONFIG_KEYS = {
    "aws_access_key_id": "config-key-id",
    "aws_secret_access_key": "config-secret",
    "region_name": "eu-west-2",
}


def s3_manager_with_keys(access_key="config-key-id", secret_access_key="config-secret") -> manager.S3ResultManager:
    return manager.S3ResultManager(
        result_file_path=S3_PATH,
        aws_s3_config=sch.AWSS3Config(
            prefix="prefix",
            bucket_name="my-bucket",
            region="eu-west-2",
            access_key=access_key,
            secret_access_key=secret_access_key,
        ),
    )


def test_s3_stream_uses_config_credentials():
    s3_client = mock.Mock()
    s3_client.get_object.return_value = {"Body": mock.Mock(**{"read.return_value": b""})}
    with patch_boto3_client(s3_client) as client_factory:
        list(s3_manager_with_keys().stream_result())
    client_factory.assert_called_once_with("s3", **CONFIG_KEYS)


def test_s3_delete_uses_config_credentials():
    with patch_boto3_client(mock.Mock()) as client_factory:
        s3_manager_with_keys().delete_result()
    client_factory.assert_called_once_with("s3", **CONFIG_KEYS)


def test_s3_adelete_uses_config_credentials():
    s3_client = mock.Mock()
    s3_client.delete_object = mock.AsyncMock(return_value={})
    with patch_aiobotocore_session(s3_client) as session_factory:
        asyncio.run(s3_manager_with_keys().adelete_result())
    session_factory.return_value.create_client.assert_called_once_with("s3", **CONFIG_KEYS)


def test_s3_aget_result_uses_config_credentials(monkeypatch):
    # Process-wide AWS settings must not take the place of the storage config
    monkeypatch.setenv("AWS_USER_ACCESS_KEY_ID", "env-key-id")
    monkeypatch.setenv("AWS_USER_SECRET_ACCESS_KEY", "env-secret")
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    s3_client = mock.Mock()
    s3_client.head_object = mock.AsyncMock(return_value={"ContentLength": 8})

    body = mock.MagicMock()
    body.__aenter__.return_value = body

    async def iter_chunks(chunk_size):
        yield b"a,b\n1,2\n"

    body.iter_chunks = iter_chunks
    s3_client.get_object = mock.AsyncMock(return_value={"Body": body})
    with patch_aiobotocore_session(s3_client) as session_factory:
        df = asyncio.run(s3_manager_with_keys().aget_result())
    session_factory.return_value.create_client.assert_called_once_with("s3", **CONFIG_KEYS)
    s3_client.head_object.assert_awaited_once_with(Bucket="my-bucket", Key="prefix/result.csv")
    assert df.to_dict("list") == {"a": [1], "b": [2]}


@pytest.mark.parametrize("access_key, secret_access_key", [(None, None), ("", "")])
def test_s3_clients_without_keys_use_default_credential_chain(access_key, secret_access_key):
    expected = {"aws_access_key_id": None, "aws_secret_access_key": None, "region_name": "eu-west-2"}
    result_manager = s3_manager_with_keys(access_key=access_key, secret_access_key=secret_access_key)
    with patch_boto3_client(mock.Mock()) as client_factory:
        result_manager.delete_result()
    client_factory.assert_called_once_with("s3", **expected)
    s3_client = mock.Mock()
    s3_client.delete_object = mock.AsyncMock(return_value={})
    with patch_aiobotocore_session(s3_client) as session_factory:
        asyncio.run(result_manager.adelete_result())
    session_factory.return_value.create_client.assert_called_once_with("s3", **expected)


def test_s3_stream_closes_body_when_consumer_stops_early():
    s3_client = mock.Mock()
    body = mock.Mock()
    body.read.side_effect = [b"a,b\n", b"1,2\n", b""]
    s3_client.get_object.return_value = {"Body": body}
    with patch_boto3_client(s3_client):
        stream_gen = s3_manager().stream_result()
        assert next(stream_gen) == b"a,b\n"
        stream_gen.close()
    body.close.assert_called_once_with()


def test_s3_stream_closes_body_when_read_fails():
    s3_client = mock.Mock()
    body = mock.Mock()
    body.read.side_effect = ConnectionResetError("reset")
    s3_client.get_object.return_value = {"Body": body}
    with patch_boto3_client(s3_client):
        with pytest.raises(errors.ResultStreamError):
            next(s3_manager().stream_result())
    body.close.assert_called_once_with()
