# mypy: disable-error-code="arg-type,attr-defined"
# (the tests pass simple stand-ins for results, sessions and S3 clients)
"""The preview of a refreshed result that is shown to the LLM has the header and the first data rows.

These tests need no database, Redis, LLM or AWS. Run them with --noconftest.
"""

import asyncio
import csv
import io
import uuid
from unittest import mock

import pytest

from basejump.core.database.result import manager
from basejump.core.models import constants, enums
from basejump.core.models import schemas as sch
from basejump.core.service.agents.types import utils as agent_utils

HEADER = ("id", "name")


def csv_bytes(rows: list[tuple]) -> bytes:
    """Write rows the way the result stores do."""
    buffer = io.StringIO(newline="")
    csv.writer(buffer).writerows(rows)
    return buffer.getvalue().encode("utf-8")


def data_rows(count: int) -> list[tuple]:
    return [(str(i), f"name {i}") for i in range(count)]


def split_bytes(data: bytes, size: int) -> list[bytes]:
    return [data[i : i + size] for i in range(0, len(data), size)]


class FakeResultManager:
    def __init__(self, chunks):
        self.chunks = chunks
        self.chunks_read = 0
        self.closed = False

    def get_stream_result_generator(self):
        return self.stream_result

    def stream_result(self):
        try:
            for chunk in self.chunks:
                self.chunks_read += 1
                yield chunk
        finally:
            self.closed = True


def run_refresh_results(result_manager) -> sch.QueryResult:
    result = mock.Mock(
        result_file_path="result.csv",
        preview_file_path="preview.csv",
        row_num_total=500,
        result_type=enums.ResultType.DATASET.value,
        sql_query="SELECT id, name FROM customers",
        result_uuid=uuid.uuid4(),
    )
    result_store = mock.Mock()
    result_store.get_result_manager.return_value = result_manager
    with (
        mock.patch.object(agent_utils, "refresh_result", mock.AsyncMock()),
        mock.patch.object(agent_utils.sch.MessageQueryResult, "from_orm", return_value=None),
    ):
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


def preview(result_manager) -> list[tuple]:
    return [tuple(row) for row in run_refresh_results(result_manager).query_result]


def expected_preview(rows: list[tuple]) -> list[tuple]:
    return [HEADER] + rows[: constants.AI_RESULT_PREVIEW_CT]


def test_local_result_preview_has_data_rows(tmp_path):
    rows = data_rows(500)
    file_path = tmp_path / "result.csv"
    file_path.write_bytes(csv_bytes([HEADER] + rows))
    result_manager = manager.LocalResultManager(result_file_path=str(file_path))
    assert preview(result_manager) == expected_preview(rows)


def test_s3_result_preview_has_data_rows():
    rows = data_rows(500)
    s3_client = mock.Mock()
    s3_client.get_object.return_value = {"Body": io.BytesIO(csv_bytes([HEADER] + rows))}
    result_manager = manager.S3ResultManager(
        result_file_path="s3://my-bucket/prefix/result.csv",
        aws_s3_config=sch.AWSS3Config(prefix="prefix", bucket_name="my-bucket", region="us-east-1"),
    )
    with mock.patch.object(manager.boto3, "client", return_value=s3_client):
        assert preview(result_manager) == expected_preview(rows)


@pytest.mark.parametrize("chunk_size", [1, 3, 7, 64, 1024 * 1024])
def test_preview_is_the_same_for_any_chunk_size(chunk_size):
    rows = [("1", "Zoë, Ångström & Søn"), ("2", "日本語 \U0001f600"), ("3", 'said "hi"'), ("4", "")] + data_rows(20)
    chunks = split_bytes(csv_bytes([HEADER] + rows), chunk_size)
    assert preview(FakeResultManager(chunks)) == expected_preview(rows)


def test_preview_keeps_quoted_commas_and_newlines_in_one_field():
    rows = [("1", "Smith, Alice"), ("2", "line one\nline two"), ("3", "line one\r\nline two")]
    chunks = split_bytes(csv_bytes([HEADER] + rows), 5)
    assert preview(FakeResultManager(chunks)) == [HEADER] + rows


def test_preview_is_capped_at_the_ai_preview_count():
    rows = data_rows(constants.AI_RESULT_PREVIEW_CT + 5)
    result_manager = FakeResultManager([csv_bytes([HEADER] + rows)])
    assert preview(result_manager) == [HEADER] + rows[: constants.AI_RESULT_PREVIEW_CT]


def test_preview_of_a_short_result_has_every_row():
    rows = data_rows(2)
    assert preview(FakeResultManager([csv_bytes([HEADER] + rows)])) == [HEADER] + rows


def test_preview_reads_last_row_without_a_trailing_newline():
    assert preview(FakeResultManager([b"id,name\r\n1,Alice"])) == [HEADER, ("1", "Alice")]


def test_preview_of_an_empty_file_has_no_rows():
    assert preview(FakeResultManager([])) == []


def test_preview_stops_reading_once_it_has_enough_rows_and_closes_the_stream():
    row_chunks = [csv_bytes([row]) for row in [HEADER] + data_rows(100)]
    result_manager = FakeResultManager(row_chunks)
    assert len(preview(result_manager)) == constants.AI_RESULT_PREVIEW_CT + 1
    # The header and the previewed rows, not the other 90
    assert result_manager.chunks_read == constants.AI_RESULT_PREVIEW_CT + 1
    assert result_manager.closed


def test_preview_closes_the_stream_when_the_file_is_read_to_the_end():
    result_manager = FakeResultManager([csv_bytes([HEADER] + data_rows(1))])
    preview(result_manager)
    assert result_manager.closed


def test_local_stream_yields_fixed_size_chunks(tmp_path):
    data = csv_bytes([HEADER] + data_rows(50))
    file_path = tmp_path / "result.csv"
    file_path.write_bytes(data)
    result_manager = manager.LocalResultManager(result_file_path=str(file_path))
    with mock.patch.object(manager, "STREAM_CHUNK_SIZE", 100):
        chunks = list(result_manager.stream_result())
    assert b"".join(chunks) == data
    assert [len(chunk) for chunk in chunks[:-1]] == [100] * (len(chunks) - 1)
    assert 0 < len(chunks[-1]) <= 100
