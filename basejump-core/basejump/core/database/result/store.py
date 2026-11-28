"""Result storage for query results."""

import copy
import csv
import io
import os
import pathlib
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from typing import Iterator, Optional
from uuid import UUID

import boto3
import sqlalchemy as sa
from botocore.exceptions import ClientError
from llama_index.core.callbacks import CallbackManager

from basejump.core.common.config.logconfig import set_logging
from basejump.core.database.result import manager
from basejump.core.database.result import utils as result_utils
from basejump.core.models import constants, errors
from basejump.core.models import schemas as sch
from basejump.core.models.ai import formats as fmt
from basejump.core.models.ai import formatter

logger = set_logging(handler_option="stream", name=__name__)

PREVIEW_SUFFIX = "_preview"


class ResultStore(ABC):
    def __init__(
        self,
        client_id: int,
        n_rows=5,
    ):
        self.top_n_rows: int = n_rows
        self.ai_query_result_view: list = []
        self.saved_preview = False
        self.counter = 0
        self.chunk_counter = 0
        self.total_row_counter = 0
        self.client_id = client_id
        self.aborted_upload = False
        self.metric_value: Optional[str] = None
        self.metric_value_formatted: Optional[str] = None

    @abstractmethod
    def get_file_name(self, uuid: UUID) -> str:
        return self.add_file_extension(file_name=str(uuid))

    @abstractmethod
    def get_file_path(self, file_name: str) -> str:
        pass

    @abstractmethod
    def get_preview_file_name(self, uuid: UUID) -> str:
        file_name = self.get_file_name(uuid=uuid)
        split_file = file_name.split(".csv")
        file_name = split_file[0]
        return f"{file_name}{PREVIEW_SUFFIX}.csv"

    @abstractmethod
    def get_preview_file_path(self, preview_file_name: str) -> str:
        return self.get_file_path(file_name=preview_file_name)

    @abstractmethod
    def get_file_info(self, result_uuid: UUID) -> sch.ResultFileInfo:
        pass

    @abstractmethod
    def store(
        self,
        file_info: sch.ResultFileInfo,
        result: sa.engine.CursorResult,
        small_model_info: sch.ModelInfo,
        initial_prompt: str,
        sql_query: str,
        callback_manager: Optional[CallbackManager] = None,
    ):
        pass

    @abstractmethod
    def get_result_manager(self, result_file_path: str):
        pass

    @abstractmethod
    def save_preview(
        self,
        preview_file_name: str,
        buffer: io.BytesIO,
        text_wrapper: io.TextIOWrapper,
        preview_file_path: Optional[str] = None,
    ):
        pass

    @staticmethod
    def add_file_extension(file_name: str) -> str:
        """Adds the file extension to the file name"""
        file_name = f"{file_name}.csv"
        return file_name

    def reset(self):
        self.ai_query_result_view = []
        self.saved_preview = False
        self.counter = 0
        self.chunk_counter = 0
        self.total_row_counter = 0
        self.aborted_upload = False
        self.metric_value = None
        self.metric_value_formatted = None

    def create_file_info(self, file_name: str, file_path: str, result_uuid: UUID) -> sch.ResultFileInfo:
        preview_file_name = self.get_preview_file_name(uuid=result_uuid)
        preview_file_path = self.get_preview_file_path(preview_file_name=preview_file_name)
        return sch.ResultFileInfo(
            file_name=file_name,
            file_path=file_path,
            preview_file_name=preview_file_name,
            preview_file_path=preview_file_path,
            result_uuid=result_uuid,
        )

    def create_query_result(
        self, sql_query: str, file_info: sch.ResultFileInfo, columns: sa.engine.result.RMKeyView
    ) -> sch.QueryResult:
        preview_row_ct = (
            result_utils.RESULT_PREVIEW_CT if self.counter > result_utils.RESULT_PREVIEW_CT else self.counter
        )
        num_rows = self.total_row_counter
        num_cols = len(columns)
        logger.debug(f"File has {num_rows} rows and {num_cols} columns.")
        result_type = result_utils.get_result_type(num_rows=num_rows, num_cols=num_cols)
        logger.info("Here is the result file path: %s", file_info.file_path)
        logger.info("Here is the result preview file path: %s", file_info.preview_file_path)
        return sch.QueryResult(
            result_uuid=file_info.result_uuid,
            preview_row_ct=preview_row_ct,
            query_result=self.ai_query_result_view[: constants.AI_RESULT_PREVIEW_CT],  # Adding as extra safeguard
            ai_preview_row_ct=constants.AI_RESULT_PREVIEW_CT,
            num_rows=num_rows,
            num_cols=len(columns),
            result_file_path=file_info.file_path,
            preview_file_path=file_info.preview_file_path,
            result_type=result_type,
            sql_query=sql_query,
            metric_value=self.metric_value,
            metric_value_formatted=self.metric_value_formatted,
            aborted_upload=self.aborted_upload,
        )

    def get_metric_value(
        self,
        small_model_info: sch.ModelInfo,
        initial_prompt: str,
        sql_query: str,
        buffer: io.BytesIO,
        callback_manager: Optional[CallbackManager] = None,
    ):
        # Get the metric values
        # TODO: Possibly stop saving metrics in S3 since we're saving them in ResultHistory now
        # Doing this does cause issues elsewhere in the code though, so needs to be done carefully
        metric_value_binary = buffer.getvalue()
        self.metric_value = str(metric_value_binary.decode().replace("\n", " ").replace("\r", "").strip())
        prompt = f"""\
Update the following metric value to be formatted based on the context. \
You are given the original user prompt, the SQL query to answer the prompt, \
and the metric value. A few examples to help explain:
- If dealing with currency, add the correct currency symbol. An example is formatting a \
metric value of 4000 to $4,000 (assume US currency if speaking English).
- Adding commas for values over 1,000.
- Adding a unit of measurement if appropriate. For example, if the metric is describing \
the number of bricks and the value was 100, then 100 would be reformatted to 100 bricks instead.
Prompt: {initial_prompt}\n
SQL Query: {sql_query}\n
Metric Value: {self.metric_value}\n
"""
        format_json_response = formatter.JSONResponseFormatter(
            small_model_info=small_model_info,
            response=prompt,
            pydantic_format=fmt.FormattedMetric,
            callback_manager=callback_manager,
        )
        extract = format_json_response.format_sync()
        self.metric_value = str(extract.metric_value)
        self.metric_value_formatted = extract.metric_value_formatted

    def clean_row(self, row):
        return [str(cell).replace("\n", "\\n").replace("\r", "") for cell in row]

    def discard(self, query_result: sch.QueryResult) -> None:
        """Delete the files of a stored result that nobody will use, such as one whose query was stopped while
        it finished storing. Errors are logged, not raised. Stores that do not override this keep the files."""
        logger.debug("This result store does not delete discarded results: %s", query_result.result_file_path)


class LocalResultStore(ResultStore):
    def __init__(
        self,
        client_id: int,
        n_rows=5,
    ):
        super().__init__(
            client_id=client_id,
            n_rows=n_rows,
        )

    def get_file_name(self, uuid: UUID) -> str:
        return super().get_file_name(uuid=uuid)

    def get_file_path(self, file_name: str) -> str:
        # Get the output directory
        output_dir = pathlib.Path("./data/sql_results")
        output_dir.mkdir(parents=True, exist_ok=True)
        file_path = output_dir / file_name
        return file_path.as_posix()

    def get_preview_file_name(self, uuid: UUID) -> str:
        return super().get_preview_file_name(uuid=uuid)

    def get_preview_file_path(self, preview_file_name: str) -> str:
        return self.get_file_path(file_name=preview_file_name)

    def get_file_info(self, result_uuid: UUID) -> sch.ResultFileInfo:
        file_name = self.get_file_name(uuid=result_uuid)
        file_path = self.get_file_path(file_name=file_name)
        return super().create_file_info(file_name=file_name, file_path=file_path, result_uuid=result_uuid)

    def store(
        self,
        file_info: sch.ResultFileInfo,
        result: sa.engine.CursorResult,
        small_model_info: sch.ModelInfo,
        initial_prompt: str,
        sql_query: str,
        callback_manager: Optional[CallbackManager] = None,
    ) -> sch.QueryResult:
        # HACK: Really just need a new result store per query instead
        super().reset()
        logger.info("Saving result_uuid to local storage: %s", str(file_info.result_uuid))

        buffer = io.BytesIO()
        text_wrapper = io.TextIOWrapper(buffer, newline="", encoding="utf-8")
        # Open local CSV file
        # Create a CSV writer that writes into the buffer
        csv_writer = csv.writer(text_wrapper)

        # Write the header
        columns = result.keys()
        csv_writer.writerow(columns)

        # Reset counters for local write
        self.counter = 0
        self.total_row_counter = 0
        self.ai_query_result_view = []
        # Process rows and write directly to file
        for row in result:
            if self.counter <= constants.AI_RESULT_PREVIEW_CT:
                self.ai_query_result_view.append(row)
            self.counter += 1
            self.total_row_counter += 1

            cleaned_row = self.clean_row(row)
            csv_writer.writerow(cleaned_row)

            # Save the preview if it hasn't been saved
            if self.counter == 100 and not self.saved_preview:
                self.save_preview(
                    preview_file_name=file_info.preview_file_name, buffer=buffer, text_wrapper=text_wrapper
                )

        # If exactly one row, compute metric as before
        if self.counter == 1:
            self.get_metric_value(
                small_model_info=small_model_info,
                initial_prompt=initial_prompt,
                sql_query=sql_query,
                buffer=buffer,
                callback_manager=callback_manager,
            )

        # Save the preview
        if not self.saved_preview:
            self.save_preview(preview_file_name=file_info.preview_file_name, buffer=buffer, text_wrapper=text_wrapper)

        # Save the result
        text_wrapper.flush()
        buffer.seek(0)
        data = buffer.getvalue()
        with open(file_info.file_path, "wb") as f:
            f.write(data)

        # Get the query result
        return self.create_query_result(
            sql_query=sql_query,
            file_info=file_info,
            columns=columns,
        )

    def get_result_manager(self, result_file_path: str):
        return manager.LocalResultManager(result_file_path=result_file_path)

    def discard(self, query_result: sch.QueryResult) -> None:
        for file_path in (query_result.result_file_path, query_result.preview_file_path):
            try:
                pathlib.Path(file_path).unlink(missing_ok=True)
            except OSError as e:
                logger.warning(f"Error deleting the discarded result file {file_path}: {str(e)}")

    def save_preview(
        self,
        preview_file_name: str,
        buffer: io.BytesIO,
        text_wrapper: io.TextIOWrapper,
        preview_file_path: Optional[str] = None,
    ):
        if not preview_file_path:
            preview_file_path = self.get_preview_file_path(preview_file_name=preview_file_name)
        text_wrapper.flush()
        buffer_to_upload = copy.deepcopy(buffer)
        buffer_to_upload.seek(0)
        data = buffer_to_upload.getvalue()
        with open(preview_file_path, "wb") as f:
            f.write(data)
        self.saved_preview = True


# TODO: Stream uploads for databases that allow streaming (Redshift does not allow streaming)
class S3ResultStore(ResultStore):
    bytes_in_a_mb = 1024 * 1024
    upload_size = 5 * bytes_in_a_mb  # S3 requires a minimum of a 5MB upload size per part
    # Results whose CSV is larger than this are aborted and the AI is asked to filter the query
    upload_limit_in_mb = 10

    def __init__(
        self,
        client_id: int,
        aws_s3_config: sch.AWSS3Config,
        n_rows=5,
    ):
        super().__init__(
            client_id=client_id,
            n_rows=n_rows,
        )
        self.multipart = False
        self.parts: list[dict] = []
        self.upload_id: Optional[str] = None
        self.multipart_upload = False
        self.etags: list = []
        self.uploaded_bytes = 0
        self.upload_seconds = 0.0
        self.upload_calls = 0
        self.metric_seconds = 0.0
        self.failed_part_uploads = 0
        self.aws_s3_config = aws_s3_config
        self.prefix = self.aws_s3_config.prefix
        self.bucket_name = self.aws_s3_config.bucket_name
        self.region = self.aws_s3_config.region
        # Empty or missing keys fall back to the default boto3 credential chain (e.g. an ECS task role)
        self.access_key_id = self.aws_s3_config.access_key or None
        self.secret_access_key = self.aws_s3_config.secret_access_key or None
        self.s3_client = boto3.client(
            "s3",
            region_name=self.region,
            aws_access_key_id=self.access_key_id,
            aws_secret_access_key=self.secret_access_key,
        )
        self.athena_client = boto3.client(
            "athena",
            region_name=self.region,
            aws_access_key_id=self.access_key_id,
            aws_secret_access_key=self.secret_access_key,
        )
        self.reset_upload_state()

    @property
    def upload_limit_bytes(self) -> int:
        return int(self.upload_limit_in_mb * self.bytes_in_a_mb)

    def reset_upload_state(self) -> None:
        """Clear the per-query upload state, since a store can be reused for more than one query."""
        self.upload_id = None
        self.multipart_upload = False
        self.etags = []
        self.uploaded_bytes = 0
        self.upload_seconds = 0.0
        self.upload_calls = 0
        self.metric_seconds = 0.0
        self.failed_part_uploads = 0

    @property
    def next_part_size(self) -> int:
        """Buffer size that triggers the next part; after a failed part, wait for another full part before retrying."""
        return self.upload_size * (self.failed_part_uploads + 1)

    @contextmanager
    def _timed_upload(self) -> Iterator[None]:
        """Add the time spent in an S3 call to this query's upload total."""
        start = time.perf_counter()
        try:
            yield
        finally:
            self.upload_seconds += time.perf_counter() - start
            self.upload_calls += 1

    @staticmethod
    def get_default_prefix(client_uuid: UUID) -> str:
        default_prefix = os.getenv("AWS_DEFAULT_PREFIX") or ""
        return default_prefix + str(client_uuid) + "/"

    @classmethod
    def get_folder_path(cls, bucket_name: str, prefix: str):
        if prefix:
            # NOTE: Prefixes end with a slash
            return f"{result_utils.S3_PREFIX}{bucket_name}/{prefix}"
        return f"{result_utils.S3_PREFIX}{bucket_name}/"

    def get_file_path(self, file_name: str) -> str:
        return result_utils.get_s3_file_path(s3_file_key=file_name, bucket_name=self.bucket_name)

    def get_file_name(self, uuid: UUID) -> str:
        file_name = super().get_file_name(uuid=uuid)
        if self.prefix:
            # NOTE: Prefixes end with a slash
            return f"{self.prefix}{file_name}"
        return file_name

    def get_preview_file_name(self, uuid: UUID) -> str:
        return super().get_preview_file_name(uuid=uuid)

    def get_preview_file_path(self, preview_file_name: str) -> str:
        return self.get_file_path(file_name=preview_file_name)

    def get_file_info(self, result_uuid: UUID) -> sch.ResultFileInfo:
        file_name = self.get_file_name(uuid=result_uuid)
        file_path = self.get_file_path(file_name=file_name)
        return super().create_file_info(file_name=file_name, file_path=file_path, result_uuid=result_uuid)

    def store(
        self,
        file_info: sch.ResultFileInfo,
        result: sa.engine.CursorResult,
        small_model_info: sch.ModelInfo,
        initial_prompt: str,
        sql_query: str,
        callback_manager: Optional[CallbackManager] = None,
    ) -> sch.QueryResult:
        super().reset()
        self.reset_upload_state()
        logger.info("Uploading result_uuid to S3: %s", str(file_info.result_uuid))
        start = time.perf_counter()

        buffer = io.BytesIO()
        text_wrapper = io.TextIOWrapper(buffer, newline="", encoding="utf-8")
        # Create a CSV writer that writes into the buffer
        csv_writer = csv.writer(text_wrapper)

        # Write the header
        columns = result.keys()
        csv_writer.writerow(columns)  # Write column names as header

        # An error part way, such as the query being cancelled, deletes the parts and the preview uploaded so far
        with self._cancel_upload_on_error(
            s3_file_key=file_info.file_name, preview_file_name=file_info.preview_file_name
        ):
            # Process rows one by one and upload in chunks
            # HACK: Use pagination since server-side cursors aren't available for redshift
            for row in result:
                if self.counter <= constants.AI_RESULT_PREVIEW_CT:
                    self.ai_query_result_view.append(row)
                self.counter += 1
                self.total_row_counter += 1
                cleaned_row = self.clean_row(row)  # Clean the row to handle newlines
                csv_writer.writerow(cleaned_row)

                # Save the preview if it hasn't been saved
                if self.counter == 100 and not self.saved_preview:
                    self.save_preview(
                        preview_file_name=file_info.preview_file_name,
                        preview_file_path=file_info.preview_file_path,
                        buffer=buffer,
                        text_wrapper=text_wrapper,
                    )

                # buffer.tell() trails the text wrapper by at most its small internal buffer, so this check is cheap
                if self.uploaded_bytes + buffer.tell() > self.upload_limit_bytes:
                    self.abort_upload(s3_file_key=file_info.file_name)
                # Parts wait for the preview, which is cut from the buffer at row 100 and needs the header and every
                # row so far. A result that ends before then goes up as a single upload, which saves the preview.
                if self.saved_preview and buffer.tell() >= self.next_part_size:
                    self.upload_chunk(s3_file_key=file_info.file_name, buffer=buffer, text_wrapper=text_wrapper)

            text_wrapper.flush()
            # Measured before the final upload, which rewinds the buffer
            file_size_bytes = self.uploaded_bytes + buffer.tell()
            if file_size_bytes > self.upload_limit_bytes:
                self.abort_upload(s3_file_key=file_info.file_name)

            # Complete the multipart upload
            if self.multipart_upload:
                self.complete_multipart_upload(
                    s3_file_key=file_info.file_name, buffer=buffer, text_wrapper=text_wrapper
                )
            else:
                # Otherwise use a single upload
                self.single_upload(
                    s3_file_key=file_info.file_name,
                    buffer=buffer,
                    text_wrapper=text_wrapper,
                    preview_file_name=file_info.preview_file_name,
                )
        if self.counter == 1:
            metric_start = time.perf_counter()
            try:
                self.get_metric_value(
                    small_model_info=small_model_info,
                    initial_prompt=initial_prompt,
                    sql_query=sql_query,
                    buffer=buffer,
                    callback_manager=callback_manager,
                )
            except BaseException:
                # Both files are in S3 by now and the caller gets no result that points at them
                logger.warning("Formatting the metric stopped with an error, deleting the stored result")
                self._delete_objects(s3_file_keys=[file_info.file_name, file_info.preview_file_name])
                raise
            self.metric_seconds = time.perf_counter() - metric_start
        total_seconds = time.perf_counter() - start
        logger.info(
            f"Stored result {file_info.result_uuid} in S3: {self.total_row_counter} rows, "
            f"{file_size_bytes / self.bytes_in_a_mb:.2f} MB, {total_seconds:.2f}s total "
            f"(reading and writing rows {total_seconds - self.upload_seconds - self.metric_seconds:.2f}s, "
            f"{self.upload_calls} S3 calls {self.upload_seconds:.2f}s, metric formatting {self.metric_seconds:.2f}s)"
        )
        return self.create_query_result(
            sql_query=sql_query,
            file_info=file_info,
            columns=columns,
        )

    @contextmanager
    def _cancel_upload_on_error(self, s3_file_key: str, preview_file_name: str) -> Iterator[None]:
        """Delete what was uploaded so far when storing stops with an error, so S3 is left with no incomplete
        upload and no preview of a result that was never stored. The original error is always the one raised."""
        try:
            yield
        except BaseException as e:
            # AbortMultipartUpload has already deleted its parts
            if self.multipart_upload and not isinstance(e, errors.AbortMultipartUpload):
                logger.warning("Storing the result stopped with an error, aborting the multipart upload")
                self.cancel_multipart_upload(s3_file_key=s3_file_key)
            if self.saved_preview:
                # The preview is its own object, written before the rest of the result
                self._delete_objects(s3_file_keys=[preview_file_name])
            raise

    def _delete_objects(self, s3_file_keys: list[str]) -> None:
        """Delete objects that no result points at. S3 errors are logged, not raised, so the caller can report
        its own."""
        for s3_file_key in s3_file_keys:
            try:
                self.s3_client.delete_object(Bucket=self.bucket_name, Key=s3_file_key)
            except Exception as e:
                logger.warning(f"Error deleting {s3_file_key} from S3: {str(e)}")

    def discard(self, query_result: sch.QueryResult) -> None:
        folder_path = self.get_file_path(file_name="")
        self._delete_objects(
            s3_file_keys=[
                file_path.removeprefix(folder_path)
                for file_path in (query_result.result_file_path, query_result.preview_file_path)
            ]
        )

    def get_result_manager(self, result_file_path: str):
        return manager.S3ResultManager(result_file_path=result_file_path, aws_s3_config=self.aws_s3_config)

    def _upload_chunk(self, s3_file_key: str, part_number, buffer: io.BytesIO):
        buffer.seek(0)
        with self._timed_upload():
            response = self.s3_client.upload_part(
                Bucket=self.bucket_name,
                Key=s3_file_key,
                PartNumber=part_number,
                UploadId=self.upload_id,
                Body=buffer.getvalue(),
            )
        return response["ETag"]

    def upload_chunk(self, s3_file_key: str, buffer: io.BytesIO, text_wrapper: io.TextIOWrapper):
        if text_wrapper:
            text_wrapper.flush()
        # Upload and reset the buffer
        if buffer.tell() >= self.upload_size:
            if not self.multipart_upload:
                self.create_multipart_upload(s3_file_key=s3_file_key)
            part_size = buffer.tell()
            try:
                etag = self._upload_chunk(s3_file_key=s3_file_key, part_number=len(self.etags) + 1, buffer=buffer)
                self.etags.append(etag)
                self.uploaded_bytes += part_size
                self.chunk_counter += 1
                self.failed_part_uploads = 0
                buffer.truncate(0)  # Reset the buffer for the next chunk
            except Exception as e:
                logger.error("Error in upload to s3 in chunks %s", str(e))
                # Not raising: the data stays in the buffer and goes up with the next part. The upload rewound
                # the buffer, so move back to the end or the next rows would overwrite the data not yet sent.
                buffer.seek(0, io.SEEK_END)
                self.failed_part_uploads += 1
                return
            logger.debug(
                f"Uploaded part {self.chunk_counter}, "
                f"{self.uploaded_bytes / self.bytes_in_a_mb:.2f} MB uploaded so far"
            )

    def create_multipart_upload(self, s3_file_key: str):
        try:
            with self._timed_upload():
                multipart_upload = self.s3_client.create_multipart_upload(
                    Bucket=self.bucket_name, Key=s3_file_key, ContentType="text/csv"
                )
        except Exception as e:
            logger.error("Error in stream query results %s", str(e))
            raise
        self.upload_id = multipart_upload["UploadId"]
        self.multipart_upload = True

    def complete_multipart_upload(self, s3_file_key: str, buffer: io.BytesIO, text_wrapper: io.TextIOWrapper):
        text_wrapper.flush()
        # Upload the last part if there is any data remaining
        if buffer.tell() > 0:
            etag = self._upload_chunk(s3_file_key=s3_file_key, part_number=len(self.etags) + 1, buffer=buffer)
            self.etags.append(etag)
        # Complete the multipart upload
        with self._timed_upload():
            self.s3_client.complete_multipart_upload(
                Bucket=self.bucket_name,
                Key=s3_file_key,
                UploadId=self.upload_id,
                MultipartUpload={
                    "Parts": [{"PartNumber": idx + 1, "ETag": etag} for idx, etag in enumerate(self.etags)]
                },
            )

    def abort_upload(self, s3_file_key: str) -> None:
        """Stop a result that is over the size limit; always raises AbortMultipartUpload."""
        logger.warning(
            f"Result is over the {self.upload_limit_in_mb} MB limit after {self.counter} rows, aborting the upload"
        )
        self.aborted_upload = True
        if self.multipart_upload:
            self.abort_multipart_upload(s3_file_key=s3_file_key)
        raise errors.AbortMultipartUpload(max_file_size=f"{self.upload_limit_in_mb} MB")

    def abort_multipart_upload(self, s3_file_key: str) -> None:
        self.aborted_upload = True
        try:
            self.cancel_multipart_upload(s3_file_key=s3_file_key)
        finally:
            raise errors.AbortMultipartUpload(max_file_size=f"{self.upload_limit_in_mb} MB")

    def cancel_multipart_upload(self, s3_file_key: str) -> None:
        """Delete the parts uploaded so far. S3 errors are logged, not raised, so the caller can report its own."""
        try:
            self.s3_client.abort_multipart_upload(Bucket=self.bucket_name, Key=s3_file_key, UploadId=self.upload_id)
            # Confirm all parts are deleted
            try:
                parts = self.s3_client.list_parts(Bucket=self.bucket_name, Key=s3_file_key, UploadId=self.upload_id)
            except ClientError as e:
                logger.warning("Error when listing parts %s", str(e))
                raise e
            # If parts still exist, then try to abort again
            if len(parts["Parts"]) > 0:
                try:
                    self.s3_client.abort_multipart_upload(
                        Bucket=self.bucket_name, Key=s3_file_key, UploadId=self.upload_id
                    )
                except Exception as e:
                    logger.warning("Error when in multipart upload %s", str(e))
                    raise
        except Exception as e:
            logger.warning(f"Error when aborting multipart upload: {str(e)}")

    def _save_preview(self, buffer, s3_client, s3_bucket_name, file_name):
        buffer.seek(0)
        logger.info(f"Saving file preview, bucket: {s3_bucket_name}, file_name: {file_name}")
        try:
            with self._timed_upload():
                s3_client.upload_fileobj(buffer, s3_bucket_name, file_name)
        except ClientError as e:
            logger.error("Error in save_preview %s", str(e))
            raise errors.InvalidClientCredentials

    def single_upload(
        self, s3_file_key: str, preview_file_name: str, buffer: io.BytesIO, text_wrapper: io.TextIOWrapper
    ):
        text_wrapper.flush()
        if not self.saved_preview:
            preview_buffer_to_upload = copy.deepcopy(buffer)
            self._save_preview(
                buffer=preview_buffer_to_upload,
                s3_client=self.s3_client,
                s3_bucket_name=self.bucket_name,
                file_name=preview_file_name,
            )
            self.saved_preview = True
        buffer.seek(0)
        buffer_to_upload = copy.deepcopy(buffer)
        try:
            with self._timed_upload():
                self.s3_client.upload_fileobj(buffer_to_upload, self.bucket_name, s3_file_key)
        except ClientError as e:
            logger.error("Invalid client creds: %s", str(e))
            raise errors.InvalidClientCredentials
        if not self.saved_preview:
            raise errors.InvariantViolation("The result preview should have been saved before the final upload")

    def save_preview(
        self,
        preview_file_name: str,
        buffer: io.BytesIO,
        text_wrapper: io.TextIOWrapper,
        preview_file_path: Optional[str] = None,
    ):
        text_wrapper.flush()
        buffer_to_upload = copy.deepcopy(buffer)
        self._save_preview(
            buffer=buffer_to_upload,
            s3_client=self.s3_client,
            s3_bucket_name=self.bucket_name,
            file_name=preview_file_name,
        )
        self.saved_preview = True
