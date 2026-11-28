"""Manage query results files."""

import asyncio
import io
import os
from abc import ABC, abstractmethod
from collections.abc import Iterator
from typing import Optional, TypedDict

import boto3
import pandas as pd
from aiobotocore.session import get_session
from botocore.exceptions import ClientError

from basejump.core.common.config.logconfig import set_logging
from basejump.core.database.result import utils as result_utils
from basejump.core.models import constants, errors
from basejump.core.models import schemas as sch

logger = set_logging(handler_option="stream", name=__name__)

# Error codes S3 returns when the requested object (or, for HEAD requests, its key) does not exist
S3_MISSING_OBJECT_CODES = {"NoSuchKey", "404", "NotFound"}

# Size in bytes of the chunks a result file is streamed in
STREAM_CHUNK_SIZE = 1024 * 1024


def _is_s3_missing_object(error: ClientError) -> bool:
    return error.response.get("Error", {}).get("Code") in S3_MISSING_OBJECT_CODES


class S3ClientKwargs(TypedDict):
    region_name: str
    aws_access_key_id: Optional[str]
    aws_secret_access_key: Optional[str]


def get_s3_client_kwargs(aws_s3_config: sch.AWSS3Config) -> S3ClientKwargs:
    """Keyword arguments for a boto3 or aiobotocore S3 client that act with a storage config's identity.

    Empty or missing keys fall back to the default boto3 credential chain (e.g. an ECS task role).
    """
    return S3ClientKwargs(
        region_name=aws_s3_config.region,
        aws_access_key_id=aws_s3_config.access_key or None,
        aws_secret_access_key=aws_s3_config.secret_access_key or None,
    )


class ResultManager(ABC):
    def __init__(self, result_file_path: str):
        self.result_file_path = result_file_path

    @abstractmethod
    def get_result(self, max_file_size=constants.MAX_FILE_SIZE) -> pd.DataFrame:
        pass

    @abstractmethod
    async def aget_result(self, max_file_size=constants.MAX_FILE_SIZE) -> pd.DataFrame:
        pass

    @abstractmethod
    def delete_result(self) -> None:
        """Delete the result file. A file that does not exist counts as deleted.

        Raises
        ------
        errors.ResultDeleteError
            If the file exists or may exist and could not be deleted.
        """
        pass

    @abstractmethod
    async def adelete_result(self) -> None:
        """Async version of delete_result, with the same contract."""
        pass

    @abstractmethod
    def stream_result(self):
        """Generator that yields the result file in chunks.

        Being a generator, it raises only once it is iterated, not when it is called.

        Raises
        ------
        errors.ResultNotFoundError
            If the result file does not exist.
        errors.ResultStreamError
            If the result file could not be read for any other reason.
        """
        pass

    def get_stream_result_generator(self):
        return self.stream_result


class LocalResultManager(ResultManager):
    def __init__(self, result_file_path: str):
        super().__init__(result_file_path=result_file_path)

    def get_result(self, max_file_size: int = constants.MAX_FILE_SIZE) -> pd.DataFrame:
        if max_file_size != constants.MAX_FILE_SIZE:
            logger.warning("Max file size not implemented for LocalResultManager")
        return pd.read_csv(self.result_file_path)

    async def aget_result(self, max_file_size: int = constants.MAX_FILE_SIZE) -> pd.DataFrame:
        if max_file_size != constants.MAX_FILE_SIZE:
            logger.warning("Max file size not implemented for LocalResultManager")
        return pd.read_csv(self.result_file_path)

    def delete_result(self) -> None:
        """Delete the result file from local storage."""
        try:
            os.remove(self.result_file_path)
            logger.info(f"Deleted file: {self.result_file_path}")
        except FileNotFoundError:
            logger.warning(f"File to delete was already gone: {self.result_file_path}")
        except Exception as e:
            logger.error(f"Error deleting file {self.result_file_path}: {str(e)}")
            raise errors.ResultDeleteError(f"Could not delete result file {self.result_file_path}: {e}") from e

    async def adelete_result(self) -> None:
        """Async wrapper to delete the result file."""
        await asyncio.to_thread(self.delete_result)

    def stream_result(self) -> Iterator:
        try:
            with open(self.result_file_path, "rb") as file:
                while chunk := file.read(STREAM_CHUNK_SIZE):
                    yield chunk
        except FileNotFoundError as e:
            logger.warning(f"File not found: {self.result_file_path}")
            raise errors.ResultNotFoundError(f"Result file not found: {self.result_file_path}") from e
        except Exception as e:
            logger.error(f"Error reading file {self.result_file_path}: {str(e)}")
            raise errors.ResultStreamError(f"Could not read result file {self.result_file_path}: {e}") from e


class S3ResultManager(ResultManager):
    def __init__(self, result_file_path: str, aws_s3_config: sch.AWSS3Config):
        """Manage results from AWS S3.

        Parameters
        ----------
        result_file_path
            Path to the result file in S3.
        aws_s3_config
            AWS S3 configuration object containing connection details.
        max_file_size
            The maximum file size in MB before throwing an error when retrieving results.
        """
        super().__init__(result_file_path=result_file_path)
        self.aws_s3_config = aws_s3_config

    def _s3_client(self):
        return boto3.client("s3", **get_s3_client_kwargs(self.aws_s3_config))

    def _async_s3_client(self):
        return get_session().create_client("s3", **get_s3_client_kwargs(self.aws_s3_config))

    def get_result(self, max_file_size: int = constants.MAX_FILE_SIZE) -> pd.DataFrame:
        raise NotImplementedError("Synchronous get result not implemented for AWS S3.")

    async def aget_result(self, max_file_size: int = constants.MAX_FILE_SIZE) -> pd.DataFrame:
        """Retrieve the result from S3"""
        buffer = io.BytesIO()
        async with self._async_s3_client() as s3_client:
            key, bucket = self.get_s3_info_from_filepath()
            response = await s3_client.head_object(Bucket=bucket, Key=key)
            file_size = response["ContentLength"]
            if file_size > max_file_size * 1024 * 1024:
                raise errors.FileSizeError
            response = await s3_client.get_object(Bucket=bucket, Key=key)
            async with response["Body"] as body:
                async for chunk in body.iter_chunks(STREAM_CHUNK_SIZE):
                    buffer.write(chunk)
            buffer.seek(0)
            return pd.read_csv(buffer)

    def delete_result(self):
        """Deletes a file from an S3 bucket."""
        try:
            s3_key, bucket_name = self.get_s3_info_from_filepath()
            s3_client = self._s3_client()
            response = s3_client.delete_object(Bucket=bucket_name, Key=s3_key)
        except ClientError as e:
            if _is_s3_missing_object(e):
                logger.warning(f"File to delete was already gone: {self.result_file_path}")
                return None
            raise self._delete_error(e) from e
        except Exception as e:
            raise self._delete_error(e) from e
        logger.info(f"File {s3_key} deleted successfully from bucket {bucket_name}.")
        return response

    async def adelete_result(self):
        try:
            s3_key, bucket_name = self.get_s3_info_from_filepath()
            async with self._async_s3_client() as s3_client:
                response = await s3_client.delete_object(Bucket=bucket_name, Key=s3_key)
        except ClientError as e:
            if _is_s3_missing_object(e):
                logger.warning(f"File to delete was already gone: {self.result_file_path}")
                return None
            raise self._delete_error(e) from e
        except Exception as e:
            raise self._delete_error(e) from e
        logger.info(f"File {s3_key} deleted successfully from bucket {bucket_name}.")
        return response

    def _delete_error(self, error: Exception) -> errors.ResultDeleteError:
        logger.error(f"Error deleting file {self.result_file_path} from S3: {error}")
        return errors.ResultDeleteError(f"Could not delete result file {self.result_file_path} from S3: {error}")

    def stream_result(self) -> Iterator:
        """Generator to stream a file from S3."""
        file_stream = None
        try:
            s3_key, bucket = self.get_s3_info_from_filepath()
            # Fetch the file from S3
            s3_client = self._s3_client()
            response = s3_client.get_object(Bucket=bucket, Key=s3_key)
            file_stream = response["Body"]

            # Read and yield chunks of the file
            while True:
                chunk = file_stream.read(STREAM_CHUNK_SIZE)
                if not chunk:
                    break
                yield chunk

        except ClientError as e:
            if _is_s3_missing_object(e):
                logger.warning(f"File not found in S3: {self.result_file_path}")
                raise errors.ResultNotFoundError(f"Result file not found in S3: {self.result_file_path}") from e
            raise self._stream_error(e) from e
        except Exception as e:
            raise self._stream_error(e) from e
        finally:
            # Also runs when the consumer stops early, so the HTTP connection goes back to the pool
            if file_stream is not None:
                file_stream.close()

    def _stream_error(self, error: Exception) -> errors.ResultStreamError:
        logger.error(f"Error fetching file {self.result_file_path} from S3: {error}")
        return errors.ResultStreamError(f"Could not read result file {self.result_file_path} from S3: {error}")

    def get_s3_info_from_filepath(self) -> tuple[str, str]:
        logger.info("Here is the S3 filepath: %s", self.result_file_path)
        try:
            s3_bucket_key = self.result_file_path.split(result_utils.S3_PREFIX)[1]
            file_components = s3_bucket_key.split("/")
            # NOTE: The bucket should be first and the key last, in between is the prefix
            bucket = file_components[0]
            s3_key = "/".join(file_components[1:])
        except Exception:
            raise Exception("Error getting the S3 key and bucket")
        return s3_key, bucket
