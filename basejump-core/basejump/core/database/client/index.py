"""Create vector indexes from the database"""

import asyncio
import uuid
from typing import Optional

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.schema import MetadataMode, TextNode
from llama_index.vector_stores.redis import RedisVectorStore
from redis.asyncio import Redis as RedisAsync
from redisvl.schema import IndexSchema
from sqlalchemy.ext.asyncio import AsyncEngine

from basejump.core.common.config.logconfig import set_logging
from basejump.core.database import utils as db_utils
from basejump.core.database.crud import crud_connection, crud_dbt, crud_table
from basejump.core.database.dbt.project import DbtProject
from basejump.core.database.manager import TableManager
from basejump.core.database.session import LocalSession
from basejump.core.database.vector.utils import get_index_name
from basejump.core.models import constants, enums, errors
from basejump.core.models import schemas as sch
from basejump.core.models.ai.catalog import AICatalog

logger = set_logging(handler_option="stream", name=__name__)

# How many times a table's embedding is requested before the update gives up, and how long to wait before the second
# request. The wait doubles after each failed request.
EMBEDDING_ATTEMPTS = 3
EMBEDDING_RETRY_SECONDS = 1.0

# Tasks that flag an index as broken, held here so they are not garbage collected if their caller is cancelled
_BACKGROUND_FLAGS: set[asyncio.Task] = set()


# The DB_INDEX_UPDATE_STATUS_KEY field of the vector_uuid hash flags a database whose vector index may be missing
# tables because writing to it failed. It holds ERROR_UPDATING_DB_INDEX while flagged and is absent otherwise, so a
# database that never had a failed update reads as healthy.
async def mark_index_update_failed(redis_client_async: RedisAsync, vector_uuid: uuid.UUID) -> None:
    await redis_client_async.hset(  # type: ignore
        str(vector_uuid),
        enums.RedisHashKeys.DB_INDEX_UPDATE_STATUS_KEY.value,
        enums.RedisValues.ERROR_UPDATING_DB_INDEX.value,
    )


async def _mark_index_update_failed_or_log(redis_client_async: RedisAsync, vector_uuid: uuid.UUID) -> None:
    try:
        await mark_index_update_failed(redis_client_async=redis_client_async, vector_uuid=vector_uuid)
    except Exception:
        # Logged with its traceback, which names the Redis error
        logger.exception("Could not flag the index for vector %s as broken", vector_uuid)


async def flag_index_update_failed(redis_client_async: RedisAsync, vector_uuid: uuid.UUID) -> None:
    """Flag the index as broken while another error is being handled.

    A Redis error is logged instead of raised, so the error being handled is the one the caller sees. The flag is
    written in its own shielded task: this runs while a cancellation is being handled too, and a second cancel of the
    caller would otherwise stop the write and leave a broken index unflagged. That cancel still propagates from here
    while the write finishes in the background.
    """
    task = asyncio.ensure_future(
        _mark_index_update_failed_or_log(redis_client_async=redis_client_async, vector_uuid=vector_uuid)
    )
    _BACKGROUND_FLAGS.add(task)
    task.add_done_callback(_BACKGROUND_FLAGS.discard)
    await asyncio.shield(task)


async def clear_index_update_failed(redis_client_async: RedisAsync, vector_uuid: uuid.UUID) -> None:
    await redis_client_async.hdel(  # type: ignore
        str(vector_uuid), enums.RedisHashKeys.DB_INDEX_UPDATE_STATUS_KEY.value
    )


async def index_update_failed(redis_client_async: RedisAsync, vector_uuid: uuid.UUID) -> bool:
    """Whether the last write to the database's vector index failed and no write since has succeeded"""
    status = await redis_client_async.hget(  # type: ignore
        str(vector_uuid), enums.RedisHashKeys.DB_INDEX_UPDATE_STATUS_KEY.value
    )
    if isinstance(status, bytes):
        status = status.decode("utf-8")
    return status == enums.RedisValues.ERROR_UPDATING_DB_INDEX.value


class DBTableIndexer:
    """Index SQL table information from the database"""

    def __init__(
        self,
        client_id: int,
        client_uuid: uuid.UUID,
        db_uuid: uuid.UUID,
        embedding_model_info: sch.EmbeddingModelInfo,
        index_name: Optional[str] = None,
        vector_uuid: Optional[uuid.UUID] = None,
        vector_database_vendor: enums.VectorVendorType = enums.VectorVendorType.REDIS,  # noqa
    ):
        # Setup variables
        self.client_id = client_id
        self.client_uuid = client_uuid
        self.db_uuid = db_uuid
        self.embedding_model_info = embedding_model_info
        self.vector_uuid = vector_uuid or uuid.uuid4()
        if not vector_database_vendor:
            raise errors.InvariantViolation("A vector database vendor is required")
        self.vector_database_vendor = vector_database_vendor
        self.vector_datasource_type = enums.VectorSourceType.TABLE
        self.index_name = get_index_name(client_id=self.client_id) if not index_name else index_name

    async def to_nodes_from_tables(self, tables: list[sch.SQLTable]) -> list[TextNode]:
        # Originally taken from the llama_index table_node_mapping.py module
        nodes = []
        for table in tables:
            table_text = f"Schema of table {table.full_table_name}:\n" f"{table.table_info}\n"

            metadata = {
                "name": table.full_table_name,
                "client_uuid": str(self.client_uuid),
                "db_uuid": str(self.db_uuid),
                "vector_type": self.vector_datasource_type.value,
            }

            if table.context_str is not None:
                table_text += f"Context of table {table.full_table_name}:\n"
                table_text += table.context_str
                metadata["context"] = table.context_str

            metadata["table_info"] = table.table_info  # type:ignore
            node = TextNode(
                text=table_text,
                metadata=metadata,
                excluded_embed_metadata_keys=["name", "context", "table_info", "client_uuid", "db_uuid"],
                excluded_llm_metadata_keys=["context", "table_info", "client_uuid", "chat_uuid", "db_uuid"],
            )
            node.id_ = str(table.tbl_uuid)
            nodes.append(node)
        return nodes

    async def create_index(self, tables: list[sch.SQLTable], redis_client_async: RedisAsync) -> None:
        """Creating and update use the same process, this function is simply here for completeness or
        those looking for a create index function"""
        await self.update_index_from_tables(tables=tables, redis_client_async=redis_client_async)

    async def update_index_from_tables(self, tables: list[sch.SQLTable], redis_client_async: RedisAsync) -> None:
        """Create an index with embeddings
        for the tables in the database

        A failure before anything is written (creating the nodes or embedding them) leaves the index as it was and
        is not flagged here. Only a caller knows whether the tables it passed are already committed to Postgres, in
        which case the index is now behind them and the caller has to flag it.
        """
        # Create the nodes
        # TODO: Move embedding to its own function
        logger.debug("Creating nodes...")
        nodes = await self.to_nodes_from_tables(tables)
        # Add embedding for each node
        # TODO: Add progress bar for embedding step
        logger.debug("Creating node embeddings...")
        ai_catalog = AICatalog()
        embed_model = ai_catalog.get_embedding_model(model_info=self.embedding_model_info)
        for node in nodes:
            node.embedding = await self._embed_with_retry(
                embed_model=embed_model, text=node.get_content(metadata_mode=MetadataMode.EMBED)
            )
        await self._update_index(nodes=list(nodes), tables=tables, redis_client_async=redis_client_async)

    @staticmethod
    async def _embed_with_retry(embed_model: BaseEmbedding, text: str) -> list[float]:
        """Embed the text, waiting and trying again after an error so that a brief one, such as a rate limit, does
        not fail the whole index update. The last attempt's error is raised."""
        delay = EMBEDDING_RETRY_SECONDS
        for attempt in range(1, EMBEDDING_ATTEMPTS + 1):
            try:
                return await embed_model.aget_text_embedding(text)
            except Exception as e:
                if attempt == EMBEDDING_ATTEMPTS:
                    raise
                logger.warning("Embedding failed and will be tried again after a wait: %s", e)
            await asyncio.sleep(delay)
            delay *= 2
        raise errors.InvariantViolation("At least one embedding attempt is required")

    async def _update_index(
        self, nodes: list[TextNode], tables: list[sch.SQLTable], redis_client_async: RedisAsync
    ) -> None:
        schema = IndexSchema.from_dict(
            {
                "index": {"name": self.index_name, "prefix": self.index_name + "/vector"},
                "fields": [
                    # Required fields
                    {"name": "id", "type": "tag"},
                    {"name": "doc_id", "type": "tag"},
                    {"name": "text", "type": "text"},
                    {"name": "vector", "type": "vector", "attrs": {"dims": 1536, "algorithm": "flat"}},
                    *constants.VECTOR_FILTERS,
                ],
            }
        )
        vector_store = RedisVectorStore(redis_client_async=redis_client_async, schema=schema, legacy_filters=True)
        # A delete or upsert that fails or is cancelled part way may have removed or skipped nodes, so the index is
        # flagged either way. Nothing is upserted after a failed delete.
        try:
            logger.debug("Deleting overlapping nodes for %s documents...", len(nodes))
            await vector_store.adelete_nodes(node_ids=[node.node_id for node in nodes])
            logger.debug("Upserting into Redis...")
            # Find tables to ignore (if any) and omit them
            ignore_tables_uuid = [str(table.tbl_uuid) for table in tables if table.ignore]
            final_nodes = [node for node in nodes if node.node_id not in ignore_tables_uuid]
            if final_nodes:
                await vector_store.async_add(final_nodes)  # type: ignore
            else:
                logger.debug("Final nodes is empty")
            logger.info("Finished indexing")
        except asyncio.CancelledError:
            logger.warning("Cancelled while updating the Redis index for vector %s", self.vector_uuid)
            await flag_index_update_failed(redis_client_async=redis_client_async, vector_uuid=self.vector_uuid)
            raise
        except Exception as e:
            logger.exception("Error updating the Redis index for vector %s", self.vector_uuid)
            await flag_index_update_failed(redis_client_async=redis_client_async, vector_uuid=self.vector_uuid)
            raise Exception("Error when updating Redis index") from e
        # Cleared only after every node is written, so an index being rebuilt after a failure reads as broken until
        # the rebuild is complete
        await clear_index_update_failed(redis_client_async=redis_client_async, vector_uuid=self.vector_uuid)


async def index_db(
    index_db_tables: DBTableIndexer,
    conn_params: sch.SQLDBSchema,
    client_user: sch.ClientUserInfo,
    db_id: int,
    db_uuid: uuid.UUID,
    conn_id: int,
    small_model_info: sch.ModelInfo,
    redis_client_async: RedisAsync,
    sql_engine: AsyncEngine,
    schemas: Optional[list[sch.DBSchema]] = None,
    tables: Optional[list[sch.SQLTable]] = None,
    check_if_exists: bool = False,
    verbose: bool = False,
    dbt_project: Optional[DbtProject] = None,
) -> sch.IndexedTables:
    """Inspect the database's tables, store them and index them.

    When the database's metadata source is dbt, the tables are described with the dbt metadata stored for it (or
    with dbt_project, when given).
    """
    try:
        # Upload tables
        logger.info("Starting database index")
        # NOTE: This is called in a task, so it needs its own AsyncSession
        session = LocalSession(client_id=client_user.client_id, engine=sql_engine)
        db = await session.open()
        try:
            if dbt_project is None:
                dbt_project = await crud_dbt.get_dbt_project(db=db, db_id=db_id)
            # Ends the transaction so no connection is held idle while the client database is inspected
            await db.commit()
            mng_tbls = TableManager(conn_params=conn_params, schemas=schemas, verbose=verbose, dbt_project=dbt_project)
            if not tables:
                tables = await mng_tbls.get_db_tables()
            # logger.debug("All tables found: %s", tables)
            permitted_tables = await asyncio.to_thread(mng_tbls.ingest_table_names, permitted_only=True)
            if verbose:
                logger.debug("Permitted tables found: %s", permitted_tables)
            await asyncio.to_thread(mng_tbls.dispose_engine)
            tables = await crud_table.upload_table_names(
                db=db,
                client_id=client_user.client_id,
                db_id=db_id,
                conn_id=conn_id,
                tables=tables,
                permitted_tables=permitted_tables,
                check_if_exists=check_if_exists,
                verbose=verbose,
            )
            # Create index
            try:
                await index_db_tables.create_index(tables=tables, redis_client_async=redis_client_async)
            except (Exception, asyncio.CancelledError):
                # upload_table_names committed the tables, so an update that fails or is cancelled at any point,
                # including before it writes anything, leaves the index behind the stored tables
                logger.exception(
                    "Indexing failed after the tables were stored, so the index for vector %s is behind them",
                    index_db_tables.vector_uuid,
                )
                await flag_index_update_failed(
                    redis_client_async=redis_client_async, vector_uuid=index_db_tables.vector_uuid
                )
                raise
            logger.info("Database index was successful")
        except Exception as e:
            await db.rollback()
            logger.error("Upload tables error!")
            logger.error(e)
            raise
        finally:
            await session.close()
    except AssertionError as e:
        logger.error("Error indexing database: %s", str(e))
        raise
        # TODO: This can likely be improved with pub/sub or something else
    except Exception as e:
        logger.error("Error indexing database: %s", str(e))
        raise
    return sch.IndexedTables(
        index_name=index_db_tables.index_name, vector_uuid=index_db_tables.vector_uuid, tables=tables
    )


async def reindex_db(
    client_user: sch.ClientUserInfo,
    conn_params: sch.SQLDBSchema,
    vector_uuid: uuid.UUID,
    db_id: int,
    db_uuid: uuid.UUID,
    conn_id: int,
    index_name: str,
    redis_client_async: RedisAsync,
    small_model_info: sch.ModelInfo,
    embedding_model_info: sch.EmbeddingModelInfo,
    sql_engine: AsyncEngine,
) -> sch.IndexedTables:
    """Rebuild the vector index for a database, indexing its tables from scratch if none are stored yet.

    Any error is logged and re-raised, so a failed reindex never reports success.
    """
    # Check if tables already exist in the DB
    session = LocalSession(client_id=client_user.client_id, engine=sql_engine)
    db = await session.open()
    try:
        db_tables = await crud_table.get_tables_using_db_id(db=db, db_id=db_id, get_columns=True)
        tables_base = [sch.GetSQLTable.from_orm(table) for table in db_tables]
        tables = await db_utils.process_db_tables(tables=tables_base)
        index_db_tables = DBTableIndexer(
            client_id=client_user.client_id,
            client_uuid=client_user.client_uuid,
            vector_uuid=vector_uuid,
            db_uuid=db_uuid,
            index_name=index_name,
            embedding_model_info=embedding_model_info,
        )
        if not db_tables:
            logger.info("No tables found. Creating tables and reindexing.")
            # index_db raises errors.NoTablesFound when the database itself has no tables
            indexed_tables = await index_db(
                index_db_tables=index_db_tables,
                conn_params=conn_params,
                client_user=client_user,
                db_id=db_id,
                conn_id=conn_id,
                db_uuid=db_uuid,
                small_model_info=small_model_info,
                redis_client_async=redis_client_async,
                sql_engine=sql_engine,
            )
            tables = indexed_tables.tables
        else:
            logger.info("Started reindexing the DB")
            for table in tables:
                table_info = TableManager.format_table_info(table=table)
                table.table_info = table_info
            await index_db_tables.create_index(tables=tables, redis_client_async=redis_client_async)
    except (Exception, asyncio.CancelledError) as e:
        logger.error("Error reindexing database: %s", str(e))
        # A reindex runs because the index is broken, missing or behind the stored tables, so one that fails or is
        # cancelled leaves it flagged for another try
        await flag_index_update_failed(redis_client_async=redis_client_async, vector_uuid=vector_uuid)
        raise
    finally:
        await session.close()
    return sch.IndexedTables(
        index_name=index_db_tables.index_name, vector_uuid=index_db_tables.vector_uuid, tables=tables
    )


class IndexUpdater:
    def __init__(
        self,
        connections: list[sch.SQLConnSchema],
        index_db_tables: DBTableIndexer,
        client_user: sch.ClientUserInfo,
        db_id: int,
        db_uuid: uuid.UUID,
        small_model_info: sch.ModelInfo,
    ):
        self.connections = connections
        self.index_db_tables = index_db_tables
        self.client_user = client_user
        self.db_id = db_id
        self.db_uuid = db_uuid
        self.small_model_info = small_model_info

    async def index_new_schemas(
        self, redis_client_async: RedisAsync, sql_engine: AsyncEngine, new_schemas: list[sch.DBSchema]
    ):
        logger.info("New schemas detected: %s", new_schemas)
        await self._update_index(redis_client_async=redis_client_async, sql_engine=sql_engine, new_schemas=new_schemas)

    async def index_new_tables(
        self,
        redis_client_async: RedisAsync,
        sql_engine: AsyncEngine,
        new_tables: list[sch.SQLTable],
        check_if_exists: bool = False,
    ):
        logger.info("New tables detected: %s", new_tables)
        await self._update_index(
            redis_client_async=redis_client_async,
            sql_engine=sql_engine,
            new_tables=new_tables,
            check_if_exists=check_if_exists,
        )

    async def _update_index(
        self,
        redis_client_async: RedisAsync,
        sql_engine: AsyncEngine,
        new_schemas: Optional[list[sch.DBSchema]] = None,
        new_tables: Optional[list[sch.SQLTable]] = None,
        check_if_exists: bool = False,
    ):
        """Update an existing index"""
        if not new_schemas and not new_tables:
            raise Exception("Either new schemas or new tables needs to be provided.")
        # Update connections
        for idx, connection in enumerate(self.connections, start=1):
            if idx == 1:
                # Only need to index the DB tables for the first connection
                await index_db(
                    index_db_tables=self.index_db_tables,
                    conn_params=connection.conn_params,
                    client_user=self.client_user,
                    db_id=self.db_id,
                    db_uuid=self.db_uuid,
                    conn_id=connection.conn_id,
                    small_model_info=self.small_model_info,
                    redis_client_async=redis_client_async,
                    sql_engine=sql_engine,
                    schemas=new_schemas,
                    tables=new_tables,
                    check_if_exists=check_if_exists,
                )
            elif not check_if_exists:
                # Otherwise just update the connection relationships to the tables
                await crud_connection.setup_connection_assoc_table(
                    client_id=self.client_user.client_id,
                    conn_id=connection.conn_id,
                    conn_params=connection.conn_params,
                    sql_engine=sql_engine,
                    new_tables=new_tables,
                    db_id=self.db_id,
                )
