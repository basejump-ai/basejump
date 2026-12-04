"""CRUD functions for the dbt metadata of a database, which make a database's metadata source dbt"""

import operator
import re
from typing import Any, Callable, Optional

from sqlalchemy import delete, func, or_, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from basejump.core.common.config.logconfig import set_logging
from basejump.core.database import utils as db_utils
from basejump.core.database.crud import crud_table
from basejump.core.database.dbt.project import DbtColumn, DbtProject, DbtRelation
from basejump.core.database.manager import TableManager
from basejump.core.models import enums, errors
from basejump.core.models import schemas as sch
from basejump.core.models.models import (
    DBParams,
    DBTableColumns,
    DBTables,
    DbtProjectInfo,
    DbtRelationInfo,
)

logger = set_logging(handler_option="stream", name=__name__)

# Stored in their own columns instead of in details
CODE_FIELDS = {"raw_code", "compiled_code"}
KEY_FIELDS = {"unique_id", "resource_type", "database", "schema_name", "identifier"}
# The first key of the advisory locks that make the uploads for one database run one at a time. The second key is
# the database ID. Any number works, as long as nothing else in Basejump locks with the same one.
DBT_UPLOAD_LOCK_NAMESPACE = 27_673_084
# How many unique IDs go into one IN (...) list. Every ID is a bind parameter, and asyncpg allows 32,767 per query.
IN_CLAUSE_BATCH_SIZE = 10_000
# NUL, and the surrogate code points U+D800 to U+DFFF. A Python string holds a surrogate only on its own (json.loads
# makes one from "\ud800"), and that can't be encoded as UTF-8.
UNSTORABLE_CHARACTERS = re.compile(r"[\x00\ud800-\udfff]")


def strip_nul(value: Any) -> Any:
    """Remove the NUL characters and the lone surrogates from a string, or from every string in a dict or list.

    Postgres can't store either in text or JSONB values and rejects the whole statement, so a single stray one in a
    description or in a model's code would otherwise fail the upload of the whole project.
    """
    if isinstance(value, str):
        return UNSTORABLE_CHARACTERS.sub("", value)
    if isinstance(value, dict):
        return {strip_nul(key): strip_nul(item) for key, item in value.items()}
    if isinstance(value, list):
        return [strip_nul(item) for item in value]
    return value


def clean_project(project: DbtProject) -> DbtProject:
    """A copy of the project without the characters Postgres can't store (see strip_nul).

    The copy is what gets both stored and applied to the indexed tables. The values written to the tables are then
    exactly the ones the stored project holds, which is how the next upload recognises them as set by dbt.
    """
    return DbtProject.model_validate(strip_nul(project.model_dump()))


def relation_to_row(client_id: int, db_id: int, relation: DbtRelation) -> DbtRelationInfo:
    return DbtRelationInfo(
        client_id=client_id,
        db_id=db_id,
        unique_id=strip_nul(relation.unique_id),
        resource_type=strip_nul(relation.resource_type),
        database_name=strip_nul(relation.database),
        schema_name=strip_nul(relation.schema_name),
        identifier=strip_nul(relation.identifier),
        raw_code=strip_nul(relation.raw_code),
        compiled_code=strip_nul(relation.compiled_code),
        details=strip_nul(relation.model_dump(mode="json", exclude=CODE_FIELDS | KEY_FIELDS)),
    )


def row_to_relation(row: DbtRelationInfo, include_code: bool = True) -> DbtRelation:
    """Rebuild a relation from its row. Without include_code the code columns are not read, so the row may have
    been loaded without them (see WITHOUT_CODE)."""
    return DbtRelation(
        **row.details,
        unique_id=row.unique_id,
        resource_type=row.resource_type,
        database=row.database_name,
        schema_name=row.schema_name,
        identifier=row.identifier,
        raw_code=row.raw_code if include_code else None,
        compiled_code=row.compiled_code if include_code else None,
    )


# Loader options that leave the code columns out of a query. The code of a large project is many megabytes, and
# most readers only need the metadata.
WITHOUT_CODE = (
    defer(DbtRelationInfo.raw_code, raiseload=True),
    defer(DbtRelationInfo.compiled_code, raiseload=True),
)


async def _lock_dbt_metadata(db: AsyncSession, db_id: int) -> None:
    """Make this transaction the only one changing the dbt metadata of the database until it ends.

    Replacing the metadata is a delete followed by inserts. Two transactions doing that at once don't see each
    other's new rows, so the second one to insert would fail on the primary key. The lock is released when the
    transaction commits or rolls back. Only Postgres has it: SQLite allows one writer at a time anyway.
    """
    if db.get_bind().dialect.name == "postgresql":
        await db.execute(select(func.pg_advisory_xact_lock(DBT_UPLOAD_LOCK_NAMESPACE, db_id)))


async def _check_database_and_lock(db: AsyncSession, client_id: int, db_id: int) -> None:
    """Make this transaction the only one changing the dbt metadata of the database until it ends, then check that
    the database belongs to the client.

    The dbt tables refer to a database by its ID alone, so without the check dbt metadata could be stored under one
    client for a database of another client.
    """
    # The lock comes first, so that the check is the transaction's first read. Under REPEATABLE READ the first read
    # fixes what the transaction sees, and it then sees everything committed before the lock was granted.
    await _lock_dbt_metadata(db=db, db_id=db_id)
    result = await db.execute(select(DBParams.client_id).where(DBParams.db_id == db_id))
    owner_ids = result.scalars().all()
    if list(owner_ids) != [client_id]:
        raise errors.NotFoundError(f"Database {db_id} does not exist for client {client_id}")


async def _store_dbt_project(db: AsyncSession, client_id: int, db_id: int, project: DbtProject) -> DbtProjectInfo:
    """Replace the dbt metadata stored for a database, without committing. The project is expected to be free of
    the characters Postgres can't store (see clean_project)."""
    await db.execute(delete(DbtRelationInfo).where(DbtRelationInfo.db_id == db_id))
    await db.execute(delete(DbtProjectInfo).where(DbtProjectInfo.db_id == db_id))
    project_info = DbtProjectInfo(
        client_id=client_id,
        db_id=db_id,
        project_name=strip_nul(project.project_name),
        dbt_version=strip_nul(project.dbt_version),
        manifest_schema_version=project.manifest_schema_version,
        adapter_type=strip_nul(project.adapter_type),
        generated_at=strip_nul(project.generated_at),
        invocation_id=strip_nul(project.invocation_id),
        has_catalog=project.has_catalog,
        stats=strip_nul(project.stats),
    )
    db.add(project_info)
    db.add_all(
        [relation_to_row(client_id=client_id, db_id=db_id, relation=relation) for relation in project.relations]
    )
    # Sends the rows now, so a row the database rejects fails here instead of at a later commit
    await db.flush()
    return project_info


async def save_dbt_project(db: AsyncSession, client_id: int, db_id: int, project: DbtProject) -> DbtProjectInfo:
    """Make dbt the metadata source of a database, replacing any dbt metadata stored for it before.

    The tables already indexed keep their metadata until the database is indexed again, or until
    apply_dbt_project_to_tables updates them. Raises NotFoundError when the database isn't one of the client's.

    For a database that is already indexed use replace_dbt_project instead. Nothing records which values of an
    indexed table came from dbt: the next upload tells by comparing them with the project stored here. When this
    function stores a project without applying it, the values an earlier project set on the tables no longer equal
    what the stored project would have set, so the next upload takes them for edits made in Basejump and neither
    updates nor clears them.
    """
    project = clean_project(project)
    try:
        await _check_database_and_lock(db=db, client_id=client_id, db_id=db_id)
        project_info = await _store_dbt_project(db=db, client_id=client_id, db_id=db_id, project=project)
        await db.commit()
    except Exception:
        await db.rollback()
        raise
    logger.info(f"Saved the dbt metadata of {len(project.relations)} relations for database {db_id}")
    return project_info


async def delete_dbt_project(db: AsyncSession, db_id: int) -> None:
    """Make the database itself the metadata source again.

    Tables already indexed keep their metadata, including every description, list of accepted values and key that
    dbt set. Nothing records that those values came from dbt, and the stored project that would tell is deleted
    here. A dbt project uploaded afterwards therefore fills the values that are empty, and keeps the others as if
    they had been edited in Basejump: it neither updates nor clears them.
    """
    try:
        # The same lock the uploads take, so a delete waits for an upload of the same database to finish
        await _lock_dbt_metadata(db=db, db_id=db_id)
        await db.execute(delete(DbtRelationInfo).where(DbtRelationInfo.db_id == db_id))
        await db.execute(delete(DbtProjectInfo).where(DbtProjectInfo.db_id == db_id))
        await db.commit()
    except Exception:
        await db.rollback()
        raise


async def get_dbt_project_info(db: AsyncSession, db_id: int) -> Optional[DbtProjectInfo]:
    """The dbt project of a database, or None when the database's metadata source is the database itself."""
    result = await db.execute(select(DbtProjectInfo).filter_by(db_id=db_id))
    return result.scalar_one_or_none()


async def is_dbt_sourced(db: AsyncSession, db_id: int) -> bool:
    return await get_dbt_project_info(db=db, db_id=db_id) is not None


async def has_dbt_code(db: AsyncSession, db_id: int) -> bool:
    """Whether the dbt project of a database has code stored for any relation, compiled or as written.

    A project without any, such as one made only of sources and seeds or indexed from a manifest that leaves the
    code out, has nothing for the dbt code tool to show.
    """

    def has_text(column):
        # Code that is only whitespace counts as none, as it does when the tool shows a relation
        return func.trim(func.coalesce(column, ""), " \t\n\r") != ""

    stmt = (
        select(DbtRelationInfo.unique_id)
        .filter_by(db_id=db_id)
        .where(or_(has_text(DbtRelationInfo.compiled_code), has_text(DbtRelationInfo.raw_code)))
        .limit(1)
    )
    result = await db.execute(stmt)
    return result.first() is not None


async def get_dbt_project(db: AsyncSession, db_id: int, include_code: bool = False) -> Optional[DbtProject]:
    """Rebuild a database's DbtProject from what was stored, for indexing without the artifacts at hand."""
    project_info = await get_dbt_project_info(db=db, db_id=db_id)
    if project_info is None:
        return None
    stmt = select(DbtRelationInfo).filter_by(db_id=db_id).order_by(DbtRelationInfo.unique_id)
    if not include_code:
        stmt = stmt.options(*WITHOUT_CODE)
    result = await db.execute(stmt)
    relations = [row_to_relation(row, include_code=include_code) for row in result.scalars().all()]
    return DbtProject(
        project_name=project_info.project_name,
        dbt_version=project_info.dbt_version,
        manifest_schema_version=project_info.manifest_schema_version,
        adapter_type=project_info.adapter_type,
        generated_at=project_info.generated_at,
        invocation_id=project_info.invocation_id,
        has_catalog=bool(project_info.has_catalog),
        relations=relations,
        stats=project_info.stats or {},
    )


async def get_dbt_relations_by_name(
    db: AsyncSession, db_id: int, schema_name: str, identifier: str
) -> list[DbtRelation]:
    """The stored relations whose schema and identifier match ignoring case, with their code.

    The caller narrows these down with DbtRelation.matches_identifier and the database name, as
    DbtProject.find_relation does.
    """
    stmt = select(DbtRelationInfo).where(
        DbtRelationInfo.db_id == db_id,
        func.lower(DbtRelationInfo.schema_name) == schema_name.lower(),
        func.lower(DbtRelationInfo.identifier) == identifier.lower(),
    )
    result = await db.execute(stmt)
    return [row_to_relation(row) for row in result.scalars().all()]


def _same_names(first: list[str], second: list[str]) -> bool:
    """Whether two lists of column names hold the same names, ignoring case and order. The stored names are spelled
    as the warehouse reports them, which can differ from dbt's spelling in case."""
    return sorted(name.casefold() for name in first) == sorted(name.casefold() for name in second)


def _same_values(first: list, second: list) -> bool:
    """Whether two lists of accepted values hold the same values, ignoring their order and type."""
    return {str(value) for value in first} == {str(value) for value in second}


def _replaceable(current: Any, previous: Any, is_same: Callable[[Any, Any], bool] = operator.eq) -> bool:
    """Whether a stored value may be replaced by dbt: it is empty, or it is what the previous dbt metadata set."""
    return not current or current == "None" or (bool(previous) and is_same(current, previous))


def _merge_dbt_value(current: Any, new: Any, previous: Any, is_same: Callable[[Any, Any], bool] = operator.eq) -> Any:
    """The value to store, given what is stored, what dbt has now and what dbt had at the previous upload.

    A stored value that is replaceable becomes the new dbt value. When dbt has no value now (None, or an empty
    string or list), a replaceable value becomes None: otherwise a description or a list of accepted values that
    was deleted in dbt would stay in Basejump forever. A stored value that differs from the previous dbt value was
    edited in Basejump (or its origin is unknown) and is kept.
    """
    if not _replaceable(current, previous, is_same):
        return current
    return new or None


def _store(row: Any, attribute: str, value: Any) -> bool:
    """Store a value on a table or column row. Returns whether what is stored changed in meaning: None, False, an
    empty string and an empty list all mean that there is no value."""
    current = getattr(row, attribute)
    if current == value:
        return False
    setattr(row, attribute, value)
    return bool(current) or bool(value)


async def apply_dbt_project_to_tables(
    db: AsyncSession,
    db_id: int,
    project: DbtProject,
    schemas: list[sch.DBSchema],
    previous_project: Optional[DbtProject] = None,
    database_name: Optional[str] = None,
    database_type: Optional[enums.DatabaseType] = None,
) -> list[DBTables]:
    """Update the tables already indexed for a database with new dbt metadata, without contacting the warehouse.

    dbt sets a table's description and primary key, and a column's description, accepted values, primary key flag
    and foreign key. Nothing records where a stored value came from, so each one is compared with what
    previous_project would have set. A value that is empty, or that still holds what previous_project set, is
    replaced by the new project's value, and cleared when the new project no longer has one. That includes every
    value of a column or of a whole relation the new project no longer has. Any other value is taken for an edit
    made in Basejump and kept. Without previous_project only empty values are filled.

    A foreign key is compared with the one previous_project resolves to among the tables indexed now. If the table
    it pointed to is no longer indexed, the stored foreign key can't be recognised as dbt's and is kept.

    database_name is the database of the connection. With database_type as well, a relation dbt builds in another
    database is not applied to a table of the same schema and name, on the warehouses where the two database names
    can be compared (see DbtRelation.is_in_database). Without database_type the database name only chooses between
    relations of the same schema and name.

    Returns the tables that changed, which then need to be indexed again (reindex_db does this from the stored
    tables). Columns and tables dbt describes but the database doesn't have are not added: indexing the database
    again adds new tables. The session is rolled back when the update fails.
    """
    try:
        changed = await _apply_dbt_project_to_tables(
            db=db,
            db_id=db_id,
            project=clean_project(project),
            schemas=schemas,
            previous_project=clean_project(previous_project) if previous_project else None,
            database_name=database_name,
            database_type=database_type,
        )
        await db.commit()
    except Exception:
        await db.rollback()
        raise
    logger.info(f"Updated {len(changed)} indexed tables of database {db_id} with dbt metadata")
    return changed


async def _apply_dbt_project_to_tables(
    db: AsyncSession,
    db_id: int,
    project: DbtProject,
    schemas: list[sch.DBSchema],
    previous_project: Optional[DbtProject] = None,
    database_name: Optional[str] = None,
    database_type: Optional[enums.DatabaseType] = None,
) -> list[DBTables]:
    """apply_dbt_project_to_tables without the commit, so it can share a transaction with storing the project.

    Both projects are expected to be free of the characters Postgres can't store (see clean_project).
    """
    db_tables = await crud_table.get_tables_using_db_id(db=db, db_id=db_id, get_columns=True)
    by_rendered_name: dict[str, DBTables] = {}
    rendered_names: dict[int, tuple[str, str]] = {}
    for db_table in db_tables:
        rendered = await TableManager.arender_query_jinja(jinja_str=db_table.table_name, schemas=schemas)
        schema_name, table_name = db_utils.get_table_schema(rendered), db_utils.get_table_name(rendered)
        if schema_name:
            rendered_names[db_table.tbl_id] = (schema_name, table_name)
            by_rendered_name[rendered.casefold()] = db_table

    def stored_table_for(relation: Optional[DbtRelation]) -> Optional[DBTables]:
        """The indexed table a foreign key's target relation is, if it is indexed and in this database."""
        if relation is None or not relation.is_in_database(database_name, database_type):
            return None
        db_table = by_rendered_name.get(f"{relation.schema_name}.{relation.identifier}".casefold())
        if db_table is None or not relation.matches_identifier(rendered_names[db_table.tbl_id][1]):
            return None
        return db_table

    def find_column(db_table: DBTables, name: str) -> Optional[DBTableColumns]:
        exact = [column for column in db_table.columns if column.column_name == name]
        matches = exact or [column for column in db_table.columns if column.column_name.casefold() == name.casefold()]
        return matches[0] if len(matches) == 1 else None

    def primary_key_columns(db_table: DBTables, relation: Optional[DbtRelation]) -> list[DBTableColumns]:
        """The table's columns that a relation's primary key names, in the order dbt lists them."""
        names = relation.primary_key if relation else []
        return [column for name in names if (column := find_column(db_table, name)) is not None]

    def foreign_key_of(
        source: Optional[DbtProject], relation: Optional[DbtRelation], dbt_column: Optional[DbtColumn]
    ) -> Optional[tuple[str, str]]:
        """The table and column names a project stores as a column's foreign key, or None when the relation has no
        foreign key for the column or its target isn't an indexed table and column."""
        if source is None or relation is None or dbt_column is None:
            return None
        for foreign_key in relation.foreign_keys:
            if foreign_key.column.casefold() != dbt_column.name.casefold():
                continue
            target_table = stored_table_for(source.get_relation(foreign_key.to_unique_id))
            target_column = find_column(target_table, foreign_key.to_column) if target_table else None
            if target_table is not None and target_column is not None:
                return target_table.table_name, target_column.column_name
        return None

    changed = []
    for db_table in db_tables:
        if db_table.tbl_id not in rendered_names:
            continue
        schema_name, table_name = rendered_names[db_table.tbl_id]
        relation = project.find_relation(
            schema=schema_name, identifier=table_name, database=database_name, database_type=database_type
        )
        previous = (
            previous_project.find_relation(
                schema=schema_name, identifier=table_name, database=database_name, database_type=database_type
            )
            if previous_project
            else None
        )
        if relation is None and previous is None:
            continue
        # From here on the relation may be missing from the new project. dbt then has no value for anything, the
        # same as for a relation it lists without them, so what the previous metadata set is cleared.
        context = _merge_dbt_value(
            current=db_table.context,
            new=relation.basejump_description() if relation else None,
            previous=previous.basejump_description() if previous else None,
        )
        table_changed = _store(db_table, "context", context)
        key_columns = primary_key_columns(db_table, relation)
        previous_key_columns = primary_key_columns(db_table, previous)
        # A primary key that differs from the previous dbt one was set in Basejump or read from the warehouse.
        # It is kept, and so are the flags of its columns.
        keys_are_dbts = _replaceable(
            db_table.primary_keys, [column.column_name for column in previous_key_columns], _same_names
        )
        if keys_are_dbts:
            primary_keys = [column.column_name for column in key_columns]
            table_changed |= _store(db_table, "primary_keys", primary_keys or None)
        for db_column in db_table.columns:
            # A column dbt no longer lists has no dbt values either, so what the previous metadata set for it is
            # cleared as well
            dbt_column = relation.get_column(db_column.column_name) if relation else None
            previous_column = previous.get_column(db_column.column_name) if previous else None
            description = _merge_dbt_value(
                current=db_column.description,
                new=dbt_column.basejump_description() if dbt_column else None,
                previous=previous_column.basejump_description() if previous_column else None,
            )
            table_changed |= _store(db_column, "description", description)
            # Reordering the accepted values in dbt doesn't make the stored list an edit. The new order is stored.
            accepted_values = dbt_column.accepted_values if dbt_column else None
            distinct_values = _merge_dbt_value(
                current=db_column.distinct_values,
                new=list(accepted_values) if accepted_values else None,
                previous=previous_column.accepted_values if previous_column else None,
                is_same=_same_values,
            )
            table_changed |= _store(db_column, "distinct_values", distinct_values)
            is_key = bool(dbt_column and dbt_column.primary_key) or any(db_column is column for column in key_columns)
            was_key = bool(previous_column and previous_column.primary_key) or any(
                db_column is column for column in previous_key_columns
            )
            if is_key:
                table_changed |= _store(db_column, "primary_key", True)
            elif was_key and keys_are_dbts and db_column.primary_key:
                # None is what a column that isn't part of a primary key stores
                table_changed |= _store(db_column, "primary_key", None)
            stored_key = (
                (db_column.foreign_key_table_name, db_column.foreign_key_column_name)
                if db_column.foreign_key_table_name
                else None
            )
            if stored_key is None or stored_key == foreign_key_of(previous_project, previous, previous_column):
                target_table_name, target_column_name = foreign_key_of(project, relation, dbt_column) or (None, None)
                table_changed |= _store(db_column, "foreign_key_table_name", target_table_name)
                table_changed |= _store(db_column, "foreign_key_column_name", target_column_name)
        if table_changed:
            changed.append(db_table)
    return changed


async def replace_dbt_project(
    db: AsyncSession,
    client_id: int,
    db_id: int,
    project: DbtProject,
    schemas: list[sch.DBSchema],
    database_name: Optional[str] = None,
    database_type: Optional[enums.DatabaseType] = None,
) -> list[DBTables]:
    """Store new dbt metadata for a database and apply it to the tables already indexed (see
    apply_dbt_project_to_tables, also for database_name and database_type). Returns the tables that changed.

    Both happen in one transaction. If the metadata were stored and the tables then failed to update, the next
    upload would compare the tables with metadata they never received, take the values the older metadata set for
    edits made in Basejump, and never update them. Raises NotFoundError when the database isn't one of the client's.
    """
    project = clean_project(project)
    try:
        # The lock comes before reading the previous metadata, so it is what the upload before this one stored
        await _check_database_and_lock(db=db, client_id=client_id, db_id=db_id)
        previous_project = await get_dbt_project(db=db, db_id=db_id)
        await _store_dbt_project(db=db, client_id=client_id, db_id=db_id, project=project)
        changed = await _apply_dbt_project_to_tables(
            db=db,
            db_id=db_id,
            project=project,
            schemas=schemas,
            previous_project=previous_project,
            database_name=database_name,
            database_type=database_type,
        )
        await db.commit()
    except Exception:
        await db.rollback()
        raise
    logger.info(
        f"Saved the dbt metadata of {len(project.relations)} relations for database {db_id} and updated "
        f"{len(changed)} indexed tables with it"
    )
    return changed


async def get_dbt_code_by_ids(
    db: AsyncSession, db_id: int, unique_ids: list[str], compiled: bool = False
) -> dict[str, str]:
    """The code stored for the relations with the given unique IDs, by unique ID: the dbt code as written, or the
    compiled SQL with compiled. Only that one code column is read, and relations without code are left out."""
    column = DbtRelationInfo.compiled_code if compiled else DbtRelationInfo.raw_code
    wanted = list(dict.fromkeys(unique_ids))
    code: dict[str, str] = {}
    # Asked for in batches: a single IN (...) with every ID could pass the limit on bind parameters
    for start in range(0, len(wanted), IN_CLAUSE_BATCH_SIZE):
        end = start + IN_CLAUSE_BATCH_SIZE
        stmt = select(DbtRelationInfo.unique_id, column).where(
            DbtRelationInfo.db_id == db_id,
            DbtRelationInfo.unique_id.in_(wanted[start:end]),
        )
        result = await db.execute(stmt)
        code.update({unique_id: text for unique_id, text in result.all() if text and text.strip()})
    return code


async def get_dbt_relations(db: AsyncSession, db_id: int, unique_ids: list[str]) -> list[DbtRelation]:
    """The stored relations with the given unique IDs, without their code."""
    # Asked for in batches: a single IN (...) with every ID could pass the limit on bind parameters
    wanted = list(dict.fromkeys(unique_ids))
    relations: list[DbtRelation] = []
    for start in range(0, len(wanted), IN_CLAUSE_BATCH_SIZE):
        end = start + IN_CLAUSE_BATCH_SIZE
        batch = wanted[start:end]
        stmt = (
            select(DbtRelationInfo)
            .where(
                DbtRelationInfo.db_id == db_id,
                DbtRelationInfo.unique_id.in_(batch),
            )
            .options(*WITHOUT_CODE)
        )
        result = await db.execute(stmt)
        relations += [row_to_relation(row, include_code=False) for row in result.scalars().all()]
    return relations
