"""CRUD functions for the dbt metadata of a database, which make a database's metadata source dbt"""

from typing import Any, Optional

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import defer

from basejump.core.common.config.logconfig import set_logging
from basejump.core.database import utils as db_utils
from basejump.core.database.crud import crud_table
from basejump.core.database.dbt.project import DbtProject, DbtRelation
from basejump.core.database.manager import TableManager
from basejump.core.models import errors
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


def strip_nul(value: Any) -> Any:
    """Remove the NUL characters from a string, or from every string in a dict or list.

    Postgres can't store NUL in text or JSONB values and rejects the whole statement, so a single stray NUL in a
    description or in a model's code would otherwise fail the upload of the whole project.
    """
    if isinstance(value, str):
        return value.replace("\x00", "")
    if isinstance(value, dict):
        return {strip_nul(key): strip_nul(item) for key, item in value.items()}
    if isinstance(value, list):
        return [strip_nul(item) for item in value]
    return value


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


async def _check_database_and_lock(db: AsyncSession, client_id: int, db_id: int) -> None:
    """Check that the database belongs to the client, then make this transaction the only one storing dbt metadata
    for the database until it ends.

    The dbt tables refer to a database by its ID alone, so without the check dbt metadata could be stored under one
    client for a database of another client.
    """
    result = await db.execute(select(DBParams.client_id).where(DBParams.db_id == db_id))
    owner_ids = result.scalars().all()
    if list(owner_ids) != [client_id]:
        raise errors.NotFoundError(f"Database {db_id} does not exist for client {client_id}")
    # Replacing the metadata is a delete followed by inserts. Two transactions doing that at once don't see each
    # other's new rows, so the second one to insert would fail on the primary key. The lock is released when the
    # transaction commits or rolls back. Only Postgres has it: SQLite allows one writer at a time anyway.
    if db.get_bind().dialect.name == "postgresql":
        await db.execute(select(func.pg_advisory_xact_lock(DBT_UPLOAD_LOCK_NAMESPACE, db_id)))


async def _store_dbt_project(db: AsyncSession, client_id: int, db_id: int, project: DbtProject) -> DbtProjectInfo:
    """Replace the dbt metadata stored for a database, without committing."""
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
    """
    await _check_database_and_lock(db=db, client_id=client_id, db_id=db_id)
    project_info = await _store_dbt_project(db=db, client_id=client_id, db_id=db_id, project=project)
    await db.commit()
    logger.info(f"Saved the dbt metadata of {len(project.relations)} relations for database {db_id}")
    return project_info


async def delete_dbt_project(db: AsyncSession, db_id: int) -> None:
    """Make the database itself the metadata source again. Tables already indexed keep their metadata."""
    await db.execute(delete(DbtRelationInfo).where(DbtRelationInfo.db_id == db_id))
    await db.execute(delete(DbtProjectInfo).where(DbtProjectInfo.db_id == db_id))
    await db.commit()


async def get_dbt_project_info(db: AsyncSession, db_id: int) -> Optional[DbtProjectInfo]:
    """The dbt project of a database, or None when the database's metadata source is the database itself."""
    result = await db.execute(select(DbtProjectInfo).filter_by(db_id=db_id))
    return result.scalar_one_or_none()


async def is_dbt_sourced(db: AsyncSession, db_id: int) -> bool:
    return await get_dbt_project_info(db=db, db_id=db_id) is not None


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


def _replaceable(current, previous) -> bool:
    """Whether a stored value may be replaced by dbt: it is empty, or it is what the previous dbt metadata set."""
    return not current or current == "None" or (previous is not None and current == previous)


def _merge_dbt_value(current, new, previous, has_new: bool):
    """The value to store, given what is stored, what dbt has now and what dbt had at the previous upload.

    A new dbt value replaces a stored one that is replaceable. When dbt no longer has a value, the stored one is
    cleared only if it is still exactly what the previous dbt metadata set: otherwise a description or a list of
    accepted values that was deleted in dbt would stay in Basejump forever. A stored value that differs from the
    previous dbt value was edited in Basejump (or its origin is unknown) and is kept.
    """
    if has_new:
        return new if _replaceable(current, previous) else current
    if current and previous is not None and current == previous:
        return None
    return current


async def apply_dbt_project_to_tables(
    db: AsyncSession,
    db_id: int,
    project: DbtProject,
    schemas: list[sch.DBSchema],
    previous_project: Optional[DbtProject] = None,
    database_name: Optional[str] = None,
) -> list[DBTables]:
    """Update the tables already indexed for a database with new dbt metadata, without contacting the warehouse.

    Only values that are empty, or that still hold what previous_project set, are replaced, so edits made in
    Basejump since the last dbt upload are kept. A description or a list of accepted values that still holds what
    previous_project set is cleared when the new project no longer has it. Returns the tables that changed, which
    then need to be indexed again (reindex_db does this from the stored tables). Columns and tables dbt describes
    but the database doesn't have are not added: indexing the database again adds new tables.
    """
    changed = await _apply_dbt_project_to_tables(
        db=db,
        db_id=db_id,
        project=project,
        schemas=schemas,
        previous_project=previous_project,
        database_name=database_name,
    )
    await db.commit()
    logger.info(f"Updated {len(changed)} indexed tables of database {db_id} with dbt metadata")
    return changed


async def _apply_dbt_project_to_tables(
    db: AsyncSession,
    db_id: int,
    project: DbtProject,
    schemas: list[sch.DBSchema],
    previous_project: Optional[DbtProject] = None,
    database_name: Optional[str] = None,
) -> list[DBTables]:
    """apply_dbt_project_to_tables without the commit, so it can share a transaction with storing the project."""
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
        if relation is None:
            return None
        db_table = by_rendered_name.get(f"{relation.schema_name}.{relation.identifier}".casefold())
        if db_table is None or not relation.matches_identifier(rendered_names[db_table.tbl_id][1]):
            return None
        return db_table

    def find_column(db_table: DBTables, name: str) -> Optional[DBTableColumns]:
        exact = [column for column in db_table.columns if column.column_name == name]
        matches = exact or [column for column in db_table.columns if column.column_name.casefold() == name.casefold()]
        return matches[0] if len(matches) == 1 else None

    changed = []
    for db_table in db_tables:
        if db_table.tbl_id not in rendered_names:
            continue
        schema_name, table_name = rendered_names[db_table.tbl_id]
        relation = project.find_relation(schema=schema_name, identifier=table_name, database=database_name)
        if relation is None:
            continue
        previous = (
            previous_project.find_relation(schema=schema_name, identifier=table_name, database=database_name)
            if previous_project
            else None
        )
        table_changed = False
        description = relation.basejump_description()
        context = _merge_dbt_value(
            current=db_table.context,
            new=description,
            previous=previous.basejump_description() if previous else None,
            has_new=bool(description),
        )
        if context != db_table.context:
            table_changed = True
            db_table.context = context
        primary_keys = [
            column.column_name for name in relation.primary_key if (column := find_column(db_table, name)) is not None
        ]
        if primary_keys and _replaceable(db_table.primary_keys, previous.primary_key if previous else None):
            table_changed |= db_table.primary_keys != primary_keys
            db_table.primary_keys = primary_keys
        foreign_keys = {foreign_key.column.casefold(): foreign_key for foreign_key in relation.foreign_keys}
        for db_column in db_table.columns:
            dbt_column = relation.get_column(db_column.column_name)
            previous_column = previous.get_column(db_column.column_name) if previous else None
            # A column dbt no longer lists has no dbt description or accepted values, the same as one it lists
            # without them, so what the previous metadata set for it is cleared as well
            column_description = dbt_column.basejump_description() if dbt_column else None
            merged_description = _merge_dbt_value(
                current=db_column.description,
                new=column_description,
                previous=previous_column.basejump_description() if previous_column else None,
                has_new=bool(column_description),
            )
            if merged_description != db_column.description:
                table_changed = True
                db_column.description = merged_description
            accepted_values = dbt_column.accepted_values if dbt_column else None
            merged_values = _merge_dbt_value(
                current=db_column.distinct_values,
                new=list(accepted_values) if accepted_values is not None else None,
                previous=previous_column.accepted_values if previous_column else None,
                has_new=accepted_values is not None,
            )
            if merged_values != db_column.distinct_values:
                table_changed = True
                db_column.distinct_values = merged_values
            if dbt_column is None:
                continue
            if dbt_column.primary_key and not db_column.primary_key:
                table_changed = True
                db_column.primary_key = True
            foreign_key = foreign_keys.get(dbt_column.name.casefold())
            target_table = stored_table_for(project.get_relation(foreign_key.to_unique_id)) if foreign_key else None
            target_column = find_column(target_table, foreign_key.to_column) if target_table and foreign_key else None
            if target_table is not None and target_column is not None and not db_column.foreign_key_table_name:
                table_changed = True
                db_column.foreign_key_table_name = target_table.table_name
                db_column.foreign_key_column_name = target_column.column_name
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
) -> list[DBTables]:
    """Store new dbt metadata for a database and apply it to the tables already indexed (see
    apply_dbt_project_to_tables). Returns the tables that changed.

    Both happen in one transaction. If the metadata were stored and the tables then failed to update, the next
    upload would compare the tables with metadata they never received, take the values the older metadata set for
    edits made in Basejump, and never update them. Raises NotFoundError when the database isn't one of the client's.
    """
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


async def get_dbt_relations(db: AsyncSession, db_id: int, unique_ids: list[str]) -> list[DbtRelation]:
    """The stored relations with the given unique IDs, without their code."""
    if not unique_ids:
        return []
    stmt = (
        select(DbtRelationInfo)
        .where(DbtRelationInfo.db_id == db_id, DbtRelationInfo.unique_id.in_(unique_ids))
        .options(*WITHOUT_CODE)
    )
    result = await db.execute(stmt)
    return [row_to_relation(row, include_code=False) for row in result.scalars().all()]
