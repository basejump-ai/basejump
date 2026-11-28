"""CRUD functions for the dbt metadata of a database, which make a database's metadata source dbt"""

from typing import Optional

from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from basejump.core.common.config.logconfig import set_logging
from basejump.core.database import utils as db_utils
from basejump.core.database.crud import crud_table
from basejump.core.database.dbt.project import DbtProject, DbtRelation
from basejump.core.database.manager import TableManager
from basejump.core.models import schemas as sch
from basejump.core.models.models import (
    DBTableColumns,
    DBTables,
    DbtProjectInfo,
    DbtRelationInfo,
)

logger = set_logging(handler_option="stream", name=__name__)

# Stored in their own columns instead of in details
CODE_FIELDS = {"raw_code", "compiled_code"}
KEY_FIELDS = {"unique_id", "resource_type", "database", "schema_name", "identifier"}


def relation_to_row(client_id: int, db_id: int, relation: DbtRelation) -> DbtRelationInfo:
    return DbtRelationInfo(
        client_id=client_id,
        db_id=db_id,
        unique_id=relation.unique_id,
        resource_type=relation.resource_type,
        database_name=relation.database,
        schema_name=relation.schema_name,
        identifier=relation.identifier,
        raw_code=relation.raw_code,
        compiled_code=relation.compiled_code,
        details=relation.model_dump(mode="json", exclude=CODE_FIELDS | KEY_FIELDS),
    )


def row_to_relation(row: DbtRelationInfo, include_code: bool = True) -> DbtRelation:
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


async def save_dbt_project(db: AsyncSession, client_id: int, db_id: int, project: DbtProject) -> DbtProjectInfo:
    """Make dbt the metadata source of a database, replacing any dbt metadata stored for it before.

    The tables already indexed keep their metadata until the database is indexed again, or until
    apply_dbt_project_to_tables updates them.
    """
    await db.execute(delete(DbtRelationInfo).where(DbtRelationInfo.db_id == db_id))
    await db.execute(delete(DbtProjectInfo).where(DbtProjectInfo.db_id == db_id))
    project_info = DbtProjectInfo(
        client_id=client_id,
        db_id=db_id,
        project_name=project.project_name,
        dbt_version=project.dbt_version,
        manifest_schema_version=project.manifest_schema_version,
        adapter_type=project.adapter_type,
        generated_at=project.generated_at,
        invocation_id=project.invocation_id,
        has_catalog=project.has_catalog,
        stats=project.stats,
    )
    db.add(project_info)
    db.add_all(
        [relation_to_row(client_id=client_id, db_id=db_id, relation=relation) for relation in project.relations]
    )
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
    result = await db.execute(select(DbtRelationInfo).filter_by(db_id=db_id).order_by(DbtRelationInfo.unique_id))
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
    Basejump since the last dbt upload are kept. Returns the tables that changed, which then need to be indexed
    again (reindex_db does this from the stored tables). Columns and tables dbt describes but the database doesn't
    have are not added: indexing the database again adds new tables.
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
        if description and _replaceable(db_table.context, previous.basejump_description() if previous else None):
            table_changed |= db_table.context != description
            db_table.context = description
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
            if dbt_column is None:
                continue
            column_description = dbt_column.basejump_description()
            if column_description and _replaceable(
                db_column.description, previous_column.basejump_description() if previous_column else None
            ):
                table_changed |= db_column.description != column_description
                db_column.description = column_description
            if dbt_column.accepted_values is not None and _replaceable(
                db_column.distinct_values, previous_column.accepted_values if previous_column else None
            ):
                table_changed |= db_column.distinct_values != dbt_column.accepted_values
                db_column.distinct_values = list(dbt_column.accepted_values)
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
    await db.commit()
    logger.info(f"Updated {len(changed)} indexed tables of database {db_id} with dbt metadata")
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
    apply_dbt_project_to_tables). Returns the tables that changed."""
    previous_project = await get_dbt_project(db=db, db_id=db_id)
    await save_dbt_project(db=db, client_id=client_id, db_id=db_id, project=project)
    return await apply_dbt_project_to_tables(
        db=db,
        db_id=db_id,
        project=project,
        schemas=schemas,
        previous_project=previous_project,
        database_name=database_name,
    )


async def get_dbt_relations(db: AsyncSession, db_id: int, unique_ids: list[str]) -> list[DbtRelation]:
    """The stored relations with the given unique IDs, without their code."""
    if not unique_ids:
        return []
    stmt = select(DbtRelationInfo).where(DbtRelationInfo.db_id == db_id, DbtRelationInfo.unique_id.in_(unique_ids))
    result = await db.execute(stmt)
    return [row_to_relation(row, include_code=False) for row in result.scalars().all()]
