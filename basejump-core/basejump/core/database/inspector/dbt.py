"""An inspector that describes a warehouse's tables with the metadata of a dbt project.

dbt describes the tables but does not hold them, so the warehouse's own inspector stays the authority on which
tables and columns exist and which the connection may read. This inspector asks it for those and adds what dbt
knows: descriptions, foreign keys, primary keys and accepted values, and a column's type when the warehouse
reports none. Anything dbt does not know comes
from the warehouse inspector unchanged.
"""

from typing import Optional

import sqlalchemy as sa

from basejump.core.common.config.logconfig import set_logging
from basejump.core.database.dbt.project import DbtProject, DbtRelation
from basejump.core.database.inspector.base import BaseInspector
from basejump.core.models import enums

logger = set_logging(handler_option="stream", name=__name__)


class DbtInspector(BaseInspector):
    def __init__(
        self,
        warehouse_inspector: BaseInspector,
        project: DbtProject,
        database_name: Optional[str] = None,
        schemas: Optional[list[str]] = None,
        table_names_cache: Optional[dict[str, dict[str, str]]] = None,
        database_type: Optional[enums.DatabaseType] = None,
    ):
        """
        Parameters
        ----------
        warehouse_inspector
            The inspector of the warehouse that holds the tables.
        project
            The dbt metadata.
        database_name
            The database the connection uses, to choose between dbt relations in different databases that have
            the same schema and name.
        schemas
            The rendered schema names configured on the connection. Foreign keys refer to these spellings, so that
            they match the schemas Basejump stores tables under.
        database_type
            The warehouse type of the connection. With it, a dbt relation built in another database than the
            connection's does not describe a table of the connection (see DbtRelation.is_in_database).
        table_names_cache
            Where the table names of each schema are kept once listed. An inspector lasts for one connection, so
            passing the same dictionary to each one lists a schema once for a whole indexing run instead of once
            for every table with a foreign key.
        """
        self.warehouse_inspector = warehouse_inspector
        self.project = project
        self.database_name = database_name
        self.database_type = database_type
        self.schemas = schemas or []
        self._table_names: dict[str, dict[str, str]] = table_names_cache if table_names_cache is not None else {}
        self._columns: dict[tuple[Optional[str], str], list[dict]] = {}

    @property
    def inspector(self):
        """The SQLAlchemy inspector of the warehouse, for callers that read attributes such as default_schema_name."""
        return getattr(self.warehouse_inspector, "inspector", None)

    @classmethod
    def inspect(cls, conn: sa.Connection):
        raise NotImplementedError("A DbtInspector wraps a warehouse inspector: build it with DbtInspector(...)")

    def get_table_names(
        self,
        schema: Optional[str] = None,
        include_views: bool = False,
        include_materialized_views: bool = False,
        include_partitioned_tbls: bool = False,
    ) -> list[str]:
        return self.warehouse_inspector.get_table_names(
            schema=schema,
            include_views=include_views,
            include_materialized_views=include_materialized_views,
            include_partitioned_tbls=include_partitioned_tbls,
        )

    def get_permitted_table_names(
        self,
        schema: Optional[str] = None,
        include_views: bool = False,
        include_materialized_views: bool = False,
        include_partitioned_tbls: bool = False,
    ):
        return self.warehouse_inspector.get_permitted_table_names(
            schema=schema,
            include_views=include_views,
            include_materialized_views=include_materialized_views,
            include_partitioned_tbls=include_partitioned_tbls,
        )

    def get_permitted_schema_names(self) -> list[str]:
        return self.warehouse_inspector.get_permitted_schema_names()

    def get_relation(self, table_name: str, schema: Optional[str] = None) -> Optional[DbtRelation]:
        if not schema:
            return None
        return self.project.find_relation(
            schema=schema, identifier=table_name, database=self.database_name, database_type=self.database_type
        )

    def get_table_comment(self, table_name: str, schema: Optional[str] = None) -> dict:
        relation = self.get_relation(table_name=table_name, schema=schema)
        description = relation.basejump_description() if relation else None
        if description:
            return {"text": description}
        return self.warehouse_inspector.get_table_comment(table_name=table_name, schema=schema)

    def _warehouse_columns(self, table_name: str, schema: Optional[str]) -> list[dict]:
        key = (schema, table_name)
        if key not in self._columns:
            self._columns[key] = [
                dict(column)
                for column in self.warehouse_inspector.get_columns(table_name=table_name, schema=schema) or []
            ]
        return self._columns[key]

    def _column_name_map(self, table_name: str, schema: Optional[str]) -> dict[str, str]:
        """Map dbt's spelling of each warehouse column (any case) to the warehouse's spelling."""
        names: dict[str, str] = {}
        for column in self._warehouse_columns(table_name=table_name, schema=schema):
            name = str(column["name"])
            names.setdefault(name, name)
            names.setdefault(name.casefold(), name)
        return names

    def get_columns(self, table_name: str, schema: Optional[str] = None) -> list[dict]:
        """The warehouse's columns, described with dbt's metadata.

        Columns that dbt documents but the warehouse doesn't have are left out, since they can't be queried. If
        the warehouse lists no columns at all, dbt's columns are used.
        """
        relation = self.get_relation(table_name=table_name, schema=schema)
        warehouse_columns = self._warehouse_columns(table_name=table_name, schema=schema)
        if relation is None:
            return warehouse_columns
        if not warehouse_columns:
            return [
                {
                    "name": column.name,
                    "type": column.data_type or "UNKNOWN",
                    "comment": column.basejump_description(),
                }
                for column in relation.columns
            ]
        columns = []
        for warehouse_column in warehouse_columns:
            column = dict(warehouse_column)
            dbt_column = relation.get_column(str(column["name"]))
            if dbt_column is not None:
                description = dbt_column.basejump_description()
                if description:
                    column["comment"] = description
                # The warehouse's type is the one queries run against, and the WHERE clause check reads it to
                # decide which columns hold text, so dbt's type is used only when the warehouse reports none
                warehouse_type = column.get("type")
                if dbt_column.data_type and (warehouse_type is None or isinstance(warehouse_type, sa.types.NullType)):
                    column["type"] = dbt_column.data_type
            columns.append(column)
        return columns

    def _referred_table(self, relation: DbtRelation) -> Optional[tuple[str, str]]:
        """The schema and table name under which the warehouse lists a dbt relation, if it lists it."""
        schema = next(
            (configured for configured in self.schemas if configured.casefold() == relation.schema_name.casefold()),
            relation.schema_name,
        )
        if schema not in self._table_names:
            try:
                table_names = self.warehouse_inspector.get_table_names(
                    schema=schema, include_views=True, include_materialized_views=True
                )
            except Exception as e:
                logger.warning(f"Couldn't list the tables of schema {schema} for dbt foreign keys: {e}")
                table_names = []
            self._table_names[schema] = {}
            for name in table_names:
                self._table_names[schema].setdefault(str(name), str(name))
                self._table_names[schema].setdefault(str(name).casefold(), str(name))
        table_names_map = self._table_names[schema]
        table_name = table_names_map.get(relation.identifier) or table_names_map.get(relation.identifier.casefold())
        if (
            table_name is None
            or not relation.matches_identifier(table_name)
            or not relation.is_in_database(self.database_name, self.database_type)
        ):
            return None
        return schema, table_name

    def get_foreign_keys(self, table_name: str, schema: Optional[str] = None) -> list[dict]:
        """The warehouse's foreign keys, plus those from dbt relationships tests and constraints.

        A dbt foreign key is kept only when both of its columns and the table it refers to exist in the warehouse.
        """
        foreign_keys = [
            dict(foreign_key)
            for foreign_key in self.warehouse_inspector.get_foreign_keys(table_name=table_name, schema=schema) or []
        ]
        relation = self.get_relation(table_name=table_name, schema=schema)
        if relation is None:
            return foreign_keys
        constrained = {
            str(column).casefold() for foreign_key in foreign_keys for column in foreign_key["constrained_columns"]
        }
        column_names = self._column_name_map(table_name=table_name, schema=schema)
        for dbt_foreign_key in relation.foreign_keys:
            column_name = column_names.get(dbt_foreign_key.column) or column_names.get(
                dbt_foreign_key.column.casefold()
            )
            if column_name is None or column_name.casefold() in constrained:
                continue
            target = self.project.get_relation(dbt_foreign_key.to_unique_id)
            referred = self._referred_table(target) if target else None
            if target is None or referred is None:
                continue
            referred_schema, referred_table = referred
            referred_columns = self._column_name_map(table_name=referred_table, schema=referred_schema)
            referred_column = referred_columns.get(dbt_foreign_key.to_column) or referred_columns.get(
                dbt_foreign_key.to_column.casefold()
            )
            if referred_column is None:
                continue
            foreign_keys.append(
                {
                    "name": None,
                    "constrained_columns": [column_name],
                    "referred_schema": referred_schema,
                    "referred_table": referred_table,
                    "referred_columns": [referred_column],
                }
            )
            constrained.add(column_name.casefold())
        return foreign_keys

    def get_pk_constraint(self, table_name: str, schema: Optional[str] = None) -> dict:
        relation = self.get_relation(table_name=table_name, schema=schema)
        if relation is not None and relation.primary_key:
            column_names = self._column_name_map(table_name=table_name, schema=schema)
            columns = [column_names.get(name) or column_names.get(name.casefold()) for name in relation.primary_key]
            if all(columns):
                return {"constrained_columns": columns, "name": None}
        return self.warehouse_inspector.get_pk_constraint(table_name=table_name, schema=schema)

    def get_column_accepted_values(self, table_name: str, schema: Optional[str] = None) -> dict[str, list[str]]:
        relation = self.get_relation(table_name=table_name, schema=schema)
        if relation is None:
            return self.warehouse_inspector.get_column_accepted_values(table_name=table_name, schema=schema)
        column_names = self._column_name_map(table_name=table_name, schema=schema)
        accepted_values = {}
        for column in relation.columns:
            warehouse_name = column_names.get(column.name) or column_names.get(column.name.casefold())
            if warehouse_name is not None and column.accepted_values is not None:
                accepted_values[warehouse_name] = list(column.accepted_values)
        return accepted_values
