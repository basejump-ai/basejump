"""The metadata Basejump keeps from a dbt project, for the relations (tables and views) that dbt describes.

A DbtProject is built from dbt's artifacts by basejump.core.database.dbt.reader. It holds no reference to the
artifacts themselves, so it can be stored with the database (see crud_dbt) and used again for a reindex, or by the
dbt code tool at chat time, without the manifest.
"""

from collections import defaultdict
from typing import Optional

from pydantic import BaseModel, Field, PrivateAttr

from basejump.core.common.config.logconfig import set_logging
from basejump.core.models import enums

logger = set_logging(handler_option="stream", name=__name__)

# The dbt resource types that are tables or views in the warehouse
RELATION_RESOURCE_TYPES = ("model", "seed", "snapshot", "source")
# When a source and a node resolve to the same relation, the node is preferred since it has the code
RESOURCE_TYPE_PREFERENCE = {"model": 0, "snapshot": 1, "seed": 2, "source": 3}
# The warehouses where the database a connection names is the database dbt records for a relation, so the two can
# be compared. Elsewhere they differ: dbt's database is the data catalog on Athena, and dbt has none on MySQL.
DATABASE_COMPARABLE_TYPES = (
    enums.DatabaseType.POSTGRES,
    enums.DatabaseType.REDSHIFT,
    enums.DatabaseType.SNOWFLAKE,
    enums.DatabaseType.SQL_SERVER,
)


def is_case_insensitive_identifier(identifier: str) -> bool:
    """Whether an identifier reads the same in any case once a warehouse folds it (all lower or all upper case)."""
    return identifier.islower() or identifier.isupper() or not any(char.isalpha() for char in identifier)


class DbtForeignKey(BaseModel):
    """A column that refers to a column of another relation, from a relationships test or a model constraint."""

    column: str = Field(description="The column of this relation, as dbt names it.")
    to_unique_id: str = Field(description="The unique ID of the relation referred to.")
    to_column: str = Field(description="The column referred to, as dbt names it.")
    origin: str = Field(description="Where dbt declares it: a relationships test or a foreign key constraint.")


class DbtColumn(BaseModel):
    name: str
    description: Optional[str] = None
    data_type: Optional[str] = Field(
        default=None, description="The type from the YAML data_type, else catalog.json, else the seed column_types."
    )
    accepted_values: Optional[list[str]] = Field(
        default=None,
        description="Every value the column can hold, from enforced accepted values tests. None when unknown.",
    )
    primary_key: bool = False
    notes: list[str] = Field(
        default_factory=list, description="Short sentences for the LLM from other tests and constraints."
    )
    meta: dict = Field(default_factory=dict)

    def basejump_description(self) -> Optional[str]:
        """The column description to index: the dbt description followed by the notes from tests and constraints."""
        parts = [self.description.strip()] if self.description and self.description.strip() else []
        parts += self.notes
        return " ".join(parts) or None


class DbtRelation(BaseModel):
    """A dbt model, seed, snapshot or source that exists as a table or view in the warehouse."""

    unique_id: str
    resource_type: str
    name: str
    package_name: Optional[str] = None
    database: Optional[str] = None
    schema_name: str
    identifier: str = Field(description="The table or view name in the warehouse (dbt's alias or identifier).")
    identifier_quoted: bool = Field(
        default=False, description="Whether dbt quotes the identifier, which makes a mixed case name case sensitive."
    )
    relation_name: Optional[str] = None
    description: Optional[str] = None
    materialization: Optional[str] = None
    language: Optional[str] = None
    original_file_path: Optional[str] = None
    raw_code: Optional[str] = None
    compiled_code: Optional[str] = None
    tags: list[str] = Field(default_factory=list)
    meta: dict = Field(default_factory=dict)
    depends_on: list[str] = Field(
        default_factory=list,
        description="Unique IDs of the upstream relations. Ephemeral models are replaced by their own upstreams.",
    )
    ephemeral_upstreams: list[str] = Field(
        default_factory=list, description="Names of the ephemeral models this relation selects from."
    )
    columns: list[DbtColumn] = Field(default_factory=list)
    foreign_keys: list[DbtForeignKey] = Field(default_factory=list)
    primary_key: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list, description="Short sentences for the LLM about the whole table.")

    def basejump_description(self) -> Optional[str]:
        """The table description to index: the dbt description followed by the notes about the table."""
        parts = [self.description.strip()] if self.description and self.description.strip() else []
        parts += self.notes
        return " ".join(parts) or None

    def get_column(self, name: str) -> Optional[DbtColumn]:
        """Find a column by name, exactly first and then ignoring case."""
        for column in self.columns:
            if column.name == name:
                return column
        matches = [column for column in self.columns if column.name.casefold() == name.casefold()]
        return matches[0] if len(matches) == 1 else None

    def is_in_database(self, database: Optional[str], database_type: Optional[enums.DatabaseType] = None) -> bool:
        """Whether this relation is in the database a connection uses, as far as that can be told.

        It is not when both databases are known, the warehouse is one where they can be compared (see
        DATABASE_COMPARABLE_TYPES) and they differ. A table of the connection with the same schema and name as
        such a relation is another table, so dbt's metadata and code for the relation don't describe it.
        """
        if not database or not self.database or database_type not in DATABASE_COMPARABLE_TYPES:
            return True
        return self.database.casefold() == database.casefold()

    def matches_identifier(self, identifier: str) -> bool:
        """Whether a warehouse table name is this relation's identifier.

        Warehouses fold unquoted names to one case (Snowflake to upper, Postgres to lower) and SQLAlchemy reports
        such names in lower case, so names are compared ignoring case. The exception is a quoted mixed case
        identifier, which only the exact name matches.
        """
        if identifier == self.identifier:
            return True
        if self.identifier_quoted and not is_case_insensitive_identifier(self.identifier):
            return False
        return identifier.casefold() == self.identifier.casefold()


class DbtProject(BaseModel):
    project_name: Optional[str] = None
    dbt_version: Optional[str] = None
    manifest_schema_version: int
    adapter_type: Optional[str] = None
    generated_at: Optional[str] = None
    invocation_id: Optional[str] = None
    has_catalog: bool = False
    relations: list[DbtRelation] = Field(default_factory=list)
    stats: dict[str, int] = Field(
        default_factory=dict, description="Counts of what was read and what was skipped, for reporting."
    )

    # Positions in relations, so the lookups stay right in a copy of the project
    _by_unique_id: dict[str, int] = PrivateAttr(default_factory=dict)
    _by_name: dict[tuple[str, str], list[int]] = PrivateAttr(default_factory=dict)
    _indexed_count: Optional[int] = PrivateAttr(default=None)

    def _lookups(self) -> tuple[dict[str, int], dict[tuple[str, str], list[int]]]:
        if self._indexed_count != len(self.relations):
            self._by_unique_id = {relation.unique_id: index for index, relation in enumerate(self.relations)}
            by_name: dict[tuple[str, str], list[int]] = defaultdict(list)
            for index, relation in enumerate(self.relations):
                by_name[(relation.schema_name.casefold(), relation.identifier.casefold())].append(index)
            self._by_name = dict(by_name)
            self._indexed_count = len(self.relations)
        return self._by_unique_id, self._by_name

    def get_relation(self, unique_id: str) -> Optional[DbtRelation]:
        index = self._lookups()[0].get(unique_id)
        return self.relations[index] if index is not None else None

    def find_relation(
        self,
        schema: str,
        identifier: str,
        database: Optional[str] = None,
        database_type: Optional[enums.DatabaseType] = None,
    ) -> Optional[DbtRelation]:
        """Find the relation dbt builds or reads at schema.identifier in the warehouse.

        Schema and identifier are matched as described in DbtRelation.matches_identifier. database is the database
        of the connection. With database_type, a relation that dbt builds in another database is not a match (see
        DbtRelation.is_in_database). When relations in more than one database still match, the one in the given
        database is chosen, and none is returned if that does not settle it.
        """
        positions = self._lookups()[1].get((schema.casefold(), identifier.casefold()), [])
        candidates = [
            self.relations[index]
            for index in positions
            if self.relations[index].matches_identifier(identifier)
            and self.relations[index].is_in_database(database, database_type)
        ]
        exact = [relation for relation in candidates if relation.identifier == identifier]
        if exact and len(candidates) > len(exact):
            # A table whose name differs from another only by case is the one spelled the same way
            candidates = exact
        if len(candidates) > 1 and database:
            in_database = [
                relation
                for relation in candidates
                if relation.database is None or relation.database.casefold() == database.casefold()
            ]
            candidates = in_database or candidates
        if len(candidates) > 1:
            # A source and the model built from it can't share a relation, but a node and a source can describe
            # the same table (a source over a seed, for example): prefer the node, which has the code
            best = min(RESOURCE_TYPE_PREFERENCE.get(relation.resource_type, 9) for relation in candidates)
            candidates = [
                relation for relation in candidates if RESOURCE_TYPE_PREFERENCE.get(relation.resource_type, 9) == best
            ]
        if len(candidates) > 1:
            logger.warning(f"More than one dbt relation matches {schema}.{identifier}, so none is used")
            return None
        return candidates[0] if candidates else None

    def summary(self) -> dict[str, int]:
        """Counts that describe how much of the project maps onto Basejump's tables and columns."""
        counts: dict[str, int] = defaultdict(int)
        for relation in self.relations:
            counts["relations"] += 1
            counts[f"{relation.resource_type}s"] += 1
            counts["relations_with_description"] += bool(relation.description and relation.description.strip())
            counts["relations_with_code"] += bool(relation.raw_code and relation.raw_code.strip())
            counts["relations_with_compiled_code"] += bool(relation.compiled_code)
            counts["relations_with_primary_key"] += bool(relation.primary_key)
            counts["relations_with_notes"] += bool(relation.notes)
            counts["foreign_keys"] += len(relation.foreign_keys)
            for column in relation.columns:
                counts["columns"] += 1
                counts["columns_with_description"] += bool(column.description and column.description.strip())
                counts["columns_with_data_type"] += bool(column.data_type)
                counts["columns_with_accepted_values"] += column.accepted_values is not None
                counts["columns_with_notes"] += bool(column.notes)
        return dict(counts)
