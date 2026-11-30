"""Check the SQL the LLM writes with sql-guardrails, against the tables and columns Basejump has indexed.

Basejump supplies what the library cannot know: the schema of the connection (from the index, with jinja schema
names rendered and ignored tables and columns left out) and the values of the columns that WHERE clause literals
are compared with, fetched from the client database.

The library asks for values through a synchronous callback, while the client database is queried asynchronously.
So values are fetched up front: a first validation records which columns and predicates need values, those are
fetched asynchronously, and a second validation reads them from that cache.
"""

from collections.abc import Awaitable, Callable
from typing import Optional

from sql_guardrails import (
    CheckResult,
    Column,
    Predicate,
    Schema,
    SourceColumn,
    Table,
    fuzzy_pattern,
    validate_sql,
)
from sql_guardrails.quoting import exact_spelling
from sql_guardrails.validate import ValueSearch
from sqlalchemy.ext.asyncio import AsyncSession
from sqlglot import exp

from basejump.core.common.config.logconfig import set_logging
from basejump.core.database import utils as db_utils
from basejump.core.database.client.query import ClientQueryRunner
from basejump.core.database.crud import crud_table
from basejump.core.database.manager import TableManager
from basejump.core.models import errors
from basejump.core.models import schemas as sch

logger = set_logging(handler_option="stream", name=__name__)

# The most values a search for the values matching a filter returns. With more, the column is not checked.
MAX_MATCHING_VALUES = 100_000
# When no value resembles a filter, this many of the column's values are shown so the LLM can see their format
SAMPLE_VALUE_CT = 50


async def build_schema(db: AsyncSession, conn_id: int, schemas: list[sch.DBSchema]) -> Schema:
    """The tables and columns of a connection that SQL may use.

    Ignored tables and columns are left out, so a query using them is told they do not exist. A column marked
    quoted only matches its exact spelling. Values stored for a column in the index are its complete set of values.
    """
    rows = await crud_table.get_all_columns(db=db, conn_id=conn_id)
    if not rows:
        raise ValueError("Missing column information in the database.")
    rendered_names: dict[str, str] = {}
    tables: dict[str, list[Column]] = {}
    for row in rows:
        if row.table_ignore:
            continue
        if row.table_name not in rendered_names:
            rendered_names[row.table_name] = await TableManager.arender_query_jinja(
                jinja_str=row.table_name, schemas=schemas
            )
        columns = tables.setdefault(rendered_names[row.table_name], [])
        if row.ignore:
            continue
        columns.append(
            Column(
                name=row.column_name,
                type=row.column_type,
                values=tuple(row.distinct_values) if row.distinct_values else None,
                # Otherwise sql-guardrails infers it from the spelling where the dialect makes that safe
                case_sensitive=True if row.quoted else None,
            )
        )
    return Schema(tables=tuple(_table(name, columns) for name, columns in tables.items()))


def _table(full_table_name: str, columns: list[Column]) -> Table:
    *qualifiers, name = full_table_name.split(".")
    return Table(
        name=name,
        columns=tuple(columns),
        schema=qualifiers[-1] if qualifiers else None,
        database=qualifiers[-2] if len(qualifiers) > 1 else None,
    )


class SQLGuardrails:
    def __init__(
        self,
        db: AsyncSession,
        sqlglot_dialect: str,
        conn_id: int,
        schemas: list[sch.DBSchema],
        conn_params: sch.SQLDBSchema,
        verbose: bool = False,
    ):
        self.db = db
        self.sqlglot_dialect = sqlglot_dialect
        self.conn_id = conn_id
        self.schemas = schemas
        self.conn_params = conn_params
        self.verbose = verbose
        self._schema: Optional[Schema] = None

    async def get_schema(self) -> Schema:
        if self._schema is None:
            self._schema = await build_schema(db=self.db, conn_id=self.conn_id, schemas=self.schemas)
        return self._schema

    async def check(self, sql_query: str) -> CheckResult:
        """Check the tables and columns of the query, and that it names its columns instead of using *.

        Filter values are not checked here (see verify_filter_values). When the result is ok, its corrected_sql is
        the query with the names the database only finds spelled exactly quoted.
        """
        schema = await self.get_schema()
        return validate_sql(sql_query, self.sqlglot_dialect, schema, reject_star=True, check_values=False)

    async def verify_filter_values(
        self, sql_query: str, before_fetch: Optional[Callable[[], Awaitable[None]]] = None
    ) -> Optional[str]:
        """Return feedback for the LLM if a string literal the query compares a column with is not one of the
        column's values in the database, or None.

        before_fetch is awaited once before values are fetched from the client database. Raises
        errors.UnverifiedColumns when the values cannot be fetched.
        """
        schema = await self.get_schema()
        requests: list[tuple[SourceColumn, Predicate]] = []

        def record(column: SourceColumn, predicate: Predicate) -> None:
            requests.append((column, predicate))
            return None

        result = self._validate_values(sql_query, schema, record)
        if requests:
            if before_fetch is not None:
                await before_fetch()
            found: dict[tuple[SourceColumn, Predicate], Optional[list]] = {}
            for column, predicate in dict.fromkeys(requests):
                try:
                    found[(column, predicate)] = await self._search_values(schema, column, predicate)
                except errors.UnverifiedColumns:
                    raise
                except Exception as e:
                    logger.warning(f"Fetching the values of {column.qualified_name} failed: {e}")
                    raise errors.UnverifiedColumns("Column verification failed") from e
            result = self._validate_values(sql_query, schema, lambda column, predicate: found.get((column, predicate)))
        if result.ok:
            return None
        return result.feedback(include_warnings=False)

    def _validate_values(self, sql_query: str, schema: Schema, value_search: ValueSearch) -> CheckResult:
        return validate_sql(sql_query, self.sqlglot_dialect, schema, value_search=value_search, auto_quote=False)

    def _identifier(self, name: str, case_sensitive: Optional[bool], is_table: bool) -> exp.Identifier:
        identifier = exp.to_identifier(name)  # quoted when the name cannot be written without quotes
        if exact_spelling(name, case_sensitive, self.sqlglot_dialect, is_table):
            identifier.set("quoted", True)
        return identifier

    async def _search_values(self, schema: Schema, column: SourceColumn, predicate: Predicate) -> Optional[list]:
        """The values of the column that could match the literals of the predicate, or, when none could, a sample
        of its values. None when there are too many matches to be sure all are listed."""
        table = schema.table(column.table, schema=column.schema, database=column.database)
        schema_column = table.column(column.column) if table is not None else None
        if table is None or schema_column is None:
            return None
        column_expr = exp.column(self._identifier(schema_column.name, schema_column.case_sensitive, is_table=False))
        table_expr = exp.table_(
            self._identifier(table.name, table.case_sensitive, is_table=True),
            db=self._identifier(table.schema, None, is_table=True) if table.schema else None,
            catalog=self._identifier(table.database, None, is_table=True) if table.database else None,
        )
        # A stored value equal to a literal, or matched by it as a LIKE pattern, is found by its fuzzy pattern
        matches_a_literal = exp.or_(
            *[
                exp.Lower(this=column_expr.copy()).like(exp.Literal.string(fuzzy_pattern(literal)))
                for literal in dict.fromkeys(predicate.string_values)
            ]
        )
        values_query = exp.select(column_expr).distinct().from_(table_expr)
        values = await self._run(values_query.where(matches_a_literal).limit(MAX_MATCHING_VALUES + 1))
        if len(values) > MAX_MATCHING_VALUES:
            logger.warning("Too many values of %s match the filter to verify it", column.qualified_name)
            return None
        if not values:
            values = await self._run(values_query.limit(SAMPLE_VALUE_CT))
        if not any(value is not None for value in values):
            logger.warning("No values found to verify the filter of %s against", column.qualified_name)
            raise errors.UnverifiedColumns("No values found to verify the filter against")
        return values

    async def _run(self, query: exp.Query) -> list:
        sql_query = query.sql(dialect=self.sqlglot_dialect)
        logger.info("Fetching filter values: %s", sql_query)
        async with ClientQueryRunner(client_conn_params=self.conn_params, sql_query=sql_query) as query_runner:
            query_result = await query_runner.arun_client_query()
        return db_utils.get_query_column_values(query_result=query_result)
