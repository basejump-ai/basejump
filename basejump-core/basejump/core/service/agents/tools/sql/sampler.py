from typing import Optional

import pandas as pd
from sql_guardrails import AnalysisError, QueryLineage, SourceColumn, analyze_lineage
from sql_guardrails.lineage import Usage
from sqlglot import parse_one

from basejump.core.common.config.logconfig import set_logging
from basejump.core.database import utils as db_utils
from basejump.core.database.client.query import ClientQueryRunner
from basejump.core.models import schemas as sch

logger = set_logging(handler_option="stream", name=__name__)


def format_sample_value(value) -> str:
    """Show a database value to the LLM, with NULLs written as NULL instead of None or nan."""
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return "NULL"
    return str(value)


def to_db_column(column: SourceColumn) -> sch.DBColumn:
    return sch.DBColumn(column_name=column.column, table_name=column.table, schema_name=column.schema)


class SQLSampler:
    def __init__(self, sqlglot_dialect: str, conn_params: sch.SQLDBSchema, verbose: bool = False):
        self.sqlglot_dialect = sqlglot_dialect
        self.conn_params = conn_params
        self.verbose = verbose

    def _get_lineage(self, sql_query: str) -> Optional[QueryLineage]:
        try:
            return analyze_lineage(sql_query, self.sqlglot_dialect)
        except AnalysisError as e:
            logger.warning("Could not find the columns of the SQL query for sample values: %s", e.reason)
            return None

    def get_query_columns(self, sql_query: str) -> list[sch.DBColumn]:
        """Every table column the query reads"""
        lineage = self._get_lineage(sql_query)
        if lineage is None:
            return []
        return [to_db_column(column) for column in lineage.source_columns()]

    def get_where_clause_columns(self, sql_query: str) -> list[sch.DBColumn]:
        """The table columns the WHERE clauses of the query read"""
        lineage = self._get_lineage(sql_query)
        if lineage is None:
            return []
        sources: dict[str, SourceColumn] = {}
        for reference in lineage.columns:
            if reference.usage is Usage.WHERE:
                for source in reference.sources:
                    sources.setdefault(source.qualified_name.casefold(), source)
        return [to_db_column(column) for column in sources.values()]

    async def get_select_sample_values(self, sql_query: str) -> tuple[Optional[list[str]], Optional[str]]:
        """Get sample values for the LLM"""
        logger.info("Here is the SQL query to parse: %s", sql_query)
        columns_base = self.get_query_columns(sql_query)
        if not columns_base:
            return None, None
        columns = [db_utils.get_column_str(column) for column in columns_base]
        col_samples = await self.get_column_sample_values(columns=columns_base)
        return columns, col_samples

    async def get_column_sample_values(self, columns: list[sch.DBColumn]) -> str:
        """Find example values from the where clause to improve accuracy"""
        # TODO: This is a temporary placeholder until the sample values can be added as part of the initial indexing
        # Determine if there is a where clause in the SQL query
        # Get all tables for each column in a dictionary and the column names
        cols_by_table: dict[str, list[sch.DBColumn]] = {}
        for column in columns:
            table_name = db_utils.get_table_name_from_column(column=column)
            table_cols = cols_by_table.setdefault(table_name, [])
            if column.column_name not in [table_col.column_name for table_col in table_cols]:
                table_cols.append(column)
        # Construct and run the queries
        col_examples = {}
        for table, table_cols in cols_by_table.items():
            cols_str = ",".join([table_col.column_name for table_col in table_cols])
            query = f"SELECT {cols_str} FROM {table}"
            logger.info("SQL query for samples: %s", query)
            # Add a LIMIT using SQLglot
            ast = parse_one(query, dialect=self.sqlglot_dialect)
            limited_ast = ast.limit(5)  # type: ignore
            limited_query = limited_ast.sql(dialect=self.sqlglot_dialect)
            # Run the SQL query
            async with ClientQueryRunner(client_conn_params=self.conn_params, sql_query=limited_query) as query_runner:
                query_result = await query_runner.arun_client_query()
            result_col_ct = len(query_result.output_df.columns)
            if result_col_ct == 0:
                # The table has no rows, so there is nothing to show
                continue
            if result_col_ct != len(table_cols):
                logger.warning(
                    "Skipping sample values, the sample query returned the wrong number of columns: %s",
                    f"{table} returned {result_col_ct} instead of {len(table_cols)}",
                )
                continue
            # The result columns come back in the order they were selected, so they are matched by position.
            # Matching by name is not reliable: databases change the case of unquoted names.
            for column_index, table_col in enumerate(table_cols):
                col_values = db_utils.get_query_column_values(query_result=query_result, column_index=column_index)
                stringified_values = ", ".join([format_sample_value(value=val) for val in col_values])
                col_examples[f"{table}.{table_col.column_name}"] = stringified_values
        final_example_str = ""
        for column_str, values in col_examples.items():
            final_example_str += f"""\
    Column: {column_str}
    Values: {values}\n\n"""
        return final_example_str

    async def get_where_clause_sample_values(self, sql_query: str) -> Optional[str]:
        """Get sample values for the LLM

        Notes
        -----
        This is the fallback for SQLGuardrails.verify_filter_values since both are providing
        guidance on how to correct the SQL query, but the distinct values approach is preferred
        since it will result in enforced correct filters as opposed to suggesting them like the
        sample values does. However, the sample values is more performant since it's not running
        a distinct to get values in the database.
        """
        columns = self.get_where_clause_columns(sql_query)
        if not columns:
            return None
        col_samples = await self.get_column_sample_values(columns=columns)
        col_samples_prefix = "Here are a few values from the first few rows for columns used in the WHERE clause \
    in your SQL query:\n\n"
        return col_samples_prefix + col_samples
