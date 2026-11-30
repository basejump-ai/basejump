"""Compare two SQL queries, to tell whether a query reuses one the LLM ran before or one from the semantic cache.

This is not a check of the query itself (that is sql-guardrails, see ``guardrails.py``), only a similarity label.
"""

import re
from typing import Optional

from sqlglot import diff
from sqlglot import errors as sqlglot_errors
from sqlglot import exp, parse_one
from sqlglot.dialects.dialect import DialectType
from sqlglot.diff import Keep, Move

from basejump.core.common.config.logconfig import set_logging
from basejump.core.models import enums
from basejump.core.models import schemas as sch

logger = set_logging(handler_option="stream", name=__name__)


def standardize_aliases(tree: exp.Expr) -> exp.Expr:
    """Rename every column and table alias in a parsed query to the same name, so aliases do not count as
    differences."""
    olda = []
    oldt = []
    for a in tree.find_all(exp.Alias):
        olda.append(a.alias)

    for t in tree.find_all(exp.TableAlias):
        oldt.append(t.this.this)

    for i in tree.find_all(exp.Identifier):
        if i.this in olda:
            new = i.args
            new["this"] = "alias"
            i.replace(exp.Identifier(**new))
        if i.this in oldt:
            new = i.args
            new["this"] = "tblalias"
            i.replace(exp.Identifier(**new))
    return tree


def remove_where_clauses(ast: exp.Expr) -> None:
    """Remove the WHERE clause of every SELECT in a parsed query"""
    for node in ast.find_all(exp.Select):
        if node.args.get("where"):
            del node.args["where"]


def get_full_table_name(query: str, table_name: str) -> Optional[str]:
    """Find schema.table_name after FROM or INNER JOIN in the query text"""
    escaped_table = re.escape(table_name)
    pattern = r"\b(?:FROM|INNER JOIN)\s+(\w+\." + escaped_table + r")\b"
    match = re.search(pattern, query, re.IGNORECASE)
    return match.group(1) if match else None


# TODO: Update all inputs to compare SQL queries to have the dialect derived from the connection params
# using the result_conn_id
# GHI: https://github.com/Basejump-AI/Basejump/issues/1301
def compare_sql_queries(
    sql_source: str, sql_target: str, dialect: Optional[DialectType] = None
) -> enums.SQLSimilarityLabel:
    """Compares two SQL queries to each other and gives them a label"""

    # TODO: Use the sqlglot optimize function on the queries to produce a more efficient and accurate diff
    # This will also help the AI compare between them
    std_source = standardize_aliases(parse_one(sql_source, dialect=dialect))
    std_target = standardize_aliases(parse_one(sql_target, dialect=dialect))
    sql_diffs = diff(std_source, std_target)
    if all(isinstance(item, Keep) for item in sql_diffs):
        return enums.SQLSimilarityLabel.IDENTICAL

    if all(isinstance(item, (Keep, Move)) for item in sql_diffs):
        return enums.SQLSimilarityLabel.EQUIVALENT

    parsed_source = parse_one(sql_source, dialect=dialect)
    parsed_target = parse_one(sql_target, dialect=dialect)
    source_tables = {table.name for table in parsed_source.find_all(exp.Table)}
    target_tables = {table.name for table in parsed_target.find_all(exp.Table)}

    if source_tables & target_tables:
        # If there are intersecting tables then they are similar
        return enums.SQLSimilarityLabel.SIMILAR

    return enums.SQLSimilarityLabel.DIFFERENT


def remove_jinjafied_schemas(query: str, schemas: list[sch.DBSchema], dialect: Optional[DialectType]) -> str:
    """Replace tables with schemas that are jinjafied with just the table name"""
    parsed_query = parse_one(query, dialect=dialect)
    tables = {table.name for table in parsed_query.find_all(exp.Table)}
    tables_to_update = {}
    for table in tables:
        full_table_name = get_full_table_name(query=query, table_name=table)
        add_table = False
        split_tbl_nm = full_table_name.split(".")  # type: ignore[union-attr]
        if len(split_tbl_nm) == 1:
            continue
        for schema in schemas:
            if schema.jinja_values:
                # Get the jinja table name without jinja
                name_no_jinja = [item for item in re.split(r"\{\{.*?\}\}", schema.schema_nm) if item]
                for item in name_no_jinja:
                    if item in full_table_name:  # type: ignore[operator]
                        add_table = True
                    else:
                        add_table = False
        # Remove the jinjafied portion of the value
        tbl_schema = split_tbl_nm[0]
        re_pattern = re.sub(r"\{\{.*?\}\}", "(.+)", schema.schema_nm)
        if not bool(re.match(f"^{re_pattern}$", tbl_schema)):
            logger.debug("Pattern did not match. Setting add_table to False.")
            add_table = False
        if add_table:
            tables_to_update[full_table_name] = table
    # Replace schemas if jinjafied
    for key, value in tables_to_update.items():
        logger.debug(f"Pattern match found. Replacing {key} with {value}")
        query = re.sub(key, value, query)  # type: ignore[arg-type]
    return query


def compare_sql_queries_no_where_clause(
    query1: str, query2: str, dialect: Optional[DialectType], schemas: Optional[list[sch.DBSchema]] = None
) -> Optional[enums.SQLSimilarityLabel]:
    """Compare everything except the where clauses"""
    try:
        if schemas:
            logger.debug("Schemas found - checking if schemas need to be replaced.")
            query1 = remove_jinjafied_schemas(query=query1, schemas=schemas, dialect=dialect)
            query2 = remove_jinjafied_schemas(query=query2, schemas=schemas, dialect=dialect)
        ast1 = parse_one(query1, dialect=dialect)
        ast2 = parse_one(query2, dialect=dialect)
        for ast in [ast1, ast2]:
            remove_where_clauses(ast=ast)
        query1 = str(ast1)
        query2 = str(ast2)
        logger.debug("query1: %s", query1)
        logger.debug("query2: %s", query2)
        return compare_sql_queries(query1, query2)
    except sqlglot_errors.ParseError as e:
        logger.warning("SQLglot failed parsing: %s", str(e))
        return None
