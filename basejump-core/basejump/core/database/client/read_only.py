"""Checks that SQL is a single read-only query before it is run against a client database.

The check parses the SQL with sqlglot and fails closed: anything that cannot be parsed, or that is not
exactly one SELECT-style query with no write, DDL or session-changing node anywhere in its tree, is rejected.
It is a static check of the SQL text and does not replace connecting with a read-only database role.
"""

from typing import Optional

import sqlglot
from sqlglot import errors as sqlglot_errors
from sqlglot import exp

from basejump.core.models import enums, errors

# Root node types that are queries. Parenthesised queries (exp.Subquery) are unwrapped before this check.
_QUERY_ROOT_TYPES: tuple[type[exp.Expression], ...] = (exp.Select, exp.SetOperation)

# Nodes that write data, change the schema, change session or transaction state, or that sqlglot could not
# understand (exp.Command). Any of these anywhere in the tree rejects the query.
_FORBIDDEN_NODE_TYPES: tuple[type[exp.Expression], ...] = (
    exp.DML,  # INSERT, UPDATE, DELETE, MERGE, COPY
    exp.DDL,  # CREATE and friends
    exp.Insert,
    exp.Update,
    exp.Delete,
    exp.Merge,
    exp.Copy,
    exp.Create,
    exp.Drop,
    exp.Alter,
    exp.TruncateTable,
    exp.Comment,
    exp.Grant,
    exp.Revoke,
    exp.Into,  # SELECT ... INTO creates a table or writes to variables or files
    exp.Lock,  # SELECT ... FOR UPDATE / FOR SHARE
    exp.Set,
    exp.Use,
    exp.Transaction,
    exp.Commit,
    exp.Rollback,
    exp.Command,
    exp.Describe,
    exp.Show,
    exp.Analyze,
    exp.Cache,
    exp.Uncache,
    exp.Refresh,
    exp.LoadData,
    exp.Kill,
    exp.Pragma,
    exp.Declare,
    exp.Summarize,
    exp.Export,
    exp.Put,
    exp.Get,
)

# Built-in functions that run SQL passed in as a string, or that change server or session state, even though
# they are called from a SELECT. This is a best-effort list of well-known built-ins, not a complete one:
# user-defined functions can do anything their owner allows.
_FORBIDDEN_FUNCTIONS = frozenset(
    {
        # SQL Server: run a statement on a linked or ad hoc server
        "openquery",
        "openrowset",
        "opendatasource",
        # Postgres: run a statement given as text
        "dblink",
        "dblink_exec",
        "query_to_xml",
        "query_to_xmlschema",
        "query_to_xml_and_xmlschema",
        # Postgres: change sequences, settings, backends or large objects
        "nextval",
        "setval",
        "set_config",
        "pg_terminate_backend",
        "pg_cancel_backend",
        "pg_reload_conf",
        "pg_rotate_logfile",
        "lo_import",
        "lo_export",
        "lo_unlink",
        "lo_create",
        "lo_from_bytea",
        "lo_put",
        # Snowflake: cancel or abort other work
        "system$cancel_all_queries",
        "system$cancel_query",
        "system$abort_session",
        "system$abort_transaction",
    }
)


def _parse(sql_query: str, sqlglot_dialect: str) -> list[exp.Expression]:
    try:
        statements = sqlglot.parse(sql_query, dialect=sqlglot_dialect)
    except (sqlglot_errors.ParseError, sqlglot_errors.TokenError) as e:
        raise errors.ReadOnlySQLError(f"The query could not be parsed: {str(e)[:1000]}") from e
    # Empty statements, such as the one after a trailing semicolon, parse to None or to a bare semicolon
    return [
        statement for statement in statements if statement is not None and not isinstance(statement, exp.Semicolon)
    ]


def _check_comments(sql_query: str, sqlglot_dialect: str) -> None:
    """Reject MySQL executable comments (/*! ... */ and /*M! ... */), which MySQL runs as SQL but sqlglot
    treats as ordinary comments."""
    try:
        tokens = sqlglot.tokenize(sql_query, dialect=sqlglot_dialect)
    except sqlglot_errors.TokenError as e:
        raise errors.ReadOnlySQLError(f"The query could not be parsed: {str(e)[:1000]}") from e
    for token in tokens:
        for comment in token.comments or []:
            if comment.lstrip().startswith(("!", "M!")):
                raise errors.ReadOnlySQLError("Executable comments (/*! ... */) are not allowed.")


def _function_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        return node.name.lower()
    return node.sql_name().lower()


def ensure_read_only_sql(sql_query: str, sqlglot_dialect: str) -> exp.Expression:
    """Raise errors.ReadOnlySQLError unless sql_query is exactly one read-only query.

    Returns the parsed query so callers can reuse it.
    """
    _check_comments(sql_query=sql_query, sqlglot_dialect=sqlglot_dialect)
    statements = _parse(sql_query=sql_query, sqlglot_dialect=sqlglot_dialect)
    if not statements:
        raise errors.ReadOnlySQLError("No SQL statement was found.")
    if len(statements) > 1:
        raise errors.ReadOnlySQLError(f"Found {len(statements)} statements; only one statement can be run.")
    statement = statements[0]

    root = statement
    while isinstance(root, exp.Subquery):
        root = root.this
    if not isinstance(root, _QUERY_ROOT_TYPES):
        raise errors.ReadOnlySQLError(f"The statement is not a SELECT query (it parsed as {statement.key.upper()}).")

    for node in statement.walk():
        if isinstance(node, _FORBIDDEN_NODE_TYPES):
            raise errors.ReadOnlySQLError(f"The query contains a {node.key.upper()} operation.")
        if isinstance(node, exp.Func) and _function_name(node) in _FORBIDDEN_FUNCTIONS:
            raise errors.ReadOnlySQLError(f"The function {_function_name(node)} is not allowed.")
    return statement


def ensure_read_only_client_sql(sql_query: str, database_type: Optional[enums.DatabaseType]) -> exp.Expression:
    """Raise errors.ReadOnlySQLError unless sql_query is exactly one read-only query for this database type."""
    sqlglot_dialect = enums.DB_TYPE_TO_SQLGLOT_DIALECT_LKUP.get(database_type)  # type: ignore[arg-type]
    if sqlglot_dialect is None:
        raise errors.ReadOnlySQLError(f"Read-only checks are not supported for database type {database_type}.")
    return ensure_read_only_sql(sql_query=sql_query, sqlglot_dialect=sqlglot_dialect)
