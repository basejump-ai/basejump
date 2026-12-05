"""Checks that SQL is a single read-only query before it is run against a client database.

The check parses the SQL with sqlglot and fails closed: anything that cannot be parsed, or that is not
exactly one SELECT-style query with no write, DDL or session-changing node anywhere in its tree, is rejected.
It is a static check of the SQL text and does not replace connecting with a read-only database role.

The read-only protection can be turned off by the calling code (enums.SQLAccess.UNRESTRICTED, see
ensure_allowed_sql). The length limit and the one-statement rule apply either way.
"""

from typing import Optional

import sqlglot
from sqlglot import errors as sqlglot_errors
from sqlglot import exp
from sqlglot.dialects.dialect import Dialect
from sqlglot.dialects.mysql import MySQL
from sqlglot.dialects.snowflake import Snowflake
from sqlglot.tokens import TokenType

from basejump.core.models import enums, errors

# The default longest SQL query, in characters, that may be run against a client database. It is far above any
# query the LLM writes for a question, so a real query is never refused or cut. A longer one is rejected whole and
# the LLM is told why, before the SQL is parsed: parsing time and memory grow with the length of the text. Callers
# can pass their own limit (max_sql_query_chars); None means this one.
MAX_SQL_QUERY_CHARS = 1_000_000

# Root node types that are queries. Parenthesised queries (exp.Subquery) are unwrapped before this check.
_QUERY_ROOT_TYPES: tuple[type[exp.Expr], ...] = (exp.Select, exp.SetOperation)

# Nodes that write data, change the schema, change session or transaction state, or that sqlglot could not
# understand (exp.Command). Any of these anywhere in the tree rejects the query.
_FORBIDDEN_NODE_TYPES: tuple[type[exp.Expr], ...] = (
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
        "dblink_open",
        "dblink_send_query",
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
        "lo_creat",
        "lo_create",
        "lo_from_bytea",
        "lo_put",
        "lo_truncate",
        "lo_truncate64",
        "lowrite",
        # Postgres: take or release advisory locks, which can block other sessions
        "pg_advisory_lock",
        "pg_advisory_lock_shared",
        "pg_advisory_xact_lock",
        "pg_advisory_xact_lock_shared",
        "pg_try_advisory_lock",
        "pg_try_advisory_lock_shared",
        "pg_try_advisory_xact_lock",
        "pg_try_advisory_xact_lock_shared",
        "pg_advisory_unlock",
        "pg_advisory_unlock_shared",
        "pg_advisory_unlock_all",
        # Postgres: notify listeners, write to the WAL, reset statistics, or manage replication and backups
        "pg_notify",
        "pg_logical_emit_message",
        "pg_stat_reset",
        "pg_stat_reset_shared",
        "pg_stat_statements_reset",
        "pg_switch_wal",
        "pg_create_restore_point",
        "pg_promote",
        "pg_create_physical_replication_slot",
        "pg_create_logical_replication_slot",
        "pg_drop_replication_slot",
        "pg_replication_slot_advance",
        "pg_logical_slot_get_changes",
        "pg_logical_slot_get_binary_changes",
        "pg_backup_start",
        "pg_backup_stop",
        "pg_start_backup",
        "pg_stop_backup",
        # MySQL: take or release named locks
        "get_lock",
        "release_lock",
        "release_all_locks",
        # SQL Server: NEXT VALUE FOR advances a sequence
        "next_value_for",
        # Snowflake: cancel or abort other work
        "system$cancel_all_queries",
        "system$cancel_query",
        "system$abort_session",
        "system$abort_transaction",
        # Snowflake: change pipes, tasks or account settings
        "system$pipe_force_resume",
        "system$task_dependents_enable",
        "system$user_task_cancel_ongoing_executions",
        "system$enable_behavior_change_bundle",
        "system$disable_behavior_change_bundle",
        "system$global_account_set_parameter",
    }
)


def _parse(sql_query: str, sqlglot_dialect: str) -> list[exp.Expr]:
    try:
        statements = sqlglot.parse(sql_query, dialect=sqlglot_dialect)
    except (sqlglot_errors.ParseError, sqlglot_errors.TokenError) as e:
        raise errors.ReadOnlySQLError(f"The query could not be parsed: {str(e)[:1000]}") from e
    # Empty statements, such as the one after a trailing semicolon, parse to None or to a bare semicolon
    return [
        statement for statement in statements if statement is not None and not isinstance(statement, exp.Semicolon)
    ]


def _is_dialect(sqlglot_dialect: str, dialect_type: type[Dialect]) -> bool:
    """Whether the dialect is dialect_type or one that sqlglot derives from it."""
    return isinstance(Dialect.get_or_raise(sqlglot_dialect), dialect_type)


def _check_comments(sql_query: str, sqlglot_dialect: str) -> None:
    """Reject text that MySQL runs as SQL but sqlglot treats as a comment: executable comments (/*! ... */ and
    /*M! ... */), and anything after a -- that is not followed by whitespace.

    Only MySQL and the dialects sqlglot derives from it are checked: elsewhere these are ordinary comments.
    """
    if not _is_dialect(sqlglot_dialect, MySQL):
        return
    try:
        tokens = sqlglot.tokenize(sql_query, dialect=sqlglot_dialect)
    except sqlglot_errors.TokenError as e:
        raise errors.ReadOnlySQLError(f"The query could not be parsed: {str(e)[:1000]}") from e
    for token, next_token in zip(tokens, tokens[1:]):
        # Newer sqlglot versions tokenize such a -- as two minus signs for some of these dialects, as MySQL
        # does. It is still rejected, so the result does not depend on how sqlglot reads it.
        if (
            token.token_type == TokenType.DASH
            and next_token.token_type == TokenType.DASH
            and next_token.start == token.end + 1
        ):
            raise errors.ReadOnlySQLError(
                "A -- comment must be followed by a space; without one MySQL runs the rest of the line."
            )
    for token in tokens:
        for comment in token.comments or []:
            # The token keeps only the text inside the comment, so look in the SQL for the opening /* to
            # tell /*! from a line comment such as "-- !" or a block comment such as "/* ! */"
            if comment.startswith(("!", "M!")) and f"/*{comment}" in sql_query:
                raise errors.ReadOnlySQLError("Executable comments (/*! ... */) are not allowed.")
            # MySQL starts a comment at -- only when whitespace or a control character follows. Otherwise it
            # reads two minus signs and runs the rest of the line, which sqlglot has dropped as a comment.
            if comment and not (comment[0].isspace() or ord(comment[0]) < 32) and f"--{comment}" in sql_query:
                raise errors.ReadOnlySQLError(
                    "A -- comment must be followed by a space; without one MySQL runs the rest of the line."
                )


def _function_name(node: exp.Func) -> str:
    if isinstance(node, exp.Anonymous):
        return node.name.lower()
    return node.sql_name().lower()


def _is_snowflake_nextval(node: exp.Expr) -> bool:
    """Whether the node is Snowflake's seq.NEXTVAL, which advances a sequence but parses as a column."""
    if isinstance(node, exp.Column):
        return bool(node.table) and node.name.lower() == "nextval"
    if isinstance(node, exp.Dot):
        return node.name.lower() == "nextval"
    return False


def resolve_max_sql_query_chars(max_sql_query_chars: Optional[int] = None) -> int:
    """The query length limit to apply: max_sql_query_chars, or MAX_SQL_QUERY_CHARS when it is None.

    Raises ValueError unless it is None or a positive integer (a bool is not one). There is no way to turn the limit
    off: a caller that needs longer queries passes a larger number.
    """
    if max_sql_query_chars is None:
        return MAX_SQL_QUERY_CHARS
    if isinstance(max_sql_query_chars, bool) or not isinstance(max_sql_query_chars, int) or max_sql_query_chars < 1:
        raise ValueError(f"max_sql_query_chars must be a positive integer or None, not {max_sql_query_chars!r}")
    return max_sql_query_chars


def ensure_sql_length(sql_query: str, max_sql_query_chars: Optional[int] = None) -> None:
    """Raise errors.SQLQueryTooLongError, which is a ReadOnlySQLError, if sql_query is longer than
    max_sql_query_chars (MAX_SQL_QUERY_CHARS when None). Applies whether or not the read-only protection is on."""
    max_length = resolve_max_sql_query_chars(max_sql_query_chars)
    if len(sql_query) > max_length:
        raise errors.SQLQueryTooLongError(length=len(sql_query), max_length=max_length)


def ensure_read_only_sql(sql_query: str, sqlglot_dialect: str, max_sql_query_chars: Optional[int] = None) -> exp.Expr:
    """Raise errors.ReadOnlySQLError unless sql_query is exactly one read-only query.

    A query longer than max_sql_query_chars (MAX_SQL_QUERY_CHARS when None) raises errors.SQLQueryTooLongError, which
    is a ReadOnlySQLError, without being parsed. Returns the parsed query so callers can reuse it.
    """
    ensure_sql_length(sql_query=sql_query, max_sql_query_chars=max_sql_query_chars)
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

    is_snowflake = _is_dialect(sqlglot_dialect, Snowflake)
    for node in statement.walk():
        if isinstance(node, _FORBIDDEN_NODE_TYPES):
            raise errors.ReadOnlySQLError(f"The query contains a {node.key.upper()} operation.")
        if isinstance(node, exp.Func) and _function_name(node) in _FORBIDDEN_FUNCTIONS:
            raise errors.ReadOnlySQLError(f"The function {_function_name(node)} is not allowed.")
        if is_snowflake and _is_snowflake_nextval(node):
            raise errors.ReadOnlySQLError("Reading NEXTVAL from a sequence is not allowed.")
    return statement


def ensure_read_only_client_sql(
    sql_query: str, database_type: Optional[enums.DatabaseType], max_sql_query_chars: Optional[int] = None
) -> exp.Expr:
    """Raise errors.ReadOnlySQLError unless sql_query is exactly one read-only query for this database type."""
    return ensure_allowed_client_sql(
        sql_query=sql_query, database_type=database_type, max_sql_query_chars=max_sql_query_chars
    )


def ensure_single_statement_sql(
    sql_query: str, sqlglot_dialect: str, max_sql_query_chars: Optional[int] = None
) -> exp.Expr:
    """Raise errors.SingleStatementSQLError unless sql_query is exactly one statement, of any kind.

    The check used when the read-only protection is turned off. The length limit, the MySQL comment check (so the
    statement that was counted is the one MySQL runs) and the one-statement rule still apply, and SQL that does not
    parse is still rejected, since its statements cannot be counted. Transaction control that sqlglot recognises
    (BEGIN, COMMIT, ROLLBACK) is rejected because each statement is committed or rolled back by the code that runs
    it; this is best effort, and harmless where it misses, since each statement runs on a connection of its own. A
    single statement can still run others itself, such as a procedure call or a Postgres DO block. Returns the
    parsed statement.
    """
    ensure_sql_length(sql_query=sql_query, max_sql_query_chars=max_sql_query_chars)
    try:
        _check_comments(sql_query=sql_query, sqlglot_dialect=sqlglot_dialect)
        statements = _parse(sql_query=sql_query, sqlglot_dialect=sqlglot_dialect)
    except errors.ReadOnlySQLError as e:
        raise errors.SingleStatementSQLError(e.reason) from e
    if not statements:
        raise errors.SingleStatementSQLError("No SQL statement was found.")
    if len(statements) > 1:
        raise errors.SingleStatementSQLError(f"Found {len(statements)} statements; only one statement can be run.")
    statement = statements[0]
    for node in statement.walk():
        if isinstance(node, (exp.Transaction, exp.Commit, exp.Rollback)):
            raise errors.SingleStatementSQLError(
                f"Transaction control ({node.key.upper()}) is not allowed: each statement is committed when it "
                "succeeds and rolled back when it fails."
            )
    return statement


def _check_sql_access(sql_access: enums.SQLAccess) -> None:
    # Only the enum member turns the protection off, so a truthy value, a bool or a string from a setting does not
    if not isinstance(sql_access, enums.SQLAccess):
        raise TypeError(f"sql_access must be an enums.SQLAccess member, not {sql_access!r}")


def ensure_allowed_sql(
    sql_query: str,
    sqlglot_dialect: str,
    sql_access: enums.SQLAccess = enums.SQLAccess.READ_ONLY,
    max_sql_query_chars: Optional[int] = None,
) -> exp.Expr:
    """Raise errors.ReadOnlySQLError unless sql_query may be run with this access.

    READ_ONLY (the default) is ensure_read_only_sql. UNRESTRICTED is ensure_single_statement_sql, which raises
    errors.SingleStatementSQLError, a ReadOnlySQLError. The length limit, max_sql_query_chars (MAX_SQL_QUERY_CHARS
    when None), applies to both.
    """
    _check_sql_access(sql_access)
    if sql_access is enums.SQLAccess.READ_ONLY:
        return ensure_read_only_sql(
            sql_query=sql_query, sqlglot_dialect=sqlglot_dialect, max_sql_query_chars=max_sql_query_chars
        )
    return ensure_single_statement_sql(
        sql_query=sql_query, sqlglot_dialect=sqlglot_dialect, max_sql_query_chars=max_sql_query_chars
    )


def ensure_allowed_client_sql(
    sql_query: str,
    database_type: Optional[enums.DatabaseType],
    sql_access: enums.SQLAccess = enums.SQLAccess.READ_ONLY,
    max_sql_query_chars: Optional[int] = None,
) -> exp.Expr:
    """ensure_allowed_sql for this database type. A database type without a sqlglot dialect is rejected."""
    _check_sql_access(sql_access)
    sqlglot_dialect = enums.DB_TYPE_TO_SQLGLOT_DIALECT_LKUP.get(database_type)  # type: ignore[arg-type]
    if sqlglot_dialect is None:
        if sql_access is enums.SQLAccess.UNRESTRICTED:
            raise errors.SingleStatementSQLError(f"SQL checks are not supported for database type {database_type}.")
        raise errors.ReadOnlySQLError(f"Read-only checks are not supported for database type {database_type}.")
    return ensure_allowed_sql(
        sql_query=sql_query,
        sqlglot_dialect=sqlglot_dialect,
        sql_access=sql_access,
        max_sql_query_chars=max_sql_query_chars,
    )


def is_read_only_sql(sql_query: str, sqlglot_dialect: str, max_sql_query_chars: Optional[int] = None) -> bool:
    """Whether sql_query passes the read-only check, for code that has to treat such queries differently."""
    try:
        ensure_read_only_sql(
            sql_query=sql_query, sqlglot_dialect=sqlglot_dialect, max_sql_query_chars=max_sql_query_chars
        )
    except errors.ReadOnlySQLError:
        return False
    return True
