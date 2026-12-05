"""Used for constants, schemas, and functions related to error handling"""

INVALID_SCHEMAS = """Only permitted schemas can be provided. \
"The following non-permitted schemas were passed in: {non_perm_schemas}"""


class InvalidSchemas(Exception):
    def __init__(self, non_perm_schemas):
        msg = INVALID_SCHEMAS.format(non_perm_schemas=non_perm_schemas)
        super().__init__(msg)


class SSLError(Exception):
    """Base exception for SSL-related errors"""


SSL_CONFIG_ERROR = "Missing SSL root certificate. Need ssl root cert if ssl mode is greater than require."


class SSLConfigError(SSLError):
    def __init__(self):
        super().__init__(SSL_CONFIG_ERROR)


class LowConfidenceResponse(Exception):
    pass


MERMAID_REFRESH_ERROR = """The Mermaid diagram is unable to be refreshed due to issues with processing."""


class MermaidRefreshError(Exception):
    def __init__(self):
        super().__init__(MERMAID_REFRESH_ERROR)


INVALID_CLIENT_CREDENTIALS = """The AWS Access credentials provided do not have access to this resource please double \
check your AWS Access Key, AWS Secret Key and Bucket name."""


class InvalidClientCredentials(Exception):
    def __init__(self):
        super().__init__(INVALID_CLIENT_CREDENTIALS)


class StrictModeFlagged(Exception):
    def __init__(self):
        super().__init__(
            "I was not able to find an answer to your solution when searching previous answers generated \
by admins. This is due to Verify Mode currently being set to STRICT. Please talk with your admin/data team to \
explore the data further and for follow-up questions. "
        )


class UnauthorizedUserRole(Exception):
    def __init__(self):
        super().__init__("A higher level of access is required")


UNAUTHORIZED_USER_VERIFY_ROLE = """Your user role does not have a high enough permission level to change the \
verification level. You must be an {role_level} or higher to edit the verification of this result."""


class UnauthorizedUserVerifyRole(Exception):
    def __init__(self, role_level):
        msg = UNAUTHORIZED_USER_VERIFY_ROLE.format(role_level=role_level)
        super().__init__(msg)


class SQLRunError(Exception):
    pass


READ_ONLY_SQL_ERROR = """Only a single read-only query can be run: one SELECT statement, optionally with CTEs or \
UNION/INTERSECT/EXCEPT. {reason} Rewrite it as one SELECT statement that only reads data."""


class ReadOnlySQLError(Exception):
    """Raised when SQL is not a single read-only query and must not be run against a client database."""

    def __init__(self, reason: str):
        self.reason = reason
        super().__init__(READ_ONLY_SQL_ERROR.format(reason=reason))


SQL_QUERY_TOO_LONG_ERROR = """The SQL query is {length:,} characters long. Queries longer than {max_length:,} \
characters are not allowed, so it was not run. Write a shorter query."""


class SQLQueryTooLongError(ReadOnlySQLError):
    """Raised when SQL is longer than the longest query that may be run against a client database.

    It is a ReadOnlySQLError so that everything that already refuses to run rejected SQL, and reports the
    rejection to the LLM, treats it the same way.
    """

    def __init__(self, length: int, max_length: int):
        self.length = length
        self.max_length = max_length
        self.reason = f"The query is {length:,} characters long and the limit is {max_length:,}."
        Exception.__init__(self, SQL_QUERY_TOO_LONG_ERROR.format(length=length, max_length=max_length))


SINGLE_STATEMENT_SQL_ERROR = """Only a single SQL statement can be run at a time. {reason} Send one statement \
per call."""


class SingleStatementSQLError(ReadOnlySQLError):
    """Raised, when the read-only protection is turned off (enums.SQLAccess.UNRESTRICTED), for SQL that is not
    exactly one statement that may be run on its own.

    It is a ReadOnlySQLError so that everything that refuses to run rejected SQL, and reports the rejection to the
    LLM, treats it the same way.
    """

    def __init__(self, reason: str):
        self.reason = reason
        Exception.__init__(self, SINGLE_STATEMENT_SQL_ERROR.format(reason=reason))


class NoRelevantTables(Exception):
    pass


class UnverifiedColumns(Exception):
    pass


class ConnectorError(Exception):
    pass


class InactivePlanError(Exception):
    pass


class DoesNotExistError(Exception):
    pass


GET_TEAM_CONN_ERROR = "Chat not found based on the provided UUID"


class GetTeamConnError(Exception):
    def __init__(self):
        super().__init__(GET_TEAM_CONN_ERROR)


CHAT_UUID_NOT_FOUND = "Chat not found based on the provided UUID"


class ChatUUIDNotFound(Exception):
    def __init__(self):
        super().__init__(CHAT_UUID_NOT_FOUND)


GET_CHAT_HISTORY_ERROR = "Error retrieving chat history"


class GetChatHistoryError(Exception):
    def __init__(self):
        super().__init__(GET_CHAT_HISTORY_ERROR)


PROMPTING_AI_ERROR = "Error prompting the AI. Please try again."


class PromptingAIError(Exception):
    def __init__(self):
        super().__init__(PROMPTING_AI_ERROR)


INVALID_SCHEMA_SYNTAX = """Invalid schema syntax either has more than 63 characters \
or has characters besides letters, numbers, or underscores"""
INVALID_SCHEMA_ARGS = "Either include_default_schema or schemas must be True."

INVALID_JINJA_BRACE_COUNT = "The number of opening and closing curly braces don't match"


class InvalidJinjaBraceCount(Exception):
    def __init__(self):
        super().__init__(INVALID_JINJA_BRACE_COUNT)


INVALID_JINJA_STARTING_BRACE = (
    "Opening curly brace found without curly brace immediately following to form double curly brace"
)


class InvalidJinjaStartingBrace(Exception):
    def __init__(self):
        super().__init__(INVALID_JINJA_STARTING_BRACE)


INVALID_JINJA_ENDING_BRACE = (
    "Closing curly brace found without curly brace immediately following to form double curly brace"
)


class InvalidJinjaEndingBrace(Exception):
    def __init__(self):
        super().__init__(INVALID_JINJA_ENDING_BRACE)


INVALID_JINJA_CONTENT = "Missing content after double jinja opening braces"


class InvalidJinjaContent(Exception):
    def __init__(self):
        super().__init__(INVALID_JINJA_CONTENT)


DB_ALIAS_CONFLICT = "This DB alias name already exists. Please pick a different DB alias name."


class DBAliasConflict(Exception):
    def __init__(self):
        super().__init__(DB_ALIAS_CONFLICT)


RESULT_UUID_NOT_FOUND = "Result not found based on the provided UUID"


class SQLIndexError(Exception):
    pass


class MissingJinjaKey(Exception):
    pass


class FileSizeError(Exception):
    """Raised when a file is too large"""


class AlreadyExists(Exception):
    """Raised when an object already exists in the database."""


class NotFoundError(ValueError):
    """Raised when a requested resource does not exist."""


class MissingEnvironmentVariable(KeyError):
    """Raiseed when missing an environment variable"""


class AbortMultipartUpload(Exception):
    def __init__(self, max_file_size: str):
        super().__init__(
            f"Upload file size exceeded the max file size of {max_file_size}. \
The results are too large and the query needs to be filtered."
        )


class UploadFileTooLarge(Exception):
    def __init__(self, max_file_size: str):
        super().__init__(f"The uploaded file is larger than the max file size of {max_file_size}.")


class InvariantViolation(AssertionError):
    """Raised when code is called in a way, or reaches a state, that its callers should have ruled out,
    such as a value that is always set by construction being None.

    Subclasses AssertionError so callers that already handle AssertionError keep working."""


class NoTablesFound(AssertionError):
    """Raised when a database has no tables to index.

    Subclasses AssertionError so callers that already handle AssertionError keep working."""


class VisualRefreshError(Exception):
    """Raised when a visualization could not be recreated while refreshing a result."""


class ResultNotFoundError(Exception):
    """Raised when a stored result file does not exist."""


class ResultStreamError(Exception):
    """Raised when a stored result file could not be read for a reason other than it not existing."""


class ResultDeleteError(Exception):
    """Raised when a stored result file could not be deleted for a reason other than it not existing."""


class DbtArtifactError(ValueError):
    """Raised when a dbt artifact (manifest.json or catalog.json) can't be read or isn't a dbt artifact."""


class UnsupportedDbtArtifact(DbtArtifactError):
    """Raised when a dbt artifact uses a schema version that isn't supported."""
