"""add dbt metadata tables

Adds connect.dbt_project, whose rows mark the databases whose table metadata comes from a dbt project, and
connect.dbt_relation, which holds the code and metadata of each dbt model, seed, snapshot and source of those
databases. No existing table changes: a database without a dbt_project row keeps taking its metadata from the
database itself.

Each client reads these tables through views in its own schema (connect12.dbt_project for client 12), which the
application creates only when a client is created, so this revision also creates them for the clients that exist.

The application can also create every table its models define that the database lacks, and the views of a new client
with them, so on a database where the new code ran before this revision some of these tables and views are already
there. This revision creates only what is missing and then runs as usual, giving the other clients their views.

Revision ID: 27c6730b6a84
Revises: 51db0d589e76
Create Date: 2026-11-28 12:00:00.000000

"""

from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# revision identifiers, used by Alembic.
revision: str = "27c6730b6a84"
down_revision: Union[str, Sequence[str], None] = "51db0d589e76"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

TABLES = ("dbt_project", "dbt_relation")
# The client schemas are connect followed by the client ID
CLIENT_SCHEMA_PATTERN = "^connect[0-9]+$"


def client_views_sql(create: bool) -> str:
    """SQL that creates (or drops) the per-client views of the new tables in every client schema that exists.

    It finds the schemas when it runs, so it gives the same result in online and offline (--sql) mode.
    """
    statements = []
    for table in TABLES:
        # Built with quote_ident and || rather than format(), since alembic doubles % signs in offline mode
        if create:
            statements.append(
                "EXECUTE 'CREATE OR REPLACE VIEW ' || quote_ident(client_schema) || '."
                + table
                + " WITH (security_invoker=TRUE) AS SELECT * FROM connect."
                + table
                + " WHERE client_id = ' || substring(client_schema from 8)::int;"
            )
        else:
            statements.append("EXECUTE 'DROP VIEW IF EXISTS ' || quote_ident(client_schema) || '." + table + "';")
    body = "\n        ".join(statements)
    return f"""
DO $$
DECLARE
    client_schema text;
BEGIN
    FOR client_schema IN
        SELECT schema_name FROM information_schema.schemata WHERE schema_name ~ '{CLIENT_SCHEMA_PATTERN}'
    LOOP
        {body}
    END LOOP;
END $$
"""


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table(
        "dbt_project",
        sa.Column("client_id", sa.Integer(), nullable=False),
        sa.Column("db_id", sa.Integer(), nullable=False),
        sa.Column("project_name", sa.String(), nullable=True),
        sa.Column("dbt_version", sa.String(), nullable=True),
        sa.Column("manifest_schema_version", sa.Integer(), nullable=False),
        sa.Column("adapter_type", sa.String(), nullable=True),
        sa.Column("generated_at", sa.String(), nullable=True),
        sa.Column("invocation_id", sa.String(), nullable=True),
        sa.Column("has_catalog", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.Column("stats", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("timestamp", sa.TIMESTAMP(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["client_id"], ["account.client.client_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["db_id"], ["connect.database.db_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("client_id", "db_id"),
        schema="connect",
        if_not_exists=True,
    )
    op.create_table(
        "dbt_relation",
        sa.Column("client_id", sa.Integer(), nullable=False),
        sa.Column("db_id", sa.Integer(), nullable=False),
        sa.Column("unique_id", sa.String(), nullable=False),
        sa.Column("resource_type", sa.String(), nullable=False),
        sa.Column("database_name", sa.String(), nullable=True),
        sa.Column("schema_name", sa.String(), nullable=False),
        sa.Column("identifier", sa.String(), nullable=False),
        sa.Column("raw_code", sa.String(), nullable=True),
        sa.Column("compiled_code", sa.String(), nullable=True),
        sa.Column("details", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("timestamp", sa.TIMESTAMP(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.ForeignKeyConstraint(["client_id"], ["account.client.client_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["db_id"], ["connect.database.db_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("client_id", "db_id", "unique_id"),
        schema="connect",
        if_not_exists=True,
    )
    op.execute(client_views_sql(create=True))


def downgrade() -> None:
    """Downgrade schema."""
    op.execute(client_views_sql(create=False))
    op.drop_table("dbt_relation", schema="connect")
    op.drop_table("dbt_project", schema="connect")
