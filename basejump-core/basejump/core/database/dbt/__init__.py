"""Index a database's tables with metadata from a dbt project's artifacts."""

from basejump.core.database.dbt.project import (
    DbtColumn,
    DbtForeignKey,
    DbtProject,
    DbtRelation,
)
from basejump.core.database.dbt.reader import read_dbt_project

__all__ = ["DbtColumn", "DbtForeignKey", "DbtProject", "DbtRelation", "read_dbt_project"]
