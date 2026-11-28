"""Read dbt's manifest.json (and optionally catalog.json) into a DbtProject.

Only the JSON artifacts are read: dbt itself is not needed. Each artifact names its schema in
metadata.dbt_schema_version, and only the versions in SUPPORTED_MANIFEST_VERSIONS and SUPPORTED_CATALOG_VERSIONS are
accepted, since those are the ones this module has been checked against.

How tests and constraints are mapped:

- accepted_values tests (and the dbt-expectations "values in set" tests) give a column's accepted values only when
  dbt enforces them for every row: the test is enabled, fails the build (severity error with the default error_if)
  and has no where (or row_condition) filter. A test that only warns, tolerates failures or covers a subset of rows
  becomes a note in the column description instead, since the column may hold other values. When a column has more
  than one such test, its accepted values are the values all of them allow.
- With quote: false (quote_values: false), dbt puts the values into the SQL as written, so they are kept as their
  SQL text, except that a single quoted string literal is unwrapped to the string itself.
- relationships tests and foreign key constraints give foreign keys whatever their severity or where filter, since
  they still say which column joins to which. Tests of disabled nodes, and disabled tests, are ignored unless
  include_disabled_tests is set (tests of nodes that are disabled or ephemeral are ignored either way, since there
  is no table for them).
- not_null, unique and unique combination tests, value range tests and not_null, unique and check constraints become
  notes in the column or table description. Primary keys (constraints, or the primary_key dbt infers) set the
  column's primary_key.
"""

import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Optional, Union

from basejump.core.common.config.logconfig import set_logging
from basejump.core.database.dbt.project import (
    RELATION_RESOURCE_TYPES,
    DbtColumn,
    DbtForeignKey,
    DbtProject,
    DbtRelation,
)
from basejump.core.models import errors

logger = set_logging(handler_option="stream", name=__name__)

# The versions checked against real artifacts: manifest v12 (written by dbt 1.8 and later) and catalog v1
SUPPORTED_MANIFEST_VERSIONS = (12,)
SUPPORTED_CATALOG_VERSIONS = (1,)

ArtifactSource = Union[str, os.PathLike, bytes, bytearray, dict]

_SCHEMA_VERSION_PATTERN = re.compile(r"/dbt/(?P<kind>[a-z_-]+)/v(?P<version>\d+)(?:\.json)?$")
_REF_PATTERN = re.compile(
    r"""^\s*ref\(\s*(['"])(?P<first>[^'"]+)\1\s*(?:,\s*(['"])(?P<second>[^'"]+)\3\s*)?.*\)\s*$"""
)
_SOURCE_PATTERN = re.compile(r"""^\s*source\(\s*(['"])(?P<source>[^'"]+)\1\s*,\s*(['"])(?P<table>[^'"]+)\3\s*\)\s*$""")
_SOURCE_CALL = re.compile(r"""source\(\s*['"][^'"]+['"]\s*,\s*['"][^'"]+['"]\s*\)""")
_LEGACY_FK_EXPRESSION = re.compile(r"^\s*(?P<relation>[^()]+?)\s*\(\s*(?P<columns>[^()]+)\)\s*$")
_IDENTIFIER_QUOTES = "\"`[]'"

ACCEPTED_VALUES_TESTS = {"accepted_values"}
VALUES_IN_SET_TESTS = {
    "expect_column_values_to_be_in_set",
    "expect_column_distinct_values_to_be_in_set",
    "expect_column_distinct_values_to_equal_set",
}
NOT_NULL_TESTS = {"not_null", "expect_column_values_to_not_be_null"}
UNIQUE_TESTS = {"unique", "expect_column_values_to_be_unique"}
RELATIONSHIPS_TESTS = {"relationships", "relationships_where"}
UNIQUE_COMBINATION_TESTS = {"unique_combination_of_columns", "expect_compound_columns_to_be_unique"}
RANGE_TESTS = {"accepted_range", "expect_column_values_to_be_between"}


def _artifact_kind_and_version(artifact: dict, expected_kind: str) -> int:
    metadata = artifact.get("metadata")
    schema_version = metadata.get("dbt_schema_version") if isinstance(metadata, dict) else None
    match = _SCHEMA_VERSION_PATTERN.search(schema_version) if isinstance(schema_version, str) else None
    if not match:
        raise errors.DbtArtifactError(
            f"This isn't a dbt {expected_kind}.json: it has no metadata.dbt_schema_version naming its schema"
        )
    if match.group("kind") != expected_kind:
        raise errors.DbtArtifactError(
            f"Expected a dbt {expected_kind}.json but got a {match.group('kind')}.json ({schema_version})"
        )
    return int(match.group("version"))


def load_artifact(source: ArtifactSource, kind: str) -> dict:
    """Load a dbt artifact of the given kind ("manifest" or "catalog") and check its schema version.

    source is a path to the file, the file's bytes, or its already parsed JSON.
    """
    if isinstance(source, dict):
        artifact: Any = source
    else:
        if isinstance(source, (bytes, bytearray)):
            raw = bytes(source)
        else:
            path = Path(source)
            try:
                raw = path.read_bytes()
            except OSError as e:
                raise errors.DbtArtifactError(f"Couldn't read the dbt {kind}.json at {path}: {e}") from e
        try:
            artifact = json.loads(raw)
        except (UnicodeDecodeError, ValueError) as e:
            raise errors.DbtArtifactError(f"The dbt {kind}.json isn't valid JSON: {e}") from e
    if not isinstance(artifact, dict):
        raise errors.DbtArtifactError(f"The dbt {kind}.json must be a JSON object")
    version = _artifact_kind_and_version(artifact, expected_kind=kind)
    supported = SUPPORTED_MANIFEST_VERSIONS if kind == "manifest" else SUPPORTED_CATALOG_VERSIONS
    if version not in supported:
        supported_str = ", ".join(f"v{supported_version}" for supported_version in supported)
        raise errors.UnsupportedDbtArtifact(
            f"dbt {kind}.json schema v{version} isn't supported (supported: {supported_str}). "
            "Regenerate the artifacts with a dbt version that writes a supported schema."
        )
    if kind == "manifest" and not isinstance(artifact.get("nodes"), dict):
        raise errors.DbtArtifactError("The dbt manifest.json has no nodes")
    return artifact


def strip_identifier_quotes(name: str) -> str:
    name = name.strip()
    if len(name) >= 2 and name[0] in _IDENTIFIER_QUOTES and name[-1] in _IDENTIFIER_QUOTES:
        return name[1:-1]
    return name


def _value_to_text(value: Any, quoted: bool) -> Optional[str]:
    if value is None:
        return None
    if quoted:
        return str(value)
    if isinstance(value, bool):
        return "true" if value else "false"
    text = str(value).strip()
    if len(text) >= 2 and text[0] == "'" and text[-1] == "'":
        return text[1:-1].replace("''", "'")
    return text


def normalize_accepted_values(values: Any, quoted: bool = True) -> Optional[list[str]]:
    """Turn the values of an accepted values test into the strings Basejump stores as distinct values."""
    if not isinstance(values, (list, tuple)):
        return None
    normalized: list[str] = []
    for value in values:
        text = _value_to_text(value, quoted=quoted)
        if text is not None and text not in normalized:
            normalized.append(text)
    return normalized


def _format_values(values: list[str]) -> str:
    return ", ".join(f"'{value}'" for value in values)


def _test_kwargs(test: dict) -> dict:
    kwargs = dict((test.get("test_metadata") or {}).get("kwargs") or {})
    # dbt 1.10 and later nest a generic test's arguments under "arguments"
    arguments = kwargs.pop("arguments", None)
    if isinstance(arguments, dict):
        kwargs = {**arguments, **kwargs}
    return kwargs


class _TestCondition:
    """Whether a test is enforced for every row, and the wording for a note when it isn't."""

    def __init__(self, test: dict, kwargs: dict):
        config = test.get("config") or {}
        severity = str(config.get("severity") or "error").lower()
        error_if = str(config.get("error_if") or "!= 0").replace(" ", "")
        self.where = config.get("where") or kwargs.get("row_condition") or kwargs.get("from_condition")
        self.fails_build = severity == "error" and error_if == "!=0"
        self.enforced = self.fails_build and not self.where

    def qualify(self, statement: str) -> str:
        """statement is a sentence without the final period, such as 'Never null'."""
        if self.where:
            statement = f"{statement} where {self.where}"
        if not self.fails_build:
            statement = f"{statement} (dbt only warns when this fails, so it may not hold)"
        return statement + "."


class _ProjectBuilder:
    def __init__(self, manifest: dict, catalog: Optional[dict], include_disabled_tests: bool):
        self.manifest = manifest
        self.catalog = catalog
        self.include_disabled_tests = include_disabled_tests
        self.metadata = manifest.get("metadata") or {}
        self.nodes: dict = manifest.get("nodes") or {}
        self.sources: dict = manifest.get("sources") or {}
        self.stats: dict[str, int] = defaultdict(int)
        self.relations: dict[str, DbtRelation] = {}
        self.ephemeral: dict[str, dict] = {}

    # Relations

    @staticmethod
    def _enabled(node: dict) -> bool:
        return (node.get("config") or {}).get("enabled", True) is not False

    def _identifier_quoted(self, node: dict, identifier: str) -> bool:
        node_quoting = (node.get("config") or {}).get("quoting") or node.get("quoting") or {}
        quoted = node_quoting.get("identifier")
        if quoted is None:
            quoted = (self.metadata.get("quoting") or {}).get("identifier")
        if quoted is None:
            relation_name = node.get("relation_name") or ""
            quoted = f'"{identifier}"' in relation_name or f"`{identifier}`" in relation_name
        return bool(quoted)

    def _catalog_columns(self, unique_id: str, resource_type: str) -> dict:
        if not self.catalog:
            return {}
        section = self.catalog.get("sources" if resource_type == "source" else "nodes") or {}
        entry = section.get(unique_id) or {}
        columns = entry.get("columns") or {}
        return columns if isinstance(columns, dict) else {}

    def _build_columns(self, node: dict, resource_type: str) -> list[DbtColumn]:
        documented = node.get("columns") or {}
        catalog_columns = self._catalog_columns(node["unique_id"], resource_type)
        seed_types = {
            str(name).casefold(): str(data_type)
            for name, data_type in ((node.get("config") or {}).get("column_types") or {}).items()
        }
        documented_by_name = {}
        for key, documented_column in documented.items():
            name = strip_identifier_quotes(str(documented_column.get("name") or key))
            documented_by_name[name.casefold()] = (name, documented_column)
        ordered: list[tuple[str, dict, dict]] = []
        # The catalog lists the columns as the warehouse has them, in order, including undocumented ones
        catalog_sorted = sorted(catalog_columns.items(), key=lambda item: (item[1] or {}).get("index") or 0)
        for key, catalog_column in catalog_sorted:
            name = str((catalog_column or {}).get("name") or key)
            _, documented_column = documented_by_name.pop(name.casefold(), (name, {}))
            ordered.append((name, documented_column, catalog_column or {}))
        for name, documented_column in documented_by_name.values():
            ordered.append((name, documented_column, {}))
        columns = []
        for name, documented_column, catalog_column in ordered:
            description = documented_column.get("description") or catalog_column.get("comment") or None
            data_type = (
                documented_column.get("data_type") or catalog_column.get("type") or seed_types.get(name.casefold())
            )
            columns.append(
                DbtColumn(
                    name=name,
                    description=description,
                    data_type=str(data_type) if data_type else None,
                    meta=documented_column.get("meta") or {},
                )
            )
        return columns

    def _add_relation(self, node: dict) -> None:
        resource_type = node.get("resource_type")
        config = node.get("config") or {}
        if resource_type == "source":
            identifier = node.get("identifier") or node.get("name")
            description = node.get("description") or node.get("source_description") or None
        else:
            identifier = node.get("alias") or node.get("name")
            description = node.get("description") or None
        schema = node.get("schema")
        if not identifier or not schema:
            self.stats["skipped_relations_without_a_name"] += 1
            return
        relation = DbtRelation(
            unique_id=node["unique_id"],
            resource_type=str(resource_type),
            name=str(node.get("name") or identifier),
            package_name=node.get("package_name"),
            database=node.get("database"),
            schema_name=strip_identifier_quotes(str(schema)),
            identifier=strip_identifier_quotes(str(identifier)),
            identifier_quoted=self._identifier_quoted(node, str(identifier)),
            relation_name=node.get("relation_name"),
            description=description,
            materialization=config.get("materialized") if resource_type != "source" else None,
            language=node.get("language") if resource_type != "source" else None,
            original_file_path=node.get("original_file_path"),
            raw_code=node.get("raw_code") or None,
            compiled_code=node.get("compiled_code") or None,
            tags=list(node.get("tags") or []),
            meta=node.get("meta") or config.get("meta") or {},
            columns=self._build_columns(node, str(resource_type)),
        )
        relation.notes += self._relation_notes(node)
        self.relations[relation.unique_id] = relation

    def _relation_notes(self, node: dict) -> list[str]:
        notes = []
        config = node.get("config") or {}
        if node.get("resource_type") == "snapshot":
            meta_columns = config.get("snapshot_meta_column_names") or {}
            valid_from = meta_columns.get("dbt_valid_from") or "dbt_valid_from"
            valid_to = meta_columns.get("dbt_valid_to") or "dbt_valid_to"
            current = config.get("dbt_valid_to_current")
            current_condition = f"{valid_to} = {current}" if current else f"{valid_to} IS NULL"
            unique_key = config.get("unique_key")
            key = f" of each {unique_key}" if isinstance(unique_key, str) else ""
            notes.append(
                f"This is a dbt snapshot: it keeps every version{key}, valid from {valid_from} until {valid_to}. "
                f"Filter on {current_condition} for the current version only."
            )
        version = node.get("version")
        latest_version = node.get("latest_version")
        if version is not None and latest_version is not None and str(version) != str(latest_version):
            notes.append(f"This is version {version} of the {node.get('name')} model; the latest is {latest_version}.")
        if node.get("deprecation_date"):
            notes.append(f"dbt marks this model as deprecated from {node['deprecation_date']}.")
        return notes

    def _collect_relations(self) -> None:
        for node in self.nodes.values():
            resource_type = node.get("resource_type")
            if resource_type not in RELATION_RESOURCE_TYPES:
                continue
            if not self._enabled(node):
                self.stats["skipped_disabled_nodes"] += 1
                continue
            if (node.get("config") or {}).get("materialized") == "ephemeral":
                self.ephemeral[node["unique_id"]] = node
                self.stats["skipped_ephemeral_models"] += 1
                continue
            self._add_relation(node)
        for source in self.sources.values():
            if not self._enabled(source):
                self.stats["skipped_disabled_nodes"] += 1
                continue
            self._add_relation(source)
        self.stats["skipped_disabled_nodes"] += sum(
            1
            for entries in (self.manifest.get("disabled") or {}).values()
            for entry in entries
            if entry.get("resource_type") in RELATION_RESOURCE_TYPES
        )

    def _upstreams(self, unique_id: str, seen: set[str]) -> tuple[list[str], list[str]]:
        """The relations a node selects from, looking through ephemeral models, and the ephemeral models used."""
        node = self.nodes.get(unique_id) or self.sources.get(unique_id) or {}
        upstream: list[str] = []
        ephemeral_names: list[str] = []
        for dependency in (node.get("depends_on") or {}).get("nodes") or []:
            if dependency in seen:
                continue
            seen.add(dependency)
            if dependency in self.relations:
                upstream.append(dependency)
            elif dependency in self.ephemeral:
                ephemeral_names.append(str(self.ephemeral[dependency].get("name")))
                more_upstream, more_ephemeral = self._upstreams(dependency, seen)
                upstream += more_upstream
                ephemeral_names += more_ephemeral
        return upstream, ephemeral_names

    def _link_upstreams(self) -> None:
        for relation in self.relations.values():
            relation.depends_on, relation.ephemeral_upstreams = self._upstreams(
                relation.unique_id, {relation.unique_id}
            )

    # References to other relations

    def _find_by_name(self, name: str, package: Optional[str] = None) -> Optional[str]:
        matches = [
            relation
            for relation in self.relations.values()
            if relation.resource_type != "source" and relation.name == name
        ]
        if package:
            matches = [relation for relation in matches if relation.package_name == package] or matches
        return matches[0].unique_id if len(matches) == 1 else None

    def _find_by_relation_name(self, relation_name: str) -> Optional[str]:
        parts = [strip_identifier_quotes(part).casefold() for part in relation_name.split(".") if part.strip()]
        if not parts:
            return None
        matches = []
        for relation in self.relations.values():
            full = [relation.database or "", relation.schema_name, relation.identifier]
            if [part.casefold() for part in full[-len(parts) :]] == parts:  # noqa: E203
                matches.append(relation.unique_id)
        return matches[0] if len(matches) == 1 else None

    def resolve_reference(self, reference: Any) -> Optional[str]:
        """Find the relation that ref('name'), source('source', 'table') or a relation name refers to."""
        if not isinstance(reference, str) or not reference.strip():
            return None
        ref_match = _REF_PATTERN.match(reference)
        if ref_match:
            if ref_match.group("second"):
                return self._find_by_name(ref_match.group("second"), package=ref_match.group("first"))
            return self._find_by_name(ref_match.group("first"))
        source_match = _SOURCE_PATTERN.match(reference)
        if source_match:
            for relation in self.relations.values():
                source = self.sources.get(relation.unique_id) or {}
                if source.get("source_name") == source_match.group("source") and relation.name == source_match.group(
                    "table"
                ):
                    return relation.unique_id
            return None
        return self._find_by_relation_name(reference)

    # Tests

    def _iter_tests(self):
        for test in self.nodes.values():
            if test.get("resource_type") == "test":
                yield test
        for entries in (self.manifest.get("disabled") or {}).values():
            for entry in entries:
                if entry.get("resource_type") == "test":
                    yield entry

    def _tested_relation(self, test: dict) -> Optional[DbtRelation]:
        """The relation a generic test is declared on.

        dbt names it in attached_node, except for a test on a source, where attached_node is empty and the source
        is the test's dependency. A relationships test on a source also depends on the relation it refers to, so
        the source is told apart by the test's model argument, which contains source('name', 'table').
        """
        attached_node = test.get("attached_node")
        if attached_node:
            return self.relations.get(attached_node)
        dependencies = [
            dependency
            for dependency in (test.get("depends_on") or {}).get("nodes") or []
            if dependency in self.sources
        ]
        if len(dependencies) > 1:
            source_call = _SOURCE_CALL.search(str(_test_kwargs(test).get("model") or ""))
            resolved = self.resolve_reference(source_call.group(0)) if source_call else None
            dependencies = [resolved] if resolved in dependencies else []
        return self.relations.get(dependencies[0]) if len(dependencies) == 1 else None

    def _apply_tests(self) -> None:
        accepted: dict[tuple[str, str], list[list[str]]] = defaultdict(list)
        for test in self._iter_tests():
            test_metadata = test.get("test_metadata")
            if not test_metadata:
                self.stats["skipped_singular_tests"] += 1
                continue
            relation = self._tested_relation(test)
            if relation is None:
                self.stats["skipped_tests_without_a_table"] += 1
                continue
            if not self._enabled(test) and not self.include_disabled_tests:
                self.stats["skipped_disabled_tests"] += 1
                continue
            name = str(test_metadata.get("name"))
            kwargs = _test_kwargs(test)
            condition = _TestCondition(test, kwargs)
            column_name = test.get("column_name") or kwargs.get("column_name")
            column = relation.get_column(strip_identifier_quotes(str(column_name))) if column_name else None
            if column_name and column is None:
                column = DbtColumn(name=strip_identifier_quotes(str(column_name)))
                relation.columns.append(column)
            if name in ACCEPTED_VALUES_TESTS or name in VALUES_IN_SET_TESTS:
                if column is None:
                    continue
                if name in ACCEPTED_VALUES_TESTS:
                    values = normalize_accepted_values(
                        kwargs.get("values"), quoted=kwargs.get("quote", True) is not False
                    )
                else:
                    values = normalize_accepted_values(
                        kwargs.get("value_set"), quoted=kwargs.get("quote_values", True) is not False
                    )
                if values is None:
                    self.stats["skipped_unrendered_tests"] += 1
                    continue
                if condition.enforced:
                    accepted[(relation.unique_id, column.name)].append(values)
                else:
                    column.notes.append(condition.qualify(f"Accepted values: {_format_values(values)}"))
                self.stats["mapped_accepted_values_tests"] += 1
            elif name in NOT_NULL_TESTS and column is not None:
                column.notes.append(condition.qualify("Never null"))
                self.stats["mapped_not_null_tests"] += 1
            elif name in UNIQUE_TESTS and column is not None:
                column.notes.append(condition.qualify("Unique"))
                self.stats["mapped_unique_tests"] += 1
            elif name in RELATIONSHIPS_TESTS and column is not None:
                if self._add_relationship(relation, column, test, kwargs):
                    self.stats["mapped_relationships_tests"] += 1
                else:
                    self.stats["skipped_relationships_tests_without_a_table"] += 1
            elif name in UNIQUE_COMBINATION_TESTS:
                combination = kwargs.get("combination_of_columns") or kwargs.get("column_list") or []
                combination = [
                    strip_identifier_quotes(str(item))
                    for item in combination
                    if isinstance(item, str) and "{{" not in item and "{%" not in item
                ]
                if combination:
                    relation.notes.append(
                        condition.qualify(f"Each row is unique on the combination of {', '.join(combination)}")
                    )
                    self.stats["mapped_unique_combination_tests"] += 1
            elif name in RANGE_TESTS and column is not None:
                note = self._range_note(kwargs, condition)
                if note:
                    column.notes.append(note)
                    self.stats["mapped_range_tests"] += 1
            else:
                self.stats["unmapped_tests"] += 1
        for (unique_id, column_name), value_lists in accepted.items():
            column = self.relations[unique_id].get_column(column_name)
            if column is None:
                continue
            allowed = value_lists[0]
            for other in value_lists[1:]:
                allowed = [value for value in allowed if value in other]
            column.accepted_values = allowed

    @staticmethod
    def _range_note(kwargs: dict, condition: _TestCondition) -> Optional[str]:
        min_value, max_value = kwargs.get("min_value"), kwargs.get("max_value")
        strictly = kwargs.get("strictly") is True or kwargs.get("inclusive") is False
        if min_value is not None and max_value is not None:
            statement = f"Values are between {min_value} and {max_value}"
            if strictly:
                statement += " (exclusive)"
        elif min_value is not None:
            statement = f"Values are {'greater than' if strictly else 'at least'} {min_value}"
        elif max_value is not None:
            statement = f"Values are {'less than' if strictly else 'at most'} {max_value}"
        else:
            return None
        return condition.qualify(statement)

    def _add_relationship(self, relation: DbtRelation, column: DbtColumn, test: dict, kwargs: dict) -> bool:
        to_column = kwargs.get("field")
        if not to_column:
            return False
        other_nodes = [
            dependency
            for dependency in (test.get("depends_on") or {}).get("nodes") or []
            if dependency != relation.unique_id
        ]
        if not other_nodes:
            # A relationships test from a model to itself depends only on that model
            target: Optional[str] = relation.unique_id
        elif len(other_nodes) == 1:
            target = other_nodes[0]
        else:
            target = self.resolve_reference(kwargs.get("to"))
        if target is None or target not in self.relations:
            return False
        self._add_foreign_key(
            relation,
            DbtForeignKey(
                column=column.name,
                to_unique_id=target,
                to_column=strip_identifier_quotes(str(to_column)),
                origin="relationships test",
            ),
        )
        return True

    @staticmethod
    def _add_foreign_key(relation: DbtRelation, foreign_key: DbtForeignKey) -> None:
        for existing in relation.foreign_keys:
            if existing.column.casefold() == foreign_key.column.casefold():
                return
        relation.foreign_keys.append(foreign_key)

    # Constraints

    def _constraint_target(self, constraint: dict) -> tuple[Optional[str], list[str]]:
        to_columns = [strip_identifier_quotes(str(column)) for column in constraint.get("to_columns") or []]
        target = self.resolve_reference(constraint.get("to"))
        if target is None and constraint.get("expression"):
            legacy = _LEGACY_FK_EXPRESSION.match(str(constraint["expression"]))
            if legacy:
                target = self._find_by_relation_name(legacy.group("relation"))
                to_columns = to_columns or [
                    strip_identifier_quotes(column) for column in legacy.group("columns").split(",")
                ]
        return target, to_columns

    def _apply_constraint(self, relation: DbtRelation, constraint: dict, columns: list[str]) -> None:
        constraint_type = str(constraint.get("type") or "").lower()
        if constraint_type == "primary_key":
            for column_name in columns:
                if column_name not in relation.primary_key:
                    relation.primary_key.append(column_name)
            self.stats["mapped_primary_key_constraints"] += 1
        elif constraint_type == "foreign_key":
            target, to_columns = self._constraint_target(constraint)
            if target is None or len(to_columns) != len(columns):
                self.stats["skipped_foreign_key_constraints"] += 1
                return
            for column_name, to_column in zip(columns, to_columns):
                self._add_foreign_key(
                    relation,
                    DbtForeignKey(column=column_name, to_unique_id=target, to_column=to_column, origin="constraint"),
                )
            self.stats["mapped_foreign_key_constraints"] += 1
        elif constraint_type in ("not_null", "unique"):
            statement = "Never null." if constraint_type == "not_null" else "Unique."
            if len(columns) == 1:
                column = relation.get_column(columns[0])
                if column is not None and statement not in column.notes:
                    column.notes.append(statement)
            elif constraint_type == "unique" and columns:
                relation.notes.append(f"Each row is unique on the combination of {', '.join(columns)}.")
            self.stats[f"mapped_{constraint_type}_constraints"] += 1
        elif constraint_type == "check" and constraint.get("expression"):
            note = f"Check constraint: {constraint['expression']}."
            if len(columns) == 1 and relation.get_column(columns[0]) is not None:
                relation.get_column(columns[0]).notes.append(note)  # type: ignore[union-attr]
            else:
                relation.notes.append(note)
            self.stats["mapped_check_constraints"] += 1

    def _apply_constraints(self) -> None:
        for unique_id, relation in self.relations.items():
            node = self.nodes.get(unique_id) or {}
            for constraint in node.get("constraints") or []:
                columns = [strip_identifier_quotes(str(column)) for column in constraint.get("columns") or []]
                self._apply_constraint(relation, constraint, columns)
            for key, documented_column in (node.get("columns") or {}).items():
                column_name = strip_identifier_quotes(str(documented_column.get("name") or key))
                for constraint in documented_column.get("constraints") or []:
                    self._apply_constraint(relation, constraint, [column_name])
            # dbt 1.9 and later infer a model's primary key from its constraints and unique and not_null tests
            if not relation.primary_key:
                relation.primary_key = [
                    strip_identifier_quotes(str(column)) for column in node.get("primary_key") or []
                ]
            for column_name in relation.primary_key:
                column = relation.get_column(column_name)
                if column is not None:
                    column.primary_key = True

    def build(self) -> DbtProject:
        self._collect_relations()
        self._link_upstreams()
        self._apply_tests()
        self._apply_constraints()
        version = _artifact_kind_and_version(self.manifest, expected_kind="manifest")
        project = DbtProject(
            project_name=self.metadata.get("project_name"),
            dbt_version=self.metadata.get("dbt_version"),
            manifest_schema_version=version,
            adapter_type=self.metadata.get("adapter_type"),
            generated_at=self.metadata.get("generated_at"),
            invocation_id=self.metadata.get("invocation_id"),
            has_catalog=self.catalog is not None,
            relations=list(self.relations.values()),
            stats=dict(self.stats),
        )
        logger.info(f"Read {len(project.relations)} relations from the dbt manifest")
        return project


def read_dbt_project(
    manifest: ArtifactSource,
    catalog: Optional[ArtifactSource] = None,
    include_disabled_tests: bool = False,
) -> DbtProject:
    """Read dbt artifacts into a DbtProject.

    Parameters
    ----------
    manifest
        dbt's target/manifest.json: a path, the file's bytes, or the parsed JSON.
    catalog
        Optionally dbt's target/catalog.json (written by dbt docs generate), which adds the column types and the
        columns that are not documented in YAML.
    include_disabled_tests
        Also map tests that are disabled in dbt (tests of disabled or ephemeral nodes are always skipped).

    Raises
    ------
    errors.DbtArtifactError
        If an artifact can't be read or isn't a dbt artifact of the expected kind.
    errors.UnsupportedDbtArtifact
        If an artifact uses a schema version that isn't supported.
    """
    manifest_artifact = load_artifact(manifest, kind="manifest")
    catalog_artifact = load_artifact(catalog, kind="catalog") if catalog is not None else None
    builder = _ProjectBuilder(
        manifest=manifest_artifact, catalog=catalog_artifact, include_disabled_tests=include_disabled_tests
    )
    return builder.build()
