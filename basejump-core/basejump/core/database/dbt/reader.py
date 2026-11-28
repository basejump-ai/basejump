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
  they still say which column joins to which. A column keeps one foreign key: a foreign key constraint is preferred
  to a relationships test, and an enforced relationships test to one that only warns or has a where filter; among
  equals the first one is kept. The others are counted in the skipped_extra_foreign_keys stat.
- Disabled tests are ignored unless include_disabled_tests is set (tests of nodes that are disabled or ephemeral
  are ignored either way, since there is no table for them). dbt doesn't record what a disabled test depends on,
  so its table is taken from attached_node or its model argument, and the table a disabled relationships test
  refers to from its to argument.
- not_null, unique and unique combination tests, value range tests and not_null, unique and check constraints become
  notes in the column or table description.
- primary_key constraints set the primary key. Without one, the primary_key dbt infers is used only when an enabled,
  enforced unique test (or unique combination test) covers exactly those columns: dbt infers it from any unique
  test, including ones that only warn and combinations the key is just a part of.
- dbt stores test arguments as written in YAML. A test whose values, bounds or columns still contain Jinja is
  skipped (the skipped_unrendered_tests stat), and so is a test on an SQL expression instead of a column
  (skipped_tests_on_expressions).

Artifacts that can't be read, or whose content doesn't have the shape dbt writes, raise errors.DbtArtifactError.
A catalog.json that describes none of the manifest's relations is rejected as belonging to another project.
"""

import json
import os
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional, Union

from pydantic import ValidationError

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
# A ref(...) or source(...) call anywhere in a test argument, such as "{{ get_where_subquery(ref('orders')) }}"
_REFERENCE_CALL = re.compile(r"\b(?:ref|source)\([^()]*\)")
_LEGACY_FK_EXPRESSION = re.compile(r"^\s*(?P<relation>[^()]+?)\s*\(\s*(?P<columns>[^()]+)\)\s*$")
_IDENTIFIER_QUOTES = "\"`[]'"
# A column name as opposed to an SQL expression. A quoted name may also contain spaces.
_PLAIN_IDENTIFIER = re.compile(r"^[\w$]+$")
_QUOTED_IDENTIFIER = re.compile(r"^[\w$ ]+$")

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

# Which foreign key a column keeps when dbt declares more than one: the highest of these, and the first among equals
_FK_RANK_CONSTRAINT = 2
_FK_RANK_ENFORCED_TEST = 1
_FK_RANK_OTHER_TEST = 0

# What reading an artifact with an unexpected shape raises
_MALFORMED_ERRORS = (AttributeError, KeyError, TypeError, ValueError, ValidationError, RecursionError)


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
    elif isinstance(source, (bytes, bytearray, str, os.PathLike)):
        if isinstance(source, (bytes, bytearray)):
            raw = bytes(source)
        else:
            try:
                raw = Path(source).read_bytes()
            except (OSError, ValueError) as e:
                # A path with a NUL character in it is a ValueError
                raise errors.DbtArtifactError(f"Couldn't read the dbt {kind}.json at {source!r}: {e}") from e
        try:
            artifact = json.loads(raw)
        except RecursionError as e:
            raise errors.DbtArtifactError(f"The dbt {kind}.json isn't valid JSON: it is nested too deeply") from e
        except (UnicodeDecodeError, ValueError) as e:
            raise errors.DbtArtifactError(f"The dbt {kind}.json isn't valid JSON: {e}") from e
    else:
        raise errors.DbtArtifactError(
            f"The dbt {kind}.json must be given as a path, bytes or parsed JSON, not {type(source).__name__}"
        )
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
    _check_entries(artifact, kind, "nodes", unique_ids=kind == "manifest")
    _check_entries(artifact, kind, "sources", unique_ids=kind == "manifest")
    if kind == "manifest":
        _check_disabled(artifact)
    return artifact


def _check_entries(artifact: dict, kind: str, section: str, unique_ids: bool) -> None:
    """Check that a section of an artifact (which may be missing or null) maps unique IDs to objects.

    In a manifest, each object must also carry the unique ID it is listed under.
    """
    entries = artifact.get(section)
    if entries is None:
        return
    if not isinstance(entries, dict):
        raise errors.DbtArtifactError(f"The dbt {kind}.json is malformed: {section} must be an object")
    for key, entry in entries.items():
        if not isinstance(entry, dict):
            raise errors.DbtArtifactError(
                f"The dbt {kind}.json is malformed: the entry for {key!r} in {section} must be an object"
            )
        if unique_ids and entry.get("unique_id") != key:
            raise errors.DbtArtifactError(
                f"The dbt {kind}.json is malformed: the entry for {key!r} in {section} has no matching unique_id"
            )


def _check_disabled(manifest: dict) -> None:
    """Check that the manifest's disabled section (which may be missing or null) maps unique IDs to lists of nodes."""
    disabled = manifest.get("disabled")
    if disabled is None:
        return
    if not isinstance(disabled, dict):
        raise errors.DbtArtifactError("The dbt manifest.json is malformed: disabled must be an object")
    for key, entries in disabled.items():
        if not isinstance(entries, list) or not all(isinstance(entry, dict) for entry in entries):
            raise errors.DbtArtifactError(
                f"The dbt manifest.json is malformed: the entry for {key!r} in disabled must be a list of objects"
            )


def _malformed_detail(error: Exception) -> str:
    if isinstance(error, ValidationError):
        first = error.errors()[0]
        location = ".".join(str(part) for part in first["loc"])
        return f"{error.title} {location}: {first['msg']}"
    return f"{type(error).__name__}: {error}"


def _has_jinja(value: Any) -> bool:
    """Whether a test argument is still a Jinja template, which dbt only renders when it runs the test."""
    return isinstance(value, str) and ("{{" in value or "{%" in value)


def _column_key(name: Any) -> str:
    """A column name in the form used to compare column sets: without identifier quotes and ignoring case."""
    return strip_identifier_quotes(str(name)).casefold()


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
    """Turn the values of an accepted values test into the strings Basejump stores as distinct values.

    Returns None when the values are not known: they are not a list, or one of them is still a Jinja template.
    """
    if not isinstance(values, (list, tuple)) or any(_has_jinja(value) for value in values):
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


@dataclass
class _ForeignKeyCandidate:
    foreign_key: DbtForeignKey
    rank: int
    # Identifies the test or constraint that declares it (a constraint on several columns declares several)
    declaration: int
    # The stat that counts the declaration when its foreign key is kept
    stat: str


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
        # The column sets that an enabled, enforced unique or unique combination test covers, by relation
        self.enforced_unique: dict[str, set[frozenset[str]]] = defaultdict(set)
        # Every foreign key dbt declares, by relation and then by column (ignoring case), in the order read
        self.foreign_key_candidates: dict[str, dict[str, list[_ForeignKeyCandidate]]] = defaultdict(
            lambda: defaultdict(list)
        )
        self.declarations = 0
        # The unique ID of the node being read, to name it when it turns out to be malformed
        self.reading: Optional[str] = None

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
        try:
            catalog_sorted = sorted(catalog_columns.items(), key=lambda item: (item[1] or {}).get("index") or 0)
        except TypeError as e:
            raise errors.DbtArtifactError(
                f"The dbt catalog.json is malformed: the column indexes of {node['unique_id']} can't be ordered"
            ) from e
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
            self.reading = node["unique_id"]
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
            self.reading = source["unique_id"]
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
        self.reading = None

    def _check_catalog(self) -> None:
        """Count the relations the catalog describes, and reject a catalog that only describes other relations.

        A catalog with no entries at all is accepted and adds nothing: dbt docs generate --empty-catalog writes one.
        """
        if self.catalog is None:
            return
        matched = 0
        for relation in self.relations.values():
            section = self.catalog.get("sources" if relation.resource_type == "source" else "nodes") or {}
            matched += relation.unique_id in section
        has_entries = bool(self.catalog.get("nodes") or self.catalog.get("sources"))
        if self.relations and has_entries and not matched:
            raise errors.DbtArtifactError(
                "The dbt catalog.json doesn't belong to this manifest.json: it has no entry for any of the "
                "manifest's relations. Use the catalog.json that dbt docs generate wrote for the same project."
            )
        self.stats["catalog_relations_matched"] = matched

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

    def _resolve_argument(self, value: Any) -> Optional[str]:
        """Find the relation named by a test's model or to argument.

        The argument is kept as written: a ref(...) or source(...) call, possibly inside Jinja, or a relation name.
        """
        if not isinstance(value, str):
            return None
        call = _REFERENCE_CALL.search(value)
        if call:
            return self.resolve_reference(call.group(0))
        return None if _has_jinja(value) else self.resolve_reference(value)

    # Tests

    def _iter_tests(self) -> Iterator[tuple[dict, bool]]:
        """Every test with whether it is disabled: by its config, or by being in the manifest's disabled section."""
        for test in self.nodes.values():
            if test.get("resource_type") == "test":
                yield test, not self._enabled(test)
        for entries in (self.manifest.get("disabled") or {}).values():
            for entry in entries:
                if entry.get("resource_type") == "test":
                    yield entry, True

    def _tested_relation(self, test: dict, disabled: bool) -> Optional[DbtRelation]:
        """The relation a generic test is declared on.

        dbt names it in attached_node, except for a test on a source, where attached_node is empty and the source
        is the test's dependency. A relationships test on a source also depends on the relation it refers to, so
        the source is told apart by the test's model argument, which contains source('name', 'table').

        dbt leaves the dependencies of a disabled test empty or incomplete, so for a disabled test only the model
        argument is used.
        """
        attached_node = test.get("attached_node")
        if attached_node:
            return self.relations.get(attached_node)
        if disabled:
            tested = self._resolve_argument(_test_kwargs(test).get("model"))
            return self.relations.get(tested) if tested else None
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
        for test, disabled in self._iter_tests():
            self.reading = test.get("unique_id")
            test_metadata = test.get("test_metadata")
            if not test_metadata:
                self.stats["skipped_singular_tests"] += 1
                continue
            relation = self._tested_relation(test, disabled)
            if relation is None:
                self.stats["skipped_tests_without_a_table"] += 1
                continue
            if disabled and not self.include_disabled_tests:
                self.stats["skipped_disabled_tests"] += 1
                continue
            name = str(test_metadata.get("name"))
            kwargs = _test_kwargs(test)
            condition = _TestCondition(test, kwargs)
            # Whether the warehouse data is known to pass the test: dbt runs it, on every row, and fails the build
            enforced = condition.enforced and not disabled
            column_name = test.get("column_name") or kwargs.get("column_name")
            column: Optional[DbtColumn] = None
            if column_name:
                plain_name = strip_identifier_quotes(str(column_name))
                column = relation.get_column(plain_name)
                if column is None:
                    # A column that isn't documented is added, but column_name can also be an SQL expression,
                    # such as lower(customer_id), which is not a column to describe
                    quoted = plain_name != str(column_name).strip()
                    if not (_QUOTED_IDENTIFIER if quoted else _PLAIN_IDENTIFIER).match(plain_name):
                        self.stats["skipped_tests_on_expressions"] += 1
                        continue
                    column = DbtColumn(name=plain_name)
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
                if enforced:
                    self.enforced_unique[relation.unique_id].add(frozenset({_column_key(column.name)}))
                self.stats["mapped_unique_tests"] += 1
            elif name in RELATIONSHIPS_TESTS and column is not None:
                rank = _FK_RANK_ENFORCED_TEST if enforced else _FK_RANK_OTHER_TEST
                if not self._add_relationship(relation, column, test, kwargs, disabled=disabled, rank=rank):
                    self.stats["skipped_relationships_tests_without_a_table"] += 1
            elif name in UNIQUE_COMBINATION_TESTS:
                combination = kwargs.get("combination_of_columns") or kwargs.get("column_list")
                if not combination:
                    self.stats["unmapped_tests"] += 1
                elif not isinstance(combination, list) or not all(
                    isinstance(item, str) and not _has_jinja(item) for item in combination
                ):
                    # Leaving out a column that is still a template would claim uniqueness on too few columns
                    self.stats["skipped_unrendered_tests"] += 1
                else:
                    combination = [strip_identifier_quotes(item) for item in combination]
                    relation.notes.append(
                        condition.qualify(f"Each row is unique on the combination of {', '.join(combination)}")
                    )
                    if enforced:
                        self.enforced_unique[relation.unique_id].add(frozenset(map(_column_key, combination)))
                    self.stats["mapped_unique_combination_tests"] += 1
            elif name in RANGE_TESTS and column is not None:
                note = self._range_note(kwargs, condition)
                if note:
                    column.notes.append(note)
                    self.stats["mapped_range_tests"] += 1
                elif _has_jinja(kwargs.get("min_value")) or _has_jinja(kwargs.get("max_value")):
                    self.stats["skipped_unrendered_tests"] += 1
            else:
                self.stats["unmapped_tests"] += 1
        self.reading = None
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
        if _has_jinja(min_value) or _has_jinja(max_value):
            return None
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

    def _add_relationship(
        self, relation: DbtRelation, column: DbtColumn, test: dict, kwargs: dict, disabled: bool, rank: int
    ) -> bool:
        """Record the foreign key a relationships test declares. Returns False when its target isn't a relation."""
        to_column = kwargs.get("field")
        if not to_column:
            return False
        named_target = self._resolve_argument(kwargs.get("to"))
        dependencies = (test.get("depends_on") or {}).get("nodes") or []
        other_nodes = [dependency for dependency in dependencies if dependency != relation.unique_id]
        target: Optional[str]
        if disabled or not dependencies:
            # dbt records no (or not all) dependencies for a disabled test, so they say nothing about the target
            target = named_target
        elif not other_nodes:
            # A relationships test from a model to itself depends only on that model
            target = relation.unique_id if named_target in (None, relation.unique_id) else None
        elif len(other_nodes) == 1:
            target = other_nodes[0]
        else:
            target = named_target
        if target is None or target not in self.relations:
            return False
        self.declarations += 1
        self._add_foreign_key(
            relation,
            DbtForeignKey(
                column=column.name,
                to_unique_id=target,
                to_column=strip_identifier_quotes(str(to_column)),
                origin="relationships test",
            ),
            rank=rank,
            stat="mapped_relationships_tests",
        )
        return True

    def _add_foreign_key(self, relation: DbtRelation, foreign_key: DbtForeignKey, rank: int, stat: str) -> None:
        candidate = _ForeignKeyCandidate(foreign_key=foreign_key, rank=rank, declaration=self.declarations, stat=stat)
        self.foreign_key_candidates[relation.unique_id][foreign_key.column.casefold()].append(candidate)

    def _resolve_foreign_keys(self) -> None:
        """Give each column the one foreign key Basejump can store for it, and count what was kept and dropped.

        A test or constraint counts as mapped when a foreign key it declares is kept, or is the same as the one
        kept. Every other foreign key counts in skipped_extra_foreign_keys.
        """
        for unique_id, by_column in self.foreign_key_candidates.items():
            relation = self.relations[unique_id]
            mapped: dict[int, str] = {}
            for candidates in by_column.values():
                # max returns the first of the candidates that share the highest rank
                kept = max(candidates, key=lambda candidate: candidate.rank)
                relation.foreign_keys.append(kept.foreign_key)
                for candidate in candidates:
                    same = (
                        candidate.foreign_key.to_unique_id == kept.foreign_key.to_unique_id
                        and candidate.foreign_key.to_column.casefold() == kept.foreign_key.to_column.casefold()
                    )
                    if same:
                        mapped[candidate.declaration] = candidate.stat
                    else:
                        self.stats["skipped_extra_foreign_keys"] += 1
            for stat in mapped.values():
                self.stats[stat] += 1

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
        if any(_has_jinja(column_name) for column_name in columns):
            # A template is not a column name, and a key or note without that column would be wrong
            self.stats["skipped_unrendered_constraints"] += 1
            return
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
            self.declarations += 1
            for column_name, to_column in zip(columns, to_columns):
                self._add_foreign_key(
                    relation,
                    DbtForeignKey(column=column_name, to_unique_id=target, to_column=to_column, origin="constraint"),
                    rank=_FK_RANK_CONSTRAINT,
                    stat="mapped_foreign_key_constraints",
                )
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
            self.reading = unique_id
            node = self.nodes.get(unique_id) or {}
            for constraint in node.get("constraints") or []:
                columns = [strip_identifier_quotes(str(column)) for column in constraint.get("columns") or []]
                self._apply_constraint(relation, constraint, columns)
            for key, documented_column in (node.get("columns") or {}).items():
                column_name = strip_identifier_quotes(str(documented_column.get("name") or key))
                for constraint in documented_column.get("constraints") or []:
                    self._apply_constraint(relation, constraint, [column_name])
            if not relation.primary_key:
                relation.primary_key = self._inferred_primary_key(relation, node)
            for column_name in relation.primary_key:
                column = relation.get_column(column_name)
                if column is not None:
                    column.primary_key = True
        self.reading = None

    def _inferred_primary_key(self, relation: DbtRelation, node: dict) -> list[str]:
        """The primary key dbt infers for a model without a primary_key constraint, when the data is sure to have it.

        dbt 1.9 and later infer the key from the not_null columns of any unique or unique combination test: also of
        a test that only warns or is disabled, and of a combination the columns are only a part of. So the key is
        kept only when an enabled, enforced unique or unique combination test covers exactly its columns.
        """
        inferred = node.get("primary_key") or []
        if isinstance(inferred, str):
            inferred = [inferred]
        if not inferred:
            return []
        columns = [strip_identifier_quotes(str(column)) for column in inferred]
        backed = frozenset(map(_column_key, columns)) in self.enforced_unique.get(relation.unique_id, set())
        if not backed or any(_has_jinja(column) for column in columns):
            self.stats["skipped_inferred_primary_keys"] += 1
            return []
        return columns

    def build(self) -> DbtProject:
        try:
            return self._build()
        except errors.DbtArtifactError:
            raise
        except _MALFORMED_ERRORS as e:
            artifacts = "manifest.json" if self.catalog is None else "manifest.json or catalog.json"
            where = f" (while reading {self.reading})" if self.reading else ""
            raise errors.DbtArtifactError(f"The dbt {artifacts} is malformed{where}: {_malformed_detail(e)}") from e

    def _build(self) -> DbtProject:
        self._collect_relations()
        self._check_catalog()
        self._link_upstreams()
        self._apply_tests()
        self._apply_constraints()
        self._resolve_foreign_keys()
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
        If an artifact can't be read, isn't a dbt artifact of the expected kind or is malformed, or if the catalog
        describes none of the manifest's relations.
    errors.UnsupportedDbtArtifact
        If an artifact uses a schema version that isn't supported.
    """
    manifest_artifact = load_artifact(manifest, kind="manifest")
    catalog_artifact = load_artifact(catalog, kind="catalog") if catalog is not None else None
    builder = _ProjectBuilder(
        manifest=manifest_artifact, catalog=catalog_artifact, include_disabled_tests=include_disabled_tests
    )
    return builder.build()
