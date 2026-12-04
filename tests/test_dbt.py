# mypy: disable-error-code="arg-type,attr-defined,union-attr,index"
# (the tests pass simple stand-ins for sessions, inspectors and table managers)
"""Indexing a database from dbt artifacts: the reader, the mapping onto Basejump's tables and columns, the overlay
inspector, storage, the migration and the dbt code tool.

These tests need no warehouse, Postgres, Redis or LLM: the warehouse inspector is a fake, storage runs on SQLite
and sessions are mocks. Run them with --noconftest. Two fixtures are used: an excerpt of a manifest of The Tuva
Project (tests/fixtures/dbt_tuva) and a tiny project with a contract and a catalog (tests/fixtures/dbt_shop).

Set DBT_MANIFEST_PATH (and optionally DBT_CATALOG_PATH) to also run the checks against a full manifest.
"""

import asyncio
import copy
import datetime
import importlib.util
import io
import json
import os
import re
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest import mock

import pytest
import sqlalchemy as sa
from alembic.operations import Operations
from alembic.runtime.migration import MigrationContext
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles

from basejump.core.database.crud import crud_dbt, crud_table
from basejump.core.database.dbt import read_dbt_project
from basejump.core.database.dbt.project import DbtProject
from basejump.core.database.dbt.reader import load_artifact, normalize_accepted_values
from basejump.core.database.inspector.base import BaseInspector
from basejump.core.database.inspector.dbt import DbtInspector
from basejump.core.database.manager import TableManager
from basejump.core.models import constants, enums, errors, models
from basejump.core.models import schemas as sch
from basejump.core.service.agents.tools import dbt as dbt_tool_module
from basejump.core.service.agents.tools.base import MAX_TOOL_DESCRIPTION_CHARS
from basejump.core.service.agents.tools.dbt import MAX_CODE_CHARS, DbtCodeTool
from basejump.core.service.agents.types import data_chat

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TUVA_MANIFEST = FIXTURES / "dbt_tuva" / "manifest.json"
SHOP_MANIFEST = FIXTURES / "dbt_shop" / "manifest.json"
SHOP_CATALOG = FIXTURES / "dbt_shop" / "catalog.json"
MIGRATION = next(
    (Path(__file__).resolve().parents[1] / "basejump-core" / "basejump" / "alembic" / "versions").glob(
        "*-27c6730b6a84_add_dbt_metadata_tables.py"
    )
)

ELIGIBILITY = "model.the_tuva_project.input_layer__eligibility"
RACE = "seed.the_tuva_project.terminology__race"
HIV = "model.the_tuva_project.chronic_conditions__cms_chronic_conditions_hiv_aids"


@pytest.fixture(scope="module")
def tuva() -> DbtProject:
    return read_dbt_project(TUVA_MANIFEST)


@pytest.fixture(scope="module")
def shop() -> DbtProject:
    return read_dbt_project(SHOP_MANIFEST, SHOP_CATALOG)


# Synthetic manifests, for cases the fixtures don't have


def manifest(nodes=(), sources=(), disabled=None, quoting=None, version=12) -> dict:
    return {
        "metadata": {
            "dbt_schema_version": f"https://schemas.getdbt.com/dbt/manifest/v{version}.json",
            "dbt_version": "1.11.2",
            "adapter_type": "snowflake",
            "project_name": "proj",
            "quoting": quoting if quoting is not None else {"identifier": False},
        },
        "nodes": {node["unique_id"]: node for node in nodes},
        "sources": {source["unique_id"]: source for source in sources},
        "disabled": disabled or {},
    }


def model(
    name, schema="ANALYTICS", alias=None, columns=None, materialized="table", enabled=True, depends_on=(), **extra
):
    node = {
        "unique_id": f"model.proj.{name}",
        "resource_type": "model",
        "name": name,
        "package_name": "proj",
        "database": "DB",
        "schema": schema,
        "alias": alias or name,
        "description": f"The {name} model.",
        "columns": {column: {"name": column, "description": f"The {column} column."} for column in columns or []},
        "config": {"enabled": enabled, "materialized": materialized},
        "depends_on": {"nodes": list(depends_on)},
        "raw_code": f"select * from {name}_upstream",
        "original_file_path": f"models/{name}.sql",
    }
    node.update(extra)
    return node


def generic_test(name, attached, column=None, severity="ERROR", where=None, enabled=True, depends_on=None, **kwargs):
    config = {"enabled": enabled, "severity": severity, "where": where, "error_if": "!= 0"}
    config.update(kwargs.pop("config", {}))
    return {
        "unique_id": f"test.proj.{name}_{attached.split('.')[-1]}_{column}_{uuid.uuid4().hex[:6]}",
        "resource_type": "test",
        "attached_node": attached,
        "column_name": column,
        "test_metadata": {"name": name, "kwargs": {"column_name": column, **kwargs}, "namespace": None},
        "config": config,
        "depends_on": {"nodes": depends_on if depends_on is not None else [attached]},
    }


# A warehouse inspector that answers from a dictionary


class FakeWarehouseInspector(BaseInspector):
    def __init__(self, tables: dict, comments=None, foreign_keys=None):
        """tables maps (schema, table) to a list of (column name, type)."""
        self.tables = tables
        self.comments = comments or {}
        self.foreign_keys = foreign_keys or {}
        self.inspector = SimpleNamespace(default_schema_name="main")

    @classmethod
    def inspect(cls, conn):
        raise NotImplementedError

    def _key(self, schema, table_name):
        # Like Snowflake, the schema name is not case sensitive
        return next(key for key in self.tables if key[0].casefold() == str(schema).casefold() and key[1] == table_name)

    def get_table_names(self, schema=None, include_views=False, include_materialized_views=False, **kwargs):
        return [table for table_schema, table in self.tables if table_schema.casefold() == str(schema).casefold()]

    def get_permitted_table_names(self, schema=None, **kwargs):
        return self.get_table_names(schema=schema)

    def get_permitted_schema_names(self):
        return sorted({schema for schema, _ in self.tables})

    def get_table_comment(self, table_name, schema=None):
        return {"text": self.comments.get((schema, table_name))}

    def get_columns(self, table_name, schema=None):
        return [
            {"name": name, "type": data_type, "comment": None}
            for name, data_type in self.tables[self._key(schema, table_name)]
        ]

    def get_foreign_keys(self, table_name, schema=None):
        return copy.deepcopy(self.foreign_keys.get((schema, table_name), []))


def tuva_warehouse() -> FakeWarehouseInspector:
    """The Tuva tables as SQLAlchemy reports them from Snowflake (unquoted names in lower case)."""
    return FakeWarehouseInspector(
        tables={
            ("input_layer", "input_layer__eligibility"): [
                ("person_id", "VARCHAR(16777216)"),
                ("gender", "VARCHAR(16777216)"),
                ("race", "VARCHAR(16777216)"),
                ("payer_type", "VARCHAR(16777216)"),
                ("state", "VARCHAR(16777216)"),
                ("birth_date", "DATE"),
                ("loaded_by_etl", "VARCHAR(16777216)"),  # Not documented in dbt
            ],
            ("terminology", "race"): [("code", "VARCHAR(16777216)"), ("description", "VARCHAR(16777216)")],
            ("chronic_conditions", "_int_cms_chronic_condition_hiv_aids"): [
                ("person_id", "VARCHAR(16777216)"),
                ("condition", "VARCHAR(16777216)"),
            ],
        },
        comments={("terminology", "race"): "A warehouse comment"},
    )


# Reader


def test_reader_accepts_a_path_bytes_or_parsed_json():
    parsed = json.loads(TUVA_MANIFEST.read_bytes())
    from_path = read_dbt_project(TUVA_MANIFEST)
    assert read_dbt_project(str(TUVA_MANIFEST)) == from_path
    assert read_dbt_project(TUVA_MANIFEST.read_bytes()) == from_path
    assert read_dbt_project(parsed) == from_path
    assert from_path.manifest_schema_version == 12
    assert from_path.dbt_version == "1.11.2"
    assert from_path.project_name == "integration_tests"
    assert from_path.adapter_type == "duckdb"
    assert not from_path.has_catalog


@pytest.mark.parametrize(
    "content, error, message",
    [
        (b"{not json", errors.DbtArtifactError, "isn't valid JSON"),
        (b"\xff\xfe", errors.DbtArtifactError, "isn't valid JSON"),
        (b"[1, 2]", errors.DbtArtifactError, "must be a JSON object"),
        (b'{"nodes": {}}', errors.DbtArtifactError, "no metadata.dbt_schema_version"),
        (
            json.dumps(manifest(version=11)).encode(),
            errors.UnsupportedDbtArtifact,
            "schema v11 isn't supported",
        ),
        (
            json.dumps(
                {"metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"}}
            ).encode(),
            errors.DbtArtifactError,
            "got a catalog.json",
        ),
        (
            json.dumps({"metadata": manifest()["metadata"]}).encode(),
            errors.DbtArtifactError,
            "has no nodes",
        ),
    ],
)
def test_reader_rejects_unreadable_or_unsupported_manifests(content, error, message):
    with pytest.raises(error, match=message):
        read_dbt_project(content)


def test_reader_rejects_a_missing_file_and_a_manifest_given_as_catalog(tmp_path):
    with pytest.raises(errors.DbtArtifactError, match="Couldn't read"):
        read_dbt_project(tmp_path / "missing.json")
    with pytest.raises(errors.DbtArtifactError, match="Expected a dbt catalog.json but got a manifest.json"):
        read_dbt_project(TUVA_MANIFEST, catalog=TUVA_MANIFEST)
    assert issubclass(errors.UnsupportedDbtArtifact, errors.DbtArtifactError)


def test_reader_keeps_relations_and_skips_ephemeral_disabled_tests_and_operations(tuva):
    by_type = {relation.unique_id: relation.resource_type for relation in tuva.relations}
    assert by_type[ELIGIBILITY] == "model"
    assert by_type[RACE] == "seed"
    assert by_type["snapshot.the_tuva_project.cms_hcc__patient_risk_scores_snapshot"] == "snapshot"
    assert by_type["source.integration_tests.source_input.eligibility"] == "source"
    assert "model.the_tuva_project.ahrq_measures__stg_pqi_patient" not in by_type  # ephemeral
    assert "model.the_tuva_project.data_quality__data_quality_test_summary" not in by_type  # disabled
    assert not [unique_id for unique_id in by_type if unique_id.startswith(("test.", "operation."))]
    assert tuva.stats["skipped_ephemeral_models"] == 1
    assert tuva.stats["skipped_disabled_nodes"] == 1
    # The disabled model's tests are skipped since there is no table for them
    assert tuva.stats["skipped_tests_without_a_table"] >= 2


def test_reader_uses_the_resolved_schema_and_alias(tuva):
    hiv = tuva.get_relation(HIV)
    assert (hiv.database, hiv.schema_name, hiv.identifier) == (
        "tuva",
        "chronic_conditions",
        "_int_cms_chronic_condition_hiv_aids",
    )
    assert hiv.name == "chronic_conditions__cms_chronic_conditions_hiv_aids"
    source = tuva.get_relation("source.integration_tests.source_input.eligibility")
    assert (source.database, source.schema_name, source.identifier) == ("dev_ci_testing", "input_layer", "eligibility")


def test_reader_looks_through_ephemeral_models_for_upstreams(tuva):
    relation = tuva.get_relation("model.the_tuva_project.ahrq_measures__int_pqi_shared_exclusion_missing_age")
    assert relation.depends_on == ["model.the_tuva_project.core__patient"]
    assert relation.ephemeral_upstreams == ["ahrq_measures__stg_pqi_patient"]
    assert tuva.get_relation(ELIGIBILITY).depends_on == ["model.integration_tests.eligibility"]


def test_find_relation_matches_case_insensitively_and_prefers_the_connection_database(tuva):
    assert tuva.find_relation("INPUT_LAYER", "INPUT_LAYER__ELIGIBILITY").unique_id == ELIGIBILITY
    # A model and a source both live at input_layer.eligibility, in different databases
    assert tuva.find_relation("input_layer", "eligibility", database="tuva").resource_type == "model"
    assert tuva.find_relation("input_layer", "eligibility", database="DEV_CI_TESTING").resource_type == "source"
    # Without a database to choose by, the model is preferred over the source since it has the code
    assert tuva.find_relation("input_layer", "eligibility").resource_type == "model"
    assert tuva.find_relation("input_layer", "no_such_table") is None


def test_quoted_mixed_case_identifiers_match_only_exactly():
    nodes = [model("Orders", schema="analytics"), model("events", schema="analytics")]
    project = read_dbt_project(manifest(nodes=nodes, quoting={"identifier": True}))
    assert project.find_relation("analytics", "Orders") is not None
    assert project.find_relation("analytics", "orders") is None
    # A quoted name in one case is folded by no warehouse, so any case still matches it
    assert project.find_relation("ANALYTICS", "EVENTS") is not None
    unquoted = read_dbt_project(manifest(nodes=nodes, quoting={"identifier": False}))
    assert unquoted.find_relation("analytics", "orders") is not None


# Mapping


def test_table_and_column_descriptions(tuva, shop):
    race = tuva.get_relation(RACE)
    assert race.description
    assert race.basejump_description() == race.description.strip()
    eligibility = tuva.get_relation(ELIGIBILITY)
    assert eligibility.get_column("gender").description.startswith(eligibility.get_column("gender").description[:10])
    assert eligibility.get_column("person_id").description
    # Doc blocks are already resolved in the manifest
    assert shop.get_relation("model.shop.orders").description == "Orders with a positive amount, one row per order."
    # A source without its own description takes the source's
    source = read_dbt_project(
        manifest(
            sources=[
                {
                    "unique_id": "source.proj.crm.accounts",
                    "resource_type": "source",
                    "name": "accounts",
                    "source_name": "crm",
                    "schema": "RAW",
                    "identifier": "ACCOUNTS",
                    "description": "",
                    "source_description": "Raw CRM export.",
                    "columns": {},
                    "config": {"enabled": True},
                }
            ]
        )
    )
    assert source.relations[0].description == "Raw CRM export."


def test_column_type_comes_from_yaml_then_catalog_then_seed_types(shop, tuva):
    customers = shop.get_relation("model.shop.customers")
    assert customers.get_column("customer_id").data_type == "integer"  # YAML data_type wins over the catalog
    raw_orders = shop.get_relation("seed.shop.raw_orders")
    assert [column.name for column in raw_orders.columns] == ["id", "customer_id", "status", "amount"]
    assert raw_orders.get_column("amount").data_type == "INTEGER"  # From the catalog
    race = tuva.get_relation(RACE)
    assert race.get_column("description").data_type  # From the seed's column_types
    snapshot = shop.get_relation("snapshot.shop.customers_snapshot")
    # Undocumented columns come from the catalog
    assert "dbt_valid_to" in [column.name for column in snapshot.columns]


def test_enforced_accepted_values_become_the_columns_values(tuva, shop):
    assert tuva.get_relation(HIV).get_column("condition").accepted_values == [
        "Human Immunodeficiency Virus and/or Acquired Immunodeficiency Syndrome (HIV/AIDS)"
    ]
    assert shop.get_relation("model.shop.customers").get_column("Customer_Status").accepted_values == [
        "active",
        "churned",
    ]


def test_warn_and_where_accepted_values_become_notes(tuva, shop):
    gender = tuva.get_relation(ELIGIBILITY).get_column("gender")
    assert gender.accepted_values is None
    assert (
        "Accepted values: 'male', 'female', 'unknown' (dbt only warns when this fails" in gender.basejump_description()
    )
    status = shop.get_relation("model.shop.orders").get_column("status")
    # The enforced test sets the values, the where test and the warn-level dbt-expectations test are notes
    assert status.accepted_values == ["placed", "shipped", "returned"]
    assert "Accepted values: 'placed', 'shipped' where amount > 15." in status.notes
    assert any("'lost'" in note and "only warns" in note for note in status.notes)


def test_accepted_values_null_and_quote_handling(shop, tuva):
    # quote: false keeps the SQL text of the values
    assert shop.get_relation("model.shop.orders").get_column("is_returned").accepted_values == ["0", "1"]
    assert normalize_accepted_values(["'a'", "'it''s'", 3, True], quoted=False) == ["a", "it's", "3", "true"]
    assert normalize_accepted_values(["a", 3, None, "a"], quoted=True) == ["a", "3"]
    assert normalize_accepted_values("{{ var('values') }}") is None
    # A None among the values is not a value (Tuva lists None for enrollment_status)
    note = tuva.get_relation(ELIGIBILITY).get_column("enrollment_status").notes[0]
    assert "'Continuing', 'New', 'Institutional', 'ESRD' (" in note


def test_values_in_set_tests_intersections_and_tolerated_failures():
    orders = model("orders", columns=["status", "kind", "flag"])
    uid = orders["unique_id"]
    tests = [
        generic_test("accepted_values", uid, "status", values=["a", "b", "c"]),
        generic_test("accepted_values", uid, "status", values=["b", "c", "d"]),
        generic_test("expect_column_values_to_be_in_set", uid, "kind", value_set=["x", "y"]),
        generic_test("accepted_values", uid, "flag", values=["1"], config={"error_if": ">10"}),
        generic_test("accepted_values", uid, "status", values=["z"], enabled=False),
    ]
    project = read_dbt_project(manifest(nodes=[orders, *tests]))
    relation = project.get_relation(uid)
    assert relation.get_column("status").accepted_values == ["b", "c"]
    assert relation.get_column("kind").accepted_values == ["x", "y"]
    assert relation.get_column("flag").accepted_values is None  # Failures are tolerated
    assert "only warns" in relation.get_column("flag").notes[0]
    assert project.stats["skipped_disabled_tests"] == 1
    with_disabled = read_dbt_project(manifest(nodes=[orders, *tests]), include_disabled_tests=True)
    assert with_disabled.get_relation(uid).get_column("status").accepted_values == []


def test_relationships_tests_become_foreign_keys(tuva):
    foreign_keys = {fk.column: fk for fk in tuva.get_relation(ELIGIBILITY).foreign_keys}
    assert foreign_keys["race"].to_unique_id == RACE
    assert foreign_keys["race"].to_column == "description"
    assert foreign_keys["race"].origin == "relationships test"
    assert {"race", "payer_type", "state"} <= set(foreign_keys)


def test_relationships_to_itself_and_to_a_missing_table():
    employees = model("employees", columns=["id", "manager_id", "team_id"])
    uid = employees["unique_id"]
    tests = [
        generic_test("relationships", uid, "manager_id", to="ref('employees')", field="id"),
        generic_test(
            "relationships", uid, "team_id", to="ref('teams')", field="id", depends_on=[uid, "model.proj.teams"]
        ),
    ]
    project = read_dbt_project(manifest(nodes=[employees, *tests]))
    foreign_keys = project.get_relation(uid).foreign_keys
    assert [(fk.column, fk.to_unique_id, fk.to_column) for fk in foreign_keys] == [("manager_id", uid, "id")]
    assert project.stats["skipped_relationships_tests_without_a_table"] == 1


def test_tests_on_sources_are_mapped():
    """dbt leaves attached_node empty for a test on a source: the source is the test's dependency."""

    def source(table, columns):
        return {
            "unique_id": f"source.proj.crm.{table}",
            "resource_type": "source",
            "source_name": "crm",
            "name": table,
            "identifier": table,
            "package_name": "proj",
            "database": "DB",
            "schema": "RAW",
            "columns": {column: {"name": column} for column in columns},
        }

    def source_test(name, table, column, depends_on=None, **kwargs):
        test = generic_test(
            name,
            f"source.proj.crm.{table}",
            column,
            depends_on=depends_on,
            model=f"{{{{ get_where_subquery(source('crm', '{table}')) }}}}",
            **kwargs,
        )
        test["attached_node"] = None
        return test

    accounts, contacts = source("accounts", ["id", "tier"]), source("contacts", ["id", "account_id"])
    tests = [
        source_test("accepted_values", "accounts", "tier", values=["free", "paid"]),
        source_test("not_null", "accounts", "id"),
        source_test(
            "relationships",
            "contacts",
            "account_id",
            to="source('crm', 'accounts')",
            field="id",
            depends_on=[accounts["unique_id"], contacts["unique_id"]],
        ),
    ]
    project = read_dbt_project(manifest(nodes=tests, sources=[accounts, contacts]))
    assert project.get_relation(accounts["unique_id"]).get_column("tier").accepted_values == ["free", "paid"]
    assert project.get_relation(accounts["unique_id"]).get_column("id").notes == ["Never null."]
    foreign_keys = project.get_relation(contacts["unique_id"]).foreign_keys
    assert [(fk.column, fk.to_unique_id, fk.to_column) for fk in foreign_keys] == [
        ("account_id", accounts["unique_id"], "id")
    ]
    assert "skipped_tests_without_a_table" not in project.stats


def test_contract_constraints_give_primary_and_foreign_keys(shop):
    orders = shop.get_relation("model.shop.orders")
    assert [(fk.column, fk.to_unique_id, fk.to_column, fk.origin) for fk in orders.foreign_keys] == [
        ("customer_id", "model.shop.customers", "customer_id", "constraint")
    ]
    customers = shop.get_relation("model.shop.customers")
    assert customers.primary_key == ["customer_id"]
    assert customers.get_column("customer_id").primary_key
    assert "Never null." in customers.get_column("customer_id").notes
    # dbt infers the primary key of orders from its unique and not_null tests
    assert orders.primary_key == ["order_id"]


def test_constraints_with_ref_and_legacy_expressions():
    parent = model("parent", columns=["id"])
    child = model(
        "child",
        columns=["parent_id", "other_id", "amount"],
        constraints=[
            {"type": "foreign_key", "columns": ["parent_id"], "to": "ref('parent')", "to_columns": ["id"]},
            {"type": "foreign_key", "columns": ["other_id"], "expression": "ANALYTICS.parent (id)"},
            {"type": "unique", "columns": ["parent_id", "other_id"]},
            {"type": "check", "columns": ["amount"], "expression": "amount >= 0"},
        ],
    )
    project = read_dbt_project(manifest(nodes=[parent, child]))
    relation = project.get_relation(child["unique_id"])
    assert [(fk.column, fk.to_unique_id, fk.to_column) for fk in relation.foreign_keys] == [
        ("parent_id", parent["unique_id"], "id"),
        ("other_id", parent["unique_id"], "id"),
    ]
    assert "Each row is unique on the combination of parent_id, other_id." in relation.notes
    assert relation.get_column("amount").notes == ["Check constraint: amount >= 0."]


def test_not_null_unique_grain_ranges_and_snapshot_notes(tuva):
    person_id = tuva.get_relation("model.the_tuva_project.core__patient").get_column("person_id")
    assert person_id.notes == ["Never null.", "Unique."]
    assert person_id.primary_key
    eligibility = tuva.get_relation(ELIGIBILITY)
    # One column of Tuva's unique combination test is a Jinja template, so the combination isn't known
    assert not eligibility.notes
    assert tuva.stats["skipped_unrendered_tests"] == 1
    # dbt infers person_id as the primary key from that combination, which person_id is only a part of
    assert eligibility.primary_key == []
    assert not eligibility.get_column("person_id").primary_key
    assert tuva.stats["skipped_inferred_primary_keys"] == 1
    assert (
        "Values are between '1900-01-02' and '2050-01-02'"
        in eligibility.get_column("birth_date").basejump_description()
    )
    snapshot = tuva.get_relation("snapshot.the_tuva_project.cms_hcc__patient_risk_scores_snapshot")
    assert "Filter on dbt_valid_to IS NULL for the current version only." in snapshot.basejump_description()


def test_where_tests_are_qualified():
    claims = model("claims", columns=["npi"])
    test = generic_test("not_null", claims["unique_id"], "npi", where="claim_type = 'professional'")
    relation = read_dbt_project(manifest(nodes=[claims, test])).get_relation(claims["unique_id"])
    assert relation.get_column("npi").notes == ["Never null where claim_type = 'professional'."]


def relationships_test(child, column, parent, severity="ERROR", **kwargs):
    kwargs.setdefault("depends_on", [parent["unique_id"], child["unique_id"]])
    return generic_test(
        "relationships", child["unique_id"], column, severity, to=f"ref('{parent['name']}')", field="id", **kwargs
    )


def test_inferred_primary_key_is_kept_only_when_an_enforced_unique_test_covers_it():
    """dbt infers primary_key from any unique test, so it is checked against the tests that are enforced."""
    names = ["kept", "quoted", "warned", "filtered", "disabled", "subset", "combination", "untested", "constrained"]
    nodes = {name: model(name, columns=["id", "line", "day"], primary_key=["id"]) for name in names}
    nodes["quoted"]["primary_key"] = ['"ID"']
    nodes["combination"]["primary_key"] = ["id", "LINE"]
    nodes["constrained"]["constraints"] = [{"type": "primary_key", "columns": ["id", "day"]}]
    uid = {name: node["unique_id"] for name, node in nodes.items()}
    tests = [
        generic_test("unique", uid["kept"], "id"),
        generic_test("expect_column_values_to_be_unique", uid["quoted"], "id"),
        generic_test("unique", uid["warned"], "id", severity="warn"),
        generic_test("unique", uid["filtered"], "id", where="day > '2020-01-01'"),
        generic_test("unique", uid["disabled"], "id", enabled=False),
        generic_test("unique_combination_of_columns", uid["subset"], combination_of_columns=["id", "line"]),
        generic_test("unique_combination_of_columns", uid["combination"], combination_of_columns=["line", "id"]),
    ]
    project = read_dbt_project(manifest(nodes=[*nodes.values(), *tests]), include_disabled_tests=True)
    primary_keys = {name: project.get_relation(uid[name]).primary_key for name in names}
    assert primary_keys == {
        "kept": ["id"],
        "quoted": ["ID"],
        "warned": [],
        "filtered": [],
        "disabled": [],
        "subset": [],
        "combination": ["id", "LINE"],
        "untested": [],
        "constrained": ["id", "day"],
    }
    assert project.get_relation(uid["quoted"]).get_column("id").primary_key
    assert not project.get_relation(uid["subset"]).get_column("id").primary_key
    assert project.stats["skipped_inferred_primary_keys"] == 5
    assert project.stats["mapped_primary_key_constraints"] == 1


def test_tests_with_unrendered_jinja_arguments_are_skipped():
    """dbt keeps test arguments as written, so a value, bound or column can still be a Jinja template."""
    orders = model("orders", columns=["status", "kind", "tier", "amount", "id"], primary_key=["{{ var('key') }}"])
    keyed = model("keyed", columns=["id"], constraints=[{"type": "primary_key", "columns": ["{{ var('key') }}"]}])
    uid = orders["unique_id"]
    tests = [
        generic_test("accepted_values", uid, "status", values=["open", "{{ var('closed_status') }}"]),
        generic_test("accepted_values", uid, "kind", severity="warn", values=["{% if x %}a{% endif %}", "b"]),
        generic_test("expect_column_values_to_be_in_set", uid, "tier", value_set=["{{ var('tier') }}"]),
        generic_test("accepted_range", uid, "amount", min_value="{{ var('min_amount') }}", max_value=100),
        generic_test("accepted_range", uid, "amount", min_value=0, max_value="{{ var('max_amount') }}"),
        generic_test("unique_combination_of_columns", uid, combination_of_columns=["id", "{{ var('key') }}"]),
        generic_test("unique_combination_of_columns", uid, combination_of_columns="{{ var('keys') }}"),
        generic_test("unique", uid, "{{ var('key') }}"),
    ]
    project = read_dbt_project(manifest(nodes=[orders, keyed, *tests]))
    relation = project.get_relation(uid)
    assert [column.name for column in relation.columns] == ["status", "kind", "tier", "amount", "id"]
    assert all(column.accepted_values is None and not column.notes for column in relation.columns)
    assert relation.notes == []
    assert project.stats["skipped_unrendered_tests"] == 7
    # A template never becomes a primary key column, whether dbt inferred the key or a constraint names it
    assert relation.primary_key == [] and project.get_relation(keyed["unique_id"]).primary_key == []
    assert project.stats["skipped_inferred_primary_keys"] == 1
    assert project.stats["skipped_unrendered_constraints"] == 1
    assert normalize_accepted_values(["a", "{{ var('b') }}"]) is None


def test_a_column_keeps_one_foreign_key_chosen_by_precedence():
    a, b, c = model("a", columns=["id"]), model("b", columns=["id"]), model("c", columns=["id"])
    child = model(
        "child",
        columns=["x", "y", "z", "w"],
        constraints=[
            {"type": "foreign_key", "columns": ["X"], "to": "ref('c')", "to_columns": ["id"]},
            {"type": "foreign_key", "columns": ["w"], "to": "ref('a')", "to_columns": ["id"]},
            {"type": "foreign_key", "columns": ["w"], "to": "ref('b')", "to_columns": ["id"]},
        ],
    )
    tests = [
        # A constraint is preferred to a test, even an enforced one that is read first
        relationships_test(child, "x", a),
        # An enforced test is preferred to one that only warns or covers some rows, and its duplicate counts too
        relationships_test(child, "y", a, severity="warn"),
        relationships_test(child, "y", c, where="y > 0"),
        relationships_test(child, "y", b),
        relationships_test(child, "y", b),
        # Among equals the first is kept
        relationships_test(child, "z", a),
        relationships_test(child, "z", b),
    ]
    project = read_dbt_project(manifest(nodes=[a, b, c, child, *tests]))
    foreign_keys = project.get_relation(child["unique_id"]).foreign_keys
    assert [(fk.column, fk.to_unique_id, fk.origin) for fk in foreign_keys] == [
        ("X", c["unique_id"], "constraint"),
        ("y", b["unique_id"], "relationships test"),
        ("z", a["unique_id"], "relationships test"),
        ("w", a["unique_id"], "constraint"),
    ]
    assert project.stats["mapped_relationships_tests"] == 3
    assert project.stats["mapped_foreign_key_constraints"] == 2
    assert project.stats["skipped_extra_foreign_keys"] == 5


def test_a_relationships_test_and_a_constraint_that_agree_are_both_mapped():
    parent = model("parent", columns=["id"])
    child = model(
        "child",
        columns=["parent_id"],
        constraints=[{"type": "foreign_key", "columns": ["parent_id"], "to": "ref('parent')", "to_columns": ["ID"]}],
    )
    test = relationships_test(child, "parent_id", parent, severity="warn")
    project = read_dbt_project(manifest(nodes=[parent, child, test]))
    foreign_keys = project.get_relation(child["unique_id"]).foreign_keys
    assert [(fk.column, fk.to_column, fk.origin) for fk in foreign_keys] == [("parent_id", "ID", "constraint")]
    assert project.stats["mapped_relationships_tests"] == 1
    assert project.stats["mapped_foreign_key_constraints"] == 1
    assert "skipped_extra_foreign_keys" not in project.stats


def test_disabled_tests_take_their_tables_from_their_arguments_not_their_dependencies():
    """dbt leaves depends_on empty or incomplete for a disabled test."""
    customers = model("customers", columns=["id"])
    orders = model("orders", columns=["id", "customer_id", "parent_id", "store_id"])
    uid = orders["unique_id"]
    in_nodes = [
        generic_test(
            "relationships", uid, "customer_id", enabled=False, depends_on=[], to="ref('customers')", field="id"
        ),
        # Its target is not a relation, which doesn't make it a reference from orders to itself
        generic_test("relationships", uid, "parent_id", enabled=False, depends_on=[], to="ref('missing')", field="id"),
        # The one dependency dbt recorded is the tested model, not the target
        generic_test("relationships", uid, "store_id", enabled=False, to="ref('missing')", field="id"),
    ]
    # In the disabled section, without attached_node: the only dependency is the model the test refers to
    detached = generic_test(
        "relationships",
        uid,
        "id",
        depends_on=[customers["unique_id"]],
        model="{{ get_where_subquery(ref('orders')) }}",
        to="ref('customers')",
        field="id",
    )
    detached["attached_node"] = None
    unresolved = generic_test("not_null", uid, "id", depends_on=[customers["unique_id"]], model="{{ var('model') }}")
    unresolved["attached_node"] = None
    content = manifest(
        nodes=[customers, orders, *in_nodes],
        disabled={detached["unique_id"]: [detached], unresolved["unique_id"]: [unresolved]},
    )
    project = read_dbt_project(content)
    assert project.get_relation(uid).foreign_keys == []
    assert project.stats["skipped_disabled_tests"] == 4
    assert project.stats["skipped_tests_without_a_table"] == 1
    with_disabled = read_dbt_project(content, include_disabled_tests=True)
    foreign_keys = with_disabled.get_relation(uid).foreign_keys
    assert [(fk.column, fk.to_unique_id, fk.to_column) for fk in foreign_keys] == [
        ("customer_id", customers["unique_id"], "id"),
        ("id", customers["unique_id"], "id"),
    ]
    assert with_disabled.get_relation(customers["unique_id"]).foreign_keys == []
    assert with_disabled.stats["mapped_relationships_tests"] == 2
    assert with_disabled.stats["skipped_relationships_tests_without_a_table"] == 2
    assert with_disabled.stats["skipped_tests_without_a_table"] == 1


def test_an_enabled_relationships_test_is_to_itself_only_when_its_to_argument_agrees():
    teams = model("teams", columns=["id"])
    employees = model("employees", columns=["id", "manager_id", "team_id", "mentor_id"])
    uid = employees["unique_id"]
    tests = [
        generic_test("relationships", uid, "manager_id", to="ref('employees')", field="id"),
        # The to argument is not a ref that can be resolved, so the dependencies decide
        generic_test("relationships", uid, "mentor_id", to="{{ var('employees_model') }}", field="id"),
        # The test depends only on employees but names teams
        generic_test("relationships", uid, "team_id", to="ref('teams')", field="id"),
    ]
    project = read_dbt_project(manifest(nodes=[teams, employees, *tests]))
    foreign_keys = project.get_relation(uid).foreign_keys
    assert [(fk.column, fk.to_unique_id) for fk in foreign_keys] == [("manager_id", uid), ("mentor_id", uid)]
    assert project.stats["skipped_relationships_tests_without_a_table"] == 1


def test_tests_on_sql_expressions_do_not_add_columns():
    orders = model("orders", columns=["customer_id"])
    uid = orders["unique_id"]
    tests = [
        generic_test("unique", uid, "(customer_id || '-' || order_date)"),
        generic_test("not_null", uid, "lower(customer_id)"),
        generic_test("not_null", uid, "'a' || customer_id || 'b'"),
        # Names of columns that are not documented
        generic_test("not_null", uid, "order_date"),
        generic_test("not_null", uid, '"Shipped At"'),
        generic_test("not_null", uid, "COST$"),
        generic_test("unique", uid, '"CUSTOMER_ID"'),
    ]
    project = read_dbt_project(manifest(nodes=[orders, *tests]))
    relation = project.get_relation(uid)
    assert [column.name for column in relation.columns] == ["customer_id", "order_date", "Shipped At", "COST$"]
    assert relation.get_column("customer_id").notes == ["Unique."]
    assert relation.get_column("Shipped At").notes == ["Never null."]
    assert project.stats["skipped_tests_on_expressions"] == 3


def catalog_json(nodes=None, sources=None) -> dict:
    return {
        "metadata": {"dbt_schema_version": "https://schemas.getdbt.com/dbt/catalog/v1.json"},
        "nodes": nodes or {},
        "sources": sources or {},
    }


def catalog_table(unique_id, columns) -> dict:
    return {"unique_id": unique_id, "columns": columns}


def test_catalog_of_another_project_is_rejected(shop):
    orders, customers = model("orders", columns=["id"]), model("customers", columns=["id"])
    content = manifest(nodes=[orders, customers])
    other = catalog_json(nodes={"model.other.orders": catalog_table("model.other.orders", {})})
    with pytest.raises(errors.DbtArtifactError, match="doesn't belong to this manifest"):
        read_dbt_project(content, other)
    # A catalog with no entries, as dbt docs generate --empty-catalog writes, loads and adds nothing
    without_entries = read_dbt_project(content, catalog_json())
    assert without_entries.has_catalog and without_entries.stats["catalog_relations_matched"] == 0
    # An ID listed as a source in the catalog is not the model of that ID
    as_source = catalog_json(sources={orders["unique_id"]: catalog_table(orders["unique_id"], {})})
    with pytest.raises(errors.DbtArtifactError, match="doesn't belong to this manifest"):
        read_dbt_project(content, as_source)
    columns = {"ID": {"name": "ID", "type": "NUMBER", "index": 1}}
    partial = catalog_json(nodes={orders["unique_id"]: catalog_table(orders["unique_id"], columns)})
    project = read_dbt_project(content, partial)
    assert project.has_catalog and project.stats["catalog_relations_matched"] == 1
    assert project.get_relation(orders["unique_id"]).get_column("id").data_type == "NUMBER"
    # A manifest without relations has nothing for a catalog to match
    empty = read_dbt_project(manifest(), other)
    assert empty.relations == [] and empty.stats["catalog_relations_matched"] == 0
    assert shop.stats["catalog_relations_matched"] == len(shop.relations) == 6
    assert "catalog_relations_matched" not in read_dbt_project(content).stats


def malformed_manifest(change) -> dict:
    """A manifest with one model and one source, changed by change(manifest, model, source)."""
    orders = model("orders", columns=["id"])
    accounts = {
        "unique_id": "source.proj.crm.accounts",
        "resource_type": "source",
        "source_name": "crm",
        "name": "accounts",
        "schema": "RAW",
        "columns": {},
    }
    content = manifest(nodes=[orders], sources=[accounts])
    change(content, orders, accounts)
    return content


def attached_test(node, test_metadata) -> dict:
    """A nodes entry for a generic test on node with the given test_metadata."""
    return {
        "test.proj.t": {
            "unique_id": "test.proj.t",
            "resource_type": "test",
            "attached_node": node["unique_id"],
            "test_metadata": test_metadata,
        }
    }


@pytest.mark.parametrize(
    "change",
    [
        lambda content, node, source: content["nodes"].update({"model.proj.x": None}),
        lambda content, node, source: content["nodes"].update({"model.proj.x": [node]}),
        lambda content, node, source: node.pop("unique_id"),
        lambda content, node, source: node.update(unique_id=5),
        lambda content, node, source: content.update(sources=[source]),
        lambda content, node, source: content["sources"].update({"source.proj.crm.x": "x"}),
        lambda content, node, source: source.pop("unique_id"),
        lambda content, node, source: content.update(disabled=[]),
        lambda content, node, source: content.update(disabled={"model.proj.x": None}),
        lambda content, node, source: content.update(disabled={"model.proj.x": [None]}),
        lambda content, node, source: content.update(disabled={"model.proj.x": node}),
        lambda content, node, source: content["metadata"].update(quoting="x"),
        lambda content, node, source: node.update(columns={"id": None}),
        lambda content, node, source: node.update(columns=["id"]),
        lambda content, node, source: node.update(columns={"id": {"name": "id", "description": 5}}),
        lambda content, node, source: node.update(columns={"id": {"name": "id", "meta": "x"}}),
        lambda content, node, source: node.update(columns={"id": {"name": "id", "constraints": [None]}}),
        lambda content, node, source: node.update(constraints=[None]),
        lambda content, node, source: node.update(constraints="primary_key"),
        lambda content, node, source: node.update(config="x"),
        lambda content, node, source: node.update(depends_on="x"),
        lambda content, node, source: node.update(depends_on={"nodes": [["model.proj.x"]]}),
        lambda content, node, source: node.update(database=5),
        lambda content, node, source: node.update(description=5),
        lambda content, node, source: node.update(raw_code=5),
        lambda content, node, source: node.update(meta="x"),
        lambda content, node, source: node.update(tags=5),
        lambda content, node, source: source.update(config="x"),
        lambda content, node, source: content["nodes"].update(attached_test(node, "x")),
        lambda content, node, source: content["nodes"].update(attached_test(node, {"name": "unique", "kwargs": "x"})),
    ],
)
def test_malformed_manifests_raise_a_dbt_artifact_error(change):
    content = malformed_manifest(change)
    with pytest.raises(errors.DbtArtifactError, match="malformed"):
        read_dbt_project(content)
    with pytest.raises(errors.DbtArtifactError, match="malformed"):
        read_dbt_project(json.dumps(content).encode(), include_disabled_tests=True)


@pytest.mark.parametrize(
    "source, message",
    [
        # Named, because pytest would otherwise print each of these sources in full as the test's name
        pytest.param(b"[" * 200000, "isn't valid JSON", id="deeply nested arrays"),
        pytest.param(b'{"a": ' * 200000, "isn't valid JSON", id="deeply nested objects"),
        ("manifest\x00.json", "Couldn't read"),
        (None, "must be given as a path, bytes or parsed JSON, not NoneType"),
        (5, "must be given as a path, bytes or parsed JSON, not int"),
        ([manifest()], "must be given as a path, bytes or parsed JSON, not list"),
    ],
)
def test_sources_that_cannot_be_loaded_raise_a_dbt_artifact_error(source, message):
    with pytest.raises(errors.DbtArtifactError, match=message):
        read_dbt_project(source)
    if source is not None:
        with pytest.raises(errors.DbtArtifactError, match=message):
            read_dbt_project(manifest(), catalog=source)


def test_malformed_catalogs_raise_a_dbt_artifact_error():
    orders = model("orders", columns=["id"])
    uid = orders["unique_id"]
    content = manifest(nodes=[orders])
    mixed_indexes = {"A": {"name": "A", "index": "1"}, "B": {"name": "B", "index": 2}}
    for catalog in (
        catalog_json(nodes={uid: catalog_table(uid, mixed_indexes)}),
        catalog_json(nodes={uid: catalog_table(uid, {"A": "x"})}),
        catalog_json(nodes={uid: None}),
        {**catalog_json(), "nodes": [uid]},
        {**catalog_json(), "sources": "x"},
    ):
        with pytest.raises(errors.DbtArtifactError, match="malformed"):
            read_dbt_project(content, catalog)


def test_null_in_place_of_an_object_or_a_list_still_loads():
    orders = model("orders", columns=["id"])
    orders.update(columns=None, depends_on=None, config=None, description=None, tags=None, meta=None, constraints=None)
    test = generic_test("not_null", orders["unique_id"], "id")
    test.update(config=None, depends_on=None)
    content = manifest(nodes=[orders, test])
    content.update(sources=None, disabled=None)
    content["metadata"]["quoting"] = None
    relation = read_dbt_project(content).get_relation(orders["unique_id"])
    assert relation.description is None and relation.tags == [] and relation.meta == {}
    assert [(column.name, column.notes) for column in relation.columns] == [("id", ["Never null."])]


def test_code_and_details_are_kept_for_the_code_tool(tuva):
    eligibility = tuva.get_relation(ELIGIBILITY)
    assert "ref(" in eligibility.raw_code
    assert eligibility.compiled_code and "ref(" not in eligibility.compiled_code
    assert eligibility.original_file_path == "models/input_layer/input_layer__eligibility.sql"
    assert eligibility.materialization in ("table", "view")
    assert isinstance(eligibility.tags, list) and isinstance(eligibility.meta, dict)
    assert tuva.get_relation(RACE).raw_code is None  # A seed has no code


# Overlay inspector


def test_inspector_delegates_what_dbt_does_not_know(tuva):
    warehouse = tuva_warehouse()
    inspector = DbtInspector(warehouse_inspector=warehouse, project=tuva, schemas=["input_layer", "terminology"])
    assert inspector.get_table_names(schema="terminology") == ["race"]
    assert inspector.get_permitted_table_names(schema="terminology") == ["race"]
    assert inspector.get_permitted_schema_names() == warehouse.get_permitted_schema_names()
    assert inspector.inspector.default_schema_name == "main"
    with pytest.raises(NotImplementedError):
        DbtInspector.inspect(conn=None)


def test_inspector_overlays_comments_columns_and_types(tuva):
    inspector = DbtInspector(warehouse_inspector=tuva_warehouse(), project=tuva)
    dbt_description = tuva.get_relation(RACE).basejump_description()
    assert inspector.get_table_comment("race", schema="terminology") == {"text": dbt_description}
    columns = {column["name"]: column for column in inspector.get_columns("input_layer__eligibility", "input_layer")}
    # The warehouse's columns, in its spelling: dbt-only columns are left out, undocumented ones kept as they are
    assert list(columns) == ["person_id", "gender", "race", "payer_type", "state", "birth_date", "loaded_by_etl"]
    assert columns["gender"]["comment"].startswith(
        tuva.get_relation(ELIGIBILITY).get_column("gender").description.strip()
    )
    assert columns["loaded_by_etl"]["comment"] is None
    assert columns["loaded_by_etl"]["type"] == "VARCHAR(16777216)"
    # Tuva keeps its column types in meta, not in data_type, so the warehouse's type is used
    assert tuva.get_relation(ELIGIBILITY).get_column("person_id").data_type is None
    assert columns["person_id"]["type"] == "VARCHAR(16777216)"


def test_inspector_keeps_the_warehouse_column_type(shop):
    """The WHERE clause check tells text columns by the warehouse's type, so dbt's type must not replace it."""
    warehouse = FakeWarehouseInspector(
        tables={("main", "customers"): [("customer_id", "BIGINT"), ("first_name", "VARCHAR(16777216)")]}
    )
    customers = shop.get_relation("model.shop.customers")
    assert [customers.get_column(name).data_type for name in ("customer_id", "first_name")] == ["integer", "varchar"]
    columns = DbtInspector(warehouse_inspector=warehouse, project=shop).get_columns("customers", "main")
    assert [column["type"] for column in columns] == ["BIGINT", "VARCHAR(16777216)"]


def test_inspector_uses_the_dbt_column_type_when_the_warehouse_reports_none(shop):
    warehouse = FakeWarehouseInspector(
        tables={("main", "customers"): [("customer_id", sa.types.NullType()), ("first_name", None)]}
    )
    columns = DbtInspector(warehouse_inspector=warehouse, project=shop).get_columns("customers", "main")
    assert [column["type"] for column in columns] == ["integer", "varchar"]


def test_inspectors_sharing_a_cache_list_each_schema_once(tuva):
    warehouse = tuva_warehouse()
    listed = []
    get_table_names = warehouse.get_table_names

    def counting_get_table_names(schema=None, **kwargs):
        listed.append(schema)
        return get_table_names(schema=schema, **kwargs)

    warehouse.get_table_names = counting_get_table_names
    cache: dict = {}
    for _ in range(2):
        inspector = DbtInspector(warehouse_inspector=warehouse, project=tuva, table_names_cache=cache)
        assert inspector.get_foreign_keys("input_layer__eligibility", "input_layer")
    assert listed and len(listed) == len(set(listed))


def test_inspector_falls_back_to_the_warehouse_for_tables_dbt_does_not_describe(tuva):
    warehouse = FakeWarehouseInspector(tables={("other", "t"): [("a", "INT")]}, comments={("other", "t"): "From WH"})
    inspector = DbtInspector(warehouse_inspector=warehouse, project=tuva)
    assert inspector.get_table_comment("t", schema="other") == {"text": "From WH"}
    assert inspector.get_columns("t", schema="other") == warehouse.get_columns("t", schema="other")
    assert inspector.get_foreign_keys("t", schema="other") == []
    assert inspector.get_pk_constraint("t", schema="other") == {"constrained_columns": [], "name": None}
    assert inspector.get_column_accepted_values("t", schema="other") == {}


def test_inspector_uses_dbt_columns_when_the_warehouse_lists_none(tuva):
    warehouse = FakeWarehouseInspector(tables={("terminology", "race"): []})
    columns = DbtInspector(warehouse_inspector=warehouse, project=tuva).get_columns("race", "terminology")
    assert [column["name"] for column in columns] == [column.name for column in tuva.get_relation(RACE).columns]


def test_inspector_foreign_keys_refer_to_warehouse_tables(tuva):
    warehouse = tuva_warehouse()
    warehouse.foreign_keys[("input_layer", "input_layer__eligibility")] = [
        {
            "name": "fk",
            "constrained_columns": ["state"],
            "referred_schema": "geo",
            "referred_table": "states",
            "referred_columns": ["code"],
        }
    ]
    inspector = DbtInspector(warehouse_inspector=warehouse, project=tuva, schemas=["INPUT_LAYER", "Terminology"])
    foreign_keys = inspector.get_foreign_keys("input_layer__eligibility", schema="input_layer")
    by_column = {fk["constrained_columns"][0]: fk for fk in foreign_keys}
    # The warehouse's foreign key is kept, and dbt's foreign key on the same column is not added
    assert by_column["state"]["referred_table"] == "states"
    # dbt's foreign key uses the configured schema spelling and the warehouse's table and column names
    assert by_column["race"]["referred_schema"] == "Terminology"
    assert by_column["race"]["referred_table"] == "race"
    assert by_column["race"]["referred_columns"] == ["description"]
    # payer_type refers to a seed that isn't in the warehouse, so it is left out
    assert "payer_type" not in by_column


def test_inspector_primary_keys_and_accepted_values_use_warehouse_names():
    orders = model("ORDERS", columns=["ORDER_ID", "STATUS"])
    tests = [
        generic_test("accepted_values", orders["unique_id"], "STATUS", values=["open", "closed"]),
        generic_test("unique", orders["unique_id"], "ORDER_ID"),
    ]
    orders["primary_key"] = ["ORDER_ID"]
    project = read_dbt_project(manifest(nodes=[orders, *tests]))
    warehouse = FakeWarehouseInspector(tables={("analytics", "orders"): [("order_id", "NUMBER"), ("status", "TEXT")]})
    inspector = DbtInspector(warehouse_inspector=warehouse, project=project)
    assert inspector.get_pk_constraint("orders", "analytics")["constrained_columns"] == ["order_id"]
    assert inspector.get_column_accepted_values("orders", "analytics") == {"status": ["open", "closed"]}


# TableManager with the dbt inspector


def make_table_manager(project: Optional[DbtProject], warehouse, schemas: list[sch.DBSchema]) -> TableManager:
    """A TableManager that inspects the fake warehouse instead of connecting to a database."""
    manager = TableManager.__new__(TableManager)
    manager.conn_params = SimpleNamespace(table_filter_string=None, database_name="tuva")
    manager.db_type = enums.DatabaseType.SNOWFLAKE
    manager.schemas = schemas
    manager.verbose = False
    manager.dbt_project = project
    manager._dbt_table_names = {}
    manager.client_db = SimpleNamespace(get_inspector=lambda conn: warehouse)
    return manager


TUVA_SCHEMAS = [
    sch.DBSchema(schema_nm="input_layer", schema_nm_rendered="input_layer"),
    sch.DBSchema(schema_nm="{{ layer }}", jinja_values={"layer": "terminology"}, schema_nm_rendered="terminology"),
    sch.DBSchema(schema_nm="chronic_conditions", schema_nm_rendered="chronic_conditions"),
]


def inspect_table(manager: TableManager, schema: sch.DBSchema, table_name: str) -> sch.SQLTable:
    table = sch.SQLTable(
        table_name=table_name,
        table_schema=schema.schema_nm,
        table_schema_rendered=schema.schema_nm_rendered,
        full_table_name=f"{schema.schema_nm}.{table_name}",
    )
    return manager.get_single_table_info_wrapper(table=table, inspector=manager.get_inspector(conn=None))


def test_table_manager_maps_dbt_metadata_onto_basejump_tables(tuva):
    manager = make_table_manager(tuva, tuva_warehouse(), TUVA_SCHEMAS)
    assert isinstance(manager.get_inspector(conn=None), DbtInspector)
    eligibility = inspect_table(manager, TUVA_SCHEMAS[0], "input_layer__eligibility")
    columns = {column.column_name: column for column in eligibility.columns}
    assert eligibility.context_str == tuva.get_relation(ELIGIBILITY).basejump_description()
    # Foreign keys use the stored (templated) schema name, as for warehouse foreign keys
    assert (columns["race"].foreign_key_table_name, columns["race"].foreign_key_column_name) == (
        "{{ layer }}.race",
        "description",
    )
    # No enforced unique test backs the primary key dbt infers for eligibility, so it has none
    assert not columns["person_id"].primary_key
    assert not eligibility.primary_keys
    assert columns["loaded_by_etl"].description is None
    hiv = inspect_table(manager, TUVA_SCHEMAS[2], "_int_cms_chronic_condition_hiv_aids")
    condition = next(column for column in hiv.columns if column.column_name == "condition")
    assert condition.distinct_values == [
        "Human Immunodeficiency Virus and/or Acquired Immunodeficiency Syndrome (HIV/AIDS)"
    ]
    # What the LLM sees
    assert "distinct_values:" in hiv.table_info and "Human Immunodeficiency Virus" in hiv.table_info
    assert "description:" in eligibility.table_info and "foreign_key_table_name: '{{ layer }}.race'" in (
        eligibility.table_info
    )


def test_table_manager_without_dbt_is_unchanged(tuva):
    warehouse = tuva_warehouse()
    manager = make_table_manager(None, warehouse, TUVA_SCHEMAS)
    assert manager.get_inspector(conn=None) is warehouse
    race = inspect_table(manager, TUVA_SCHEMAS[1], "race")
    assert race.context_str is None
    assert race.description == "A warehouse comment"
    assert all(not column.distinct_values and not column.primary_key for column in race.columns)


# Storage


@compiles(JSONB, "sqlite")
def _compile_jsonb_for_sqlite(type_, compiler, **kwargs):
    return "JSON"


async def sqlite_session():
    engine = create_async_engine(
        "sqlite+aiosqlite://", execution_options={"schema_translate_map": {"connect": None, "account": None}}
    )

    @sa.event.listens_for(engine.sync_engine, "connect")
    def add_now(dbapi_connection, connection_record):
        dbapi_connection.create_function("now", 0, lambda: datetime.datetime.now().isoformat())

    async with engine.begin() as conn:
        await conn.run_sync(lambda sync_conn: models.DbtProjectInfo.__table__.create(sync_conn))
        await conn.run_sync(lambda sync_conn: models.DbtRelationInfo.__table__.create(sync_conn))
        # A stand-in for connect.database, which saving a dbt project checks the database's owner against
        await conn.execute(sa.text('CREATE TABLE "database" (client_id INTEGER NOT NULL, db_id INTEGER PRIMARY KEY)'))
        await conn.execute(sa.text('INSERT INTO "database" (client_id, db_id) VALUES (1, 7), (1, 8)'))
    return engine, async_sessionmaker(engine, expire_on_commit=False)


def test_crud_stores_and_rebuilds_the_project(tuva, shop):
    async def run():
        engine, session_maker = await sqlite_session()
        async with session_maker() as db:
            assert not await crud_dbt.is_dbt_sourced(db=db, db_id=7)
            await crud_dbt.save_dbt_project(db=db, client_id=1, db_id=7, project=tuva)
            await crud_dbt.save_dbt_project(db=db, client_id=1, db_id=8, project=shop)
            assert await crud_dbt.is_dbt_sourced(db=db, db_id=7)
            rebuilt = await crud_dbt.get_dbt_project(db=db, db_id=7, include_code=True)
            without_code = await crud_dbt.get_dbt_project(db=db, db_id=7)
            matches = await crud_dbt.get_dbt_relations_by_name(
                db=db, db_id=7, schema_name="INPUT_LAYER", identifier="Input_Layer__Eligibility"
            )
            upstream = await crud_dbt.get_dbt_relations(db=db, db_id=7, unique_ids=[RACE, "model.x.missing"])
            # Saving again replaces the metadata
            await crud_dbt.save_dbt_project(db=db, client_id=1, db_id=7, project=shop)
            replaced = await crud_dbt.get_dbt_project(db=db, db_id=7)
            await crud_dbt.delete_dbt_project(db=db, db_id=7)
            deleted = await crud_dbt.is_dbt_sourced(db=db, db_id=7)
            other_database = await crud_dbt.get_dbt_project(db=db, db_id=8)
        await engine.dispose()
        return rebuilt, without_code, matches, upstream, replaced, deleted, other_database

    rebuilt, without_code, matches, upstream, replaced, deleted, other_database = asyncio.run(run())
    original = {relation.unique_id: relation for relation in tuva.relations}
    assert {relation.unique_id: relation for relation in rebuilt.relations} == original
    assert rebuilt.stats == tuva.stats and rebuilt.manifest_schema_version == 12
    assert all(relation.raw_code is None for relation in without_code.relations)
    assert [relation.unique_id for relation in matches] == [ELIGIBILITY]
    assert matches[0].compiled_code == original[ELIGIBILITY].compiled_code
    assert [relation.unique_id for relation in upstream] == [RACE]
    assert {relation.unique_id for relation in replaced.relations} == {r.unique_id for r in shop.relations}
    assert deleted is False
    assert other_database.project_name == "shop"


def test_has_dbt_code_needs_a_relation_with_code(tuva):
    without_code = tuva.model_copy(deep=True)
    for relation in without_code.relations:
        relation.raw_code = None
        relation.compiled_code = "  \n" if relation.compiled_code else None
    only_raw_code = without_code.model_copy(deep=True)
    only_raw_code.relations[0].raw_code = "select 1"

    async def run():
        engine, session_maker = await sqlite_session()
        async with session_maker() as db:
            no_project = await crud_dbt.has_dbt_code(db=db, db_id=7)
            await crud_dbt.save_dbt_project(db=db, client_id=1, db_id=7, project=without_code)
            # The database is dbt-sourced, but its project has only blank code
            sourced = await crud_dbt.is_dbt_sourced(db=db, db_id=7)
            blank = await crud_dbt.has_dbt_code(db=db, db_id=7)
            await crud_dbt.save_dbt_project(db=db, client_id=1, db_id=8, project=only_raw_code)
            raw = await crud_dbt.has_dbt_code(db=db, db_id=8)
            # The code of another database's project doesn't count
            still_blank = await crud_dbt.has_dbt_code(db=db, db_id=7)
            await crud_dbt.save_dbt_project(db=db, client_id=1, db_id=7, project=tuva)
            full = await crud_dbt.has_dbt_code(db=db, db_id=7)
        await engine.dispose()
        return no_project, sourced, blank, raw, still_blank, full

    assert asyncio.run(run()) == (False, True, False, True, False, True)


def test_upload_table_names_stores_distinct_values_and_primary_keys():
    db = mock.MagicMock()
    db.commit = mock.AsyncMock()
    table = sch.SQLTable(
        table_name="orders",
        table_schema="analytics",
        full_table_name="analytics.orders",
        primary_keys=["order_id"],
        columns=[
            sch.SQLTableColumn(column_name="order_id", column_type="INT", primary_key=True),
            sch.SQLTableColumn(column_name="status", column_type="TEXT", distinct_values=["open", "closed"]),
            sch.SQLTableColumn(column_name="note", column_type="TEXT"),
        ],
    )
    with mock.patch.object(crud_table.crud_utils, "get_next_val", mock.AsyncMock(return_value=5)):
        asyncio.run(
            crud_table.upload_table_names(
                db=db, client_id=1, db_id=2, conn_id=3, tables=[table], permitted_tables=[table]
            )
        )
    added = [call.args[0] for call in db.add.call_args_list]
    stored_table = next(item for item in added if isinstance(item, models.DBTables))
    columns = {item.column_name: item for item in added if isinstance(item, models.DBTableColumns)}
    assert stored_table.primary_keys == ["order_id"]
    assert columns["order_id"].primary_key is True
    assert columns["status"].distinct_values == ["open", "closed"]
    # Warehouse columns store NULL, as before
    assert columns["note"].distinct_values is None and columns["note"].primary_key is None


def stored_table(table_name, columns, context=None, tbl_id=None):
    return SimpleNamespace(
        tbl_id=tbl_id or abs(hash(table_name)),
        table_name=table_name,
        context=context,
        primary_keys=None,
        columns=[
            SimpleNamespace(
                column_name=name,
                description=description,
                distinct_values=None,
                primary_key=None,
                foreign_key_table_name=None,
                foreign_key_column_name=None,
            )
            for name, description in columns
        ],
    )


def test_applying_a_new_project_updates_stored_tables_and_keeps_edits(tuva):
    eligibility = stored_table(
        "input_layer.input_layer__eligibility", [("person_id", None), ("gender", "Edited in Basejump"), ("race", None)]
    )
    race = stored_table("{{ layer }}.race", [("description", "None")], context="Edited context")
    hiv = stored_table("chronic_conditions._int_cms_chronic_condition_hiv_aids", [("condition", None)])
    db = mock.MagicMock()
    db.commit = mock.AsyncMock()
    with mock.patch.object(
        crud_dbt.crud_table, "get_tables_using_db_id", mock.AsyncMock(return_value=[eligibility, race, hiv])
    ):
        changed = asyncio.run(crud_dbt.apply_dbt_project_to_tables(db=db, db_id=1, project=tuva, schemas=TUVA_SCHEMAS))
    assert {table.table_name for table in changed} == {eligibility.table_name, race.table_name, hiv.table_name}
    assert eligibility.context == tuva.get_relation(ELIGIBILITY).basejump_description()
    # No enforced unique test backs the primary key dbt infers for eligibility, so it has none
    assert not eligibility.primary_keys
    columns = {column.column_name: column for column in eligibility.columns}
    assert columns["gender"].description == "Edited in Basejump"  # Kept
    assert columns["person_id"].description and not columns["person_id"].primary_key
    assert (columns["race"].foreign_key_table_name, columns["race"].foreign_key_column_name) == (
        "{{ layer }}.race",
        "description",
    )
    assert race.context == "Edited context"  # Kept
    assert race.columns[0].description == tuva.get_relation(RACE).get_column("description").basejump_description()
    assert hiv.columns[0].distinct_values == tuva.get_relation(HIV).get_column("condition").accepted_values
    db.commit.assert_awaited()


def test_applying_a_project_again_replaces_what_the_previous_one_set(tuva):
    previous = tuva.model_copy(deep=True)
    current = tuva.model_copy(deep=True)
    current.get_relation(RACE).description = "Race codes, updated."
    race = stored_table("terminology.race", [], context=previous.get_relation(RACE).basejump_description())
    db = mock.MagicMock()
    db.commit = mock.AsyncMock()
    with mock.patch.object(crud_dbt.crud_table, "get_tables_using_db_id", mock.AsyncMock(return_value=[race])):
        asyncio.run(
            crud_dbt.apply_dbt_project_to_tables(
                db=db, db_id=1, project=current, previous_project=previous, schemas=TUVA_SCHEMAS
            )
        )
    assert race.context == "Race codes, updated."


# Migration


def load_migration():
    spec = importlib.util.spec_from_file_location("add_dbt_metadata_tables", MIGRATION)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def migration_sql(step: str) -> str:
    module = load_migration()
    buffer = io.StringIO()
    context = MigrationContext.configure(dialect_name="postgresql", opts={"as_sql": True, "output_buffer": buffer})
    with Operations.context(context):
        getattr(module, step)()
    return buffer.getvalue()


def test_migration_only_adds_new_tables_and_client_views():
    module = load_migration()
    assert module.down_revision == "51db0d589e76"
    sql = migration_sql("upgrade")
    assert "CREATE TABLE IF NOT EXISTS connect.dbt_project" in sql
    assert "CREATE TABLE IF NOT EXISTS connect.dbt_relation" in sql
    assert "ALTER TABLE" not in sql and "DROP" not in sql
    # Views for the clients that exist, found when the migration runs. The clients come from account.client and
    # not from the schema names, so connect0 and schemas that belong to no client get no views
    assert "FROM account.client" in sql
    assert "WHERE client_id > 0" in sql
    assert "EXISTS (SELECT 1 FROM pg_namespace WHERE nspname = 'connect' || client_id::text)" in sql
    assert "schema_name ~" not in sql
    for table in ("dbt_project", "dbt_relation"):
        assert (
            f"'CREATE OR REPLACE VIEW ' || quote_ident(client.client_schema) || '.{table} "
            f"WITH (security_invoker=TRUE) AS SELECT * FROM connect.{table} WHERE client_id = ' || client.client_id;"
        ) in sql
    assert "%" not in sql


def test_migration_downgrade_drops_views_before_tables():
    sql = migration_sql("downgrade")
    assert sql.index("DROP VIEW IF EXISTS ' || quote_ident(client.client_schema) || '.dbt_relation") < sql.index(
        "DROP TABLE IF EXISTS connect.dbt_relation"
    )
    assert "DROP TABLE IF EXISTS connect.dbt_project" in sql
    assert "FROM account.client" in sql


@pytest.mark.parametrize("model_class", [models.DbtProjectInfo, models.DbtRelationInfo])
def test_migration_matches_the_models(model_class):
    sql = migration_sql("upgrade")
    table = model_class.__table__
    create = re.search(
        rf"CREATE TABLE IF NOT EXISTS {table.schema}\.{table.name} \((.*?)\n\);", sql, flags=re.DOTALL
    ).group(1)
    migrated = {
        match.group(1): "NOT NULL" in match.group(0)
        for match in re.finditer(r"^\s+(\w+) [A-Z]\w*(?:\([^)]*\))?[^,\n]*", create, flags=re.MULTILINE)
        if match.group(1) not in ("PRIMARY", "FOREIGN", "CONSTRAINT")
    }
    assert migrated == {column.name: not column.nullable for column in table.columns}
    primary_key = re.search(r"PRIMARY KEY \(([^)]*)\)", create).group(1)
    assert primary_key == ", ".join(column.name for column in table.primary_key.columns)


# The dbt code tool


def tool_context(
    conn_id=3,
    db_id=7,
    schemas=None,
    table_filter_string=None,
    database_name="tuva",
    database_type=None,
    data_source_desc="",
):
    return SimpleNamespace(
        conn_id=conn_id,
        db_id=db_id,
        client_conn_params=SimpleNamespace(
            schemas=schemas or [],
            table_filter_string=table_filter_string,
            database_name=database_name,
            database_type=database_type,
            data_source_desc=data_source_desc,
        ),
        service_context=SimpleNamespace(redis_client_async=mock.Mock()),
    )


class FakeHandler:
    thoughts: list[str] = []

    def __init__(self, **kwargs):
        pass

    async def create_message(self, db, role, content, msg_type):
        assert msg_type == enums.MessageType.THOUGHT
        FakeHandler.thoughts.append(content)

    async def send_api_message(self):
        pass


def run_tool(
    project: DbtProject, permitted: list[str], table_name: str, lookup_error=None, **context_kwargs
) -> tuple[str, dict]:
    """Run the dbt code tool with the connection permitted to the given tables. Returns the output and the calls.

    With lookup_error, reading the relations from the application database raises it.
    """
    relations = {relation.unique_id: relation for relation in project.relations}
    calls: dict = {"by_name": 0}

    async def by_name(db, db_id, schema_name, identifier):
        calls["by_name"] += 1
        if lookup_error is not None:
            raise lookup_error
        return [
            relation
            for relation in relations.values()
            if relation.schema_name.lower() == schema_name.lower()
            and relation.identifier.lower() == identifier.lower()
        ]

    async def by_ids(db, db_id, unique_ids):
        return [
            relations[unique_id].model_copy(update={"raw_code": None})
            for unique_id in unique_ids
            if unique_id in relations
        ]

    db = mock.MagicMock()
    db.commit = mock.AsyncMock()
    db.rollback = mock.AsyncMock()
    tool = DbtCodeTool(
        db=db, sql_tool_context=tool_context(**context_kwargs), prompt_metadata=mock.Mock(), chat_metadata=mock.Mock()
    )
    conn_tables = [SimpleNamespace(table_name=name, ignore=False) for name in permitted]
    render_jinja = mock.AsyncMock(side_effect=TableManager.arender_query_jinja)
    with (
        mock.patch.object(dbt_tool_module, "ChatMessageHandler", FakeHandler),
        mock.patch.object(dbt_tool_module.crud_table, "get_conn_tables", mock.AsyncMock(return_value=conn_tables)),
        mock.patch.object(dbt_tool_module.crud_dbt, "get_dbt_relations_by_name", by_name),
        mock.patch.object(dbt_tool_module.crud_dbt, "get_dbt_relations", by_ids),
        mock.patch.object(dbt_tool_module.TableManager, "arender_query_jinja", render_jinja),
    ):
        output = asyncio.run(tool.get_dbt_code(table_name=table_name))
    calls["commits"], calls["rollbacks"] = db.commit.await_count, db.rollback.await_count
    calls["jinja_renders"] = render_jinja.await_count
    # The transaction is always closed, so the connection isn't left idle in transaction
    assert calls["commits"] + calls["rollbacks"] == 1
    return output, calls


def tool_relation(name, resource_type="model", schema="s", database="tuva", **fields):
    """A dbt relation as the tool reads it from storage."""
    fields.setdefault("identifier", name)
    return dbt_tool_module.DbtRelation(
        unique_id=f"{resource_type}.proj.{schema}.{fields['identifier']}",
        resource_type=resource_type,
        name=name,
        database=database,
        schema_name=schema,
        **fields,
    )


def tool_project(*relations) -> DbtProject:
    return DbtProject(manifest_schema_version=12, relations=list(relations))


def test_tool_metadata():
    tool = DbtCodeTool(
        db=mock.Mock(), sql_tool_context=tool_context(), prompt_metadata=mock.Mock(), chat_metadata=mock.Mock()
    )
    function_tool, _ = asyncio.run(tool.get_tools())
    assert function_tool.metadata.name == constants.get_dbt_code_tool_nm(conn_id=3) == "get_dbt_code_3"
    description = function_tool.metadata.description
    assert "how a column is derived" in description and "Don't use it to find tables" in description
    assert "The code can name tables that you can't query: only query the tables in the table information." in (
        description
    )
    assert "description of the SQL database connection" not in description
    # The connection's description tells the tools of several dbt-sourced connections apart
    tool = DbtCodeTool(
        db=mock.Mock(),
        sql_tool_context=tool_context(conn_id=4, data_source_desc="Claims warehouse"),
        prompt_metadata=mock.Mock(),
        chat_metadata=mock.Mock(),
    )
    function_tool, _ = asyncio.run(tool.get_tools())
    assert function_tool.metadata.name == "get_dbt_code_4"
    # The text names the tools of its own connection
    assert function_tool.metadata.description == (
        description.replace("search_dbt_code_3", "search_dbt_code_4")
        + " Here is a description of the SQL database connection: Claims warehouse"
    )


def test_tool_description_leaves_room_for_the_connection_description():
    def description_with(data_source_desc: str) -> str:
        tool = DbtCodeTool(
            db=mock.Mock(),
            sql_tool_context=tool_context(data_source_desc=data_source_desc),
            prompt_metadata=mock.Mock(),
            chat_metadata=mock.Mock(),
        )
        function_tool, _ = asyncio.run(tool.get_tools())
        # Raises when the description is over the limit of the OpenAI models
        function_tool.metadata.to_openai_tool()
        return function_tool.metadata.description

    # A connection description of a realistic length is given whole
    realistic = ("Claims, eligibility and pharmacy data of a health plan, built by The Tuva Project. " * 4)[:300]
    assert description_with(realistic).endswith("connection: " + realistic.strip())
    # The connection's description has no length limit, and a long one is cut to fit
    description = description_with("claims " * 10_000)
    assert len(description) <= MAX_TOOL_DESCRIPTION_CHARS
    assert description.endswith("claims claims...")


def test_tool_returns_the_code_file_materialization_and_upstreams(tuva):
    FakeHandler.thoughts = []
    output, _ = run_tool(
        tuva,
        permitted=["input_layer.input_layer__eligibility", "input_layer.eligibility", "terminology.race"],
        table_name="INPUT_LAYER.INPUT_LAYER__ELIGIBILITY",
    )
    eligibility = tuva.get_relation(ELIGIBILITY)
    assert output.startswith(
        f"dbt model for table input_layer.input_layer__eligibility: input_layer__eligibility ({ELIGIBILITY})"
    )
    assert f"Materialization: {eligibility.materialization}" in output
    assert "File: models/input_layer/input_layer__eligibility.sql" in output
    assert "- input_layer.eligibility (model, " in output
    assert "call get_dbt_code_3 with one of these to step upstream" in output
    assert "Compiled SQL" in output and eligibility.compiled_code[:200] in output
    assert "dbt code as written" in output and eligibility.raw_code[:200] in output
    assert FakeHandler.thoughts == ["Reading the dbt code for INPUT_LAYER.INPUT_LAYER__ELIGIBILITY..."]


def test_tool_only_offers_to_step_into_upstreams_the_user_can_query(tuva):
    output, _ = run_tool(
        tuva, permitted=["input_layer.input_layer__eligibility"], table_name="input_layer__eligibility"
    )
    before_code, code = output.split("Compiled SQL")
    assert "input_layer.eligibility" not in before_code
    assert "call get_dbt_code_3 with one of these" not in before_code
    assert (
        "1 other upstream relation(s) are not tables you can query, so get_dbt_code_3 can't step into them" in output
    )
    # The code is shown as dbt has it, so it still names the upstream table, and the tool says so
    assert '"input_layer"."eligibility"' in code
    assert "Their names may appear in the code below." in before_code
    # The upstream table itself is refused like a table that doesn't exist
    refused, _ = run_tool(
        tuva, permitted=["input_layer.input_layer__eligibility"], table_name="input_layer.eligibility"
    )
    missing, _ = run_tool(tuva, permitted=["input_layer.input_layer__eligibility"], table_name="input_layer.nope")
    assert refused.replace("input_layer.eligibility", "X") == missing.replace("input_layer.nope", "X")


def test_tool_refuses_tables_the_connection_cannot_query(tuva):
    output, calls = run_tool(tuva, permitted=["terminology.race"], table_name="input_layer.input_layer__eligibility")
    assert output.startswith("There is no table named input_layer.input_layer__eligibility that you can query")
    assert calls["by_name"] == 0  # The code is never looked up
    # A table excluded by the connection's table filter is refused the same way
    output, calls = run_tool(
        tuva, permitted=["terminology.race"], table_name="terminology.race", table_filter_string="rac"
    )
    assert output.startswith("There is no table named terminology.race")
    assert calls["by_name"] == 0


def test_tool_renders_jinja_schemas_and_asks_to_qualify_ambiguous_names(tuva):
    schemas = [sch.DBSchema(schema_nm="{{ layer }}", jinja_values={"layer": "terminology"})]
    output, calls = run_tool(
        tuva, permitted=["{{ layer }}.race", "input_layer.eligibility"], table_name="terminology.race", schemas=schemas
    )
    assert output.startswith("dbt seed for table terminology.race")
    assert "This is a dbt seed" in output and "```" not in output
    assert calls["jinja_renders"] == 1  # Only the name that has Jinja is rendered
    output, _ = run_tool(tuva, permitted=["a.orders", "b.orders"], table_name="orders")
    assert output == "More than one table is named orders. Call get_dbt_code_3 again with one of: a.orders, b.orders"


def test_tool_prefers_the_table_spelled_the_same_way_when_names_differ_only_by_case():
    project = tool_project(
        tool_relation("Orders", resource_type="source", identifier_quoted=True),
        tool_relation("orders", raw_code="select 1 as model_code"),
    )
    both = ["s.Orders", "s.orders"]
    output, _ = run_tool(project, permitted=both, table_name="s.Orders")
    assert output.startswith("dbt source for table s.Orders: Orders")
    output, _ = run_tool(project, permitted=both, table_name="s.orders")
    assert output.startswith("dbt model for table s.orders: orders") and "select 1 as model_code" in output
    output, _ = run_tool(project, permitted=both, table_name="orders")
    assert output.startswith("dbt model for table s.orders: orders")
    # No table is spelled this way and two match ignoring case, so the LLM is asked to pick
    output, calls = run_tool(project, permitted=both, table_name="S.ORDERS")
    assert output == "More than one table is named S.ORDERS. Call get_dbt_code_3 again with one of: s.Orders, s.orders"
    assert calls["by_name"] == 0
    output, _ = run_tool(project, permitted=both, table_name="ORDERS")
    assert output == "More than one table is named ORDERS. Call get_dbt_code_3 again with one of: s.Orders, s.orders"
    # A single table that matches ignoring case is still found
    output, _ = run_tool(project, permitted=["s.orders"], table_name="S.ORDERS")
    assert output.startswith("dbt model for table s.orders: orders")
    # Only the quoted source is permitted: its name returns the source, not the model that differs by case
    output, _ = run_tool(project, permitted=["s.Orders"], table_name="s.Orders")
    assert output.startswith("dbt source for table s.Orders: Orders") and "model_code" not in output


def test_tool_ignores_relations_dbt_builds_in_another_database():
    snowflake = {"database_name": "tuva", "database_type": enums.DatabaseType.SNOWFLAKE}
    elsewhere = tool_project(tool_relation("payments", schema="stripe", database="ANALYTICS", raw_code="select 1"))
    output, calls = run_tool(elsewhere, permitted=["stripe.payments"], table_name="stripe.payments", **snowflake)
    assert output == "dbt doesn't build or describe the table stripe.payments, so there is no dbt code for it."
    assert calls["by_name"] == 1
    # A source in another database with the name of the model built from it is not a table to step into
    raw = tool_relation("payments", resource_type="source", schema="stripe", database="RAW")
    built = tool_relation(
        "payments", schema="stripe", database="TUVA", raw_code="select * from src", depends_on=[raw.unique_id]
    )
    output, _ = run_tool(
        tool_project(raw, built), permitted=["stripe.payments"], table_name="stripe.payments", **snowflake
    )
    assert output.startswith("dbt model for table stripe.payments: payments")
    assert "to step upstream" not in output and "- stripe.payments" not in output
    assert "1 other upstream relation(s) are not tables you can query" in output


def test_tool_says_when_dbt_does_not_describe_a_table(tuva):
    output, calls = run_tool(tuva, permitted=["terminology.not_dbt"], table_name="terminology.not_dbt")
    assert output == "dbt doesn't build or describe the table terminology.not_dbt, so there is no dbt code for it."
    assert calls["by_name"] == 1


def test_tool_shows_long_code_whole_and_never_in_part():
    assert MAX_CODE_CHARS == 200_000
    last_line = "select * from deduplicated where row_number = 1"
    long_code = "select 1 as filler\n" * 3200 + last_line
    assert len(long_code) > 60_000
    output, _ = run_tool(tool_project(tool_relation("t", raw_code=long_code)), ["s.t"], "s.t")
    assert f"```sql\n{long_code}\n```" in output and output.endswith(f"{last_line}\n```")
    # A block of exactly the limit is shown, and one character more is not
    at_limit = "a" * MAX_CODE_CHARS
    output, _ = run_tool(tool_project(tool_relation("t", compiled_code=at_limit, raw_code="select 2")), ["s.t"], "s.t")
    assert f"```sql\n{at_limit}\n```" in output and "is not shown" not in output
    over_limit = "b" * (MAX_CODE_CHARS + 1)
    too_long_compiled = (
        "The compiled SQL is 200,001 characters long, which is over the 200,000 character limit, so it is not shown."
    )
    too_long_written = (
        "The dbt code as written is 200,001 characters long, which is over the 200,000 character limit, so it is "
        "not shown."
    )
    output, _ = run_tool(
        tool_project(tool_relation("t", compiled_code=over_limit, raw_code="select 2")), ["s.t"], "s.t"
    )
    assert too_long_compiled in output and "bbb" not in output and "Compiled SQL (" not in output
    assert output.endswith("dbt code as written (refs and Jinja not yet resolved):\n```sql\nselect 2\n```")
    output, _ = run_tool(
        tool_project(tool_relation("t", compiled_code="select 3", raw_code=over_limit)), ["s.t"], "s.t"
    )
    assert "```sql\nselect 3\n```" in output and output.endswith(too_long_written) and "bbb" not in output
    # Both too long: the details of the relation and the two statements
    output, _ = run_tool(
        tool_project(tool_relation("t", materialization="table", compiled_code=over_limit, raw_code=over_limit)),
        ["s.t"],
        "s.t",
    )
    assert output.splitlines() == [
        "dbt model for table s.t: t (model.proj.s.t)",
        "Materialization: table",
        "It selects from no other dbt models, seeds, snapshots or sources.",
        too_long_compiled,
        too_long_written,
    ]


def test_tool_says_there_is_no_code_only_when_neither_kind_is_stored():
    output, _ = run_tool(tool_project(tool_relation("t", compiled_code="select 3")), ["s.t"], "s.t")
    assert output.endswith("```sql\nselect 3\n```") and "dbt has no code stored for it." not in output
    for compiled_code in (None, "", " \n\t"):
        relation = tool_relation("t", compiled_code=compiled_code, raw_code="  \n")
        output, _ = run_tool(tool_project(relation), ["s.t"], "s.t")
        assert output.endswith("dbt has no code stored for it.") and "```" not in output and "Compiled" not in output


def test_tool_caps_the_tags_ephemeral_models_and_meta_it_lists():
    relation = tool_relation(
        "t",
        raw_code="select 1",
        tags=[f"tag{number}" for number in range(53)],
        ephemeral_upstreams=[f"eph{number}" for number in range(51)],
        meta={"owner": "x" * 600},
    )
    lines = run_tool(tool_project(relation), ["s.t"], "s.t")[0].splitlines()
    (tags,) = [line for line in lines if line.startswith("Tags: ")]
    assert tags.endswith("tag48, tag49, ... and 3 more") and "tag50" not in tags
    (ephemeral,) = [line for line in lines if line.startswith("Ephemeral models it uses")]
    assert ephemeral.endswith("eph48, eph49, ... and 1 more") and "eph50" not in ephemeral
    (meta,) = [line for line in lines if line.startswith("Meta: ")]
    assert meta.endswith("x ... [cut: 113 more characters]") and len(meta) < 550
    # Short lists and meta are shown as they are
    relation = tool_relation("t", raw_code="select 1", tags=["a", "b"], ephemeral_upstreams=["e"], meta={"k": 1})
    output, _ = run_tool(tool_project(relation), ["s.t"], "s.t")
    assert (
        'Tags: a, b\nMeta: {"k": 1}\nEphemeral models it uses (inlined into its compiled SQL as CTEs): e\n' in output
    )


def test_tool_replies_to_the_llm_when_reading_the_code_fails(tuva):
    output, calls = run_tool(
        tuva,
        permitted=["terminology.race"],
        table_name="terminology.race",
        lookup_error=RuntimeError("relation dbt_relation does not exist"),
    )
    assert output == (
        "The dbt code for terminology.race couldn't be read because of an internal error. Continue without it."
    )
    assert calls == {"by_name": 1, "commits": 0, "rollbacks": 1, "jinja_renders": 0}


# The tool is offered only for databases whose dbt project has code stored


def setup_tools(dbt_code_db_ids: set[int], failing_db_ids: frozenset[int] = frozenset(), db=None) -> list[str]:
    """The names of the tools a data chat is set up with. The dbt lookup raises for the failing databases."""
    agent = data_chat.DataChatAgent.__new__(data_chat.DataChatAgent)
    agent.db = db or mock.MagicMock()
    agent.db.commit = mock.AsyncMock()
    agent.db.rollback = mock.AsyncMock()
    agent.conn_id = None
    agent.chat_metadata = SimpleNamespace(team_id=1, parent_msg_uuid=uuid.uuid4())
    agent.prompt_metadata = SimpleNamespace(user_id=1, client_id=1, user_uuid=uuid.uuid4())
    agent.service_context = mock.Mock()
    agent.llm = mock.Mock()
    agent.db_conn_params = mock.Mock()
    agent.select_sample_values = False
    agent.sql_checks = enums.SQLChecks.FULL
    agent.result_store = mock.Mock()
    agent.memory = SimpleNamespace(query_result=mock.Mock())
    agent.use_docs_tool = False
    connections = [models.DBConn(conn_id=3, db_id=7), models.DBConn(conn_id=4, db_id=8)]

    async def sql_tool_context(service_context, conn):
        return tool_context(conn_id=conn.conn_id, db_id=conn.db_id)

    class FakeTool:
        def __init__(self, name):
            self.name = name

        async def get_tools(self):
            return [SimpleNamespace(metadata=SimpleNamespace(name=self.name))]

    async def has_dbt_code(db, db_id):
        if db_id in failing_db_ids:
            raise RuntimeError("relation dbt_relation does not exist")
        return db_id in dbt_code_db_ids

    with (
        mock.patch.object(data_chat.ChatAgentSetup, "get_connections", mock.AsyncMock(return_value=connections)),
        mock.patch.object(data_chat.tool_utils, "get_sql_tool_context", sql_tool_context),
        mock.patch.object(
            data_chat, "SQLTool", lambda sql_tool_context, **kwargs: FakeTool(f"sql_{sql_tool_context.conn_id}")
        ),
        mock.patch.object(data_chat, "VisTool", lambda **kwargs: FakeTool("plot")),
        mock.patch.object(data_chat.crud_dbt, "has_dbt_code", has_dbt_code),
    ):
        tools = asyncio.run(agent.setup_tools())
    return [tool.metadata.name for tool in tools]


def test_the_dbt_code_tool_is_offered_only_for_databases_with_dbt_code():
    assert setup_tools(dbt_code_db_ids=set()) == ["sql_3", "sql_4", "plot"]
    assert setup_tools(dbt_code_db_ids={8}) == ["sql_3", "sql_4", "get_dbt_code_4", "search_dbt_code_4", "plot"]


def test_chat_is_set_up_without_the_dbt_code_tool_when_its_lookup_fails():
    db = mock.MagicMock()
    assert setup_tools(dbt_code_db_ids={7, 8}, failing_db_ids=frozenset({7, 8}), db=db) == [
        "sql_3",
        "sql_4",
        "plot",
    ]
    # Each failed lookup is rolled back, so the statements that follow run in a working transaction
    assert db.rollback.await_count == 2
    # A lookup that fails for one database doesn't take the tool from another
    db = mock.MagicMock()
    assert setup_tools(dbt_code_db_ids={7, 8}, failing_db_ids=frozenset({7}), db=db) == [
        "sql_3",
        "sql_4",
        "get_dbt_code_4",
        "search_dbt_code_4",
        "plot",
    ]
    assert db.rollback.await_count == 1
    db = mock.MagicMock()
    setup_tools(dbt_code_db_ids={8}, db=db)
    db.rollback.assert_not_awaited()


# A full manifest, when one is given


@pytest.mark.skipif(not os.getenv("DBT_MANIFEST_PATH"), reason="Set DBT_MANIFEST_PATH to a full dbt manifest.json")
def test_full_manifest():
    project = read_dbt_project(os.environ["DBT_MANIFEST_PATH"], os.getenv("DBT_CATALOG_PATH") or None)
    summary = project.summary()
    print(f"\n{os.environ['DBT_MANIFEST_PATH']}\nsummary: {summary}\nstats: {project.stats}")
    assert summary["relations"] > 0
    unique_ids = {relation.unique_id for relation in project.relations}
    for relation in project.relations:
        assert relation.schema_name and relation.identifier
        assert set(relation.depends_on) <= unique_ids
        assert {foreign_key.to_unique_id for foreign_key in relation.foreign_keys} <= unique_ids
        # Every relation can be found again by the name the warehouse reports for it
        found = project.find_relation(relation.schema_name.lower(), relation.identifier.lower(), relation.database)
        assert found is None or found.schema_name.casefold() == relation.schema_name.casefold()
    # Rows round-trip
    for relation in project.relations:
        assert crud_dbt.row_to_relation(crud_dbt.relation_to_row(1, 1, relation)) == relation
    # The overlay over a warehouse that has exactly dbt's tables, named in lower case as SQLAlchemy reports them
    warehouse = FakeWarehouseInspector(
        tables={
            (relation.schema_name.lower(), relation.identifier.lower()): [
                (column.name.lower(), column.data_type or "VARCHAR") for column in relation.columns
            ]
            for relation in project.relations
            if relation.resource_type != "source"
        }
    )
    schemas = sorted({schema for schema, _ in warehouse.tables})
    inspector = DbtInspector(warehouse_inspector=warehouse, project=project, schemas=schemas)
    counts = {"tables": 0, "described": 0, "foreign_keys": 0, "accepted_values": 0, "primary_keys": 0}
    for schema, table in warehouse.tables:
        counts["tables"] += 1
        counts["described"] += bool(inspector.get_table_comment(table, schema)["text"])
        counts["foreign_keys"] += len(inspector.get_foreign_keys(table, schema))
        counts["accepted_values"] += len(inspector.get_column_accepted_values(table, schema))
        counts["primary_keys"] += bool(inspector.get_pk_constraint(table, schema)["constrained_columns"])
    print(f"overlay: {counts}")
    assert counts["described"] > 0


def test_load_artifact_reads_a_catalog():
    catalog = load_artifact(SHOP_CATALOG, kind="catalog")
    assert "model.shop.customers" in catalog["nodes"]
