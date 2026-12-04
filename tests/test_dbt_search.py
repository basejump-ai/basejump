# mypy: disable-error-code="arg-type,attr-defined,union-attr,index"
# (the tests pass simple stand-ins for sessions and table managers)
"""The dbt code search tool: matching, the output budget, the bounds on the LLM's pattern and access control.

These tests need no warehouse, Postgres, Redis or LLM: the stored relations are read from the fixtures through
stand-ins for the CRUD functions, and storage is checked on SQLite. Run them with --noconftest. The fixtures are the
ones test_dbt.py uses: an excerpt of The Tuva Project's manifest and a tiny project with an ephemeral model.
"""

import asyncio
import datetime
import re
import time
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
from sqlalchemy.ext.compiler import compiles

from basejump.core.database.crud import crud_dbt
from basejump.core.database.dbt import read_dbt_project
from basejump.core.database.dbt.project import DbtProject, DbtRelation
from basejump.core.models import constants, enums, models
from basejump.core.service.agents.tools import dbt as dbt_tool_module
from basejump.core.service.agents.tools import dbt_search
from basejump.core.service.agents.tools.base import (
    DATA_SOURCE_DESCRIPTION_INTRO,
    MAX_TOOL_DESCRIPTION_CHARS,
)
from basejump.core.service.agents.types import data_chat
from basejump.core.service.agents.tools.dbt import (
    SEARCH_TOOL_DESCRIPTION,
    TOOL_DESCRIPTION,
    DbtCodeTool,
)

FIXTURES = Path(__file__).resolve().parent / "fixtures"
TUVA_MANIFEST = FIXTURES / "dbt_tuva" / "manifest.json"
SHOP_MANIFEST = FIXTURES / "dbt_shop" / "manifest.json"
SHOP_CATALOG = FIXTURES / "dbt_shop" / "catalog.json"
# Every Tuva table with dbt code, as the connection names them
TUVA_TABLES = [
    "input_layer.eligibility",
    "ahrq_measures._int_pqi_shared_exclusions_missing_age",
    "chronic_conditions._int_cms_chronic_condition_hiv_aids",
    "cms_hcc.patient_risk_scores",
    "core.patient",
    "input_layer.input_layer__eligibility",
    "cms_hcc.patient_risk_scores_snapshot",
]
# Exponential backtracking on a run of a's that doesn't end the line: Python's re doesn't finish on 60 of them
CATASTROPHIC = r"^(a|aa)+$"
CATASTROPHIC_LINE = "a" * 60 + "!"


@pytest.fixture(scope="module")
def tuva() -> DbtProject:
    return read_dbt_project(TUVA_MANIFEST)


@pytest.fixture(scope="module")
def shop() -> DbtProject:
    return read_dbt_project(SHOP_MANIFEST, SHOP_CATALOG)


def tool_context(conn_id=3, db_id=7, data_source_desc="", table_filter_string=None, database_type=None):
    return SimpleNamespace(
        conn_id=conn_id,
        db_id=db_id,
        client_conn_params=SimpleNamespace(
            schemas=[],
            table_filter_string=table_filter_string,
            database_name="tuva",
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


def make_tool(**context_kwargs) -> DbtCodeTool:
    db = mock.MagicMock()
    db.commit = mock.AsyncMock()
    db.rollback = mock.AsyncMock()
    return DbtCodeTool(
        db=db, sql_tool_context=tool_context(**context_kwargs), prompt_metadata=mock.Mock(), chat_metadata=mock.Mock()
    )


def run_search(
    project: DbtProject, permitted: list[str], *, lookup_error=None, database_type=None, **arguments
) -> tuple[str, dict]:
    """Run the search tool with the connection permitted to the given tables. Returns the output and the code read.

    The stored project is handed out without code, as crud_dbt.get_dbt_project does, so the only code the tool can
    search is what it asks get_dbt_code_by_ids for. calls["code_read"] holds the unique IDs it asked for.
    """
    relations = {relation.unique_id: relation for relation in project.relations}
    calls: dict = {"code_read": []}

    async def get_project(db, db_id, include_code=False):
        assert not include_code
        if lookup_error is not None:
            raise lookup_error
        return project.model_copy(
            update={
                "relations": [
                    relation.model_copy(update={"raw_code": None, "compiled_code": None})
                    for relation in project.relations
                ]
            }
        )

    async def code_by_ids(db, db_id, unique_ids, compiled=False):
        calls["code_read"] += list(unique_ids)
        code = {}
        for unique_id in unique_ids:
            text = getattr(relations[unique_id], "compiled_code" if compiled else "raw_code")
            if text and text.strip():
                code[unique_id] = text
        return code

    tool = make_tool(database_type=database_type)
    conn_tables = [SimpleNamespace(table_name=name, ignore=False) for name in permitted]
    with (
        mock.patch.object(dbt_tool_module, "ChatMessageHandler", FakeHandler),
        mock.patch.object(dbt_tool_module.crud_table, "get_conn_tables", mock.AsyncMock(return_value=conn_tables)),
        mock.patch.object(dbt_tool_module.crud_dbt, "get_dbt_project", get_project),
        mock.patch.object(dbt_tool_module.crud_dbt, "get_dbt_code_by_ids", code_by_ids),
    ):
        output = asyncio.run(tool.search_dbt_code(**arguments))
    calls["commits"], calls["rollbacks"] = tool.db.commit.await_count, tool.db.rollback.await_count
    # The transaction is always closed, so the connection isn't left idle in transaction
    assert calls["commits"] + calls["rollbacks"] == 1
    return output, calls


def relation(name, code, schema="s", path=None, compiled_code=None, resource_type="model") -> DbtRelation:
    return DbtRelation(
        unique_id=f"{resource_type}.proj.{name}",
        resource_type=resource_type,
        name=name,
        database="tuva",
        schema_name=schema,
        identifier=name,
        original_file_path=path or f"models/{name}.sql",
        raw_code=code,
        compiled_code=compiled_code,
    )


def project_of(*relations) -> DbtProject:
    return DbtProject(manifest_schema_version=12, relations=list(relations))


def model_lines(output: str, name: str) -> list[str]:
    """The lines a reply shows for one model, without its heading."""
    blocks = output.split("\n\n")
    (block,) = [block for block in blocks if block.split(" ")[1:2] == [name]]
    return block.splitlines()[1:]


# Matching


def test_a_text_is_found_with_line_numbers_and_context(tuva):
    FakeHandler.thoughts = []
    output, _ = run_search(tuva, TUVA_TABLES, pattern="TUVA_LAST_RUN")
    assert output.startswith(
        "Found the text 'TUVA_LAST_RUN' (ignoring case) in the dbt code as written on 5 line(s) of 4 of the 7 model(s) "
        "searched. Lines are number:text for a match and number-text for context. Pass a model's table to "
        "get_dbt_code_3 to read it whole."
    )
    scores = tuva.get_relation("model.the_tuva_project.cms_hcc__patient_risk_scores")
    lines = scores.raw_code.splitlines()
    (number,) = [index + 1 for index, line in enumerate(lines) if "tuva_last_run" in line]
    # One line of context on each side by default, marked with - as grep does
    assert model_lines(output, "cms_hcc__patient_risk_scores") == [
        f"{number - 1}-{lines[number - 2]}",
        f"{number}:{lines[number - 1]}",
        f"{number + 1}-{lines[number]}",
    ]
    assert (
        "\nmodel cms_hcc__patient_risk_scores (models/cms_hcc/final/cms_hcc__patient_risk_scores.sql), table "
        "cms_hcc.patient_risk_scores:\n" in output
    )
    # The snapshot's two matches are on adjacent lines, so they are one block of four lines
    snapshot = model_lines(output, "cms_hcc__patient_risk_scores_snapshot")
    assert [line[:3] for line in snapshot] == ["12-", "13:", "14:", "15-"]
    assert FakeHandler.thoughts == ["Searching the dbt code for TUVA_LAST_RUN..."]


def test_case_is_ignored_unless_asked_for():
    project = project_of(relation("orders", "select Country_Long,\n  country_long as c\nfrom x"))
    output, _ = run_search(project, ["s.orders"], pattern="COUNTRY_LONG")
    assert "1:select Country_Long," in output and "2:  country_long as c" in output
    output, _ = run_search(project, ["s.orders"], pattern="country_long", case_sensitive=True)
    # The other spelling is only context
    assert "2:  country_long as c" in output and "1-select Country_Long," in output and "on 1 line(s)" in output
    output, _ = run_search(project, ["s.orders"], pattern="COUNTRY_LONG", case_sensitive=True)
    assert output.startswith("Nothing matched") and "case_sensitive=false" in output


def test_a_regular_expression_is_matched_one_line_at_a_time():
    code = "with installs as (\n  select coalesce(installs, 0) as installs\n  from app_store\n)\nselect 1"
    project = project_of(relation("overview", code))
    output, _ = run_search(project, ["s.overview"], pattern=r"coalesce\(\s*installs\s*,\s*0\)", regex=True)
    assert "2:  select coalesce(installs, 0) as installs" in output
    assert "regular expression" in output
    # The same text without regex is searched as written, parentheses included
    output, _ = run_search(project, ["s.overview"], pattern="coalesce(installs, 0)")
    assert "2:  select coalesce(installs, 0) as installs" in output
    # \b works as in Python
    output, _ = run_search(project, ["s.overview"], pattern=r"\bapp_store\b", regex=True)
    assert "3:  from app_store" in output
    # A pattern never matches across lines
    output, _ = run_search(project, ["s.overview"], pattern=r"installs\s+from", regex=True)
    assert output.startswith("Nothing matched")


def test_a_regex_looking_text_suggests_regex_when_nothing_matches():
    project = project_of(relation("orders", "select status from x where status in ('a', 'b')"))
    output, _ = run_search(project, ["s.orders"], pattern="status.*in")
    assert output.startswith("Nothing matched") and "regex=true if the pattern is a regular expression" in output
    output, _ = run_search(project, ["s.orders"], pattern="status.*in", regex=True)
    assert "1:select status" in output


def test_context_lines_are_capped_and_overlapping_blocks_merged():
    code = "\n".join(f"line {number}" for number in range(1, 21))
    project = project_of(relation("t", code))
    output, _ = run_search(project, ["s.t"], pattern="line 10", context_lines=50)
    assert model_lines(output, "t") == [
        f"{number}{':' if number == 10 else '-'}line {number}" for number in range(7, 14)
    ]
    output, _ = run_search(project, ["s.t"], pattern="line 10", context_lines=0)
    assert model_lines(output, "t") == ["10:line 10"]
    # Matches whose context touches are one block; others are separated by --
    output, _ = run_search(project, ["s.t"], pattern=r"^line (3|5|15)$", regex=True)
    assert model_lines(output, "t") == [
        "2-line 2",
        "3:line 3",
        "4-line 4",
        "5:line 5",
        "6-line 6",
        "--",
        "14-line 14",
        "15:line 15",
        "16-line 16",
    ]


def test_compiled_sql_finds_inlined_ephemeral_models(shop):
    permitted = ["main.orders", "main.customers"]
    # stg_orders is ephemeral, so it is no table and its code is only in the compiled SQL of orders
    output, _ = run_search(shop, permitted, pattern="id as order_id")
    assert output.startswith("Nothing matched") and "compiled=true" in output
    output, _ = run_search(shop, permitted, pattern="id as order_id", compiled=True)
    assert "in the compiled SQL" in output and "model orders (models/orders.sql), table main.orders:" in output


def test_a_long_line_is_shown_around_its_match():
    line = "select " + ", ".join(f"col_{number}" for number in range(2000)) + ", country_long from x"
    output, _ = run_search(project_of(relation("wide", line)), ["s.wide"], pattern="country_long")
    (shown,) = model_lines(output, "wide")
    assert shown.startswith("1:...") and shown.endswith("...") is False
    assert "country_long from x" in shown and len(shown) < dbt_search.MAX_LINE_CHARS + 20


# The output budget


def many_matches_project(models=30, matches=12) -> DbtProject:
    code = "\n".join(f"  coalesce(installs_{number}, 0) as installs_{number}," for number in range(matches))
    return project_of(*[relation(f"m{index:02d}", f"select\n{code}\nfrom t") for index in range(models)])


def test_the_reply_caps_lines_per_model_and_models_and_says_what_was_left_out():
    project = many_matches_project()
    permitted = [f"s.m{index:02d}" for index in range(30)]
    output, _ = run_search(project, permitted, pattern="coalesce", context_lines=0)
    assert output.startswith(
        "Found the text 'coalesce' (ignoring case) in the dbt code as written on 360 line(s) of "
        "30 of the 30 model(s) searched."
    )
    shown_models = [line for line in output.splitlines() if line.startswith("model m")]
    assert len(shown_models) == dbt_search.MAX_MODELS_SHOWN
    assert len(model_lines(output, "m00")) == dbt_search.MAX_MATCHES_PER_MODEL + 1
    assert model_lines(output, "m00")[-1] == "... and 7 more matching line(s) in this model, not shown."
    assert output.endswith(
        "Left out to keep this reply short: 240 more matching line(s) in 20 more model(s): m10, m11, m12, m13, m14, "
        "m15, m16, m17, m18, m19, ... and 10 more. Narrow the search with a more specific pattern, path_prefix or "
        "model_name."
    )
    assert len(output) <= dbt_search.SEARCH_TOKEN_BUDGET * 4 + 1000


def test_the_character_budget_cuts_between_blocks_and_counts_the_rest():
    # Long lines: the token budget, not the number of models, is what cuts
    code = "\n".join(f"{'x' * 200} needle {number} {'y' * 30}" for number in range(5))
    project = project_of(*[relation(f"m{index:02d}", code) for index in range(9)])
    output, _ = run_search(project, [f"s.m{index:02d}" for index in range(9)], pattern="needle", context_lines=0)
    assert len(output) <= dbt_search.SEARCH_TOKEN_BUDGET * dbt_search.table_catalog.CHARS_PER_TOKEN + 500
    shown = len(re.findall(r"^\d+:", output, flags=re.MULTILINE))
    assert 0 < shown < 45 and "model m08" not in output
    left_out = output.split("Left out to keep this reply short: ")[1]
    more_in_models = sum(
        int(line.split(" and ")[1].split(" ")[0]) for line in output.splitlines() if line.startswith("... and ")
    )
    # Every matching line is either shown or counted as left out
    assert shown + more_in_models + int(left_out.split(" ")[0]) == 45


def test_filters_narrow_by_path_prefix_and_model_name(tuva):
    output, _ = run_search(tuva, TUVA_TABLES, pattern="select", path_prefix="models/cms_hcc/")
    assert "model cms_hcc__patient_risk_scores " in output
    assert "eligibility" not in output.split("searched")[1]
    assert "searched with a file path starting with 'models/cms_hcc/'." in output
    output, _ = run_search(tuva, TUVA_TABLES, pattern="select", model_name="ELIGIBILITY")
    names = {line.split(" ")[1] for line in output.splitlines() if line.startswith("model ")}
    assert names == {"eligibility", "input_layer__eligibility"}
    # A part of the table's name works too, since the LLM may know a model by its table
    output, _ = run_search(tuva, TUVA_TABLES, pattern="select", model_name="_int_cms_chronic")
    names = {line.split(" ")[1] for line in output.splitlines() if line.startswith("model ")}
    assert names == {"chronic_conditions__cms_chronic_conditions_hiv_aids"}
    output, calls = run_search(tuva, TUVA_TABLES, pattern="select", path_prefix="models/nothing_here/")
    assert output == (
        "No model you can query has a file path starting with 'models/nothing_here/', so nothing was searched. "
        "Check path_prefix and model_name, or leave them out."
    )
    assert calls["code_read"] == []


def test_nothing_matched_says_so_without_inviting_a_retry_loop(tuva):
    output, _ = run_search(tuva, TUVA_TABLES, pattern="country_long", model_name="patient")
    assert output == (
        "Nothing matched: no line of the 3 model(s) you can query with a name containing 'patient' has the text "
        "'country_long' (ignoring case) in the dbt code as written. To broaden, try a shorter or more general "
        "pattern; or leaving out path_prefix and model_name; or compiled=true, which also searches expanded macros "
        "and ephemeral models. If a broader search finds nothing either, the code doesn't have it: go on without it."
    )


# The pattern is bounded


@pytest.mark.parametrize(
    "pattern, regex, expected",
    [
        ("", False, "The pattern is empty."),
        ("x" * 201, False, "The pattern is 201 characters long, and at most 200 are allowed."),
        ("coalesce(installs", True, "The pattern is not a valid regular expression (missing ) at position"),
        ("[a-", True, "The pattern is not a valid regular expression (unterminated character set"),
        (r"(?:a{9999}){9999}", True, "The pattern repeats too much"),
        (r"\w*", True, "The pattern matches an empty string, so it matches every line."),
        ("x?|$", True, "The pattern matches an empty string"),
    ],
)
def test_a_pattern_that_cannot_be_searched_gets_a_message_and_reads_nothing(tuva, pattern, regex, expected):
    output, calls = run_search(tuva, TUVA_TABLES, pattern=pattern, regex=regex)
    assert output.startswith(expected)
    assert calls["code_read"] == [] and calls["commits"] == 1
    if "valid regular expression" in expected:
        assert output.endswith("Fix it, or pass regex=false to search for the text exactly as written.")


def test_an_invalid_regex_is_fine_as_text():
    project = project_of(relation("t", "select coalesce(installs, 0)"))
    output, _ = run_search(project, ["s.t"], pattern="coalesce(installs")
    assert "1:select coalesce(installs, 0)" in output


def test_catastrophic_backtracking_is_stopped_by_the_time_limit():
    project = project_of(relation("slow", f"select 1\n{CATASTROPHIC_LINE}\nselect 2"), relation("z_later", "aaaa"))
    with mock.patch.object(dbt_search, "SEARCH_TIME_LIMIT_SECONDS", 0.3):
        started = time.monotonic()
        output, _ = run_search(project, ["s.slow", "s.z_later"], pattern=CATASTROPHIC, regex=True)
        elapsed = time.monotonic() - started
    # The regex package checks the limit every so many steps, so it can run over by about as much again
    assert elapsed < 1.5, elapsed
    assert output == (
        "The search stopped after 0.3 seconds, with 0 of the 2 models searched. Use a simpler or more specific "
        "pattern, or narrow the search with path_prefix or model_name. Plain text with regex=false is the fastest."
    )
    # The classic (a+)+$ is no problem for the regex package, and the same text without regex takes no time
    started = time.monotonic()
    output, _ = run_search(project, ["s.slow", "s.z_later"], pattern=r"^(a+)+$", regex=True)
    assert "2:" not in output and "model z_later" in output and time.monotonic() - started < 1
    output, _ = run_search(project, ["s.slow", "s.z_later"], pattern=CATASTROPHIC)
    assert output.startswith("Nothing matched")


def test_what_was_found_before_the_time_limit_is_shown():
    project = project_of(relation("a_first", "aaaa"), relation("slow", CATASTROPHIC_LINE))
    with mock.patch.object(dbt_search, "SEARCH_TIME_LIMIT_SECONDS", 0.2):
        output, _ = run_search(project, ["s.a_first", "s.slow"], pattern=CATASTROPHIC, regex=True)
    assert output.startswith("The search stopped after 0.2 seconds, with 1 of the 2 models searched")
    assert "on 1 line(s) of 1 of the 1 model(s) searched" in output and "1:aaaa" in output


def test_the_whole_search_shares_one_time_limit():
    # Each line is quick on its own, but the lines together take longer than the limit
    line = "a" * 12 + "!"
    models = [
        dbt_search.SearchableModel(name=f"m{index}", table_name=f"s.m{index}", code="\n".join([line] * 50))
        for index in range(500)
    ]
    pattern = dbt_search.compile_pattern(CATASTROPHIC, is_regex=True, case_sensitive=False)
    started = time.monotonic()
    outcome = dbt_search.search_models(models[:1], pattern, time_limit=5)
    assert not outcome.timed_out and time.monotonic() - started < 0.1
    started = time.monotonic()
    outcome = dbt_search.search_models(models, pattern, time_limit=0.5)
    assert time.monotonic() - started < 1.5
    assert outcome.timed_out and outcome.searched < 500


# Access control


def test_code_of_tables_the_user_cannot_query_is_neither_read_nor_hinted_at():
    visible = relation("finance_report", "select country_name as country\nfrom codes")
    hidden = relation("secret_report", "select coalesce(alternative_country_name, country_name) as country_long")
    project = project_of(visible, hidden)
    output, calls = run_search(project, ["s.finance_report"], pattern="country_long")
    assert calls["code_read"] == [visible.unique_id]
    assert "secret" not in output
    # The reply is the one for a project without the hidden model
    alone, _ = run_search(project_of(visible), ["s.finance_report"], pattern="country_long")
    assert output == alone
    found, _ = run_search(project, ["s.finance_report"], pattern="country")
    assert "of 1 of the 1 model(s) searched" in found and "secret" not in found
    # A table excluded by the connection's table filter is not searched either
    tool = make_tool(table_filter_string="secret")
    conn_tables = [SimpleNamespace(table_name=name, ignore=False) for name in ["s.finance_report", "s.secret_report"]]
    with mock.patch.object(dbt_tool_module.crud_table, "get_conn_tables", mock.AsyncMock(return_value=conn_tables)):
        permitted = asyncio.run(tool.get_permitted_tables())
    assert permitted.names == {"s.finance_report"}


def test_code_naming_tables_the_user_cannot_query_is_shown_as_dbt_has_it(tuva):
    # As with get_dbt_code: the code of a permitted model can name an upstream table that isn't permitted
    output, calls = run_search(tuva, ["input_layer.input_layer__eligibility"], pattern="ref(")
    assert "ref('eligibility')" in output
    assert calls["code_read"] == ["model.the_tuva_project.input_layer__eligibility"]


def test_a_relation_dbt_builds_in_another_database_is_not_searched():
    elsewhere = relation("payments", "select 1 as secret_column", schema="stripe").model_copy(
        update={"database": "ANALYTICS"}
    )
    snowflake = {"database_type": enums.DatabaseType.SNOWFLAKE}
    output, calls = run_search(project_of(elsewhere), ["stripe.payments"], pattern="secret", **snowflake)
    assert output == "No model you can query has dbt code as written stored. Try compiled=true."
    assert calls["code_read"] == []


def test_no_code_stored_and_internal_errors_are_said_plainly(tuva):
    output, _ = run_search(tuva, ["terminology.race"], pattern="race")
    assert output == "No model you can query has dbt code as written stored. Try compiled=true."
    output, calls = run_search(tuva, TUVA_TABLES, pattern="x", lookup_error=RuntimeError("no dbt_relation"))
    assert output == "The dbt code couldn't be searched because of an internal error. Continue without it."
    assert calls["rollbacks"] == 1


# The tool, its description and when it is offered


def test_the_search_tool_is_built_like_the_code_tool():
    tool = make_tool()
    code_tool, search_tool = asyncio.run(tool.get_tools())
    assert code_tool.metadata.name == "get_dbt_code_3"
    assert search_tool.metadata.name == constants.get_search_dbt_code_tool_nm(conn_id=3) == "search_dbt_code_3"
    description = search_tool.metadata.description
    assert "To read one known model whole use get_dbt_code_3; to find tables use the table tools." in description
    assert "to search code across models use search_dbt_code_3." in code_tool.metadata.description
    parameters = search_tool.metadata.get_parameters_dict()
    assert parameters["required"] == ["pattern"]
    assert set(parameters["properties"]) == {
        "pattern",
        "regex",
        "case_sensitive",
        "compiled",
        "path_prefix",
        "model_name",
        "context_lines",
    }
    # Raises when a description is over the limit of the OpenAI models
    search_tool.metadata.to_openai_tool()


@pytest.mark.parametrize("data_source_desc", ["", "Claims warehouse", "claims " * 10_000])
def test_the_descriptions_stay_within_the_limit(data_source_desc):
    tool = make_tool(conn_id=1_234_567_890, data_source_desc=data_source_desc)
    for function_tool in asyncio.run(tool.get_tools()):
        assert len(function_tool.metadata.description) <= MAX_TOOL_DESCRIPTION_CHARS
        function_tool.metadata.to_openai_tool()
    # Both leave room for a connection description of a realistic length
    longest_name_room = MAX_TOOL_DESCRIPTION_CHARS - len(DATA_SOURCE_DESCRIPTION_INTRO)
    assert longest_name_room - len(TOOL_DESCRIPTION.format(search_tool="search_dbt_code_1234567890")) >= 300
    assert longest_name_room - len(SEARCH_TOOL_DESCRIPTION.format(dbt_code_tool="get_dbt_code_1234567890")) >= 200


def test_the_search_tool_is_offered_only_with_the_code_tool():
    connections = [models.DBConn(conn_id=3, db_id=7), models.DBConn(conn_id=4, db_id=8)]

    def tools_with(dbt_code_db_ids):
        chat = data_chat.DataChatAgent.__new__(data_chat.DataChatAgent)
        chat.db = mock.MagicMock()
        chat.db.commit = mock.AsyncMock()
        chat.db.rollback = mock.AsyncMock()
        chat.conn_id = None
        chat.chat_metadata = SimpleNamespace(team_id=1, parent_msg_uuid=None)
        chat.prompt_metadata = SimpleNamespace(user_id=1, client_id=1, user_uuid=None)
        chat.service_context = mock.Mock()
        chat.llm = mock.Mock()
        chat.db_conn_params = mock.Mock()
        chat.select_sample_values = False
        chat.result_store = mock.Mock()
        chat.memory = SimpleNamespace(query_result=mock.Mock())
        chat.use_docs_tool = False
        chat.sql_checks = enums.SQLChecks.FULL

        async def sql_tool_context(service_context, conn):
            return tool_context(conn_id=conn.conn_id, db_id=conn.db_id)

        class FakeTool:
            def __init__(self, name):
                self.name = name

            async def get_tools(self):
                return [SimpleNamespace(metadata=SimpleNamespace(name=self.name))]

        async def has_dbt_code(db, db_id):
            return db_id in dbt_code_db_ids

        with (
            mock.patch.object(data_chat.ChatAgentSetup, "get_connections", mock.AsyncMock(return_value=connections)),
            mock.patch.object(data_chat.tool_utils, "get_sql_tool_context", sql_tool_context),
            mock.patch.object(data_chat, "SQLTool", lambda sql_tool_context, **kwargs: FakeTool("sql")),
            mock.patch.object(data_chat, "VisTool", lambda **kwargs: FakeTool("plot")),
            mock.patch.object(data_chat.crud_dbt, "has_dbt_code", has_dbt_code),
        ):
            return [tool.metadata.name for tool in asyncio.run(chat.setup_tools())]

    assert tools_with(set()) == ["sql", "sql", "plot"]
    assert tools_with({8}) == ["sql", "sql", "get_dbt_code_4", "search_dbt_code_4", "plot"]


# Storage: only the code column asked for is read


@compiles(JSONB, "sqlite")
def _compile_jsonb_for_sqlite(type_, compiler, **kwargs):
    return "JSON"


def test_get_dbt_code_by_ids_reads_one_kind_of_code_for_the_given_relations(tuva):
    async def run():
        engine = create_async_engine(
            "sqlite+aiosqlite://", execution_options={"schema_translate_map": {"connect": None, "account": None}}
        )

        @sa.event.listens_for(engine.sync_engine, "connect")
        def add_now(dbapi_connection, connection_record):
            dbapi_connection.create_function("now", 0, lambda: datetime.datetime.now().isoformat())

        async with engine.begin() as conn:
            await conn.run_sync(lambda sync_conn: models.DbtProjectInfo.__table__.create(sync_conn))
            await conn.run_sync(lambda sync_conn: models.DbtRelationInfo.__table__.create(sync_conn))
            await conn.execute(
                sa.text('CREATE TABLE "database" (client_id INTEGER NOT NULL, db_id INTEGER PRIMARY KEY)')
            )
            await conn.execute(sa.text('INSERT INTO "database" (client_id, db_id) VALUES (1, 7), (1, 8)'))
        session_maker = async_sessionmaker(engine, expire_on_commit=False)
        async with session_maker() as db:
            await crud_dbt.save_dbt_project(db=db, client_id=1, db_id=7, project=tuva)
            await crud_dbt.save_dbt_project(db=db, client_id=1, db_id=8, project=tuva)
            ids = [relation.unique_id for relation in tuva.relations]
            raw = await crud_dbt.get_dbt_code_by_ids(db=db, db_id=7, unique_ids=ids)
            compiled = await crud_dbt.get_dbt_code_by_ids(db=db, db_id=7, unique_ids=ids[:2], compiled=True)
            none = await crud_dbt.get_dbt_code_by_ids(db=db, db_id=7, unique_ids=[])
        await engine.dispose()
        return raw, compiled, none

    raw, compiled, none = asyncio.run(run())
    with_code = {relation.unique_id: relation.raw_code for relation in tuva.relations if relation.raw_code}
    assert raw == with_code and len(raw) == 7
    assert set(compiled) <= set(with_code) and all(
        compiled[unique_id] == tuva.get_relation(unique_id).compiled_code for unique_id in compiled
    )
    assert none == {}


# Performance over a project the size of the full Tuva Project


def test_searching_a_project_the_size_of_tuva_stays_fast(tuva):
    # The fixture's models copied into 150 schemas: 1,050 models and about 1.2 MB of code, close to the 933 models
    # of the full Tuva Project
    copies = []
    permitted = []
    for copy in range(150):
        for original in tuva.relations:
            if not original.raw_code:
                continue
            schema = f"{original.schema_name}_{copy}"
            copies.append(
                original.model_copy(update={"unique_id": f"{original.unique_id}_{copy}", "schema_name": schema})
            )
            permitted.append(f"{schema}.{original.identifier}")
    big = project_of(*copies)
    assert len(big.relations) == 1_050 and sum(len(relation.raw_code) for relation in big.relations) > 1_100_000
    timings = {}
    for label, arguments in {
        "text": {"pattern": "payer_type"},
        "regex": {"pattern": r"coalesce\(\w+,\s*0\)", "regex": True},
        "compiled": {"pattern": "person_id", "compiled": True},
    }.items():
        started = time.monotonic()
        output, _ = run_search(big, permitted, **arguments)
        timings[label] = time.monotonic() - started
        assert len(output) <= dbt_search.SEARCH_TOKEN_BUDGET * dbt_search.table_catalog.CHARS_PER_TOKEN + 1500
    print(f"Search times over 1,050 models: {timings}")
    assert all(seconds < 1.5 for seconds in timings.values()), timings


@pytest.mark.parametrize(
    "pattern",
    [r"\Aselect", r"^\s*,", r"_id$", r"(?<=as )\w+", r"(?i)FROM", r"ref\('\w+'\)", r"\bcast\(", r"x\Z", r"[^a-z]{3}"],
)
def test_skipping_models_by_their_whole_code_never_misses_a_line(tuva, pattern):
    models = [
        dbt_search.SearchableModel(name=relation.name, table_name="s.t", code=code)
        for relation in tuva.relations
        # Also with Windows line endings, which end a line as \n does
        for code in (relation.raw_code, relation.compiled_code, (relation.raw_code or "").replace("\n", "\r\n"))
        if code
    ]
    compiled = dbt_search.compile_pattern(pattern, is_regex=True, case_sensitive=False)
    line_by_line = dbt_search.CompiledSearch(line=compiled.line, whole=None)

    def matched(outcome):
        return [(found.model.name, sorted(found.matches)) for found in outcome.found]

    assert matched(dbt_search.search_models(models, compiled)) == matched(
        dbt_search.search_models(models, line_by_line)
    )
    # \A matches at the start of each line, as grep's ^ does
    if pattern == r"\Aselect":
        project = project_of(relation("t", "select 1\nfrom x\nselect 2\n"))
        output, _ = run_search(project, ["s.t"], pattern=pattern, regex=True)
        assert "1:select 1" in output and "3:select 2" in output and "on 2 line(s)" in output
