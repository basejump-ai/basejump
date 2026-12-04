"""The descriptions of the agent tools stay within the length the OpenAI models accept.

llama-index refuses to send a tool whose description is over 1024 characters to the OpenAI, Azure OpenAI and Responses
API models, which fails the chat on its first LLM call. The connection's description, which several tools end with,
has no length limit. The dbt code tool and the table tools are checked in test_dbt.py and test_table_tools.py.
"""

import asyncio
import uuid
from unittest import mock

import pytest

from basejump.core.models import errors
from basejump.core.service.agents.tools.base import (
    DATA_SOURCE_DESCRIPTION_INTRO,
    MAX_TOOL_DESCRIPTION_CHARS,
    cut_at_word,
    describe_tool,
)
from basejump.core.service.agents.tools.dbt import TOOL_DESCRIPTION as DBT_TOOL_DESCRIPTION
from basejump.core.service.agents.tools.docs import DocsTool
from basejump.core.service.agents.tools.sql.runner import SQLRunnerTool
from basejump.core.service.agents.tools.visualize import VisTool

TOOL = "Returns what the tool returns."


def test_a_short_connection_description_is_passed_through_unchanged():
    assert describe_tool(TOOL, data_source_desc="HR Database") == TOOL + DATA_SOURCE_DESCRIPTION_INTRO + "HR Database"
    # Leading and trailing whitespace is dropped, and a missing or blank description is not announced
    assert describe_tool(TOOL, data_source_desc="  HR Database\n") == (
        TOOL + DATA_SOURCE_DESCRIPTION_INTRO + "HR Database"
    )
    for missing in (None, "", " \n"):
        assert describe_tool(TOOL, data_source_desc=missing) == TOOL
    # One that exactly fills the room is given whole
    room = MAX_TOOL_DESCRIPTION_CHARS - len(TOOL + DATA_SOURCE_DESCRIPTION_INTRO)
    exact = ("word " * room)[: room - 1] + "x"
    assert describe_tool(TOOL, data_source_desc=exact) == TOOL + DATA_SOURCE_DESCRIPTION_INTRO + exact


@pytest.mark.parametrize(
    "data_source_desc",
    [
        "Customer orders and payments. " * 1000,
        "x" * 100_000,
        "A" + "\n" * 5000 + "B" * 5000,
    ],
)
def test_a_long_connection_description_is_cut_to_fit(data_source_desc):
    description = describe_tool(TOOL, data_source_desc=data_source_desc)
    assert len(description) <= MAX_TOOL_DESCRIPTION_CHARS
    assert description.startswith(TOOL + DATA_SOURCE_DESCRIPTION_INTRO)
    assert description.endswith("...")


def test_the_cut_is_at_a_word_boundary():
    assert cut_at_word("one two three", max_chars=13) == "one two three"
    assert cut_at_word("one two three", max_chars=12) == "one two..."
    # The word ending at the edge of the room is kept
    assert cut_at_word("one two three", max_chars=10) == "one two..."
    assert cut_at_word("one two three", max_chars=9) == "one..."
    # A text with no word boundary in the room is cut inside its first word
    assert cut_at_word("abcdefghij klm", max_chars=8) == "abcde..."
    assert cut_at_word("abcdefghij", max_chars=2) == ".."


def test_a_tool_text_over_the_limit_raises():
    describe_tool("x" * MAX_TOOL_DESCRIPTION_CHARS)
    with pytest.raises(errors.InvariantViolation):
        describe_tool("x" * (MAX_TOOL_DESCRIPTION_CHARS + 1))
    # The tool's text and the introduction of the connection's description must fit
    with pytest.raises(errors.InvariantViolation):
        describe_tool("x" * MAX_TOOL_DESCRIPTION_CHARS, data_source_desc="HR Database")


def test_the_dbt_tool_text_leaves_room_for_a_connection_description():
    dbt_text = DBT_TOOL_DESCRIPTION.format(search_tool="search_dbt_code_1234567890")
    room = MAX_TOOL_DESCRIPTION_CHARS - len(dbt_text + DATA_SOURCE_DESCRIPTION_INTRO)
    assert room >= 300


def test_the_tools_without_the_connection_description_are_within_the_limit():
    docs_tool = DocsTool(
        db=mock.Mock(),
        client_id=3,
        db_id=1,
        db_uuid=uuid.uuid4(),
        llm=mock.Mock(),
        service_context=mock.Mock(),
        prompt_metadata=mock.Mock(),
        chat_metadata=mock.Mock(),
    )
    vis_tool = VisTool(
        db=mock.Mock(),
        llm=mock.Mock(),
        query_result=mock.Mock(),
        service_context=mock.Mock(),
        user_uuid=uuid.uuid4(),
        parent_msg_uuid=uuid.uuid4(),
        result_store=mock.Mock(),
    )
    # The runner's constructor sets up the SQL checks, which its tool's description doesn't need
    runner_tool = SQLRunnerTool.__new__(SQLRunnerTool)
    runner_tool.conn_id = 10**12
    tools = [docs_tool.get_tool(), vis_tool.get_plot_tool(), *asyncio.run(runner_tool.get_tools())]
    for tool in tools:
        # Raises when the description is over the limit of the OpenAI models
        tool.metadata.to_openai_tool()
        assert len(tool.metadata.description) <= MAX_TOOL_DESCRIPTION_CHARS
