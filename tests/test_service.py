import uuid
from datetime import datetime
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from llama_index.core.llms import MessageRole

from basejump.core.models import enums
from basejump.core.service.agents.message import ChatMessageHandler, MessageHandler
from basejump.core.service.agents.utils import parse_message


def test_message_parsing():
    text = """
    Here’s my plan for your request:

    >> Identify the filters for the query based on the initial user prompt: Claims related to type 2 diabetes
    - Filter for claims that are associated with the chronic condition “Type 2 Diabetes.”

    >> Determine if you have enough information or if you need to ask the user clarifying questions.
    - The filter “Type 2 Diabetes” is clear and matches the chronic condition value set.

    I will now retrieve claims related to type 2 diabetes, including claim ID, person ID, claim start date, claim type, payer, plan, paid amount, and charge amount. If you want additional details or a specific time frame, let me know!
    """  # noqa

    message_result = parse_message(text=text)
    message = "\n\n".join(message_result)
    assert (
        message
        == "Here’s my plan for your request:\n\nI will now retrieve claims related to type 2 diabetes, including claim ID, person ID, claim start date, claim type, payer, plan, paid amount, and charge amount. If you want additional details or a specific time frame, let me know!"  # noqa
    )
    text = """
    Here’s my plan for your request:
    >> Identify the filters for the query based on the initial user prompt: Claims related to type 2 diabetes
    - Filter for claims that are associated with the chronic condition “Type 2 Diabetes.”

    I will now retrieve claims related to type 2 diabetes.
    >> Determine if you have enough information or if you need to ask the user clarifying questions.
    - The filter “Type 2 Diabetes” is clear and matches the chronic condition value set.

    This will include claim ID, person ID, claim start date, claim type, payer, plan, paid amount, and charge amount. If you want additional details or a specific time frame, let me know!
    """  # noqa
    message_result = parse_message(text=text)
    message = "\n\n".join(message_result)
    assert (
        message
        == """Here’s my plan for your request:\n\nI will now retrieve claims related to type 2 diabetes.\n\nThis will include claim ID, person ID, claim start date, claim type, payer, plan, paid amount, and charge amount. If you want additional details or a specific time frame, let me know!"""  # noqa
    )


test_message_parsing()


def api_content(content: str, msg_type: enums.MessageType = enums.MessageType.RESPONSE) -> str:
    """The content sent to the API for a message of the assistant"""
    now = datetime.now(ZoneInfo("UTC"))
    prompt_metadata = SimpleNamespace(
        prompt_uuid=uuid.uuid4(), initial_prompt="hi", prompt_time=now, return_visual_json=False
    )
    chat_metadata = SimpleNamespace(semcache_response=None, parent_msg_uuid=uuid.uuid4())
    handler = ChatMessageHandler(
        prompt_metadata=prompt_metadata,  # type: ignore[arg-type]
        chat_metadata=chat_metadata,  # type: ignore[arg-type]
        redis_client_async=None,  # type: ignore[arg-type]
    )
    MessageHandler.create_message(handler, role=MessageRole.ASSISTANT, content=content, msg_type=msg_type)
    return handler.api_message.content


@pytest.mark.parametrize("msg_type", [enums.MessageType.RESPONSE, enums.MessageType.ERROR])
def test_a_message_shown_to_the_user_is_sent_as_it_is_when_every_line_reads_as_a_thought(msg_type):
    answer = "The search_tables tool found that hr.employees is the most relevant table."
    assert parse_message(text=answer) == []
    assert api_content(answer, msg_type) == answer


def test_lines_that_read_as_thoughts_are_still_dropped_from_a_response_with_other_lines():
    assert api_content("I will call run_sql_1 now\nThere are 7 tables.\nAnything else?") == (
        "There are 7 tables.\n\nAnything else?"
    )


def test_a_thought_is_blank_when_every_line_of_it_is_dropped():
    assert api_content("I will call run_sql_1 now", enums.MessageType.THOUGHT) == ""


def test_a_blank_response_stays_blank():
    assert api_content("") == ""
