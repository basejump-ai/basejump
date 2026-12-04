"""Tests for the context added to the user's question before it reaches the LLM: the verified SQL queries of similar
earlier prompts. These need no database or Redis: the semantic cache, the message handler and the LLM are replaced."""

import asyncio
import time
import uuid
from types import SimpleNamespace
from typing import Optional

import pytest
from llama_index.core.llms import ChatMessage, MessageRole

from basejump.core.models import constants
from basejump.core.service.agents.context import supplement
from basejump.core.service.agents.memory.semantic import cache as semantic_cache
from basejump.core.service.agents.types import data_chat
from basejump.core.service.agents.types.data_chat import DataChatAgent

CLIENT_ID = 7
SALES_DB = uuid.UUID("00000000-0000-0000-0000-00000000000a")
HR_DB = uuid.UUID("00000000-0000-0000-0000-00000000000b")
QUESTION = "How many customers are in California?"


class FakeSemanticMemory:
    def __init__(self, examples: Optional[dict] = None, error: Optional[Exception] = None, delay: float = 0):
        self.examples = examples or {}
        self.error = error
        self.delay = delay
        self.lookups: list[dict] = []

    async def get_cached_prompts(self, prompt, client_id, db_uuid, num_results=1, distance_threshold=None):
        self.lookups.append({"prompt": prompt, "client_id": client_id, "db_uuid": db_uuid, "num_results": num_results})
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error:
            raise self.error
        assert distance_threshold == constants.REDIS_SEMCACHE_SIMILAR_DISTANCE
        return [
            SimpleNamespace(prompt=prompt, sql_query=sql_query)
            for prompt, sql_query in self.examples.get(db_uuid, [])[:num_results]
        ]


class FakeHandler:
    """Records the messages the agent stores instead of saving and sending them"""

    stored: list[tuple] = []

    def __init__(self, **kwargs):
        self.message = None

    async def create_message(self, db, role, content, **kwargs):
        FakeHandler.stored.append((role, content))
        self.message = content

    async def save_message(self, message):
        pass

    async def send_api_message(self, **kwargs):
        pass


def sql_tool_context(db_uuid: uuid.UUID, conn_id: int, database_name: str) -> SimpleNamespace:
    conn_params = SimpleNamespace(database_name=database_name, database_name_alias=None)
    return SimpleNamespace(db_uuid=db_uuid, conn_id=conn_id, client_conn_params=conn_params)


def agent(semantic_memory: FakeSemanticMemory, sql_tool_contexts=None, use_sql_examples: bool = True):
    chat_agent = DataChatAgent.__new__(DataChatAgent)
    chat_agent.use_sql_examples = use_sql_examples
    chat_agent.use_semantic_cache = False
    chat_agent.sql_tool_contexts = sql_tool_contexts or [sql_tool_context(SALES_DB, 1, "Sales")]
    chat_agent.prompt_metadata = SimpleNamespace(client_id=CLIENT_ID, initial_prompt=QUESTION)
    chat_agent.chat_metadata = SimpleNamespace(parent_msg_uuid=uuid.uuid4())
    chat_agent.semantic_memory = semantic_memory  # type: ignore[assignment]
    chat_agent.memory = SimpleNamespace(chat_history=[])  # type: ignore[assignment]
    chat_agent.db = None
    chat_agent.redis_client_async = None
    chat_agent.verbose = False
    chat_agent.llm_inputs = []  # type: ignore[attr-defined]

    async def chat_base(prompt):
        # The LLM sees the history it was given and the new message, which the agent then adds to that history
        chat_agent.llm_inputs.append(  # type: ignore[attr-defined]
            [message.content for message in chat_agent.memory.chat_history] + [prompt]
        )
        chat_agent.memory.chat_history.append(ChatMessage(role=MessageRole.USER, content=prompt))
        chat_agent.memory.chat_history.append(ChatMessage(role=MessageRole.ASSISTANT, content="answer"))
        return "answer"

    chat_agent._chat_base = chat_base  # type: ignore[method-assign]
    return chat_agent


@pytest.fixture(autouse=True)
def fake_handler(monkeypatch):
    FakeHandler.stored = []
    monkeypatch.setattr(data_chat, "ChatMessageHandler", FakeHandler)


def chat(chat_agent, prompt: str = QUESTION):
    return asyncio.run(chat_agent._chat(prompt=prompt))


SALES_EXAMPLE = ("Customers in New York", "SELECT COUNT(*) FROM sales.customers WHERE state = 'NY'")


def test_verified_sql_examples_go_to_the_llm_but_not_into_the_stored_message():
    semantic_memory = FakeSemanticMemory(examples={str(SALES_DB): [SALES_EXAMPLE]})
    chat_agent = agent(semantic_memory)
    assert chat(chat_agent) == "answer"
    llm_input = chat_agent.llm_inputs[0][-1]
    assert llm_input == (
        f"{QUESTION}\n\n{supplement.SUPPLEMENT_HEADER}\n\n{supplement.SQL_EXAMPLES_INTRO}\n\n"
        f"Prompt: {SALES_EXAMPLE[0]}\nSQL Query Answer: {SALES_EXAMPLE[1]}"
    )
    # One database: no label
    assert "Database:" not in llm_input
    assert FakeHandler.stored == [(MessageRole.USER, QUESTION)]
    assert semantic_memory.lookups == [
        {
            "prompt": QUESTION,
            "client_id": CLIENT_ID,
            "db_uuid": str(SALES_DB),
            "num_results": constants.SQL_QUERY_EXAMPLE_CT,
        }
    ]


def test_without_examples_the_question_goes_to_the_llm_unchanged():
    chat_agent = agent(FakeSemanticMemory())
    chat(chat_agent)
    assert chat_agent.llm_inputs[0][-1] == QUESTION


def test_a_failed_lookup_leaves_the_examples_out():
    chat_agent = agent(FakeSemanticMemory(error=NameError("name 'torch' is not defined")))
    assert chat(chat_agent) == "answer"
    assert chat_agent.llm_inputs[0][-1] == QUESTION


def test_a_slow_lookup_is_given_up(monkeypatch):
    monkeypatch.setattr(constants, "PROMPT_CONTEXT_TIMEOUT", 0.05)
    chat_agent = agent(FakeSemanticMemory(examples={str(SALES_DB): [SALES_EXAMPLE]}, delay=5))
    start = time.monotonic()
    assert chat(chat_agent) == "answer"
    assert time.monotonic() - start < 2
    assert chat_agent.llm_inputs[0][-1] == QUESTION


def test_examples_of_several_databases_are_labelled():
    hr_example = ("Headcount by team", "SELECT team, COUNT(*) FROM hr.employees GROUP BY team")
    semantic_memory = FakeSemanticMemory(examples={str(SALES_DB): [SALES_EXAMPLE], str(HR_DB): [hr_example]})
    contexts = [
        sql_tool_context(SALES_DB, 1, "Sales"),
        # Two connections to one database: it is searched once
        sql_tool_context(SALES_DB, 2, "Sales"),
        sql_tool_context(HR_DB, 3, "HR"),
    ]
    chat_agent = agent(semantic_memory, sql_tool_contexts=contexts)
    chat(chat_agent)
    assert [lookup["db_uuid"] for lookup in semantic_memory.lookups] == [str(SALES_DB), str(HR_DB)]
    llm_input = chat_agent.llm_inputs[0][-1]
    assert (
        f"Database: Sales (run its queries with run_sql_1, run_sql_2)\nPrompt: {SALES_EXAMPLE[0]}\n"
        f"SQL Query Answer: {SALES_EXAMPLE[1]}"
    ) in llm_input
    assert f"Database: HR (run its queries with run_sql_3)\nPrompt: {hr_example[0]}" in llm_input


def test_examples_can_be_switched_off():
    semantic_memory = FakeSemanticMemory(examples={str(SALES_DB): [SALES_EXAMPLE]})
    chat_agent = agent(semantic_memory, use_sql_examples=False)
    chat(chat_agent)
    assert chat_agent.llm_inputs[0][-1] == QUESTION
    assert semantic_memory.lookups == []


def test_a_follow_up_question_gets_its_own_examples_and_none_pile_up():
    semantic_memory = FakeSemanticMemory(examples={str(SALES_DB): [SALES_EXAMPLE]})
    chat_agent = agent(semantic_memory)
    chat(chat_agent)
    follow_up = "And in Texas?"
    chat(chat_agent, prompt=follow_up)
    history, llm_input = chat_agent.llm_inputs[1][:-1], chat_agent.llm_inputs[1][-1]
    # The earlier question is in the history as the user wrote it
    assert history == [QUESTION, "answer"]
    assert llm_input.startswith(f"{follow_up}\n\n{supplement.SUPPLEMENT_HEADER}")
    assert llm_input.count(supplement.SQL_EXAMPLES_INTRO) == 1
    assert [lookup["prompt"] for lookup in semantic_memory.lookups] == [QUESTION, follow_up]
    assert [message.content for message in chat_agent.memory.chat_history] == [QUESTION, "answer", follow_up, "answer"]


def test_the_supplement_is_capped():
    assert supplement.supplement_prompt(QUESTION, ["a" * 10, "b" * 10], max_chars=15) == (
        f"{QUESTION}\n\n{supplement.SUPPLEMENT_HEADER}\n\n" + "a" * 10
    )
    assert supplement.supplement_prompt(QUESTION, ["a" * 20], max_chars=15) == QUESTION
    assert supplement.supplement_prompt(QUESTION, ["", ""]) == QUESTION


def test_examples_over_the_limit_are_left_out():
    examples = [(f"Prompt {number}", "SELECT " + "x" * 100) for number in range(3)]
    semantic_memory = FakeSemanticMemory(examples={str(SALES_DB): examples})
    contexts = [sql_tool_context(SALES_DB, 1, "Sales")]
    limit = len(supplement.SQL_EXAMPLES_INTRO) + 300
    sql_examples = asyncio.run(
        supplement.get_sql_examples(QUESTION, CLIENT_ID, contexts, semantic_memory, max_chars=limit)  # type: ignore
    )
    assert "Prompt 0" in sql_examples and "Prompt 1" in sql_examples and "Prompt 2" not in sql_examples
    assert len(sql_examples) <= limit
    # Not even one example fits: nothing at all
    assert (
        asyncio.run(
            supplement.get_sql_examples(QUESTION, CLIENT_ID, contexts, semantic_memory, max_chars=50)  # type: ignore
        )
        == ""
    )


# The semantic cache's vectorizer


def test_the_vectorizer_loads_once_without_blocking_the_event_loop(monkeypatch):
    loads = []

    class SlowVectorizer:
        def __init__(self, model):
            loads.append(model)
            time.sleep(0.3)

    monkeypatch.setattr(semantic_cache, "HFTextVectorizer", SlowVectorizer)

    async def first_wait_gives_up():
        ticks = 0

        async def tick():
            nonlocal ticks
            while True:
                await asyncio.sleep(0.01)
                ticks += 1

        ticker = asyncio.create_task(tick())
        with pytest.raises(TimeoutError):
            async with asyncio.timeout(0.05):
                await semantic_cache.get_default_vectorizer()
        ticker.cancel()
        # The event loop kept running while the model loaded
        assert ticks >= 2
        # The load went on and the next caller gets it
        return await semantic_cache.get_default_vectorizer(), await semantic_cache.get_default_vectorizer()

    first, second = asyncio.run(first_wait_gives_up())
    assert isinstance(first, SlowVectorizer) and first is second
    assert loads == [semantic_cache.VECTORIZER_MODEL]


def test_a_failed_vectorizer_load_is_tried_again(monkeypatch):
    attempts = []

    class BrokenVectorizer:
        def __init__(self, model):
            attempts.append(model)
            raise NameError("name 'torch' is not defined")

    monkeypatch.setattr(semantic_cache, "HFTextVectorizer", BrokenVectorizer)
    for _ in range(2):
        with pytest.raises(NameError):
            asyncio.run(semantic_cache.get_default_vectorizer())
    assert len(attempts) == 2
