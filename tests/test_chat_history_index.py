# mypy: disable-error-code="arg-type,assignment,override"
# (the tests pass small fakes where the code expects database, Redis and service objects)
"""A chat message that can't be indexed into vector memory does not cost the user the answer.

After an answer, save_messages indexes the chat's messages into vector memory and then saves them to the database.
The embedding model limits its input (8,192 tokens for OpenAI's text-embedding-3 models) and nothing chunks or
truncates a message, so a long prompt or answer is refused with a 400, which used to fail the whole chat. These tests
need no database, Redis or network: the embedding model refuses texts over a few characters like the real one refuses
texts over its limit, the vector store is in memory and the database calls are fakes. Run them with --noconftest.
"""

import asyncio
import uuid
from datetime import datetime, timedelta
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import httpx
import openai
import pytest
import redis
from llama_index.core import VectorStoreIndex
from llama_index.core.base.llms.types import ChatMessage, MessageRole
from llama_index.core.embeddings import MockEmbedding
from llama_index.core.vector_stores import SimpleVectorStore

from basejump.core.database.crud import crud_chat
from basejump.core.database.crud.utils import create_callback_mgrs
from basejump.core.models import enums, errors
from basejump.core.models import schemas as sch
from basejump.core.models.ai.catalog import AICatalog
from basejump.core.service.agents.memory import agent as memory_agent
from basejump.core.service.agents.message import ChatMessageHandler
from basejump.core.service.agents.types.chat import ChatAgent

# Texts longer than this are refused, standing in for the 8,192 token limit. A message's indexed text also holds
# its timestamp, so short messages are about 70 characters and a node with a user message and its answer about 140.
MAX_EMBED_CHARS = 400
LONG = "word " * 200
ANSWER = "There were 12 orders last month."


def input_too_long() -> openai.BadRequestError:
    """The error Azure OpenAI returns for an input over text-embedding-3-small's limit"""
    body = {"message": "Invalid 'input[0]': maximum input length is 8192 tokens.", "type": "invalid_request_error"}
    request = httpx.Request("POST", "https://example.openai.azure.com/openai/deployments/embed/embeddings")
    return openai.BadRequestError(
        f"Error code: 400 - {{'error': {body}}}", response=httpx.Response(400, request=request), body=body
    )


class LimitedEmbedding(MockEmbedding):
    """Refuses texts over MAX_EMBED_CHARS, or raises the given error for every text"""

    error: Any = None

    def _check(self, text: str) -> None:
        if self.error is not None:
            raise self.error
        if len(text) > MAX_EMBED_CHARS:
            raise input_too_long()

    def _get_text_embedding(self, text: str) -> list[float]:
        self._check(text)
        return super()._get_text_embedding(text)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        self._check(text)
        return await super()._aget_text_embedding(text)


class TextVectorStore(SimpleVectorStore):
    """An in-memory stand-in for the Redis vector store, which stores text"""

    stores_text: bool = True


def indexed(store: SimpleVectorStore) -> dict[str, list[str]]:
    """The node ids in the store, each with the start of the content of the messages in it"""
    return {
        node_id: [sub_dict["content"].split(" ")[0] for sub_dict in metadata["sub_dicts"]]
        for node_id, metadata in store.data.metadata_dict.items()
    }


@pytest.fixture
def embedding(monkeypatch):
    embed_model = LimitedEmbedding(embed_dim=8)
    monkeypatch.setattr(AICatalog, "get_embedding_model", lambda self, model_info: embed_model)
    return embed_model


@pytest.fixture
def fake_db(monkeypatch):
    """The chat row and the database calls save_messages makes, with the messages it saves"""
    chat = SimpleNamespace(chat_in_index=True)
    saved: list[dict] = []

    async def get_chat_from_id(db, chat_id):
        return chat

    async def save_message(db, message, prompt_metadata, chat_metadata, query_result, msg_in_index=False):
        saved.append({"msg_uuid": message.msg_uuid, "content": message.content, "msg_in_index": msg_in_index})

    async def get_chat_history_for_chats(db, chat_ids, get_msgs_in_index=True):
        return []

    monkeypatch.setattr(crud_chat, "get_chat_from_id", get_chat_from_id)
    monkeypatch.setattr(crud_chat, "save_message", save_message)
    monkeypatch.setattr(crud_chat, "get_chat_history_for_chats", get_chat_history_for_chats)
    return SimpleNamespace(chat=chat, saved=saved)


class FakeDB:
    async def commit(self):
        pass


def model_info() -> sch.AWSModelInfo:
    endpoint_info = sch.AWSEndpointInfo(endpoint="bedrock", deployment_region="us-east-2")
    return sch.AWSModelInfo(model_name=enums.AIModelSchema.GPT_OSS_120B, endpoint_info=endpoint_info)


def prompt_metadata(prompt: str = "How many orders were placed last month?") -> sch.PromptMetadata:
    conversation = create_callback_mgrs(enums.AIModelSchema.GPT4o)
    return sch.PromptMetadata(
        initial_prompt=prompt,
        prompt_uuid=uuid.uuid4(),
        prompt_id=42,
        model_name=enums.AIModelSchema.GPT4o,
        llm_type=enums.LLMType.DATA_AGENT,
        prompt_time=datetime.now(ZoneInfo("UTC")),
        user_id=7,
        user_uuid=uuid.uuid4(),
        client_id=3,
        client_uuid=uuid.uuid4(),
        user_role=enums.UserRoles.ADMIN.value,
        token_counter=conversation.token_counter,
        llama_debug=conversation.llama_debug,
        callback_manager=conversation.callback_manager,
    )


def api_message(
    metadata: sch.PromptMetadata, parent_msg_uuid: uuid.UUID, role: MessageRole, content: str, **kwargs
) -> sch.APIMessage:
    return sch.APIMessage(
        role=role,
        content=content,
        msg_type=kwargs.get("msg_type", enums.MessageType.RESPONSE),
        msg_uuid=kwargs.get("msg_uuid", uuid.uuid4()),
        timestamp=datetime.now(ZoneInfo("UTC")),
        prompt_uuid=metadata.prompt_uuid,
        initial_prompt=metadata.initial_prompt,
        prompt_time=metadata.prompt_time,
        parent_msg_uuid=parent_msg_uuid,
    )


def chat_metadata(store: SimpleVectorStore) -> sch.ChatMetadata:
    return sch.ChatMetadata(
        chat_id=1,
        chat_uuid=uuid.uuid4(),
        vector_id=1,
        index_name="idx",
        team_id=1,
        team_uuid=uuid.uuid4(),
        parent_msg_uuid=uuid.uuid4(),
        vector_store=store,
        embedding_model_info=model_info(),
    )


def index(messages: list[sch.APIMessage], store: SimpleVectorStore) -> set[str]:
    return asyncio.run(
        crud_chat.index_chat_history(
            db=FakeDB(),
            client_uuid=uuid.uuid4(),
            chat_id=1,
            chat_uuid=uuid.uuid4(),
            vector_id=1,
            chat_history=messages,
            callback_manager=prompt_metadata().callback_manager,
            vector_store=store,
            embedding_model_info=model_info(),
        )
    )


def conversation(*contents: str) -> list[sch.APIMessage]:
    """Messages alternating user and assistant, starting with the user"""
    metadata = prompt_metadata()
    parent = uuid.uuid4()
    roles = [MessageRole.USER, MessageRole.ASSISTANT]
    return [api_message(metadata, parent, roles[i % 2], content) for i, content in enumerate(contents)]


# ---------------------------------------------------------------------------------------------------------------
# index_chat_history
# ---------------------------------------------------------------------------------------------------------------


def test_an_answer_over_the_limit_leaves_the_other_messages_indexed(embedding, fake_db):
    store = TextVectorStore()
    first, long_answer, second, second_answer = conversation("First?", "LONG " + LONG, "Second?", "Twelve.")

    not_indexed = index([first, long_answer, second, second_answer], store)

    assert not_indexed == {str(long_answer.msg_uuid)}
    # The failed write deleted the first prompt's node, which is put back without the answer
    assert indexed(store) == {
        str(first.msg_uuid): ["First?"],
        str(second.msg_uuid): ["Second?", "Twelve."],
    }


def test_a_prompt_over_the_limit_leaves_its_node_out_and_the_next_one_in(embedding, fake_db):
    store = TextVectorStore()
    long_prompt, answer, second, second_answer = conversation("LONG " + LONG, "Twelve.", "Second?", "Five.")

    not_indexed = index([long_prompt, answer, second, second_answer], store)

    # The answer is joined to the prompt's text in one node, so it can't be indexed either
    assert not_indexed == {str(long_prompt.msg_uuid), str(answer.msg_uuid)}
    assert indexed(store) == {str(second.msg_uuid): ["Second?", "Five."]}


def test_a_short_chat_is_indexed_whole(embedding, fake_db):
    store = TextVectorStore()
    prompt, answer = conversation("Orders?", "Twelve.")

    assert not index([prompt, answer], store)
    assert indexed(store) == {str(prompt.msg_uuid): ["Orders?", "Twelve."]}


def test_a_node_that_cant_be_put_back_is_reported(embedding, fake_db, monkeypatch):
    store = TextVectorStore()
    prompt, long_answer = conversation("Orders?", "LONG " + LONG)
    real_insert = VectorStoreIndex.ainsert_nodes
    calls = []

    async def ainsert_nodes(self, nodes, **kwargs):
        calls.append(nodes)
        # The writes of the prompt and of the answer (which is refused) run; putting the prompt back fails
        if len(calls) == 3:
            raise redis.exceptions.ConnectionError("Redis went away")
        return await real_insert(self, nodes, **kwargs)

    monkeypatch.setattr(VectorStoreIndex, "ainsert_nodes", ainsert_nodes)

    assert index([prompt, long_answer], store) == {str(prompt.msg_uuid), str(long_answer.msg_uuid)}
    assert indexed(store) == {}


def test_other_errors_while_indexing_still_fail(embedding, fake_db):
    embedding.error = RuntimeError("a bug, not a refused embedding")
    with pytest.raises(RuntimeError, match="a bug"):
        index(conversation("Orders?", "Twelve."), TextVectorStore())


def test_a_missing_chat_still_fails(embedding, fake_db, monkeypatch):
    async def no_chat(db, chat_id):
        return None

    monkeypatch.setattr(crud_chat, "get_chat_from_id", no_chat)
    with pytest.raises(errors.NotFoundError):
        index(conversation("Orders?", "Twelve."), TextVectorStore())


# ---------------------------------------------------------------------------------------------------------------
# save_messages and the chat agent
# ---------------------------------------------------------------------------------------------------------------


def handler_with_history(store: SimpleVectorStore, *contents: str) -> ChatMessageHandler:
    metadata = prompt_metadata()
    chat = chat_metadata(store)
    roles = [MessageRole.USER, MessageRole.ASSISTANT]
    chat.curr_chat_history = [
        api_message(metadata, chat.parent_msg_uuid, roles[i % 2], content) for i, content in enumerate(contents)
    ]
    return ChatMessageHandler(prompt_metadata=metadata, chat_metadata=chat, redis_client_async=None)


def test_save_messages_saves_every_message_when_one_is_not_indexed(embedding, fake_db):
    store = TextVectorStore()
    handler = handler_with_history(store, "Orders?", "LONG " + LONG)
    prompt, long_answer = handler.chat_metadata.curr_chat_history

    asyncio.run(handler.save_messages(db=FakeDB()))

    assert fake_db.saved == [
        {"msg_uuid": prompt.msg_uuid, "content": "Orders?", "msg_in_index": True},
        {"msg_uuid": long_answer.msg_uuid, "content": "LONG " + LONG, "msg_in_index": False},
    ]
    assert handler.chat_metadata.curr_chat_history == []
    assert indexed(store) == {str(prompt.msg_uuid): ["Orders?"]}


def test_save_messages_still_fails_when_saving_to_the_database_fails(embedding, fake_db, monkeypatch):
    async def save_fails(**kwargs):
        raise RuntimeError("database is down")

    monkeypatch.setattr(crud_chat, "save_message", save_fails)
    handler = handler_with_history(TextVectorStore(), "Orders?", "Twelve.")
    with pytest.raises(RuntimeError, match="database is down"):
        asyncio.run(handler.save_messages(db=FakeDB()))


def test_the_agent_returns_an_answer_that_cant_be_indexed(embedding, fake_db):
    """The path of the benchmark failure: _chat_base -> ChatAgent._get_message -> save_messages"""
    store = TextVectorStore()
    long_answer = ANSWER + " " + LONG
    handler = handler_with_history(store, "LONG " + LONG)
    agent = ChatAgent.__new__(ChatAgent)
    agent.prompt_metadata = handler.prompt_metadata
    agent.chat_metadata = handler.chat_metadata
    agent.memory = SimpleNamespace(query_result=sch.MessageQueryResult())
    agent.redis_client_async = None
    agent.verbose = False
    agent.db = FakeDB()
    # The placeholder the answer replaces, saved with the prompt when the chat started
    parent = agent.chat_metadata.parent_msg_uuid
    init = api_message(agent.prompt_metadata, parent, MessageRole.ASSISTANT, "", msg_type=enums.MessageType.INIT)
    agent.chat_metadata.curr_chat_history.append(init)

    message = asyncio.run(agent._get_message(response=long_answer))

    assert message.content == long_answer
    assert [saved["content"] for saved in fake_db.saved] == ["LONG " + LONG, long_answer]
    assert [saved["msg_in_index"] for saved in fake_db.saved] == [False, False]
    assert indexed(store) == {}


# ---------------------------------------------------------------------------------------------------------------
# The next turn
# ---------------------------------------------------------------------------------------------------------------


def test_the_next_turn_works_when_none_of_the_chats_messages_are_indexed(embedding, monkeypatch):
    monkeypatch.setattr(memory_agent, "RedisVectorStore", lambda **kwargs: TextVectorStore())
    memory = memory_agent.AgentMemory.__new__(memory_agent.AgentMemory)
    memory.service_context = SimpleNamespace(embedding_model_info=model_info(), redis_client_async=None)
    memory.prompt_metadata = prompt_metadata(prompt="And the month before?")
    memory.chat_metadata = SimpleNamespace(index_name="idx", chat_uuid=uuid.uuid4())
    start = datetime.now(ZoneInfo("UTC"))
    # The previous turn, read from the database
    history = [
        ChatMessage(role=MessageRole.USER, content="LONG " + LONG, timestamp=start),
        ChatMessage(role=MessageRole.ASSISTANT, content=ANSWER, timestamp=start + timedelta(seconds=5)),
    ]

    chat_history = asyncio.run(
        memory._retrieve_chats_from_index(full_chat_history=history, team_info=None, system_prompt="system")
    )

    assert [(msg.role, msg.content) for msg in chat_history] == [
        (MessageRole.SYSTEM, "system"),
        (MessageRole.USER, "LONG " + LONG),
        (MessageRole.ASSISTANT, ANSWER),
    ]
