"""Offline stand-ins for the LLM and embedding model, so tests make no calls to Azure, OpenAI or Bedrock.

FakeEmbedding hashes words into a fixed-size vector: the same text always gets the same vector, and texts that
share words are similar, so vector search still returns sensible tables.

FakeLLM plays the part of a function-calling model with a fixed script. With the data agent's tools it asks for
tables, runs a SELECT on the first table it was given (twice, since the first call only returns planning
instructions), then answers. With a single output-schema tool (FunctionCallingProgram) it calls that tool with
default values for each field. Without tools it answers yes/no questions with "False" and anything else with a
fixed sentence.
"""

import hashlib
import json
import logging
import math
import re
import uuid
from typing import Any, Optional, Sequence

from basejump.core.models import constants, enums
from basejump.core.models.ai.catalog import EMBEDDING_DIMENSIONS, AICatalog
from basejump.core.service.agents.memory.semantic import cache as semantic_cache
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.base.llms.types import (
    ChatMessage,
    ChatResponse,
    ChatResponseAsyncGen,
    ChatResponseGen,
    CompletionResponse,
    CompletionResponseAsyncGen,
    CompletionResponseGen,
    LLMMetadata,
    MessageRole,
)
from llama_index.core.llms.callbacks import llm_chat_callback, llm_completion_callback
from llama_index.core.llms.function_calling import FunctionCallingLLM
from llama_index.core.llms.llm import ToolSelection
from llama_index.core.tools.types import BaseTool
from redisvl.redis.utils import array_to_buffer
from redisvl.utils.vectorize import BaseVectorizer

logger = logging.getLogger(__name__)

FAKE_ANSWER = "Here is the report you asked for. (This answer comes from the fake LLM used in tests.)"

# Table and column lines in the get_sql_tables output
TABLE_NAME_PATTERN = re.compile(r"table_name: (\S+)")
COLUMN_NAME_PATTERN = re.compile(r"column_name: (\w+)")
# The SQL tool's reply asking for a query plan, and the result_uuid at the end of its reply with results
PLAN_SQL_MARKER = "Run this tool again"
RESULT_UUID_PATTERN = re.compile(r"The result_uuid to do this is ([0-9a-f-]{36})")
# Prompts that ask for a chart
CHART_WORDS = re.compile(r"\b(chart|plot|graph|visuali[sz]e)", re.IGNORECASE)


def _words(text: str) -> list[str]:
    # Splits on underscores too, so a column like created_date shares the word "date"
    return [word for word in re.split(r"[^a-z0-9]+", text.lower()) if word]


def _features(text: str) -> list[str]:
    # Words plus their character trigrams, so "clients" is still close to "client"
    features = []
    for word in _words(text):
        features.append(word)
        padded = f"#{word}#"
        features += [padded[i : i + 3] for i in range(len(padded) - 2)]
    return features


# Weight of a component every vector shares, which keeps any two texts at least
# SHARED_WEIGHT**2 / (1 + SHARED_WEIGHT**2) = 0.2 similar, above the table retriever's relevance threshold
SHARED_WEIGHT = 0.5


def fake_embedding(text: str, dims: int = EMBEDDING_DIMENSIONS) -> list[float]:
    vector = [0.0] * dims
    for feature in _features(text):
        digest = hashlib.sha256(feature.encode()).digest()
        # Index 0 is kept for the shared component
        index = 1 + int.from_bytes(digest[:4], "big") % (dims - 1)
        vector[index] += 1.0
    norm = math.sqrt(sum(value * value for value in vector))
    if not norm:
        vector[0] = 1.0
        return vector
    vector = [value / norm for value in vector]
    vector[0] = SHARED_WEIGHT
    norm = math.sqrt(1 + SHARED_WEIGHT**2)
    return [value / norm for value in vector]


class FakeEmbedding(BaseEmbedding):
    model_name: str = "fake-embedding"

    def _get_query_embedding(self, query: str) -> list[float]:
        return fake_embedding(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return fake_embedding(query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return fake_embedding(text)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return fake_embedding(text)


# Dimensions of sentence-transformers/all-mpnet-base-v2, the semantic cache's default vectorizer
SEMANTIC_CACHE_DIMENSIONS = 768


class FakeTextVectorizer(BaseVectorizer):
    """Replaces redisvl's HFTextVectorizer in the semantic cache, which loads a sentence-transformers model"""

    def __init__(self, model: str = "fake-vectorizer", dtype: str = "float32", **kwargs: Any):
        super().__init__(model=model, dtype=dtype, dims=SEMANTIC_CACHE_DIMENSIONS)

    def _vector(self, text: str, preprocess: Optional[Any], as_buffer: bool) -> Any:
        if preprocess:
            text = preprocess(text)
        vector = fake_embedding(text, dims=SEMANTIC_CACHE_DIMENSIONS)
        return array_to_buffer(vector, dtype=self.dtype) if as_buffer else vector

    def embed(self, text: str, preprocess: Optional[Any] = None, as_buffer: bool = False, **kwargs: Any) -> Any:
        return self._vector(text, preprocess, as_buffer)

    def embed_many(
        self,
        texts: list[str],
        preprocess: Optional[Any] = None,
        batch_size: int = 1000,
        as_buffer: bool = False,
        **kwargs: Any,
    ) -> list:
        return [self._vector(text, preprocess, as_buffer) for text in texts]


def _resolve_ref(ref: str, root: dict) -> Optional[dict]:
    """The schema a local reference such as "#/$defs/Name" or "#/definitions/Name" points to in the root schema"""
    node: Any = root
    for part in ref.lstrip("#/").split("/"):
        node = node.get(part) if isinstance(node, dict) else None
        if node is None:
            return None
    return node if isinstance(node, dict) else None


def _default_for(schema: dict, root: Optional[dict] = None, resolving: tuple[str, ...] = ()) -> Any:
    """A placeholder value for a JSON schema field, used to fill in output-schema tool calls.

    The value has to pass the output model's validation, so enums get their first value, nested models get
    their required fields filled in, and references are looked up in root, the schema that holds the
    definitions. resolving lists the references being filled in further up, so a model that refers to itself
    stops instead of nesting forever.
    """
    root = schema if root is None else root
    if "default" in schema:
        return schema["default"]
    if "const" in schema:
        return schema["const"]
    if schema.get("enum"):
        return schema["enum"][0]
    ref = schema.get("$ref")
    if ref:
        target = _resolve_ref(ref, root)
        if target is None or ref in resolving:
            return None
        return _default_for(target, root, resolving + (ref,))
    for key in ("anyOf", "oneOf"):
        if schema.get(key):
            # The first branch that is not null, skipping a model that is already being filled in: an optional
            # field that points back to its own model can only end with null
            for branch in schema[key]:
                if branch.get("type") != "null" and branch.get("$ref") not in resolving:
                    return _default_for(branch, root, resolving)
            return None
    if schema.get("allOf"):
        # Every branch applies at once, so nested models are merged; anything else takes the first branch
        values = [_default_for(branch, root, resolving) for branch in schema["allOf"]]
        if all(isinstance(value, dict) for value in values):
            return {name: value for branch_value in values for name, value in branch_value.items()}
        return values[0]
    if schema.get("type") == "object" or "properties" in schema:
        properties = schema.get("properties", {})
        return {
            name: _default_for(properties[name], root, resolving)
            for name in schema.get("required", [])
            if name in properties
        }
    return {
        "boolean": False,
        "integer": 0,
        "number": 0,
        "string": "",
        "array": [],
    }.get(schema.get("type", "string"), None)


class FakeLLM(FunctionCallingLLM):
    # Token counting prices each call by model name, so this reports a model that has a price
    model: str = enums.AIModelSchema.GPT41.value
    max_tokens: Optional[int] = None
    max_output_tokens: Optional[int] = None

    @property
    def metadata(self) -> LLMMetadata:
        return LLMMetadata(
            context_window=200_000,
            num_output=4096,
            is_chat_model=True,
            is_function_calling_model=True,
            model_name=self.model,
        )

    def _raw(self) -> dict:
        """Provider response fields that llama-index's TokenCountingHandler reads"""
        # Roughly what a real data-agent step uses, so credit balances still run down in billing tests
        return {
            "model": self.model,
            "usage": {"prompt_tokens": 4000, "completion_tokens": 500, "total_tokens": 4500},
        }

    def _chat_response(self, messages: Sequence[ChatMessage], tools: Sequence[BaseTool]) -> ChatResponse:
        message = self._reply(messages, tools)
        logger.debug(
            "FakeLLM: tools=%s, tool results=%s -> %s",
            [tool.metadata.name for tool in tools],
            [m.additional_kwargs.get("name") for m in messages if m.role == MessageRole.TOOL],
            message.content,
        )
        return ChatResponse(message=message, delta=str(message.content or ""), raw=self._raw())

    # === Script ===

    def _reply(self, messages: Sequence[ChatMessage], tools: Sequence[BaseTool]) -> ChatMessage:
        tool_names = [tool.metadata.name for tool in tools]
        if not tools:
            return ChatMessage(role=MessageRole.ASSISTANT, content=self._text_reply(messages))

        tables_tool = next((name for name in tool_names if name.startswith(constants.SQL_TABLES_TOOL_NM_PREFIX)), None)
        sql_tool = next((name for name in tool_names if name.startswith(constants.SQL_EXEC_TOOL_NM_PREFIX)), None)
        # The script restarts with each user message. Chat history still holds the tool results of earlier turns,
        # and counting those would make a follow-up question skip straight to the answer.
        last_user = max((i for i, message in enumerate(messages) if message.role == MessageRole.USER), default=-1)
        turn = messages[last_user + 1 :]
        tool_results = [message for message in turn if message.role == MessageRole.TOOL]
        last_result = tool_results[-1] if tool_results else None
        last_tool = last_result.additional_kwargs.get("name", "") if last_result else ""

        if tables_tool and sql_tool:
            if not any(r.additional_kwargs.get("name") == tables_tool for r in tool_results):
                return self._tool_call(tables_tool, {"inquiry": self._last_user_prompt(messages)})
            if last_result and last_tool == tables_tool:
                sql_query = self._query_first_table(str(last_result.content))
                if sql_query:
                    return self._tool_call(sql_tool, {"sql_query": sql_query})
            if last_result and last_tool == sql_tool:
                sql_output = str(last_result.content)
                # The first call only returns instructions to plan the query, so run it once more
                if PLAN_SQL_MARKER in sql_output:
                    return self._tool_call(sql_tool, self._last_tool_kwargs(turn, sql_tool))
                prompt = self._last_user_prompt(messages)
                result_uuid = RESULT_UUID_PATTERN.search(sql_output)
                if result_uuid and constants.VIS_TOOL_NM in tool_names and CHART_WORDS.search(prompt):
                    return self._tool_call(
                        constants.VIS_TOOL_NM, {"result_uuid": result_uuid.group(1), "prompt": prompt}
                    )
            return ChatMessage(role=MessageRole.ASSISTANT, content=FAKE_ANSWER)

        # A single tool the agent didn't define is a FunctionCallingProgram output schema
        if len(tools) == 1 and not last_result:
            # The whole schema goes along with each field, since nested models are defined at its top level
            parameters = tools[0].metadata.get_parameters_dict() or {}
            properties = parameters.get("properties", {})
            return self._tool_call(
                tool_names[0], {name: _default_for(field, parameters) for name, field in properties.items()}
            )
        return ChatMessage(role=MessageRole.ASSISTANT, content=FAKE_ANSWER)

    @staticmethod
    def _text_reply(messages: Sequence[ChatMessage]) -> str:
        prompt = str(messages[-1].content) if messages else ""
        if "Return True if" in prompt or "return False" in prompt:
            return "False"
        # chat2plot puts its instructions and a description of the data in the system message
        conversation = "\n".join(str(message.content) for message in messages)
        if "generate chart configuration" in conversation:
            return FakeLLM._plot_config(conversation)
        return FAKE_ANSWER

    @staticmethod
    def _plot_config(prompt: str) -> str:
        """A chat2plot reply: a bar chart counting rows by the first column of the data in the prompt, which
        chat2plot describes as a markdown table"""
        header = next((line for line in prompt.splitlines() if line.strip().startswith("|")), "")
        columns = [cell.strip() for cell in header.strip().strip("|").split("|") if cell.strip()]
        column = columns[0] if columns else "value"
        config = {
            "chart_type": "bar",
            "x": {"column": column, "label": column},
            "y": {"column": column, "aggregation": "COUNTROWS", "label": "Rows"},
        }
        return f"<explain>Rows by {column}.</explain>\n<json>{json.dumps(config)}</json>"

    @staticmethod
    def _last_user_prompt(messages: Sequence[ChatMessage]) -> str:
        """The question being answered now: the most recent user message, not one from an earlier turn"""
        users = [message for message in messages if message.role == MessageRole.USER]
        return str(users[-1].content) if users else ""

    @staticmethod
    def _query_first_table(tables_output: str) -> Optional[str]:
        """A SELECT of a few columns from the first table in the get_sql_tables output, which lists tables as
        "table_name: schema.table" followed by "- column_name: column" lines"""
        table_match = TABLE_NAME_PATTERN.search(tables_output)
        if not table_match:
            return None
        next_table = TABLE_NAME_PATTERN.search(tables_output, table_match.end())
        section = tables_output[table_match.end() : next_table.start() if next_table else None]
        columns = COLUMN_NAME_PATTERN.findall(section)[:3]
        if not columns:
            return None
        return f"SELECT {', '.join(columns)} FROM {table_match.group(1)}"

    @staticmethod
    def _last_tool_kwargs(messages: Sequence[ChatMessage], tool_name: str) -> dict:
        for message in reversed(messages):
            for tool_call in message.additional_kwargs.get("tool_calls", []):
                if tool_call.tool_name == tool_name:
                    return tool_call.tool_kwargs
        return {}

    @staticmethod
    def _tool_call(tool_name: str, kwargs: dict) -> ChatMessage:
        tool_call = ToolSelection(tool_id=f"call_{uuid.uuid4().hex[:12]}", tool_name=tool_name, tool_kwargs=kwargs)
        return ChatMessage(
            role=MessageRole.ASSISTANT,
            content=f"Calling {tool_name} with {json.dumps(kwargs)}",
            additional_kwargs={"tool_calls": [tool_call]},
        )

    # === FunctionCallingLLM interface ===

    def _prepare_chat_with_tools(
        self,
        tools: Sequence[BaseTool],
        user_msg: Optional[Any] = None,
        chat_history: Optional[list[ChatMessage]] = None,
        verbose: bool = False,
        allow_parallel_tool_calls: bool = False,
        **kwargs: Any,
    ) -> dict[str, Any]:
        messages = list(chat_history or [])
        if user_msg:
            if isinstance(user_msg, str):
                user_msg = ChatMessage(role=MessageRole.USER, content=user_msg)
            messages.append(user_msg)
        return {"messages": messages, "tools": tools}

    def get_tool_calls_from_response(
        self, response: ChatResponse, error_on_no_tool_call: bool = True, **kwargs: Any
    ) -> list[ToolSelection]:
        tool_calls = response.message.additional_kwargs.get("tool_calls", [])
        if not tool_calls and error_on_no_tool_call:
            raise ValueError(f"Expected at least one tool call, but got 0. Response: {response.message.content}")
        return tool_calls

    @llm_chat_callback()
    def chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        return self._chat_response(messages, kwargs.get("tools") or [])

    @llm_chat_callback()
    async def achat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponse:
        return self._chat_response(messages, kwargs.get("tools") or [])

    @llm_completion_callback()
    def complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        text = self._text_reply([ChatMessage(role=MessageRole.USER, content=prompt)])
        return CompletionResponse(text=text, raw=self._raw())

    @llm_completion_callback()
    async def acomplete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponse:
        return self.complete(prompt, formatted=formatted, **kwargs)

    @llm_chat_callback()
    def stream_chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponseGen:
        response = self._chat_response(messages, kwargs.get("tools") or [])

        def gen() -> ChatResponseGen:
            yield response

        return gen()

    @llm_chat_callback()
    async def astream_chat(self, messages: Sequence[ChatMessage], **kwargs: Any) -> ChatResponseAsyncGen:
        response = self._chat_response(messages, kwargs.get("tools") or [])

        async def gen() -> ChatResponseAsyncGen:
            yield response

        return gen()

    @llm_completion_callback()
    def stream_complete(self, prompt: str, formatted: bool = False, **kwargs: Any) -> CompletionResponseGen:
        text = self.complete(prompt).text

        def gen() -> CompletionResponseGen:
            yield CompletionResponse(text=text, delta=text, raw=self._raw())

        return gen()

    @llm_completion_callback()
    async def astream_complete(
        self, prompt: str, formatted: bool = False, **kwargs: Any
    ) -> CompletionResponseAsyncGen:
        text = self.complete(prompt).text

        async def gen() -> CompletionResponseAsyncGen:
            yield CompletionResponse(text=text, delta=text, raw=self._raw())

        return gen()


def fake_get_llm(self, model_info) -> FakeLLM:
    """Replaces the AICatalog methods that build an LLM"""
    return FakeLLM(callback_manager=self.callback_manager)


def fake_get_embedding_model(self, model_info) -> FakeEmbedding:
    """Replaces the AICatalog methods that build an embedding model"""
    return FakeEmbedding(callback_manager=self.callback_manager)


# Code that calls a provider-specific method directly gets the fake too
FAKE_AI_CATALOG_METHODS = {
    "get_llm": fake_get_llm,
    "get_azure_llm": fake_get_llm,
    "get_aws_llm": fake_get_llm,
    "get_embedding_model": fake_get_embedding_model,
    "get_aws_embedding_model": fake_get_embedding_model,
}
# Kept so tests of AICatalog itself can put the real methods back
REAL_AI_CATALOG_METHODS = {name: AICatalog.__dict__[name] for name in FAKE_AI_CATALOG_METHODS}


def patch_ai_catalog(patcher) -> None:
    """Replaces every model the app builds: AICatalog's LLMs and embedding models, and the semantic cache's
    vectorizer"""
    for name, fake in FAKE_AI_CATALOG_METHODS.items():
        patcher.setattr(AICatalog, name, fake)
    patcher.setattr(semantic_cache, "HFTextVectorizer", FakeTextVectorizer)


def unpatch_ai_catalog(patcher) -> None:
    for name, real in REAL_AI_CATALOG_METHODS.items():
        patcher.setattr(AICatalog, name, real)
