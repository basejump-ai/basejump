"""Measures how well Basejump's table retrieval finds the gold tables of the Spider 2.0-Snow questions.

Run from the repo root (the model and Redis settings are read from the .env there):

    .venv/bin/python -m benchmarks.spider2.run_retrieval --mode dense
"""

import argparse
import asyncio
import hashlib
import json
import logging
import random
import re
import time
import uuid
from collections import Counter
from collections.abc import Awaitable, Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional

import numpy as np
import openai
import tiktoken
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.callbacks import CallbackManager
from llama_index.core.indices.base import BaseIndex
from llama_index.core.llms import LLM, ChatMessage, ChatResponse
from llama_index.core.schema import MetadataMode, TextNode
from llama_index.core.vector_stores import FilterOperator, MetadataFilter, MetadataFilters
from redis.asyncio import Redis as RedisAsync

from basejump.core.database.client.index import DBTableIndexer
from basejump.core.database.vector.utils import get_redis_index
from basejump.core.models import enums, errors
from basejump.core.models import schemas as sch
from basejump.core.models.ai.catalog import AICatalog
from basejump.core.service.agents.tools.sql.retriever import RELEVANCE_THRESHOLD, TableRetrieverTool
from basejump.demo import settings
from benchmarks.spider2.dataset import (
    BENCH_NAMESPACE,
    REPO_ROOT,
    Database,
    Question,
    family,
    load_databases,
    load_questions,
)

# The only Redis names this benchmark writes to: the index (whose documents are stored under INDEX_NAME/vector_*)
# and keys starting with KEY_PREFIX
INDEX_NAME = "basejump_bench_spider2"
KEY_PREFIX = "bench:spider2:"
CLIENT_ID = 0
CLIENT_UUID = uuid.uuid5(BENCH_NAMESPACE, "client")
VECTOR_UUID = uuid.uuid5(BENCH_NAMESPACE, "vector")

BENCH_DIR = REPO_ROOT / "data" / "spider2_bench"
EMBEDDING_DIR = BENCH_DIR / "embeddings"
RUN_DIR = BENCH_DIR / "runs"
DESCRIPTION_DIR = BENCH_DIR / "descriptions"

# The embedding model accepts 8,191 tokens, production embeds the text untruncated and would fail on longer ones
MAX_EMBED_TOKENS = 8000
EMBED_CONCURRENCY = 8
EMBED_ATTEMPTS = 8
WRITE_CHUNK = 500
DENSE_TOP_K = 50
DENSE_CONCURRENCY = 16
VERIFY_QUESTIONS = 5
# 8 was production's number of tables until it became TableRetrieverTool.TABLES_TO_RETRIEVE (12)
K_VALUES = (8, 12, 20, 50)
TIERS: tuple[tuple[str, float], ...] = (
    ("<=8", 8),
    ("9-30", 30),
    ("31-100", 100),
    ("101-500", 500),
    (">500", float("inf")),
)
TRANSIENT_ERRORS = (openai.RateLimitError, openai.APIConnectionError, openai.InternalServerError)

CATALOG_VARIANTS = ("names", "columns", "descriptions")
CATALOG_MIN_TABLES = 9
CATALOG_MAX_COLUMNS = 60
CATALOG_CONCURRENCY = 4
PREFILTER_TOP_K = 300
DESCRIPTION_CONCURRENCY = 8
DESCRIPTION_INPUT_TOKENS = 2000
DESCRIPTION_MAX_CHARS = 300
LLM_ATTEMPTS = 8
PICK_PROMPT = """\
You choose the database tables needed to answer a question with SQL. The catalog lists one table per line, starting \
with its name. A name ending in * stands for a group of tables that share one structure and differ only by a date or \
number suffix.
Return every table the SQL query needs, including join and bridge tables, and nothing else. Answer with only a JSON \
array of catalog names, exactly as written in the catalog."""
DESCRIPTION_PROMPT = """\
Describe this database table in one sentence of at most 25 words that says what one row represents. Answer with \
only the sentence.{family_note}

{table_info}"""
FAMILY_NOTE = (
    " It stands for {count} tables named {name} that share this structure and differ only by a date or number "
    "suffix, so describe the group and not one date or number."
)


@dataclass
class EmbedStats:
    embedded: int = 0
    cached: int = 0
    truncated: int = 0
    retries: int = 0
    rate_limit_errors: int = 0
    seconds: float = 0.0


def embedding_path(model_name: str, text: str) -> Path:
    key = hashlib.sha256(f"{model_name}\n{text}".encode()).hexdigest()
    return EMBEDDING_DIR / key[:2] / f"{key}.npy"


def embed_text(node: TextNode, encoder: tiktoken.Encoding) -> tuple[str, bool]:
    """The text production embeds for a node, cut to MAX_EMBED_TOKENS, and whether it had to be cut"""
    text = node.get_content(metadata_mode=MetadataMode.EMBED)
    tokens = encoder.encode(text, disallowed_special=())
    if len(tokens) <= MAX_EMBED_TOKENS:
        return text, False
    return encoder.decode(tokens[:MAX_EMBED_TOKENS]), True


async def embed_to_cache(embed_model: BaseEmbedding, texts: list[str], stats: EmbedStats) -> None:
    """Embed the texts that are not in the disk cache yet, in concurrent batches of the model's batch size"""
    missing = [text for text in dict.fromkeys(texts) if not embedding_path(embed_model.model_name, text).exists()]
    stats.cached += len(texts) - len(missing)
    semaphore = asyncio.Semaphore(EMBED_CONCURRENCY)

    async def embed_batch(batch: list[str]) -> None:
        async with semaphore:
            for attempt in range(EMBED_ATTEMPTS):
                try:
                    embeddings = await embed_model.aget_text_embedding_batch(batch)
                    break
                except TRANSIENT_ERRORS as e:
                    if attempt == EMBED_ATTEMPTS - 1:
                        raise
                    stats.retries += 1
                    stats.rate_limit_errors += isinstance(e, openai.RateLimitError)
                    await asyncio.sleep(min(60, 2**attempt) + random.random())
        for text, embedding in zip(batch, embeddings):
            path = embedding_path(embed_model.model_name, text)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, np.asarray(embedding, dtype=np.float32))
        stats.embedded += len(batch)

    size = embed_model.embed_batch_size
    start = time.monotonic()
    await asyncio.gather(*(embed_batch(missing[i : i + size]) for i in range(0, len(missing), size)))
    stats.seconds += time.monotonic() - start


async def index_databases(
    databases: dict[str, Database], embed_model: BaseEmbedding, redis_client_async: RedisAsync
) -> None:
    """Write each database's tables to the benchmark index, skipping databases whose content is already there"""
    encoder = tiktoken.get_encoding("cl100k_base")
    stats = EmbedStats()
    index_exists = INDEX_NAME.encode() in await redis_client_async.execute_command("FT._LIST")
    pending: list[tuple[Database, DBTableIndexer, list[TextNode], list[str], str]] = []
    for database in databases.values():
        indexer = DBTableIndexer(
            client_id=CLIENT_ID,
            client_uuid=CLIENT_UUID,
            db_uuid=database.db_uuid,
            embedding_model_info=settings.embedding_model_info,
            index_name=INDEX_NAME,
            vector_uuid=VECTOR_UUID,
        )
        nodes = await indexer.to_nodes_from_tables(database.tables)
        texts = []
        for node in nodes:
            text, truncated = embed_text(node, encoder)
            texts.append(text)
            stats.truncated += truncated
        content = [embed_model.model_name, str(CLIENT_UUID), sorted(zip((node.id_ for node in nodes), texts))]
        content_hash = hashlib.sha256(json.dumps(content).encode()).hexdigest()
        stored_hash = await redis_client_async.get(f"{KEY_PREFIX}indexed:{database.db_id}")
        if not (index_exists and stored_hash == content_hash.encode()):
            pending.append((database, indexer, nodes, texts, content_hash))
    print(f"Indexing {len(pending)} of {len(databases)} databases ({len(databases) - len(pending)} already indexed)")

    await embed_to_cache(embed_model, [text for *_, texts, _ in pending for text in texts], stats)
    for database, indexer, nodes, texts, content_hash in pending:
        for node, text in zip(nodes, texts):
            node.embedding = np.load(embedding_path(embed_model.model_name, text)).tolist()
        for i in range(0, len(nodes), WRITE_CHUNK):
            try:
                await indexer._update_index(
                    nodes=nodes[i : i + WRITE_CHUNK],
                    tables=database.tables[i : i + WRITE_CHUNK],
                    redis_client_async=redis_client_async,
                )
            except Exception:
                # A failed write makes production flag the index as broken in a hash named after the vector UUID.
                # That key is outside the benchmark's prefix, so it is removed again.
                await redis_client_async.delete(str(VECTOR_UUID))
                raise
        await redis_client_async.set(f"{KEY_PREFIX}indexed:{database.db_id}", content_hash)
        for node in nodes:
            node.embedding = None
    rate = stats.embedded / stats.seconds if stats.embedded else 0.0
    print(
        f"Embedded {stats.embedded} tables in {stats.seconds:.1f}s ({rate:.1f} tables/sec), {stats.cached} from the "
        f"cache, {stats.retries} retries ({stats.rate_limit_errors} rate limited); {stats.truncated} of "
        f"{sum(len(database.tables) for database in databases.values())} tables truncated to {MAX_EMBED_TOKENS} tokens"
    )


def table_filters(database: Database) -> MetadataFilters:
    """Production's filters without the `name IN <permitted tables>` ones, since every table is permitted here"""
    return MetadataFilters(
        filters=[
            MetadataFilter(key="db_uuid", value=str(database.db_uuid), operator=FilterOperator.EQ),
            MetadataFilter(key="client_uuid", value=str(CLIENT_UUID), operator=FilterOperator.EQ),
            MetadataFilter(key="vector_type", value=enums.VectorSourceType.TABLE.value, operator=FilterOperator.EQ),
        ]
    )


def production_tool(table_index: BaseIndex, database: Database, redis_client_async: RedisAsync) -> TableRetrieverTool:
    """A TableRetrieverTool that retrieves from the benchmark index.

    __init__ and get_tools need the application database (vector connection, permitted tables) and a chat agent's
    context, none of which the benchmark has, so only the attributes the retrieval methods read are set.
    """
    tool = TableRetrieverTool.__new__(TableRetrieverTool)
    tool.prompt_metadata = SimpleNamespace(callback_manager=CallbackManager())  # type: ignore[assignment]
    tool.service_context = sch.ServiceContext(
        sql_engine=settings.sql_engine,  # required by the schema, never connected
        redis_client_async=redis_client_async,
        large_model_info=settings.large_model_info,
        small_model_info=settings.small_model_info,
        embedding_model_info=settings.embedding_model_info,
    )
    tool.vector_uuid = VECTOR_UUID
    tool.table_index = table_index  # type: ignore[assignment]
    tool.filters = table_filters(database)
    # Every table of the database is permitted, so the names are passed instead of being in the filters
    tool.sql_retriever = tool.setup_sql_retriever(top_k=tool.TABLES_TO_RETRIEVE, permitted_names=database.gold_names)
    return tool


async def production_top_k(tool: TableRetrieverTool, text: str) -> list[str]:
    """The table_info strings of production's retrieval: its top TABLES_TO_RETRIEVE above the relevance threshold"""
    try:
        return await tool.get_sql_tables_helper(inquiry=text, sql_retriever=tool.sql_retriever)
    except errors.NoRelevantTables:
        return []


async def retrieve_dense(
    table_index: BaseIndex, database: Database, question: Question
) -> list[tuple[str, Optional[float]]]:
    retriever = table_index.as_retriever(similarity_top_k=DENSE_TOP_K, filters=table_filters(database))
    nodes = await retriever.aretrieve(question.text)
    return [(database.gold_names[node.node.metadata["name"]], float(node.score or 0.0)) for node in nodes]


@dataclass
class CatalogLine:
    """One line of a database's catalog: a table, or a family of tables that differ only by a date or number suffix"""

    name: str
    members: list[sch.SQLTable]
    description: str = ""
    text: str = ""
    tokens: int = 0


def catalog_lines(database: Database) -> list[CatalogLine]:
    groups: dict[str, list[sch.SQLTable]] = {}
    for table in database.tables:
        groups.setdefault(family(table.full_table_name), []).append(table)
    lines = []
    for family_name, members in groups.items():
        members.sort(key=lambda table: table.table_name)
        name = family_name[:-1] + "*" if len(members) > 1 else members[0].full_table_name
        lines.append(CatalogLine(name=name, members=members))
    return lines


def render_line(line: CatalogLine, variant: str) -> str:
    first, last = line.members[0], line.members[-1]
    text = line.name
    if len(line.members) > 1:
        text += f" ({len(line.members)} tables, {first.table_name} ... {last.table_name})"
    if variant == "columns":
        columns = [column.column_name for column in first.columns]
        more = [f"+{len(columns) - CATALOG_MAX_COLUMNS} more"] if len(columns) > CATALOG_MAX_COLUMNS else []
        text += f" ({', '.join(columns[:CATALOG_MAX_COLUMNS] + more)})"
    elif variant == "descriptions":
        text += f": {line.description}"
    return text


async def chat_with_retries(llm: LLM, messages: list[ChatMessage], retries: Counter[str]) -> ChatResponse:
    for attempt in range(LLM_ATTEMPTS):
        try:
            return await llm.achat(messages)
        except TRANSIENT_ERRORS as e:
            if attempt == LLM_ATTEMPTS - 1:
                raise
            retries[type(e).__name__] += 1
            await asyncio.sleep(min(60, 2**attempt) + random.random())
    raise AssertionError("unreachable")


async def describe_lines(lines: list[CatalogLine], encoder: tiktoken.Encoding) -> None:
    """Give every catalog line a one-line description: the one in the Spider2 DDL file, else one the small model
    writes.

    Generated descriptions are cached on disk by model name and prompt. A family is described once, from its first
    member.
    """
    model_name = settings.small_model_info.model_name.value
    llm = AICatalog().get_llm(model_info=settings.small_model_info)
    semaphore = asyncio.Semaphore(DESCRIPTION_CONCURRENCY)
    counts: Counter[str] = Counter()

    async def describe(line: CatalogLine) -> str:
        published = next((table.description for table in line.members if table.description), None)
        if published:
            counts["published"] += 1
            return published
        # A family's description is written from its first member, shown under the family's name
        table_info = (line.members[0].table_info or "").replace(line.members[0].full_table_name, line.name)
        tokens = encoder.encode(table_info, disallowed_special=())
        note = FAMILY_NOTE.format(count=len(line.members), name=line.name) if len(line.members) > 1 else ""
        prompt = DESCRIPTION_PROMPT.format(
            family_note=note, table_info=encoder.decode(tokens[:DESCRIPTION_INPUT_TOKENS])
        )
        key = hashlib.sha256(f"{model_name}\n{prompt}".encode()).hexdigest()
        path = DESCRIPTION_DIR / key[:2] / f"{key}.txt"
        if path.exists():
            counts["cached"] += 1
            return path.read_text()
        async with semaphore:
            response = await chat_with_retries(llm, [ChatMessage(role="user", content=prompt)], counts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(response.message.content or "")
        counts["generated"] += 1
        return path.read_text()

    start = time.monotonic()
    texts = await asyncio.gather(*(describe(line) for line in lines))
    seconds = time.monotonic() - start
    retries = sum(counts[error.__name__] for error in TRANSIENT_ERRORS)
    rate = f" in {seconds:.0f}s ({counts['generated'] / seconds:.1f}/sec)" if counts["generated"] else ""
    print(
        f"Descriptions for {len(lines)} catalog lines: {counts['published']} from the DDL files, {counts['cached']} "
        f"from the cache, {counts['generated']} generated with {model_name}{rate}, {retries} retries "
        f"({counts['RateLimitError']} rate limited)"
    )
    # One line each, cut so that a long published description does not dominate the catalog
    for line, text in zip(lines, texts):
        line.description = " ".join(text.split())[:DESCRIPTION_MAX_CHARS]


async def question_catalog(
    lines: list[CatalogLine], max_tokens: int, table_index: BaseIndex, database: Database, question: Question
) -> tuple[list[CatalogLine], bool]:
    """The catalog lines shown for a question, and whether they had to be prefiltered to fit the token budget.

    A catalog over the budget is cut down to the lines of the question's dense top tables, taken in rank order
    until the next line would exceed the budget, and shown in catalog order.
    """
    if sum(line.tokens for line in lines) <= max_tokens:
        return lines, False
    line_of = {table.full_table_name: line for line in lines for table in line.members}
    retriever = table_index.as_retriever(similarity_top_k=PREFILTER_TOP_K, filters=table_filters(database))
    kept: set[str] = set()
    used = 0
    for node in await retriever.aretrieve(question.text):
        line = line_of[node.node.metadata["name"]]
        if line.name in kept:
            continue
        if used + line.tokens > max_tokens:
            break
        kept.add(line.name)
        used += line.tokens
    return [line for line in lines if line.name in kept], True


def parse_picks(content: str) -> Optional[list[str]]:
    """The names in the model's JSON array, ignoring code fences and other text around it; None when there is none"""
    match = re.search(r"\[.*\]", content, re.DOTALL)
    try:
        picks = json.loads(match.group(0)) if match else None
    except json.JSONDecodeError:
        return None
    return [str(pick) for pick in picks] if isinstance(picks, list) else None


async def retrieve_catalog(
    llm: LLM,
    lines: list[CatalogLine],
    database: Database,
    question: Question,
    encoder: tiktoken.Encoding,
    retries: Counter[str],
) -> tuple[list[str], dict[str, Any]]:
    """The tables of the catalog lines the large model picks for a question in one call, and the details of the pick"""
    # The catalog comes before the question so that the prompt prefix is the same for every question of a database
    catalog = "\n".join(line.text for line in lines)
    messages = [
        ChatMessage(role="system", content=PICK_PROMPT),
        ChatMessage(role="user", content=f"Catalog:\n{catalog}\n\nQuestion: {question.text}"),
    ]
    content, error, usage = "", None, None
    try:
        response = await chat_with_retries(llm, messages, retries)
        content = response.message.content or ""
        usage = getattr(response.raw, "usage", None)
    except openai.APIError as e:
        # For example a content filter or context length refusal, which should not end the whole run
        error = f"{type(e).__name__}: {str(e)[:200]}"
    picks = parse_picks(content)

    # A pick may also name a single table of a family, or carry the database name in front
    by_name = {line.name.upper(): line for line in lines}
    for line in lines:
        for table in line.members:
            by_name.setdefault(table.full_table_name.upper(), line)
            by_name.setdefault(database.gold_names[table.full_table_name], line)
    picked: dict[str, CatalogLine] = {}
    unknown = []
    for pick in picks or []:
        line_or_none = by_name.get(pick.strip().strip('"`').split(" (")[0].upper())
        if line_or_none is None:
            unknown.append(pick)
        else:
            picked[line_or_none.name] = line_or_none

    shown = {database.gold_names[table.full_table_name] for line in lines for table in line.members}
    gold = [name for name in question.gold_tables if name in database.gold_names.values()]
    details = {
        "catalog_lines": len(lines),
        "catalog_tokens": sum(line.tokens for line in lines),
        "gold_in_catalog": sum(name in shown for name in gold) / len(gold) if gold else None,
        "picked": picks,
        "lines_picked": len(picked),
        "unknown_names": unknown,
        "unparsable": picks is None and error is None,
        "error": error,
        "prompt_tokens": getattr(usage, "prompt_tokens", None),
        "completion_tokens": getattr(usage, "completion_tokens", None),
    }
    if details["prompt_tokens"] is None:
        # Without usage in the response, the tokens are counted here and exclude the chat format's overhead
        prompt = "".join(message.content or "" for message in messages)
        details["prompt_tokens"] = len(encoder.encode(prompt, disallowed_special=()))
        details["completion_tokens"] = len(encoder.encode(content, disallowed_special=()))
        details["tokens_estimated"] = True
    tables = [database.gold_names[table.full_table_name] for line in picked.values() for table in line.members]
    return tables, details


def score(gold: set[str], retrieved: list[str]) -> dict[str, Any]:
    found = set(retrieved)
    gold_families, found_families = {family(name) for name in gold}, {family(name) for name in found}
    return {
        "recall": len(gold & found) / len(gold),
        "full_coverage": gold <= found,
        "family_recall": len(gold_families & found_families) / len(gold_families),
        "family_full_coverage": gold_families <= found_families,
    }


def dense_metrics(gold: set[str], retrieved: list[tuple[str, Optional[float]]]) -> dict[str, Any]:
    # The relevance threshold production applies to its top tables is kept for every cut-off
    relevant = [
        name for name, table_score in retrieved if table_score is not None and table_score > RELEVANCE_THRESHOLD
    ]
    return {str(k): score(gold, relevant[:k]) for k in K_VALUES}


def build_row(
    question: Question,
    database: Database,
    mode: str,
    retrieved: list[tuple[str, Optional[float]]],
    details: dict[str, Any],
) -> dict[str, Any]:
    known = set(database.gold_names.values())
    gold = {name for name in question.gold_tables if name in known}
    names = [name for name, _ in retrieved]
    return {
        "instance_id": question.instance_id,
        "db_id": question.db_id,
        "n_tables": len(database.tables),
        "mode": mode,
        "gold": sorted(gold),
        "gold_missing": sorted(set(question.gold_tables) - known),
        "retrieved": retrieved,
        **details,
        # Questions with no gold table in the loaded schema cannot be scored
        "metrics": (
            (dense_metrics(gold, retrieved) if mode == "dense" else {"returned": score(gold, names)}) if gold else None
        ),
    }


async def write_rows(answers: Iterable[Awaitable[dict[str, Any]]], run_path: Path) -> list[dict[str, Any]]:
    """Wait for every question's row, writing each to the run file as soon as it is ready"""
    rows = []
    answers = list(answers)
    run_path.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    with open(run_path, "w") as run_file:
        for done, task in enumerate(asyncio.as_completed(answers), start=1):
            rows.append(await task)
            run_file.write(json.dumps(rows[-1]) + "\n")
            run_file.flush()
            if done % 50 == 0 or done == len(answers):
                print(f"Retrieved {done}/{len(answers)} questions in {time.monotonic() - start:.0f}s")
    return rows


async def run_catalog(
    variant: str,
    max_tokens: int,
    questions: list[Question],
    databases: dict[str, Database],
    run_path: Path,
    redis_client_async: RedisAsync,
) -> list[dict[str, Any]]:
    """Catalog mode: the large model picks each question's tables from a catalog of its database, in one call.

    Nothing is written to Redis. The existing index is only read, to prefilter catalogs over the token budget.
    """
    encoder = tiktoken.get_encoding("cl100k_base")
    lines = {db_id: catalog_lines(database) for db_id, database in databases.items()}
    all_lines = [line for db_lines in lines.values() for line in db_lines]
    if variant == "descriptions":
        await describe_lines(all_lines, encoder)
    for line in all_lines:
        line.text = render_line(line, variant)
        line.tokens = len(encoder.encode(line.text, disallowed_special=())) + 1

    embed_model = AICatalog().get_embedding_model(model_info=settings.embedding_model_info)
    table_index = get_redis_index(
        index_name=INDEX_NAME, embed_model=embed_model, redis_client_async=redis_client_async
    )
    llm = AICatalog().get_llm(model_info=settings.large_model_info)
    semaphore = asyncio.Semaphore(CATALOG_CONCURRENCY)
    retries: Counter[str] = Counter()

    async def answer(question: Question) -> dict[str, Any]:
        database = databases[question.db_id]
        async with semaphore:
            shown, prefiltered = await question_catalog(
                lines[question.db_id], max_tokens, table_index, database, question
            )
            tables, details = await retrieve_catalog(llm, shown, database, question, encoder, retries)
        details = {"catalog_variant": variant, "prefiltered": prefiltered, **details}
        return build_row(question, database, "catalog", [(name, None) for name in tables], details)

    rows = await write_rows((answer(question) for question in questions), run_path)
    print(f"Large-model retries: {sum(retries.values())} ({retries['RateLimitError']} rate limited)")
    return rows


async def run_dense(
    questions: list[Question],
    databases: dict[str, Database],
    run_path: Path,
    redis_client_async: RedisAsync,
) -> list[dict[str, Any]]:
    embed_model = AICatalog().get_embedding_model(model_info=settings.embedding_model_info)
    await index_databases(databases, embed_model, redis_client_async)
    table_index = get_redis_index(
        index_name=INDEX_NAME, embed_model=embed_model, redis_client_async=redis_client_async
    )
    tools = {
        db_id: production_tool(table_index, database, redis_client_async) for db_id, database in databases.items()
    }
    info_names = {
        db_id: {table.table_info: database.gold_names[table.full_table_name] for table in database.tables}
        for db_id, database in databases.items()
    }
    semaphore = asyncio.Semaphore(DENSE_CONCURRENCY)

    async def answer(question: Question) -> dict[str, Any]:
        database = databases[question.db_id]
        async with semaphore:
            return build_row(question, database, "dense", await retrieve_dense(table_index, database, question), {})

    rows = await write_rows((answer(question) for question in questions), run_path)

    # Production's result should be the first TABLES_TO_RETRIEVE of the top 50 that are above the relevance threshold
    top_k = TableRetrieverTool.TABLES_TO_RETRIEVE
    by_id = {row["instance_id"]: row for row in rows}
    matches = 0
    for question in questions[:VERIFY_QUESTIONS]:
        table_infos = await production_top_k(tools[question.db_id], question.text)
        direct = [info_names[question.db_id][table_info] for table_info in table_infos]
        top_50 = by_id[question.instance_id]["retrieved"]
        expected = [name for name, table_score in top_50 if table_score > RELEVANCE_THRESHOLD][:top_k]
        matches += direct == expected
        if direct != expected:
            print(f"MISMATCH for {question.instance_id}: production {direct} != first {top_k} of top 50 {expected}")
    checked = min(len(questions), VERIFY_QUESTIONS)
    print(f"Production top-{top_k} retrieval equals the first {top_k} of the top 50 on {matches}/{checked} questions")
    return rows


def print_summary(rows: list[dict[str, Any]]) -> None:
    mode = rows[0]["mode"]
    columns = [
        (f"{name}{label}", key, metric)
        for key, label in ((("8", "@8"), ("12", "@12")) if mode == "dense" else (("returned", ""),))
        for name, metric in (
            ("recall", "recall"),
            ("full", "full_coverage"),
            ("fam_recall", "family_recall"),
            ("fam_full", "family_full_coverage"),
        )
    ]
    if mode == "dense":
        columns += [("recall@20", "20", "recall"), ("recall@50", "50", "recall")]

    missing = sum(len(row["gold_missing"]) for row in rows)
    variant = f" ({rows[0]['catalog_variant']})" if mode == "catalog" else ""
    print(f"\nMode: {mode}{variant}, {len(rows)} questions")
    print(
        f"Gold tables missing from the loaded schemas (left out of the scores): {missing} in "
        f"{sum(bool(row['gold_missing']) for row in rows)} questions; "
        f"{sum(row['metrics'] is None for row in rows)} questions have no gold table left and are not scored"
    )
    if mode == "subq":
        # Only for runs saved before production dropped its sub-question step, which this mode measured
        used = sum(bool(row["used_sub_questions"]) for row in rows)
        tables = sum(len(row["retrieved"]) for row in rows) / len(rows)
        failed = sum(bool(row["sub_question_error"]) for row in rows)
        print(
            f"Sub-questions used for {used}/{len(rows)} questions ({failed} fell back to plain retrieval after an "
            f"error); {tables:.1f} tables returned per question on average"
        )

    groups: dict[str, list[dict[str, Any]]] = {"all": rows, **{name: [] for name, _ in TIERS}}
    for row in rows:
        tier = next(name for name, upper in TIERS if row["n_tables"] <= upper)
        groups[tier].append(row)
    if mode == "catalog":
        prefiltered = [row for row in rows if row["prefiltered"]]
        groups["full catalog"] = [row for row in rows if not row["prefiltered"]]
        groups["prefiltered"] = prefiltered
        mean = {key: sum(row[key] for row in rows) / len(rows) for key in ("lines_picked", "catalog_tokens")}
        print(
            f"Catalog lines picked per question: {mean['lines_picked']:.1f} on average "
            f"({sum(len(row['retrieved']) for row in rows) / len(rows):.1f} tables with families expanded); "
            f"catalog tokens per question: {mean['catalog_tokens']:.0f} on average"
        )
        estimated = " (estimated)" if any(row.get("tokens_estimated") for row in rows) else ""
        print(
            f"Large-model tokens{estimated}: {sum(row['prompt_tokens'] for row in rows)} prompt, "
            f"{sum(row['completion_tokens'] for row in rows)} completion"
        )
        print(
            f"Picked names not in the catalog: {sum(len(row['unknown_names']) for row in rows)}; unparsable "
            f"responses: {sum(row['unparsable'] for row in rows)}; failed calls: "
            f"{sum(bool(row['error']) for row in rows)}"
        )
        if prefiltered:
            in_catalog = [row["gold_in_catalog"] for row in prefiltered if row["gold_in_catalog"] is not None]
            share = f"{sum(in_catalog) / len(in_catalog):.3f}" if in_catalog else "-"
            print(
                f"Prefiltered to the dense top tables: {len(prefiltered)}/{len(rows)} questions; share of their "
                f"gold tables left in the catalog: {share}"
            )
        else:
            print(f"Prefiltered to the dense top tables: 0/{len(rows)} questions")

    header = f"{'db tables':<13}{'questions':>10}{'scored':>8}" + "".join(f"{name:>14}" for name, _, _ in columns)
    print(header + "\n" + "-" * len(header))
    for name, group in groups.items():
        scored = [row["metrics"] for row in group if row["metrics"] is not None]
        cells = "".join(
            f"{sum(metrics[key][metric] for metrics in scored) / len(scored):>14.3f}" if scored else f"{'-':>14}"
            for _, key, metric in columns
        )
        print(f"{name:<13}{len(group):>10}{len(scored):>8}{cells}")


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--dbs", help="Comma-separated database ids to index and evaluate (default: all with questions)"
    )
    parser.add_argument("--mode", choices=("dense", "catalog"), default="dense")
    parser.add_argument("--catalog-variant", choices=CATALOG_VARIANTS, default="names", help="Catalog mode only")
    parser.add_argument(
        "--max-catalog-tokens",
        type=int,
        default=60000,
        help="Catalog mode only: larger catalogs are cut down to the lines of the question's dense top tables",
    )
    parser.add_argument(
        "--min-tables",
        type=int,
        default=CATALOG_MIN_TABLES,
        help="Catalog mode only: skip questions on databases with fewer tables, which would be passed whole",
    )
    parser.add_argument("--limit", type=int, help="Only run the first N questions")
    parser.add_argument("--run-name", help="Name of the run file (default: the mode and a timestamp)")
    parser.add_argument("--score-only", type=Path, metavar="RUN_FILE", help="Print the summary of a saved run")
    args = parser.parse_args()

    if args.score_only:
        with open(args.score_only) as run_file:
            rows = [json.loads(line) for line in run_file]
        for row in rows:
            if row["mode"] == "dense" and row["metrics"] is not None:
                # Recomputed so that runs saved with other cut-offs can be summarised
                row["metrics"] = dense_metrics(set(row["gold"]), row["retrieved"])
        print_summary(rows)
        return

    # Production logs every retrieval and LLM call at debug level
    logging.disable(logging.INFO)
    questions = load_questions()
    if args.dbs:
        db_ids = {db_id.strip().upper() for db_id in args.dbs.split(",")}
        questions = [question for question in questions if question.db_id in db_ids]
    if args.mode == "catalog":
        sized = load_databases({question.db_id for question in questions})
        questions = [question for question in questions if len(sized[question.db_id].tables) >= args.min_tables]
    questions = questions[: args.limit]
    if not questions:
        parser.error("No questions match --dbs/--limit/--min-tables")
    databases = load_databases({question.db_id for question in questions})
    run_name = args.run_name or f"{args.mode}-{datetime.now():%Y%m%d-%H%M%S}"
    run_path = RUN_DIR / f"{run_name}.jsonl"
    redis_client_async = settings.get_redis_client_async_instance()
    try:
        if args.mode == "catalog":
            rows = await run_catalog(
                args.catalog_variant, args.max_catalog_tokens, questions, databases, run_path, redis_client_async
            )
        else:
            rows = await run_dense(questions, databases, run_path, redis_client_async)
    finally:
        await redis_client_async.aclose()
    print_summary(rows)
    print(f"\nWrote {run_path}")


if __name__ == "__main__":
    asyncio.run(main())
