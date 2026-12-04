Basejump indexes a database and connects it with an AI data agent to chat with your data.

## Key Features
* ✅ **Accuracy**: Uses SQLglot to parse and validate queries, preventing hallucinated tables, columns, or filters
* 🔒 **Security**: Role-based access control ensures users and AI agents only access provisioned data
* ⚡ **Fast Indexing**: Redis vector database integration for rapid semantic search
* 🗄️ **Full Tracking**: Pre-configured schema tracks chat history, clients, teams, users, and query results
- 💾 **Smart Caching**: Support semantic caching for retrieval of datasets based on similar questions
- 📦 **Result Storage**: Saves data results for later reference and auditing

## Installation
Create a virtual environment and then install from PYPI:
```bash
pip install basejump-core
```

### Example usage
A complete working example can be found in the [basejump repo](https://github.com/basejump-ai/basejump) under `basejump-demo/main.py`. Here's the core functionality in just 10 lines:

```python
async with service.run_session() as (core_session, db):
    service_context = service.create_service_context(core_session)
    user_info = await service.create_internal_user_info(db, service_context)
    connection = await service.setup_database(db, service_context, user_info, client_conn_params)
    await service.chat(
        db,
        "Provide a report of all clients.",
        service_context,
        user_info,
        connection,
    )
```

## Next steps

### Index your own database
Modify the `client_conn_params` in basejump-demo/settings to your own test database to explore how Basejump AI responds to your data.

### Index a database from dbt artifacts
If a dbt project builds the tables, Basejump can describe them with dbt's metadata instead of only what the warehouse
reports. dbt describes and the warehouse executes: Basejump still connects to the warehouse, which decides which
tables and columns exist and which the connection may read, and runs every query. dbt adds table and column
descriptions, foreign keys (from `relationships` tests and contract constraints), primary keys, notes from
`not_null`, `unique` and similar tests, and the accepted values of columns, which the agent then checks WHERE
clause values against without querying the column. A column's type is the warehouse's; dbt's type is used only when
the warehouse reports none. Only dbt's JSON artifacts are read, so dbt itself isn't needed.

```python
from basejump.core.database.crud import crud_dbt
from basejump.core.database.dbt import read_dbt_project

# target/manifest.json, and optionally target/catalog.json from `dbt docs generate` for column types
project = read_dbt_project("target/manifest.json", catalog="target/catalog.json")
# Makes dbt the metadata source of the database (db_id) and stores what the next index needs
await crud_dbt.save_dbt_project(db=db, client_id=client_id, db_id=db_id, project=project)
```

Indexing the database (`index_db`) then uses the stored dbt metadata, as does a reindex, so the artifacts are only
needed again when the dbt project changes. For a database that is already indexed, `crud_dbt.replace_dbt_project`
stores new artifacts and updates the stored tables without overwriting edits made in Basejump since; reindex
afterwards. To inspect tables without storing anything, pass `dbt_project=project` to `TableManager`.

For a database whose metadata source is dbt, the agent also gets two tools on the stored dbt code. One reads a
table's dbt code (the compiled and the Jinja SQL, file path, materialization and upstream tables). The other searches
the code of every model at once, like grep: it returns the matching lines with line numbers and context, grouped by
model with the table to read it whole, so the agent can find where a column, expression or convention appears across
models without reading each one. It searches the code as written by default and the compiled SQL on request (where
macros and ephemeral models are expanded), takes plain text or a regular expression, and its reply is capped in lines,
models and characters. Macros and ephemeral models are not stored on their own, so the code as written doesn't show
them. Both tools only read the code of tables the connection can query, but the code is shown as dbt has it, so it
can name upstream tables and columns the connection can't query.
Manifests with schema v12 (dbt 1.8 and later) are supported.

### Chat history and the embedding model's input limit
After each answer the chat's messages are indexed into a vector memory in Redis, which later turns search for
earlier messages. Each user message is embedded whole, together with the answers that follow it, without chunking or
truncation, and the embedding model limits its input: 8,192 tokens for OpenAI's text-embedding-3 models. A message
over the limit is therefore not indexed into vector memory until chunking or truncation is added. The error is logged
with the message's uuid, the answer is still returned, and the message stays in the chat history in the database,
from which the next turn still gets the latest prompt and answer.

### How the agent runs SQL
The agent's `run_sql` tool runs a query on the first call once it passes the checks: a single read-only statement,
tables and columns that exist (sql-ground, which also quotes names the database only finds spelled exactly) and
WHERE clause values the column holds. A failed check returns its feedback to the agent instead of running the query.
The chat stops when the agent sends the same query a fifth time in a row, so a query runs at most four times in a row.

`DataChatAgent(sql_checks=...)` selects the accuracy checks (`basejump.core.models.enums.SQLChecks`):
- `FULL` (the default): the sql-ground checks and the other accuracy helpers: with `select_sample_values=True`,
  sample values of the WHERE clause columns when their values can't be checked, and a hint to rewrite the query
  using only the tables in context when the database returns an error.
- `SQL_GROUND`: only sql-ground's table and column check (and its quoting of names) and its filter value check.
- `NONE`: the query runs as the model wrote it. Names the database only finds spelled exactly are not quoted for
  it, so getting them right is up to the model.

The read-only check, the query length limit, timeouts, the repeated-query guard and strict verify mode apply in every
mode. The verified SQL examples below are context, not a check, and have their own switch.

### Verified SQL queries
SQL queries that users marked as correct are stored with their prompts in the semantic cache of the client and
database (`basejump.core.service.agents.context.utils.upload_sql_query_example`). Before each question reaches the LLM, the data agent searches the cache of every database it can query for
up to 3 similar earlier prompts and adds their verified SQL queries after the question, marked as context the user
did not write. Only the LLM gets them: the stored message, chat history and everything else keep the user's own
words. The lookup is given 3 seconds and a failure leaves the examples out, so it never holds up or fails a chat.
`DataChatAgent(use_sql_examples=False)` turns it off. With `use_semantic_cache=True`, a near-identical earlier prompt
returns its stored answer instead of prompting the LLM.

### Try Basejump Cloud
If you want to see the basejump open source project in action, you can check out https://basejump.ai/ to see how we implemented it.
Docs on using the web interface can be found here: https://docs.basejump.ai/

The Basejump API docs can be found here: https://docs.basejump.ai/api/api-reference

## Related Projects
Basejump would not be possible without all of the open source projects it is built on. The following are vital to the success of Basejump :clap:
- [Llama Index](https://github.com/run-llama/llama_index): For AI data agents
- [SQLAlchemy](https://github.com/sqlalchemy/sqlalchemy): For database inspection and connections
- [SQLGlot](https://github.com/tobymao/sqlglot): SQL query parsing
- [sql-ground](https://github.com/basejump-ai/sql-ground): Checks the SQL the AI writes (tables, columns and filter values) before it runs

## Supported Databases
The following databases are currently supported. If you don't see one, submit a PR to get yours added:
- Postgres
- Snowflake
- Athena
- MySQL
- Redshift
- SQL Server

## Supported AI Models
Basejump is built on Llama Index and can theoretically support any AI models Llama Index supports.
Adding support for a new model is relatively straightforward, so please request one if you don't see it.

Most of the LLMS from OpenAI and Anthropic are available via Azure and AWS respectively. Supported Claude models can be found [here](https://github.com/basejump-ai/basejump-llama-index/blob/main/llama-index-integrations/llms/llama-index-llms-bedrock-converse/llama_index/llms/bedrock_converse/utils.py). Supported OpenAI models can be found [here](https://github.com/basejump-ai/basejump-llama-index/blob/main/llama-index-integrations/llms/llama-index-llms-openai/llama_index/llms/openai/utils.py).

To add a new model to Basejump, just update the `AIModelSchema` in `basejump.core.models.schemas` and submit a PR.
