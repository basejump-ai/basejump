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

For a database whose metadata source is dbt, the agent also gets a tool that reads a table's dbt code (the compiled
and the Jinja SQL, file path, materialization and upstream tables). It only answers for tables the connection can
query, but the code is shown as dbt has it, so it can name upstream tables and columns the connection can't query.
Manifests with schema v12 (dbt 1.8 and later) are supported.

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

The read-only check (unless turned off, below), the query length limit, timeouts, the repeated-query guard and strict
verify mode apply in every mode. The verified SQL examples below are context, not a check, and have their own switch.

The query length limit rejects a longer query whole, before it is parsed, and tells the agent the limit. It is
1,000,000 characters unless the code that builds the agent passes its own, `DataChatAgent(max_sql_query_chars=...)`: a
positive integer, or `None` for the default. Any other value (0, a negative number, a bool, a float, a string) raises
`ValueError` when the agent is built. There is no way to turn the limit off; pass a larger number for longer queries,
keeping in mind that parsing time and memory grow with the length. It applies whether or not the read-only protection
is on, in the SQL tool and again in `ClientQueryRunner`, which also takes `max_sql_query_chars`, as do
`refresh_result` and `refresh_results` (the semantic cache's refresh passes the agent's limit).

#### Turning the read-only protection off
By default the agent can only read: every statement must be a single read-only query, checked by the SQL tool and
again by `ClientQueryRunner` just before it runs, and nothing is committed. The code that builds the agent can turn
this off with `DataChatAgent(sql_access=enums.SQLAccess.UNRESTRICTED)` (the default is `SQLAccess.READ_ONLY`).

**Risk:** with `UNRESTRICTED` the agent can change or delete data, and change the schema or grants, with whatever
rights the database user of each connection has, and each statement that succeeds is committed. The model decides
what to run from the chat, so anyone who can chat with the agent can ask it to. The real control is then that
database user's privileges: give it only the rights the agent should use. A warning is logged each time an agent is
built this way. Only Python code can set it: the tool takes nothing but the SQL, so the model, a prompt or anything a
user types cannot change it, and there is no environment variable or API field for it. Whether to offer it to end
users is a decision for the API that builds the agent.

With `UNRESTRICTED`:
- One statement per call still: more than one, SQL that doesn't parse, and transaction control (`BEGIN`, `COMMIT`,
  `ROLLBACK`, best effort) are rejected. A single statement can still run others itself (a procedure call, a
  Postgres `DO` block). The MySQL comment checks still apply, so the statement that was counted is the one MySQL runs.
- A statement that succeeds is committed on its connection; one that fails, times out or is cancelled before the
  commit is rolled back. Postgres, Redshift, SQL Server, Snowflake and MySQL (InnoDB) roll back an uncommitted
  write, which is why read-only mode never commits. DDL is committed by MySQL and Snowflake as it runs, writes to
  non-transactional MySQL tables (MyISAM) persist at once, and Athena has no transactions, so there a statement's
  effects persist even if it later fails or times out. Statements that can't run in a transaction (Postgres `VACUUM`,
  `CREATE INDEX CONCURRENTLY`, `CREATE DATABASE`) fail.
- The sql-ground checks and the filter value check (`sql_checks`) only analyse queries. They still run on a
  read-only query; a statement that isn't one (INSERT, UPDATE, DELETE, DDL, or a SELECT that calls a function with
  side effects) runs without them, and the database's own error comes back if it is wrong.
- A statement that returns no rows stores nothing: the agent is told it ran and how many rows it affected, and there
  is no result to show, chart or refresh. Rows it returns (`RETURNING`) are stored like a query's.
- Refreshing a stored result (`refresh_result`, and the semantic cache's refresh of an answer older than a day)
  always runs read-only, so a stored statement that changes data is never repeated; a cached answer whose SQL isn't
  read-only is answered again instead. The SQL tool's own sampling and filter value queries are read-only too.
- Strict verify mode, timeouts, the length limit and the repeated-query guard still apply. MySQL's server-side time
  limit (`max_execution_time`) only covers SELECT statements; writes are still cancelled from the client.
- The tool's description tells the model that it can change data and that a statement is committed.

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
