# Spider2-dbt: Basejump agent against the model alone

Asks whether the Basejump agent (`basejump-core`, "the harness") completes [Spider2-dbt](https://github.com/xlang-ai/Spider2)
projects better than the same model called directly without it ("the baseline"). Each of the 68 tasks is an
unfinished dbt project on a DuckDB database plus an instruction. The solver writes the missing models, dbt builds them,
and the official evaluator compares chosen tables of the resulting `.duckdb` with a gold database.

Everything except who writes the SQL is the same for both arms: the preparation, the task brief, the answer format,
the outer loop, the dbt runs, the feedback and the scoring.

## How a task is run

1. **Preparation**, shared and cached in `data/spider2_dbt/prep/<task>/` (see `prepare.py`):
   - `project/`: a copy of `examples/<task>/`, with `dbt deps` run when `packages.yml` declares packages and
     `dbt_packages/` is missing or has an empty package folder (git packages).
   - The missing models: models declared in a models `.yml` with no `.sql`, with their yml entry as the spec (a text
     fallback cuts the entries out of yml files that do not parse). Also the file tree, `dbt_project.yml`, sources,
     macro signatures, and the models and sources the manifest knows (project and packages).
   - The baseline build: in a scratch copy, `dbt seed` when the project has seed files, then `dbt run`, disabling
     every model (of the project or a package) or exposure that refs a node that does not exist until the project
     compiles. The resulting database,
     `built/<file>.duckdb`, is the starting database of both arms, and the per-model outcome (built, failed with its
     error, skipped, left out) is in the brief of both arms.
2. **Harness preparation** (harness arm only): `built/<file>.duckdb` is copied into the Postgres database
   `spider2_<task>` (views become tables, names are lowercased, tables over `--mirror-row-cap` rows are cut to their
   first rows), the manifest's `database` fields are rewritten from the DuckDB catalog to `spider2_<task>` so Basejump's
   dbt overlay matches its relations, and one Basejump connection per task is created with `setup_db`,
   `save_dbt_project` and `index_db`. Both steps are cached on the built file's hash.
3. **Solving**, up to `--max-rounds` rounds (default 3):
   - Round 1 prompt: the task brief (`prompts.task_brief`): the instruction, the missing models' yml specs, the
     file tree, `dbt_project.yml`, sources, the manifest's models and sources, macros, the baseline build state. The
     system prompt holds the rules, taken from the official agent's `DBT_SYSTEM` prompt, and the answer format:
     complete files in fenced blocks whose info string carries the path (```` ```sql path=models/x.sql ````).
   - Baseline: one direct call per round with no tools. Its round 1 prompt also carries a context pack
     (`prompts.context_pack`): the schema of the built database (tables, types, row counts), then the sources yml
     files, the project's model SQL, its macros and its other yml files, in that order, until `--context-budget`
     tokens (default 60,000). The run line records whether it was cut and what was left out.
   - Harness: `DataChatAgent` restricted to the task's connection, with a system prompt that tells it to explore the
     Postgres mirror with its tools (table search and schemas, `get_dbt_code`, `run_sql`) in Postgres SQL, and to
     answer with DuckDB SQL. `--max-tool-calls` (default 30, the official agent's step limit) per round.
   - The runner writes the file blocks into the work folder (`data/spider2_dbt/work/<run>/<arm>/<task>/`; paths
     outside the project, `profiles.yml`, `.duckdb`, `target/` and `logs/` are refused), runs `dbt run` on the whole
     project on DuckDB (`--dbt-timeout`), and stops when dbt reports no error and every missing model was built.
     Otherwise it sends the failing models' errors and the missing models not built (`prompts.feedback`, capped at
     `--feedback-chars`) as the next user turn, in the same conversation (harness: chat history; baseline: the
     previous messages plus the feedback).
4. **Submission and scoring**: the work folder's `.duckdb`, whatever its state, is copied to
   `data/spider2_dbt/submissions/<run>/<arm>/<task>/`. `score_tasks.py` scores it with the evaluator's own
   `duckdb_match` (in the data venv), and `--official` also runs `evaluate.py` on the submission folder.

Each arm reports three numbers: passes out of 68 (the official denominator), passes out of the scorable tasks (the
tasks whose gold scores 1 against itself, with the three gold file-name aliases), and passes among the tasks that do
not already pass with the untouched starting database. Both sets are computed once by `scoring.reference()` and
cached in `data/spider2_dbt/reference/reference.json`.

Every model call of both arms goes to the same model (`--model`): GPT-6 Astra by default, on its own Azure resource
(`BASEJUMP_AZURE_ASTRA_MODEL_ENDPOINT`, `_KEY`, `_DEPLOY_NAME` in `.env`). The harness's large model is an
`AzureModelInfo` with `model_name=GPT6_ASTRA` on that resource, so `AICatalog.get_azure_llm` builds
`ReasoningOpenAIResponses` (the Responses API on the resource's `/openai/v1/` endpoint); the small and embedding models
stay as in `.env`. The baseline sends the same request with the `openai` SDK (`models.py`): the deployment name as the
model, the system prompt as a `developer` message, `max_output_tokens`, `store=False`, `truncation="disabled"`,
`tools=[]` and null `include`, `instructions`, `metadata`, `previous_response_id` and `user`; no temperature, top_p or
reasoning setting (`ReasoningOpenAIResponses` removes the first two and llama-index sends no reasoning effort for this
model, so both arms use the model's default effort). `--max-output-tokens` (default 32,000), `--llm-timeout` (default
600 s) and 3 retries apply to both. `--model gpt-4.1` (chat completions, temperature 0, on the `.env` large model
resource) is only accepted with `--plumbing`, which labels the run as a plumbing run.

## Data

The task data, the evaluation suite and the data venv are set up in `data/spider2_dbt/` (gitignored):

- `Spider2/spider2-dbt/examples/` (68 task projects with their starting `.duckdb`) and
  `Spider2/spider2-dbt/evaluation_suite/` (`evaluate.py`, `gold/`), from the Spider2 repository and its gold download.
- `venv/`: Python 3.11 with dbt-core 1.9.11, dbt-duckdb 1.9.6 and duckdb 1.1.3 (plus pandas, psycopg2 and the
  evaluator's imports). Every dbt command and every DuckDB file access uses this venv: newer dbt or duckdb versions
  break several tasks.

## Prerequisites

- The `postgres` container on localhost:5432 with the `BASEJUMP_LOCAL_DB_*` credentials of the repo's `.env`, and the
  metadata database `spider2_dbt_meta`. The benchmark only creates, drops and reads Postgres databases named
  `spider2_<task>` and writes Basejump metadata into `spider2_dbt_meta`.
- Redis Stack on the `BASEJUMP_LOCAL_REDIS_*` host and port. The benchmark only writes indexes named with the prefix
  `spider2_dbt_pclient`.
- The Azure OpenAI large, small and embedding model settings in `.env` (`basejump.demo.settings`). For GPT-6 Astra
  the large model resource needs the `gpt-6-astra` deployment.
- Until the sql-ground ORDER BY fix is released, install it into the venv (temporary):
  `uv pip install --python .venv/bin/python -e <path to the sql-ground checkout with the fix>`. Each run's
  `<run>.meta.json` records the sql-ground build. Without the fix, pass `--order-by-hint` so the harness agent is told
  not to use ORDER BY in `run_sql`.
- Network access the first time a task needs `dbt deps`.

## Running

From the repo root:

```bash
# Optional: build every task's preparation, Postgres mirror and Basejump index first (no model calls; resumable),
# logged to data/spider2_dbt/runs/prepare_only.jsonl
.venv/bin/python -m benchmarks.spider2_dbt.run_benchmark --prepare-only --arm both --concurrency 4

# Full run, one arm at a time (or --arm both)
.venv/bin/python -m benchmarks.spider2_dbt.run_benchmark --arm harness --run-name astra-full
.venv/bin/python -m benchmarks.spider2_dbt.run_benchmark --arm baseline --run-name astra-full

# Score a run (both arms in it), adding the official evaluate.py
.venv/bin/python -m benchmarks.spider2_dbt.run_benchmark --score-only data/spider2_dbt/runs/astra-full.jsonl --official

# A subset with another model, labeled as a plumbing run
.venv/bin/python -m benchmarks.spider2_dbt.run_benchmark --arm both --tasks playbook002,asana001 --model gpt-4.1 \
    --plumbing --run-name plumbing

# Check that a known-correct answer scores as a pass through the same path (answers in sanity/)
.venv/bin/python -m benchmarks.spider2_dbt.run_benchmark --arm replay --replay benchmarks/spider2_dbt/sanity \
    --tasks playbook002 --run-name sanity-replay
```

Each run appends one JSON line per task and arm to `data/spider2_dbt/runs/<run-name>.jsonl` as it completes, and a
rerun with the same name skips the pairs already there (delete a line to redo it). A line holds the task, arm, model,
rounds used and per round the files written and the dbt outcome (models ok, errors trimmed, skipped), whether every
missing model was produced, the LLM calls and tokens (input, output, cached and reasoning, for the large and small
model, and embedding tokens for the harness), the harness's tool-call summary, the context pack's size (baseline),
preparation and solving time, any exception, and after scoring the evaluator's verdict. Prompts, answers, dbt logs and
the harness's tool trace of every round are in `data/spider2_dbt/work/<run>/<arm>/<task>.rounds/`. Scores are in
`<run-name>.scores.json`, run settings in `<run-name>.meta.json`, and the model API requests of each invocation by
endpoint and HTTP status (429: rate limited; retries included) in `<run-name>.http.jsonl`.

Other flags: `--limit N`, `--concurrency N` (task/arm pairs in parallel, default 6, which ran without a single 429 in
the Astra plumbing run; each pair has its own work folder and DuckDB file, the harness its own Postgres database;
lower it if `<run-name>.http.jsonl` shows 429s), `--max-rounds`, `--max-tool-calls`, `--context-budget`, `--mirror-row-cap`,
`--no-score`. Delete `data/spider2_dbt/prep/<task>/` to rebuild a task's preparation.

## Patches to basejump-core

The runner changes no library code; `harness.py` patches it from outside, the same way for every run:

- `vector_utils.REDIS_PARTITION_PREFIX = "spider2_dbt_pclient"`, so the benchmark never touches other indexes.
- `SemanticMemory.get_cached_prompts` returns no cached prompts: the semantic cache fails on the Intel Mac's torch
  2.2.2 build, so it is off for every run.
- `tools.utils.update_llm_tokens` never sets the LLM's max output tokens below `--max-output-tokens` (`run_sql` resets
  it to 2,000, too few for long SQL files and for a reasoning model's reasoning tokens).
- `AICatalog.get_azure_llm` sets the LLM's API timeout and retry count to the run's (llama-index defaults to 60 s).
- `crud_chat.save_token_counts` is wrapped to read the embedding token counts before basejump resets them, and
  `DBTableIndexer._embed_with_retry` to count indexing's embedding calls.
- The agent's final text is taken from the agent engine's response before `_chat_base` post-processes it (it drops
  sentences containing "Option 1:" and removes "Answer:" and "Thought:").

## Known limitations

How the two arms differ, on purpose:

- Tools: the harness explores the data with Basejump's tools; the baseline has none and gets a static context pack
  instead (schema and project files, no data values). The harness gets no context pack.
- The harness explores a Postgres mirror, not the DuckDB database dbt runs on. Its exploration queries are Postgres
  SQL and its answers DuckDB SQL; names are lowercased in the mirror, views of the DuckDB file are tables there, column
  types can differ (STRUCT, MAP and UNION columns are JSON text, HUGEINT is DECIMAL), and tables over the row cap are
  cut, so counts there can be lower than in DuckDB (the run line lists capped tables).
- The harness's system prompt adds the tool instructions; its token counts include the small model and embeddings.
- The tool-call limit (30) applies per round; a round that reaches it ends without an answer (llama-index replaces the
  answer with "Reached max iterations."), and the next round's feedback says so.
- The harness's `run_sql` answers the first call for a new query with a planning prompt that repeats the whole
  original prompt (the task brief), which costs input tokens on every new query.

Where the setup departs from the official Spider2-dbt agent setting:

- No bash and no file editing actions: the solver answers with complete files and the runner writes them and runs
  `dbt run`. It cannot delete files, run `dbt deps`, load CSV files or inspect dbt's compiled SQL itself.
- A fixed number of rounds (`--max-rounds`), each one model answer (baseline) or one agent conversation (harness),
  instead of 30 single actions.
- The solver gets a prepared brief (missing models, baseline build state, file tree, manifest nodes) that the
  official agent would have to gather itself.
- Seeds are loaded and packages installed during preparation, not by the solver.
- dbt runs with dbt-core 1.9 and duckdb 1.1.3 (newer versions break several tasks); the official agent's
  environment may pin other versions.

Scoring and data:

- Four tasks have no gold (airbnb002, biketheft001, gitcoin001, google_ads001) and chinook001's gold lacks the
  evaluated tables. f1001's gold scored 0, 1 and 1 against itself in three runs of the evaluator, so even a perfect
  answer passes only sometimes; it is left out of the scorable set (`scoring.UNSTABLE_GOLD`). That leaves 62 scorable
  tasks (see `reference.json`). Three tasks name a
  gold file that does not exist; the scorer and the aliased gold folder use the one file in their gold folder.
- Nine tasks already pass with the untouched starting database.
- playbook002's gold sums the linear attribution columns although its yml describes forty-twenty-forty attribution.
- About ten projects are broken as shipped (missing data or macros, DuckDB version issues); five never parse (yml
  syntax errors) until the solver fixes the yml; gitcoin001 has no database at all, so Basejump refuses to register it
  (no schema) and its harness line records an exception (it has no gold either); tpch002's database lacks most of
  its source tables.
- `run_sql` in the harness checks queries with sql-ground; until the ORDER BY fix is released, it rejects some ORDER BY
  clauses on joined columns.
