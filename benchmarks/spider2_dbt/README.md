# Spider2-dbt: Basejump agent against the model alone

Asks whether the Basejump agent (`basejump-core`, "the harness") completes [Spider2-dbt](https://github.com/xlang-ai/Spider2)
projects better than the same model called directly without it ("the baseline"). Each of the 68 tasks is an
unfinished dbt project on a DuckDB database plus an instruction. The solver writes the missing models, dbt builds them,
and the official evaluator compares chosen tables of the resulting `.duckdb` with a gold database.

Everything except who writes the SQL is the same for both arms: the preparation, the task brief, the answer format,
the outer loop, the dbt runs, the feedback and the scoring.

A third arm, `sqlground`, asks what the [sql-ground](https://github.com/basejump-ai/sql-ground) package alone adds to
the bare model: it is the baseline plus a sql-ground check of the solver's compiled SQL after each round, with no
basejump-core (see [The sqlground arm](#the-sqlground-arm)).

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
     Postgres mirror with its tools (table search and schemas, `get_dbt_code`, `search_dbt_code` to find a column,
     expression or convention across sibling models before writing one, `run_sql`) in Postgres SQL, and to answer
     with DuckDB SQL. `--max-tool-calls` (default 30, the official agent's step limit) per round.
     `--harness-checks none|sql_ground|full` (default `full`) is the agent's `sql_checks`: the accuracy checks
     `run_sql` applies before it runs a query (see basejump-core's README, "How the agent runs SQL").
     `--harness-pack system|user|off` (default `system`) gives the harness the baseline's context pack (same builder,
     same `--context-budget`): after the tool instructions in its system prompt, after the brief in its round 1
     message like the baseline, or not at all. The system prompt says whether the pack is whole or, when the budget
     cut it, which parts were left out and that the tools reach them. The run line's `context_pack` records the mode,
     whether it was included whole, truncated or off, and its tokens.
   - The runner writes the file blocks into the work folder (`data/spider2_dbt/work/<run>/<arm>/<task>/`; paths
     outside the project, `profiles.yml`, `.duckdb`, `target/` and `logs/` are refused), runs `dbt run` on the whole
     project on DuckDB (`--dbt-timeout`), and stops when dbt reports no error and every missing model was built.
     Otherwise it sends the failing models' errors and the missing models not built (`prompts.feedback`, capped at
     `--feedback-chars`) as the next user turn, in the same conversation (harness: chat history; baseline: the
     previous messages plus the feedback).
   - sqlground: the baseline's round exactly (same call, prompt, context pack and rounds), then the sql-ground
     check below; its findings are added to the round's feedback and a round with findings is not finished.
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

# Full run, one arm at a time (or --arm both for harness and baseline, --arm all for the three arms)
.venv/bin/python -m benchmarks.spider2_dbt.run_benchmark --arm harness --run-name astra-full
.venv/bin/python -m benchmarks.spider2_dbt.run_benchmark --arm baseline --run-name astra-full
.venv/bin/python -m benchmarks.spider2_dbt.run_benchmark --arm sqlground --run-name astra-full-sqlground

# Score a run (every arm in it), adding the official evaluate.py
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
model, and embedding tokens for the harness), the harness's tool-call summary (calls by tool; `run_sql` outcomes:
ran, stopped by the table and column check or the value check, database error, and how many distinct queries ran on
their first call; the dbt tools' outcomes), the context pack's size, preparation and solving time, any exception, and
after scoring the evaluator's verdict. Prompts, answers, dbt logs and the harness's tool trace of every round are in
`data/spider2_dbt/work/<run>/<arm>/<task>.rounds/`. Scores are in `<run-name>.scores.json`, run settings in
`<run-name>.meta.json` (with the basejump-core commit and the harness's checks and pack mode), and the model API
requests of each invocation by
endpoint and HTTP status (429: rate limited; retries included) in `<run-name>.http.jsonl`.

Other flags: `--limit N`, `--concurrency N` (task/arm pairs in parallel, default 6, which ran without a single 429 in
the Astra plumbing run; each pair has its own work folder and DuckDB file, the harness its own Postgres database;
lower it if `<run-name>.http.jsonl` shows 429s), `--max-rounds`, `--max-tool-calls`, `--context-budget`, `--mirror-row-cap`,
`--no-score`. Delete `data/spider2_dbt/prep/<task>/` to rebuild a task's preparation.

## The sqlground arm

`--arm sqlground` is the baseline arm with one step added; `--arm all` runs the three arms (`--arm both` stays the
harness and the baseline). It imports sql-ground (`sql_ground`) and never basejump-core (`sqlground_check.py`).

- **Identical to the baseline:** model, request settings, system prompt, brief, context pack, answer format, rounds
  (`--max-rounds`), the dbt run and the dbt part of the feedback. No model call is added: the arm gets the same
  rounds, with more informed feedback.
- **What is checked:** after each round's `dbt run`, the compiled SQL (`compiled_code` in the work folder's
  `target/manifest.json`) of every project model whose file the solver has written so far. Models dbt skipped are
  not compiled by `dbt run`, so they are not checked.
- **How:** `validate_sql(sql, "duckdb", schema, value_search=..., auto_quote=False)` (DuckDB is one of
  sql-ground's tested dialects) in a subprocess of the repo venv (timeout `--sqlground-timeout`, 60 s per model).
  The schema is that of the work folder's `.duckdb` after the round (every schema, table and view with column
  types: the sources and every model built so far), with the file's catalog as database, so dbt-duckdb's
  three-part names resolve. Filter values are grounded against the data, the way Basejump's guardrails do it: a
  first validation records the (column, predicate) pairs, `duck.py values` fetches in one call the column's
  distinct values whose lower-cased text matches `fuzzy_pattern` of a literal (or a sample of 50 when none does;
  nothing when more than 10,000 match, or when the column has no non-null value), and a second validation reads
  them.
- **Which findings block** (`BLOCKING` in `sqlground_check.py`): `unknown_value` (a string literal in WHERE, JOIN,
  HAVING or QUALIFY that the column does not hold: the model runs and silently loses rows, which dbt cannot see),
  and `unknown_column`, `ambiguous_column`, `unknown_table`, `ambiguous_table` only in a model dbt did not build
  (on a built model DuckDB resolved every name, so they are false by construction; in a failing or ephemeral model
  they list every wrong name at once, with suggestions, where DuckDB stops at the first). Recorded and never fed
  back (`NOT_BLOCKING`): `unknown_value_negated` (`!=` / NOT IN on an absent value excludes nothing; defensive
  filters are common in correct code), `unknown_value_case` (a literal in a CASE WHEN of the select list: mapping
  CASEs list every documented status, and the task databases are small samples that lack most of them; on the
  correct models of ten passing tasks this fired 59 times and `unknown_value` in a filter 9 times),
  `unknown_value_in_partial` (the absent literals of an IN list another literal of which occurs: the filter still
  returns rows, and defensive supersets such as `kind in ('sale', 'capture', 'refund')` are common), `unanalysable`
  (sqlglot cannot read the SQL; dbt's error is better), the warnings `unresolved_column` and
  `value_lookup_failed`, and `identifier_case` (never raised for DuckDB).
- **Guard against false findings (calibration):** once per task, the check runs on the models the solver did not
  write that dbt builds in the baseline build and in the round (so they do not depend on the solver's models). A
  blocking type that fires there is suppressed for the task: sql-ground is wrong on this project's SQL, or the data
  lacks values that correct code filters on. The run line records the calibration (models, findings, suppressed
  types).
- **Feedback:** the findings are appended to the round's dbt feedback, after the dbt result, under a
  `sql-ground findings` heading, one line per finding with the model file, the type, sql-ground's message and its
  suggestions; capped at `--feedback-chars`. A round with a fed-back finding is not finished, like a round with
  dbt errors. Findings of the last round are recorded (`sent: false`) and reach no model.
- **Recorded per round** (run line `rounds[].sqlground`, and `<task>.rounds/round<N>_sqlground.json`): findings
  by type, the findings fed back and those held back with the reason, check errors, value queries and seconds, and
  for the previous round's fed-back findings how many were fixed, persist or were not checked. The line's
  `sqlground` sums it up. The meta file records the sql-ground build (version, checkout path and commit, sqlglot).

Known limitations: skipped models are not checked; a solver model that compiles but refs a model that failed is
checked against the table that failed to build (absent, or an older build); suppression is per task and type, so
one false `unknown_value` in the project silences value checks of the solver's models in that task; a correct filter
on a value the sample data lacks is fed back (the solver is told only that the value is absent) and can lead the
model to change a correct filter. sql-ground gaps that show here: a DuckDB file path read as a table
(`from 'data/nba/nba_elo.csv'`) is an `unknown_table` (nba001's calibration suppresses that type); `LATERAL` subquery
columns are untraceable (`unresolved_column`); and an `unknown_table`'s suggestions do not offer the table of the
same name in another schema (apple_store001: `main.apple_store_country_codes` for
`main_apple_store_source.apple_store_country_codes`), which DuckDB's own error does.

## Patches to basejump-core

The runner changes no library code; `harness.py` patches it from outside, the same way for every run:

- `vector_utils.REDIS_PARTITION_PREFIX = "spider2_dbt_pclient"`, so the benchmark never touches other indexes.
- Not a patch but a setting: `DataChatAgent(use_sql_examples=False)`. These connections have no verified SQL
  queries, and the lookup goes through the semantic cache, whose vectorizer fails to load on the Intel Mac's torch
  2.2.2 build. The semantic answer cache (`use_semantic_cache`) is off by default.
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
  instead (schema and project files, no data values). The harness gets the same pack with `--harness-pack system` or
  `user`, none with `off` (the `astra-full-v2` harness had none).
- The harness explores a Postgres mirror, not the DuckDB database dbt runs on. Its exploration queries are Postgres
  SQL and its answers DuckDB SQL; names are lowercased in the mirror, views of the DuckDB file are tables there, column
  types can differ (STRUCT, MAP and UNION columns are JSON text, HUGEINT is DECIMAL), and tables over the row cap are
  cut, so counts there can be lower than in DuckDB (the run line lists capped tables).
- The harness's system prompt adds the tool instructions; its token counts include the small model and embeddings.
- The tool-call limit (30) applies per round; a round that reaches it ends without an answer (llama-index replaces the
  answer with "Reached max iterations."), and the next round's feedback says so.
- Runs before the planning step was removed from `run_sql` (`astra-full-v2` and earlier) answered the first call for
  each new query with a planning prompt that repeated the task brief; the harness of those runs also lost round 1 on
  briefs over the embedding model's 8,192-token limit, which basejump-core now logs and skips.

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
- `run_sql` in the harness checks queries with sql-ground (`--harness-checks sql_ground` or `full`); until the ORDER BY
  fix is released, it rejects some ORDER BY clauses on joined columns.

## Lenient pass, partial credit and verification checks

The official score stays the headline. `lenient.py` adds two scores computed from a finished run's submissions, and
`dbt_checks.py` measures what a verification step could have caught. Both run in the data venv (they re-execute
themselves there), read the run's submissions and work folders read-only and do every rebuild in a scratch copy under
`data/spider2_dbt/lenient/scratch/`.

```bash
# Lenient pass and partial credit for every arm of a run: <run>.lenient.json beside the run file,
# data/spider2_dbt/lenient/<run>.report.txt; --no-clock, --no-null-zero, --no-surrogate-keys switch a relaxation off
.venv/bin/python -m benchmarks.spider2_dbt.lenient data/spider2_dbt/runs/astra-full-v2.jsonl

# dbt tests on the solver's models and two query self-checks: data/spider2_dbt/lenient/<run>.dbt_checks.json
.venv/bin/python -m benchmarks.spider2_dbt.dbt_checks data/spider2_dbt/runs/astra-full-v2.jsonl
```

- **Official matching, per column.** `lenient.py` re-implements the evaluator's `duckdb_match` column by column (same
  `SELECT *`, same transposition, sort key and 0.01 tolerance) and reports any task where it disagrees with the run's
  verdict.
- **Lenient pass**: the official matching with three relaxations, each switchable, and per extra pass the minimal
  set of relaxations it needed:
  - `clock`: the solver's final work folder is rebuilt (`dbt run`) with DuckDB's clock frozen at the gold's build date
    by `frozen_dbt.py` (temporary macros that shadow `current_date`, `now()`, `current_timestamp`, `today()` and the
    rest on every cursor dbt-duckdb opens, `run_query` included), and the rebuilt database is scored instead of the
    submission. The as-of dates and how each was derived are in `lenient_clock.tsv`; `clock_calibrate.py` derives
    them by rebuilding the shipped project (no solver code) at every date of a window and keeping the dates on which
    every clock-dependent table matches the gold, which on the start-pass tasks is also the check that the frozen
    clock reproduces the gold's tables. A `clip` method (cut the produced rows at the gold's last date) exists for a
    task whose rebuild is not reliable.
  - `null_zero`: NULL and 0 are the same value when both columns are numeric.
  - `surrogate_keys`: the gold columns with decision `skip` in `lenient_keys.tsv` (written by `surrogate_keys.py`:
    hash or UUID ids that occur nowhere in the starting database's source tables and whose yml description gives no
    recipe) are not compared.
- **Partial credit**: per task the share of evaluated gold columns some produced column matches (official matching on
  the submission); a missing table, or a table whose row count differs, counts all its columns unmatched. Row-count
  mismatches are listed apart, with the share over the equal-row-count tables only. Means over the 68 tasks, the
  scorable tasks and the tasks outside the start-pass set, and the distribution (0%, 1-49%, 50-89%, 90-99%, 100%).
- **dbt_checks.py**: `dbt test --select <the models the solver wrote>` on a scratch copy of the final state, and two
  self-checks an agent with query access could run: a model's row count against the table its yml description gives
  as its grain ("one row per X"), and columns that are NULL on every row. Each is set against the official verdict:
  hits on failed tasks, false alarms on passed ones, and which test types fire.
