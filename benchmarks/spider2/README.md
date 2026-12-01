# Spider 2.0-Snow table retrieval benchmark

Measures how often Basejump's table retrieval returns the tables a question needs. Each of the 547
[Spider 2.0-Snow](https://github.com/xlang-ai/Spider2) questions comes with a list of gold tables. The benchmark
reports recall (share of gold tables retrieved) and full coverage (all gold tables retrieved), overall and by the
number of tables in the question's database.

Two modes:

- `dense`: the vector search behind `TableRetrieverTool`. Every database's tables are indexed with the production
  indexer and the top 50 are retrieved per question. Production returns the first `TABLES_TO_RETRIEVE` with
  score > 0.1; the summary reports cut-offs 8, 12, 20 and 50.
- `catalog`: instead of searching, the large model is shown a catalog of the database's tables and picks the ones the
  question needs, in one call. This asks whether an agent that saw a catalog would choose the right tables, and how
  rich the catalog has to be (`--catalog-variant`):
  - `names`: `SCHEMA.TABLE`
  - `columns`: the name and up to 60 column names, `SCHEMA.TABLE (col_a, col_b, +12 more)`
  - `descriptions`: the name and a one-line description, taken from the Spider2 DDL file when it has one and
    otherwise written by the small model from the table's schema (cached in `data/spider2_bench/descriptions/`)

Metrics are also given with date- or number-sharded tables (`EVENTS_20210107`, `EVENTS_20210108`, ...) collapsed into
one family.

## How catalog mode works

- Tables of one schema that differ only by a trailing date or number become one catalog line, such as
  `SCHEMA.EVENTS_* (366 tables, EVENTS_20201101 ... EVENTS_20210131)`, with the columns or description of the first
  member. Picking the line (or any single member of it) counts every member as retrieved. The summary also gives the
  number of catalog lines picked, which is how many schemas an agent would actually be sent.
- A catalog over `--max-catalog-tokens` (default 60,000) is cut down, per question, to the lines of the question's
  dense top tables (at most 300, taken in rank order until the budget is full). Those questions are marked
  `prefiltered` and scored separately as well as together. A gold table that the prefilter drops cannot be picked.
- Questions on databases with fewer than `--min-tables` tables (default 9) are skipped, since such a database would
  simply be passed whole.
- Names the model returns that are not in the catalog are counted (`unknown_names`), as are responses without a JSON
  array and failed calls.
- The pick is single-shot, so the result is a lower bound on an agent that can look at the catalog, inspect tables and
  ask again.

Catalog mode only reads the Redis index (for prefiltering); it needs the index that `dense` mode builds.

## Data

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/xlang-ai/Spider2 data/Spider2
cd data/Spider2
git sparse-checkout set --no-cone '/spider2-snow/*.jsonl' '/methods/gold-tables/' '/spider2-snow/resource/databases/**/DDL.csv'
```

## Prerequisites

- Redis Stack on the host and port in `.env` (default `localhost:6379`). The benchmark only writes the
  `basejump_bench_spider2` index (documents under `basejump_bench_spider2/vector:*`) and `bench:spider2:*` keys.
- The Azure OpenAI embedding, small and large model settings in the `.env` at the repo root, as used by
  `basejump.demo.settings`. `dense` only needs the embedding model.

## Running

From the repo root:

```bash
# Index all databases (skipped when already indexed) and run dense retrieval on all questions
.venv/bin/python -m benchmarks.spider2.run_retrieval --mode dense --run-name dense-full

# Catalog mode, one run per variant
.venv/bin/python -m benchmarks.spider2.run_retrieval --mode catalog --catalog-variant names --run-name catalog-names
.venv/bin/python -m benchmarks.spider2.run_retrieval --mode catalog --catalog-variant columns --run-name catalog-columns
.venv/bin/python -m benchmarks.spider2.run_retrieval --mode catalog --catalog-variant descriptions \
    --run-name catalog-descriptions

# A subset: only some databases, only the first N questions, a smaller catalog budget
.venv/bin/python -m benchmarks.spider2.run_retrieval --mode catalog --dbs FEC,GA360 --limit 5 --max-catalog-tokens 3000

# Reprint the summary of a saved run
.venv/bin/python -m benchmarks.spider2.run_retrieval --score-only data/spider2_bench/runs/dense-full.jsonl
```

Each run writes one JSON line per question to `data/spider2_bench/runs/<run-name>.jsonl` as the questions complete, and
prints a summary. Embeddings are cached in `data/spider2_bench/embeddings/`, so only the first indexing run pays for
them.

`--score-only` also prints runs saved by the removed `subq` mode (`subq-full.jsonl`), which measured the sub-question
step production had until it was deleted. That run is the baseline for the old behavior.

## Known limitations

- Schemas come from the published DDL files, not a live Snowflake connection, so the index lacks the distinct column
  values Basejump samples from a live database.
- 526 tables in five marketplace databases have an empty DDL in the published files, so they are indexed with a name
  and no columns. None of them is a gold table.
- Table descriptions are not part of the indexed text, because `TableManager.format_table_info` drops them (issue #39).
- The per-connection `name IN <permitted tables>` filter is omitted: every table of the database is permitted.
- Table texts over 8,000 tokens are truncated before embedding (the count is printed). Production does not truncate
  and would fail to embed them.
- Gold tables that are not in the DDL files are counted separately and left out of the scores.
- Tables removed from a database after it was indexed stay in the index. Delete the `basejump_bench_spider2/vector:*`
  and `bench:spider2:indexed:*` keys to rebuild from scratch.
- Families are detected by name only (a trailing run of four or more digits), so versioned tables such as
  `ACTIVITIES_29` stay separate lines and a family's members are assumed to share the first member's columns.
