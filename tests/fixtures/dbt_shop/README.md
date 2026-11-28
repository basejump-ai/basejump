# Small dbt project fixture

`project/` is a tiny dbt project written for these tests. It uses the dbt features that the Tuva fixture doesn't:
model contracts with primary and foreign key constraints, a quoted mixed case column, accepted values tests with
`quote: false` and with a `where` config, dbt-expectations tests, a source and an ephemeral model.

`manifest.json` and `catalog.json` were generated from it with dbt-core 1.11.2 and dbt-duckdb 1.11.1
(`dbt deps`, `dbt build`, `dbt docs generate`). Absolute paths were replaced with `dbt_shop`, the anonymous
`user_id` and the `env` metadata were removed, and the manifest's macros (and dbt's own docs) were dropped.
