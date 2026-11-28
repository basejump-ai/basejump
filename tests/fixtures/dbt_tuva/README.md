# Tuva Project dbt manifest fixture

`manifest.json` is a small excerpt of a dbt manifest of [The Tuva Project](https://github.com/tuva-health/tuva)
(version 0.16.0, commit 4f8a8aad), used by `tests/test_dbt.py`.

The Tuva Project is licensed under the Apache License, Version 2.0; a copy is in `LICENSE-2.0.txt`. This file is a
modified derivative of the manifest that dbt generates for that project, not a file of the project itself.

How it was made, and what was changed:

- The manifest was generated with `dbt compile` (dbt-core 1.11.2, dbt-duckdb 1.11.1) in the project's
  `integration_tests` directory, with the vars `use_synthetic_data: false`, `snapshots_enabled: true` and
  `hedis_enabled: true`, selecting the models and snapshots.
- It keeps 13 relations (6 models, 5 seeds, a snapshot and a source), an ephemeral model, a disabled model, the generic tests
  attached to them (only two of the test types Basejump does not map), and the parent and child maps between them.
  All other nodes, macros and docs were removed.
- Absolute paths of the machine it was generated on were replaced with `the_tuva_project` and `target`, and the
  anonymous `user_id` and the `env` metadata were removed. The JSON was written without indentation.
