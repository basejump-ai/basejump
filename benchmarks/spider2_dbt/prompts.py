"""The prompts of both arms: the shared system rules and task brief, each arm's addition, the baseline's context pack,
the feedback after a dbt run, and parsing of the file blocks in an answer.

The rules follow the official Spider2-dbt agent prompt (DBT_SYSTEM in
Spider2/methods/spider-agent-dbt/spider_agent/agent/prompts.py), with the action space replaced by "answer with
complete files": the runner writes them and runs `dbt run` for the solver.
"""

import re
from pathlib import Path
from typing import Optional

import tiktoken

ENCODING = tiktoken.get_encoding("o200k_base")


def count_tokens(text: str) -> int:
    return len(ENCODING.encode(text, disallowed_special=()))


SYSTEM_COMMON = """You are a data scientist proficient in databases, SQL and dbt projects.
You are given an unfinished dbt project whose data is stored in a DuckDB database. dbt runs on DuckDB, so every model \
you write must be DuckDB SQL.

# dbt project rules #
1. The project is unfinished. Understand the task and use the YAML files to identify which defined models have no \
SQL yet, and write those models. You must complete all of them according to the YAML files.
2. Solve the task by reviewing the YAML files, understanding the task requirements, understanding the database and \
identifying the SQL transformations needed to complete the project.
3. In models, refer to other models with {{ ref('model_name') }} and to source tables with \
{{ source('source_name', 'table_name') }}, never with hard-coded database or schema names.
4. When you meet errors, do not modify the YAML files; write correct SQL that matches the existing YAML instead. \
Only edit a YAML file when that file itself is what is broken (for example it does not parse).
5. In most cases you do not need to modify existing SQL files; you only need to create new SQL files according to \
the YAML files. Modify an existing file only when it is clearly unfinished or broken (for example it fails in the \
baseline build).
6. Columns, their names and their order should follow the YAML definition of the model. Do not end a model with \
ORDER BY or LIMIT.
7. You may need several models to reach the answer; do not assume the task is complete too early.

# Answer format #
After your reasoning, give every file you create or change as a COMPLETE file (never a diff or an excerpt), each in \
its own fenced code block whose info string is the language followed by path= and the file's path relative to the \
project root, for example:
```sql path=models/marts/customer_orders.sql
select ...
```
Use ```yaml path=...``` for YAML files. A file you give replaces the file at that path; files you do not give stay \
as they are. The runner writes your files and runs `dbt run` on the whole project (DuckDB), and tells you the \
result."""

SYSTEM_BASELINE = """
# How you work #
You have no tools and cannot query the database. Everything you know about the project and the database is in the \
task brief and the project context below it (the database schema and the project's files). Answer with the files \
in one reply."""

SYSTEM_HARNESS = """
# How you work #
You have tools to explore a read-only Postgres MIRROR of the task's DuckDB database. The mirror holds the source \
tables and the models that the baseline build produced, under the same schema names, with table and column names in \
lower case. Large tables may be cut to their first rows in the mirror, so counts and totals there can be lower than \
in DuckDB.
1. Find the relevant tables with the table tools (get_sql_tables, list_tables, search_tables, get_table_schemas) to \
see their exact columns.
2. Read the dbt code of an existing model you build on with get_dbt_code, to learn its dbt name, how its columns \
are derived and what it selects from.
3. Before you write a model, search the code of all models at once with search_dbt_code to find where a column, \
expression, filter value, macro call or convention appears across sibling models (for example how other models \
derive the same column, or which macro they call for it), and follow what they do. It is plain text and \
case-insensitive by default; compiled=true searches the compiled SQL. The two dbt tools are only offered when the \
project has dbt code stored for the tables you can query.
4. Look at the data and check your logic with run_sql. run_sql runs ONE plain read-only SELECT on the Postgres \
mirror, so it must be Postgres SQL with schema.table names: never ref(), source() or other Jinja there. A query \
that passes its checks runs on the first call; otherwise it tells you what to fix.
5. The dbt models you answer with run on DuckDB, not Postgres: write them in DuckDB SQL with ref() and source().
Do not answer before you have looked at the tables and columns your models use."""

ORDER_BY_HINT = """
Queries you run with run_sql must not use ORDER BY (the SQL checker wrongly rejects ORDER BY on joined columns)."""

# How the harness's static context pack is introduced (--harness-pack system or user)
PACK_WHOLE = """
# Project context #
The project context (the DuckDB schema and the project's files, as they were before you wrote anything) is given \
{where} complete: read it first and use the tools for what it does not show (the data, and the code of package \
models)."""
PACK_TRUNCATED = """
# Project context #
The project context (the DuckDB schema and the project's files, as they were before you wrote anything) is given \
{where}, but it did not fit whole: these parts were left out and are reachable with the tools (get_dbt_code and \
search_dbt_code for model code, the table tools for schemas): {left_out}."""


def system_prompt(arm: str, order_by_hint: bool = False) -> str:
    if arm in ("baseline", "sqlground"):  # the sqlground arm is the baseline plus a check: same prompt
        return SYSTEM_COMMON + "\n" + SYSTEM_BASELINE
    return SYSTEM_COMMON + "\n" + SYSTEM_HARNESS + (ORDER_BY_HINT if order_by_hint else "")


def harness_pack_note(pack_info: dict, where: str, max_listed: int = 40) -> str:
    """The text that introduces the harness's context pack (`where`: "below" or "in the task message"): whole, or
    truncated with what was left out."""
    if not pack_info["truncated"]:
        return PACK_WHOLE.format(where=where)
    left = pack_info["left_out"]
    listed = ", ".join(left[:max_listed]) + (f", and {len(left) - max_listed} more" if len(left) > max_listed else "")
    return PACK_TRUNCATED.format(where=where, left_out=listed)


def trim(text: str, limit: int) -> str:
    text = " ".join(text.split()) if "\n" not in text else text
    return text if len(text) <= limit else text[: limit - 15] + " ...[truncated]"


def build_state_text(record: dict, per_error: int = 500) -> str:
    """The baseline build state: what the project as shipped builds on DuckDB, before the solver writes anything."""
    build = record["build"]
    run = build["run"] or {}
    lines = []
    if record.get("deps") and record["deps"]["rc"]:
        lines.append("`dbt deps` failed: " + trim(record["deps"]["output"], per_error))
    if build.get("seed") and build["seed"]["rc"]:
        lines.append(f"`dbt seed` failed: {trim(str(build['seed']['errors']), per_error)}")
    if run.get("fatal"):
        lines.append("`dbt run` failed before running any model:\n" + trim(run["fatal"], 2000))
    if run.get("ok"):
        lines.append(f"Built successfully ({len(run['ok'])}): {', '.join(sorted(run['ok']))}")
    for name, message in sorted((run.get("error") or {}).items()):
        lines.append(f"FAILED {name}: {trim(message, per_error)}")
    if run.get("skipped"):
        lines.append(f"Skipped because an upstream model failed: {', '.join(sorted(run['skipped']))}")
    if build.get("disabled"):
        lines.append(
            "Not built because they ref a model that does not exist yet: "
            + ", ".join(f"{d['file']} (needs {d['needs']})" for d in build["disabled"])
        )
    return "\n".join(lines) or "`dbt run` succeeded with nothing to build: the project has no model SQL yet."


def task_brief(task: dict, record: dict) -> str:
    """Round 1 prompt shared by both arms."""
    missing = record["missing_models"]
    parts = [f"# Task #\n{task['instruction']}"]
    if missing:
        specs = "\n\n".join(
            f"## {m['name']} (declared in {m['yml']}"
            f"{', from text: the file does not parse' if m['from_text'] else ''})"
            f"\n```yaml\n{m['spec'].rstrip()}\n```"
            for m in missing
        )
        parts.append(
            f"# Models declared in YAML that have no SQL file ({len(missing)}) #\n"
            f"These are the models you most likely need to write.\n\n{specs}"
        )
    else:
        parts.append("# Models declared in YAML that have no SQL file #\nNone: every declared model has a SQL file.")
    if record["unparsable_yml"]:
        parts.append(
            "# YAML files that do not parse #\n"
            + "\n".join(f"{u['file']}: {u['error']}" for u in record["unparsable_yml"])
        )
    parts.append(f"# Project files #\n```\n{record['file_tree']}\n```")
    parts.append(f"# dbt_project.yml #\n```yaml\n{record['dbt_project_yml'].rstrip()}\n```")
    if record["sources"]:
        parts.append(
            "# Sources #\n"
            + "\n".join(
                f"source('{s['name']}', ...) schema {s['schema'] or 'main'} ({s['file']}): "
                + ", ".join(str(t) for t in s["tables"])
                for s in record["sources"]
            )
        )
    nodes = record.get("dbt_nodes")
    if nodes:
        run = record["build"]["run"] or {}
        status = {name: "built" for name in run.get("ok") or []}
        status.update({name: "FAILED" for name in run.get("error") or {}})
        status.update({name: "skipped" for name in run.get("skipped") or []})
        by_package: dict[str, list[str]] = {}
        for m in nodes["models"]:
            if not m["enabled"]:
                continue
            note = m["type"] if m["type"] != "model" else status.get(m["name"], "not run")
            by_package.setdefault(m["package"] or "?", []).append(f"{m['name']} ({note})")
        lines = [f"{package}: {', '.join(names)}" for package, names in by_package.items()]
        sources: dict[str, list[str]] = {}
        for s in nodes["sources"]:
            sources.setdefault(f"source('{s['source']}', ...) [{s['package']}]", []).append(s["table"])
        lines += [f"{key}: {', '.join(tables)}" for key, tables in sources.items()]
        parts.append(
            "# dbt nodes of the project and its packages (from the manifest of the baseline build) #\n"
            "Models and seeds by package, for ref('name') (status in the baseline build), then sources by package, "
            "for source('source', 'table'):\n" + "\n".join(lines)
        )
    if record["macros"]:
        parts.append("# Macros of the project #\n" + "\n".join(record["macros"]))
    parts.append(
        f"# Baseline build state (`dbt run` of the project as shipped, on DuckDB) #\n{build_state_text(record)}"
    )
    return "\n\n".join(parts)


def schema_lines(record: dict) -> list[tuple[str, str]]:
    """One (key, line) per table of the built DuckDB database: schema.table (type, rows): column type, ..."""
    out = []
    for table in record["schema"]["tables"]:
        cols = ", ".join(f"{c} {t}" for c, t in table["columns"])
        rows = "?" if table["rows"] is None else table["rows"]
        out.append(
            (
                f"{table['schema']}.{table['name']}",
                f"{table['schema']}.{table['name']} ({table['type'].lower()}, {rows} rows): {cols}",
            )
        )
    return out


def context_pack(record: dict, project: Path, budget: int) -> tuple[str, dict]:
    """The baseline's static context: the DuckDB schema and the project's files, in a fixed priority order, until the
    token budget is used.

    Order: the database schema (all tables, as one block); sources YAML files; existing model SQL of the project;
    macros of the project; the other YAML files of the project. dbt_packages/ is left out (the brief lists the
    packages). A part that does not fit is left out whole, and later smaller parts may still fit. Returns the text and
    {"tokens", "truncated", "left_out"}.
    """
    model_paths = record["model_paths"]
    config_dirs = list(dict.fromkeys(model_paths + ["macros"]))
    yml_files, sql_files, macro_files = [], [], []
    source_files = {s["file"] for s in record["sources"]}
    for base in config_dirs:
        root = project / base
        if not root.is_dir():
            continue
        for path in sorted(root.rglob("*")):
            rel = path.relative_to(project)
            if not path.is_file() or set(rel.parts) & {"dbt_packages", "target", "logs"}:
                continue
            if base not in model_paths and path.suffix == ".sql":
                macro_files.append(rel)
            elif path.suffix in (".sql", ".py"):
                sql_files.append(rel)
            elif path.suffix in (".yml", ".yaml"):
                yml_files.append(rel)
    parts: list[tuple[str, str]] = []
    schema_text = "\n".join(line for _, line in schema_lines(record))
    parts.append(("database schema", f"# Database schema (DuckDB, after the baseline build) #\n{schema_text}"))
    ordered = (
        [f for f in yml_files if str(f) in source_files]
        + sql_files
        + macro_files
        + [f for f in yml_files if str(f) not in source_files]
    )
    for rel in ordered:
        lang = "sql" if rel.suffix in (".sql",) else ("python" if rel.suffix == ".py" else "yaml")
        text = (project / rel).read_text(errors="replace").rstrip()
        parts.append((str(rel), f"```{lang} path={rel}\n{text}\n```"))
    used, kept, left_out = 0, [], []
    for key, text in parts:
        tokens = count_tokens(text) + 2
        if used + tokens > budget:
            left_out.append(key)
            continue
        used += tokens
        kept.append(text)
    header = "# Project context (read-only reference; files are shown as they are now) #"
    return header + "\n\n" + "\n\n".join(kept), {"tokens": used, "truncated": bool(left_out), "left_out": left_out}


def feedback(
    round_summary: dict, missing: list[str], written: list[str], rejected: list[str], limit: int, extra: str = ""
) -> str:
    """What the solver is told after a round: the failing models' errors (trimmed) and the missing models not built.

    The same text, built the same way, for every arm. `extra` (the sqlground arm's sql-ground findings, capped
    separately) is added after the dbt result.
    """
    lines = []
    if not written:
        lines.append("Your previous answer contained no file blocks in the required format, so nothing was written.")
    else:
        lines.append(f"Files written: {', '.join(written)}.")
    if rejected:
        lines.append(
            f"Files refused (paths must stay inside the project and not be profiles.yml): {', '.join(rejected)}."
        )
    run = round_summary
    if run.get("timed_out"):
        lines.append("`dbt run` timed out.")
    if run.get("fatal"):
        lines.append("`dbt run` failed before running any model:\n" + run["fatal"])
    per_error = max(300, limit // max(1, len(run.get("error") or {}) + 1))
    for name, message in sorted((run.get("error") or {}).items()):
        lines.append(f"ERROR in model {name}: {trim(message, per_error)}")
    if run.get("skipped"):
        lines.append(f"Skipped because an upstream model failed: {', '.join(sorted(run['skipped']))}.")
    ok = {m.lower() for m in run.get("ok") or []}
    not_built = [m for m in missing if m.lower() not in ok]
    if not_built:
        lines.append(f"Declared models that were not built: {', '.join(not_built)}.")
    text = "\n".join(lines)
    if len(text) > limit:
        text = text[: limit - 40] + "\n...[dbt output truncated]"
    return (
        "The runner wrote your files and ran `dbt run` on DuckDB. Result:\n"
        + text
        + (f"\n\n{extra}" if extra else "")
        + "\n\nFix the problems and answer again with the complete files to create or change, in the same format."
    )


NO_ANSWER = "(no answer: the attempt ended with an error)"

BLOCK = re.compile(r"^```[ \t]*([\w+-]*)[ \t]+path=[\"']?([^\s\"'`]+)[\"']?[^\n]*\n(.*?)^```[ \t]*$", re.M | re.S)


def parse_files(answer: str) -> list[tuple[str, str]]:
    """The (path, content) of every file block in an answer, the last one winning for a repeated path."""
    files: dict[str, str] = {}
    for m in BLOCK.finditer(answer or ""):
        files[m.group(2).strip()] = m.group(3)
    return list(files.items())


def write_files(work: Path, files: list[tuple[str, str]]) -> tuple[list[str], list[str]]:
    """Write file blocks into the work folder. Returns (written, refused) paths."""
    written, refused = [], []
    root = work.resolve()
    for rel, content in files:
        rel = rel[2:] if rel.startswith("./") else rel
        target = (root / rel).resolve()
        if (
            Path(rel).is_absolute()
            or root not in target.parents
            or target.name == "profiles.yml"
            or target.suffix in (".duckdb", ".wal")
            or (target.relative_to(root).parts[0] in ("target", "logs"))
        ):
            refused.append(rel)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content if content.endswith("\n") else content + "\n")
        written.append(str(target.relative_to(root)))
    return written, refused


def missing_produced(missing: list[str], run: dict) -> Optional[bool]:
    ok = {m.lower() for m in run.get("ok") or []}
    return all(m.lower() in ok for m in missing) if missing else None
