"""The sqlground arm's check: dbt's compiled SQL of the models, checked with sql-ground against the task's DuckDB file.

The runner (run_benchmark.py) calls check() after each round's `dbt run`. It reads the compiled SQL of the models from
the work folder's target/manifest.json and runs this module as a subprocess of the repo venv (sql-ground and sqlglot
are there, sqlglot analysis is CPU-bound and a pathological query can take long, so the subprocess keeps it off the
runner's event loop and under a timeout). The subprocess:

1. reads the schema of the work folder's .duckdb (every schema, table and view with its columns and types: the source
   tables and every model built so far) with duck.py in the data venv, and builds a sql-ground Schema with the file's
   catalog as the database, so the three-part names dbt-duckdb compiles (`"catalog"."main"."table"`) resolve;
2. validates each model's compiled SQL with `validate_sql(sql, "duckdb", schema, value_search=..., auto_quote=False)`.
   Filter values are looked up the way Basejump's guardrails do it (two passes): the first validation records which
   (column, predicate) pairs need values, duck.py fetches them in one call (the column's distinct values whose
   lower-cased text matches the fuzzy pattern of a literal, or a sample when none does), and a second validation reads
   them from that cache;
3. prints one JSON object: per model its findings (type, message, identifier, location, suggestions) and seconds.

Which findings are fed back is decided in the runner (feedback_findings), from the types below.
"""

import json
import re
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional

from benchmarks.spider2_dbt.common import DATA, DATA_PYTHON, PKG_DIR

DIALECT = "duckdb"

# Finding types (sql-ground's issue code, with unknown_value split by where the literal is) that block a round, that is
# are fed back and make the round not finished, like a dbt error:
#   unknown_value         a string literal compared in WHERE, JOIN, HAVING or QUALIFY with a column that holds no
#                         such value: the model runs and silently drops the rows, which dbt cannot see.
#   unknown_column, ambiguous_column, unknown_table, ambiguous_table
#                         blocking only in a model dbt did not build (it failed): on a model DuckDB built they are
#                         false by construction (DuckDB resolved every name), and in a failing model they list every
#                         wrong name at once, with suggestions, where DuckDB stops at the first.
BLOCKING = ("unknown_value", "unknown_column", "ambiguous_column", "unknown_table", "ambiguous_table")
EXISTENCE = ("unknown_column", "ambiguous_column", "unknown_table", "ambiguous_table")
# Recorded, never fed back:
#   unknown_value_negated  `!=` / NOT IN with a value that does not occur: excludes nothing, harmless, and defensive
#                          filters like `status != 'deleted'` are common in correct dbt code.
#   unknown_value_case     a literal in a CASE WHEN of the select list (or another clause): a branch that never fires
#                          on this data, common in correct mapping CASEs written for values the sample lacks.
#   unknown_value_in_partial  absent literals of an IN list some other literal of which occurs: the filter still
#                          returns rows, and a defensive superset (`kind in ('sale', 'capture', 'refund')`) is
#                          common in correct code.
#   unanalysable           sqlglot cannot parse or analyse the DuckDB SQL (macros expand to syntax it does not
#                          handle); dbt's own error is the better feedback.
#   unresolved_column, value_lookup_failed  warnings (UNNEST, VALUES, table functions; a value query that failed).
#   identifier_case        never raised for DuckDB (case-insensitive names); listed for completeness.
NOT_BLOCKING = (
    "unknown_value_negated",
    "unknown_value_case",
    "unknown_value_in_partial",
    "unanalysable",
    "unresolved_column",
    "value_lookup_failed",
    "identifier_case",
)
PER_MODEL_TIMEOUT = 60
# The functions sql-ground applies to a column's values before matching literals (LOWER(col) = 'x', ...)
STRING_FUNCTIONS = {
    "LOWER": str.lower,
    "UPPER": str.upper,
    "TRIM": str.strip,
    "LTRIM": str.lstrip,
    "RTRIM": str.rstrip,
}


def finding_type(issue: Any) -> str:
    code = issue.code.value
    if code == "unknown_value":
        if "excludes nothing" in issue.message:
            return "unknown_value_negated"
        if issue.location not in ("WHERE", "JOIN", "HAVING", "QUALIFY"):
            return "unknown_value_case"
    return code


def duck(args: list[str], timeout: float) -> Any:
    proc = subprocess.run(
        [str(DATA_PYTHON), "-I", str(PKG_DIR / "duck.py"), *args],
        cwd=DATA,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"duck.py {args[0]} failed: {(proc.stdout + proc.stderr)[-1500:]}")
    return json.loads(proc.stdout.strip().splitlines()[-1])


def build_schema(db_schema: dict) -> Any:
    from sql_ground import Column, Schema, Table

    catalog = db_schema["catalog"]
    tables = tuple(
        Table(
            name=t["name"],
            schema=t["schema"],
            database=catalog,
            columns=tuple(Column(name=c, type=ty) for c, ty in t["columns"]),
        )
        for t in db_schema["tables"]
    )
    return Schema(tables=tables)


class _Timeout(Exception):
    pass


def _alarm(signum, frame):
    raise _Timeout()


def run_check(db_path: str, models: list[dict], timeout: float) -> dict:
    """models: [{"name", "sql"}]. Returns {"models": {name: {"findings", "seconds"}}, "schema_seconds",
    "value_seconds", "value_requests"}."""
    from sql_ground import fuzzy_pattern, validate_sql

    t0 = time.monotonic()
    schema = build_schema(duck(["schema", db_path], timeout))
    out: dict = {"schema_seconds": round(time.monotonic() - t0, 2), "models": {}}
    requests: dict[tuple, int] = {}

    def record(column, predicate):
        if predicate.string_values:
            requests.setdefault((column, predicate), len(requests))
        return None

    signal.signal(signal.SIGALRM, _alarm)

    def validate(sql: str, search) -> tuple[Optional[list], float, Optional[str]]:
        start = time.monotonic()
        signal.alarm(PER_MODEL_TIMEOUT)
        try:
            result = validate_sql(sql, DIALECT, schema, value_search=search, auto_quote=False)
            return result.issues, time.monotonic() - start, None
        except _Timeout:
            return None, time.monotonic() - start, f"timed out after {PER_MODEL_TIMEOUT}s"
        except Exception as e:  # sql-ground raising is a gap to report, not a finding
            return None, time.monotonic() - start, f"{type(e).__name__}: {str(e)[:300]}"
        finally:
            signal.alarm(0)

    first: dict[str, tuple] = {}
    for model in models:
        before = len(requests)
        issues, seconds, error = validate(model["sql"], record)
        first[model["name"]] = (issues, seconds, error, len(requests) > before)
    values: dict = {}
    t1 = time.monotonic()
    if requests:
        payload = [
            {
                "key": str(key),
                "schema": column.schema,
                "table": column.table,
                "column": column.column,
                "patterns": [fuzzy_pattern(v) for v in dict.fromkeys(predicate.string_values)],
            }
            for (column, predicate), key in requests.items()
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(payload, f)
        try:
            values = duck(["values", db_path, f.name], timeout)
        finally:
            Path(f.name).unlink(missing_ok=True)
    out["value_requests"] = len(requests)
    out["value_seconds"] = round(time.monotonic() - t1, 2)

    # IN lists of which some literal does occur (a defensive superset such as `kind in ('sale', 'capture', 'refund')`
    # still returns rows): (column, the absent literals). An unknown_value on that column naming exactly those
    # literals is unknown_value_in_partial.
    partial_in: list[tuple[str, tuple[str, ...]]] = []
    for (column, predicate), key in requests.items():
        found = values.get(str(key))
        if not isinstance(found, list) or predicate.negated or predicate.operator != "IN":
            continue
        texts = [v for v in found if isinstance(v, str)]
        for function in predicate.functions:
            texts = [STRING_FUNCTIONS[function](v) for v in texts] if function in STRING_FUNCTIONS else []
        literals = tuple(dict.fromkeys(predicate.string_values))
        misses = tuple(v for v in literals if v not in texts)
        if misses and len(misses) < len(literals):
            partial_in.append((column.qualified_name, misses))

    def quoted_literals(message: str) -> set[str]:
        # The literals sql-ground names, between "compared with" and "which"
        head = message.split(" compared with ", 1)[-1].split(", which", 1)[0]
        return set(re.findall(r"'((?:[^']|'')*)'", head))

    def kind(issue) -> str:
        found = finding_type(issue)
        if found == "unknown_value":
            named = quoted_literals(issue.message)
            if any(name == issue.identifier and set(misses) == named for name, misses in partial_in):
                return "unknown_value_in_partial"
        return found

    def lookup(column, predicate):
        key = requests.get((column, predicate))
        found = values.get(str(key)) if key is not None else None
        if isinstance(found, dict):
            raise RuntimeError(found.get("error"))
        return found

    for model in models:
        issues, seconds, error, needs_values = first[model["name"]]
        if needs_values and issues is not None:
            issues, more, error = validate(model["sql"], lookup)
            seconds += more
        out["models"][model["name"]] = {
            "seconds": round(seconds, 2),
            "error": error,
            "findings": [
                {
                    "type": kind(i),
                    "message": i.message,
                    "identifier": i.identifier,
                    "location": i.location,
                    "suggestions": list(i.suggestions),
                }
                for i in issues or []
            ],
        }
    out["seconds"] = round(time.monotonic() - t0, 2)
    return out


def compiled_models(work: Path) -> dict[str, dict]:
    """Every model in the work folder's target/manifest.json that has compiled SQL (dbt compiles the models it runs,
    not the ones it skips): {name: {"name", "package", "path", "sql"}}."""
    manifest_file = work / "target" / "manifest.json"
    if not manifest_file.exists():
        return {}
    manifest = json.loads(manifest_file.read_text())
    project = (manifest.get("metadata") or {}).get("project_name")
    out = {}
    for node in (manifest.get("nodes") or {}).values():
        if node.get("resource_type") != "model" or not node.get("compiled_code"):
            continue
        if node.get("language", "sql") != "sql":
            continue
        out[node["name"]] = {
            "name": node["name"],
            "package": node.get("package_name"),
            "own": node.get("package_name") == project,
            "path": node.get("original_file_path"),
            "sql": node["compiled_code"],
        }
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Runner side (the main process)


async def run_subprocess(db_path: Path, models: list[dict], timeout: float) -> dict:
    """run_check in a subprocess of this venv. Raises on failure or timeout."""
    from benchmarks.spider2_dbt.common import REPO_ROOT, run_proc

    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"db": str(db_path), "models": models, "timeout": timeout}, f)
    try:
        proc = await run_proc(
            [sys.executable, "-m", "benchmarks.spider2_dbt.sqlground_check", f.name], cwd=REPO_ROOT, timeout=timeout
        )
    finally:
        Path(f.name).unlink(missing_ok=True)
    if proc.timed_out:
        raise RuntimeError(f"the sql-ground check timed out after {timeout}s")
    if proc.returncode != 0:
        raise RuntimeError(f"the sql-ground check failed: {proc.output[-1500:]}")
    return json.loads(proc.output.strip().splitlines()[-1])


def _key(model: str, finding: dict) -> str:
    return f"{model}|{finding['type']}|{finding.get('identifier')}|{finding.get('location')}"


def _count(findings: list[dict]) -> dict[str, int]:
    out: dict[str, int] = {}
    for f in findings:
        out[f["type"]] = out.get(f["type"], 0) + 1
    return dict(sorted(out.items()))


class SqlGroundStep:
    """The sqlground arm's check of one task, round by round (state: the calibration and the last feedback)."""

    def __init__(self, record: dict, timeout: float):
        self.record = record
        self.timeout = timeout
        self.calibration: Optional[dict] = None
        self.last_fed: list[dict] = []

    async def calibrate(self, work: Path, compiled: dict, solver: set[str], ok: set[str]) -> dict:
        """Check the models the solver did not write and that dbt builds, both in the baseline build (so they do not
        depend on the solver's models) and in this round: a blocking finding type that fires on one of them is
        suppressed for the task (sql-ground is wrong there, or the data lacks a value correct code filters on)."""
        run = self.record["build"]["run"] or {}
        built_before = {m.lower() for m in run.get("ok") or []}
        models = [
            {"name": m["name"], "sql": m["sql"]}
            for name, m in compiled.items()
            if name not in solver and name.lower() in built_before and name in ok
        ]
        cal: dict = {"models": len(models), "suppressed_types": [], "findings_by_type": {}, "examples": {}}
        if models:
            start = time.monotonic()
            try:
                result = await run_subprocess(work / self.record["duckdb_file"], models, self.timeout)
            except Exception as e:
                cal["error"] = str(e)[:500]
                result = {"models": {}}
            cal["seconds"] = round(time.monotonic() - start, 1)
            findings = [dict(f, model=n) for n, r in result["models"].items() for f in r["findings"]]
            cal["findings_by_type"] = _count(findings)
            cal["check_errors"] = sum(1 for r in result["models"].values() if r.get("error"))
            cal["suppressed_types"] = sorted({f["type"] for f in findings if f["type"] in BLOCKING})
            for f in findings:
                if f["type"] in BLOCKING:
                    cal["examples"].setdefault(f["type"], f"{f['model']}: {f['message'][:300]}")
        return cal

    async def after_round(self, work: Path, written_files: list[str], summary: dict) -> tuple[dict, list[dict]]:
        """Check the solver's models after a round's dbt run. Returns the round's record and the findings to feed
        back (each {"model", "file", "type", "identifier", "location", "message", "suggestions"})."""
        start = time.monotonic()
        compiled = compiled_models(work)
        written = set(written_files)
        solver = {n for n, m in compiled.items() if m["own"] and m["path"] in written}
        ok = set(summary.get("ok") or [])
        rec: dict = {"solver_models_checked": sorted(solver)}
        if self.calibration is None and compiled:
            self.calibration = await self.calibrate(work, compiled, solver, ok)
        suppressed = set((self.calibration or {}).get("suppressed_types") or [])
        rec["suppressed_types"] = sorted(suppressed)
        written_models = {Path(p).stem for p in written if p.endswith(".sql")}
        rec["solver_models_not_compiled"] = sorted(written_models - set(compiled))
        result: dict = {"models": {}}
        if solver:
            try:
                result = await run_subprocess(
                    work / self.record["duckdb_file"],
                    [{"name": n, "sql": compiled[n]["sql"]} for n in sorted(solver)],
                    self.timeout,
                )
            except Exception as e:
                rec["error"] = str(e)[:500]
        fed, held = [], []
        for name, r in result["models"].items():
            for f in r["findings"]:
                entry = {"model": name, "file": compiled[name]["path"], **f}
                if f["type"] not in BLOCKING:
                    held.append({**entry, "reason": "not a blocking type"})
                elif f["type"] in suppressed:
                    held.append({**entry, "reason": "suppressed: fires on project models dbt builds"})
                elif f["type"] in EXISTENCE and name in ok:
                    held.append({**entry, "reason": "dbt built the model"})
                else:
                    fed.append(entry)
        # Did the previous round's fed-back findings go away?
        if self.last_fed:
            now = {_key(n, f) for n, r in result["models"].items() for f in r["findings"]}
            checked = {n for n, r in result["models"].items() if not r.get("error")}
            rec["previous_fed_back"] = {
                "fixed": sum(1 for f in self.last_fed if f["model"] in checked and _key(f["model"], f) not in now),
                "persisting": sum(1 for f in self.last_fed if _key(f["model"], f) in now),
                "not_checked": sum(1 for f in self.last_fed if f["model"] not in checked),
            }
        self.last_fed = fed
        all_findings = [f for r in result["models"].values() for f in r["findings"]]
        rec.update(
            findings_by_type=_count(all_findings),
            fed_back_by_type=_count(fed),
            fed_back=[
                {k: f[k] for k in ("model", "type", "identifier", "location", "message", "suggestions")} for f in fed
            ],
            held_back=[
                {k: f[k] for k in ("model", "type", "identifier", "reason")} | {"message": f["message"][:300]}
                for f in held
                if f["type"] != "unresolved_column"
            ],
            check_errors={n: r["error"] for n, r in result["models"].items() if r.get("error")},
            value_requests=result.get("value_requests"),
            check_seconds=result.get("seconds"),
            seconds=round(time.monotonic() - start, 1),
        )
        return rec, fed


def feedback_text(fed: list[dict], limit: int) -> str:
    """The sql-ground section of the feedback message: one item per finding, with its file and suggestion."""
    lines = [
        "sql-ground findings (a static check of the compiled SQL of your models against the DuckDB database: its "
        "tables, its columns and the values stored in them). A filter on a value the column does not hold runs "
        "without error in dbt but drops those rows:"
    ]
    for f in fed:
        item = f"- {f['file']} (model {f['model']}), {f['type']}: {f['message']}"
        if f.get("suggestions"):
            item += " sql-ground suggests: " + ", ".join(str(s) for s in f["suggestions"][:5]) + "."
        lines.append(item)
    text = "\n".join(lines)
    return text if len(text) <= limit else text[: limit - 40] + "\n...[sql-ground findings truncated]"


if __name__ == "__main__":
    request = json.loads(Path(sys.argv[1]).read_text())
    print(json.dumps(run_check(request["db"], request["models"], request.get("timeout", 300))))
