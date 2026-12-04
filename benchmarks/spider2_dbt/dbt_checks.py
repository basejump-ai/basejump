"""Would a verification step have caught the failures? dbt tests and two query self-checks on a run's final state.

    python -m benchmarks.spider2_dbt.dbt_checks data/spider2_dbt/runs/<run>.jsonl [--concurrency N] [--tasks a,b]

Runs in the data venv. For every task and arm, on a scratch copy of the final work folder (never the folder itself):

- ``dbt test --select <models the solver wrote>`` (the data venv's dbt; eager indirect selection, so relationships
  tests of other models that point at them run too; each test is recorded with whether it is attached to a
  solver-written model). Status ``fail`` / ``warn`` is a firing test; ``error`` (the test could not run, mostly a
  missing model or column) is counted apart.
- Self-check (i), grain: when a solver-written model's yml description states its grain ("one row per X", "each
  row/record represents a X", "unique per X"), the model's row count against the row count of the table that X names
  (``stg_*X`` first, then any table whose name ends in X or its plural); flagged when they differ.
- Self-check (ii): columns of a solver-written model that are NULL on every row (the table has rows).

Each finding is set against the task's official verdict (``<run>.lenient.json`` when present, else the run line): a
hit is a failed task with a finding, a false alarm a passed task with one. Each finding is also checked on the gold
database (``gold_too``): a not_null or unique test the gold table violates too, a column the gold also leaves all NULL,
a grain the gold also breaks, points at the spec rather than at a bug, and the ``*_gold_clean`` counts leave such
findings out. ``--resummarize`` recomputes this and the summary without running dbt again. Writes
``data/spider2_dbt/lenient/<run>.dbt_checks.json`` and prints a summary.
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

from benchmarks.spider2_dbt import lenient as L

DBT = L.DATA_VENV / "bin" / "dbt"
GRAIN = re.compile(
    r"\b(?:one|a single|single|1)\s+(?:row|record|line|entry)\s+(?:per|for each|for every|for)\s+"
    r"(?:each\s+|every\s+|a\s+|an\s+|one\s+)?"
    r"(?P<a>[a-z_][a-z_ ]{1,40}?)\b(?=[,.;:()]|\s+(?:and|with|in|that|which|including|containing|where|across|from|"
    r"over|on|at|by|for)\b|$)"
    r"|\b(?:each|every)\s+(?:row|record)\s+(?:represents|is|corresponds to|contains)\s+(?:a|an|one|the)?\s*"
    r"(?:single\s+|unique\s+|individual\s+|distinct\s+)?(?P<b>[a-z_][a-z_ ]{1,40}?)\b"
    r"(?=[,.;:()']|\s+(?:and|with|in|that|"
    r"which|including|containing|where|across|from|over|on|at|by|for|'s)\b|$)",
    re.I,
)


def ensure_data_venv() -> None:
    if Path(sys.prefix).resolve() != L.DATA_VENV.resolve():
        os.chdir(L.REPO_ROOT)
        os.execv(str(L.DATA_PYTHON), [str(L.DATA_PYTHON), "-m", "benchmarks.spider2_dbt.dbt_checks", *sys.argv[1:]])


def solver_models(line: dict, work: Path) -> list[str]:
    """Models whose .sql the solver wrote (any round) and that are still in the final work folder."""
    files = set(line.get("files_written") or [])
    for r in line.get("rounds") or []:
        files.update(r.get("files_written") or [])
    return sorted(
        {
            Path(f).stem
            for f in files
            if f.endswith(".sql")
            and (work / f).exists()
            and not f.startswith(("macros/", "tests/", "analyses/", "snapshots/"))
        }
    )


def model_specs(work: Path) -> dict[str, dict]:
    """model name -> {description, columns} from the project's own yml files."""
    out: dict[str, dict] = {}
    for f in work.rglob("*.yml"):
        if any(p in f.parts for p in ("dbt_packages", "target", "logs")):
            continue
        try:
            doc = yaml.safe_load(f.read_text())
        except Exception:
            continue
        for m in (doc or {}).get("models", []) or []:
            if isinstance(m, dict) and m.get("name"):
                out[m["name"]] = {"description": " ".join(str(m.get("description") or "").split())}
    return out


def grain_table(entity: str, tables: dict[str, int]) -> str | None:
    """The table an entity phrase names: stg_*<x> first, then a table named <x>, then any ending in <x> (or plural)."""
    words = [w for w in re.split(r"[\s_]+", entity.lower().strip()) if w]
    if not words:
        return None
    base = "_".join(words)
    forms = {base, base + "s", base + "es", base[:-1] + "ies" if base.endswith("y") else base}
    names = sorted(tables)
    for pick in (
        lambda n: n.startswith("stg_") and any(n.endswith(f) for f in forms),
        lambda n: n in forms,
        lambda n: any(n.endswith("_" + f) or n.endswith("__" + f) for f in forms),
        lambda n: any(n.endswith("_" + f + "_data") for f in forms),
    ):
        hits = [n for n in names if pick(n)]
        if hits:
            return min(hits, key=len)
    return None


def self_checks(db: Path, models: list[str], specs: dict[str, dict]) -> dict:
    import duckdb

    out: dict = {"grain": [], "all_null": [], "grain_unresolved": []}
    con = duckdb.connect(str(db), read_only=True)
    try:
        tables = {}
        for schema, name in con.execute("select table_schema, table_name from information_schema.tables").fetchall():
            tables.setdefault(name, schema)
        for m in models:
            if m not in tables:
                continue
            rel = f'"{tables[m]}"."{m}"'
            try:
                n = con.execute(f"select count(*) from {rel}").fetchone()[0]
                cols = [r[0] for r in con.execute(f"describe {rel}").fetchall()]
                counts = con.execute("select " + ", ".join(f'count("{c}")' for c in cols) + f" from {rel}").fetchone()
            except Exception as e:  # a view over files the scratch copy's relative paths no longer reach
                out.setdefault("unreadable", []).append({"model": m, "error": f"{type(e).__name__}: {str(e)[:150]}"})
                continue
            nulls = [c for c, k in zip(cols, counts) if k == 0] if n else []
            if nulls:
                out["all_null"].append({"model": m, "rows": n, "columns": nulls})
            desc = specs.get(m, {}).get("description", "")
            g = GRAIN.search(desc)
            if g:
                entity = (g.group("a") or g.group("b") or "").strip()
                target = grain_table(entity, {t: 0 for t in tables if t != m})
                if target is None:
                    out["grain_unresolved"].append({"model": m, "entity": entity})
                    continue
                try:
                    tn = con.execute(f'select count(*) from "{tables[target]}"."{target}"').fetchone()[0]
                except Exception:
                    out["grain_unresolved"].append({"model": m, "entity": entity, "table": target})
                    continue
                out["grain"].append(
                    {
                        "model": m,
                        "entity": entity,
                        "table": target,
                        "model_rows": n,
                        "table_rows": tn,
                        "differs": n != tn,
                    }
                )
    finally:
        con.close()
    return out


def check_one(run: str, arm: str, task: str, line: dict) -> dict:
    work = L.WORK_DIR / run / arm / task
    res: dict = {"task": task, "arm": arm}
    if not work.is_dir():
        res["error"] = "no work folder"
        return res
    models = solver_models(line, work)
    res["solver_models"] = models
    if not models:
        res["error"] = "no solver-written model"
        return res
    scratch = L.OUT_DIR / "scratch" / "dbt_checks" / run / arm / task
    shutil.rmtree(scratch, ignore_errors=True)
    shutil.copytree(
        work, scratch, symlinks=True, ignore=shutil.ignore_patterns("target", "logs", "*.duckdb.wal", ".user.yml")
    )
    try:
        proc = subprocess.run(
            [str(DBT), "test", "--select", *models, "--profiles-dir", "."],
            cwd=scratch,
            env={**os.environ, **L.DBT_ENV},
            capture_output=True,
            text=True,
            timeout=1800,
        )
        out = proc.stdout + proc.stderr
        tests = []
        rr, mf = scratch / "target" / "run_results.json", scratch / "target" / "manifest.json"
        if rr.exists() and mf.exists():
            nodes = json.loads(mf.read_text())["nodes"]
            for r in json.loads(rr.read_text()).get("results", []):
                node = nodes.get(r["unique_id"], {})
                meta = node.get("test_metadata") or {}
                attached = (node.get("attached_node") or "").split(".")[-1]
                parents = [
                    p.split(".")[-1] for p in node.get("depends_on", {}).get("nodes", []) if p.startswith("model.")
                ]
                tests.append(
                    {
                        "test": r["unique_id"].split(".")[2] if r["unique_id"].count(".") >= 2 else r["unique_id"],
                        "type": (meta.get("namespace") + "." if meta.get("namespace") else "")
                        + (meta.get("name") or "singular"),
                        "model": attached or (parents[0] if parents else None),
                        "column": node.get("column_name"),
                        "on_solver_model": (attached in models) if attached else any(p in models for p in parents),
                        "status": r.get("status"),
                        "failures": r.get("failures"),
                        "message": " ".join((r.get("message") or "").split())[:240],
                    }
                )
        else:
            res["dbt_fatal"] = "\n".join(l for l in out.splitlines() if "rror" in l)[-1500:] or out[-1500:]
        res["tests"] = tests
        db = next(iter(sorted(scratch.glob("*.duckdb"))), None)
        res["self_checks"] = self_checks(db, models, model_specs(scratch)) if db else None
    finally:
        shutil.rmtree(scratch, ignore_errors=True)
    return res


def safe_check(run: str, arm: str, task: str, line: dict) -> dict:
    try:
        return check_one(run, arm, task, line)
    except Exception as e:
        return {"task": task, "arm": arm, "error": f"{type(e).__name__}: {str(e)[:300]}"}


def gold_annotate(r: dict, specs: dict) -> None:
    """Mark each finding with whether the gold database shares it (``gold_too``: True, False, or None when the gold
    lacks the table or the test type cannot be replayed). A finding the gold shares points at the spec, not the bug."""
    import duckdb

    spec = specs.get(r["task"])
    gold = L.gold_file(r["task"], spec) if spec else None
    con = duckdb.connect(str(gold), read_only=True) if gold else None

    def q(sql):
        try:
            return con.execute(sql).fetchone() if con else None
        except Exception:
            return None

    try:
        for t in r.get("tests") or []:
            if t["status"] not in ("fail", "warn") or not t["on_solver_model"]:
                continue
            row = None
            if t["type"] == "not_null" and t["column"]:
                row = q(f'select count(*) - count("{t["column"]}") from "{t["model"]}"')
            elif t["type"] == "unique" and t["column"]:
                row = q(f'select count("{t["column"]}") - count(distinct "{t["column"]}") from "{t["model"]}"')
            t["gold_too"] = None if row is None else row[0] > 0
        sc = r.get("self_checks") or {}
        for a in sc.get("all_null", []):
            flags = {}
            for c in a["columns"]:
                row = q(f'select count(*), count("{c}") from "{a["model"]}"')
                flags[c] = None if row is None else (row[0] > 0 and row[1] == 0)
            a["gold_too"] = flags
        for g in sc.get("grain", []):
            row = q(f'select count(*) from "{g["model"]}"')
            g["gold_rows"] = row[0] if row else None
            g["gold_too"] = None if row is None else row[0] != g["table_rows"]
    finally:
        if con:
            con.close()


def summarize(results: list[dict], verdicts: dict[tuple[str, str], int], arm: str) -> dict:
    rs = [r for r in results if r["arm"] == arm]

    def fired(r, kinds=("fail", "warn")):
        return [t for t in r.get("tests") or [] if t["on_solver_model"] and t["status"] in kinds]

    findings = {
        "dbt_test_fail": lambda r: bool(fired(r)),
        "dbt_test_fail_or_error": lambda r: bool(fired(r, ("fail", "warn", "error"))),
        "grain_rowcount_differs": lambda r: any(g["differs"] for g in (r.get("self_checks") or {}).get("grain", [])),
        "all_null_column": lambda r: bool((r.get("self_checks") or {}).get("all_null")),
        # The same, keeping only findings the gold does not share (gold_too False)
        "dbt_test_fail_gold_clean": lambda r: any(t.get("gold_too") is False for t in fired(r)),
        "grain_rowcount_differs_gold_clean": lambda r: any(
            g["differs"] and g.get("gold_too") is False for g in (r.get("self_checks") or {}).get("grain", [])
        ),
        "all_null_column_gold_clean": lambda r: any(
            v is False
            for a in (r.get("self_checks") or {}).get("all_null", [])
            for v in a.get("gold_too", {}).values()
        ),
    }
    out: dict = {
        "tasks": len(rs),
        "failed_tasks": sum(not verdicts.get((r["task"], arm)) for r in rs),
        "passed_tasks": sum(bool(verdicts.get((r["task"], arm))) for r in rs),
        "with_tests_on_solver_models": sum(any(t["on_solver_model"] for t in r.get("tests") or []) for r in rs),
        "grain_stated_and_resolved": sum(bool((r.get("self_checks") or {}).get("grain")) for r in rs),
        "dbt_fatal": [r["task"] for r in rs if r.get("dbt_fatal")],
    }
    for name, f in findings.items():
        hit = [r["task"] for r in rs if f(r) and not verdicts.get((r["task"], arm))]
        alarm = [r["task"] for r in rs if f(r) and verdicts.get((r["task"], arm))]
        out[name] = {
            "hits_on_failed": len(hit),
            "false_alarms_on_passed": len(alarm),
            "hit_tasks": hit,
            "false_alarm_tasks": alarm,
        }
    types_fail = Counter(t["type"] for r in rs for t in fired(r))
    types_fail_tasks = Counter(t for r in rs for t in {x["type"] for x in fired(r)})
    types_run = Counter(t["type"] for r in rs for t in r.get("tests") or [] if t["on_solver_model"])
    out["test_types"] = {
        k: {"run": types_run[k], "failed": types_fail[k], "tasks_failed": types_fail_tasks[k]}
        for k in sorted(types_run)
    }
    for name, keys in (
        ("any_check", ("dbt_test_fail", "grain_rowcount_differs", "all_null_column")),
        (
            "any_check_gold_clean",
            ("dbt_test_fail_gold_clean", "grain_rowcount_differs_gold_clean", "all_null_column_gold_clean"),
        ),
    ):
        found = [r["task"] for r in rs if any(findings[k](r) for k in keys)]
        out[name] = {
            "hits_on_failed": sum(not verdicts.get((t, arm)) for t in found),
            "false_alarms_on_passed": sum(bool(verdicts.get((t, arm))) for t in found),
        }
    return out


def main() -> None:
    ensure_data_venv()
    p = argparse.ArgumentParser()
    p.add_argument("run_file", type=Path)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--tasks")
    p.add_argument("--resummarize", action="store_true", help="recompute the gold notes and summary, no dbt run")
    args = p.parse_args()
    run_file = args.run_file.resolve()
    run = run_file.name.removesuffix(".jsonl")
    lines = L.run_lines(run_file)
    lenient_file = run_file.with_name(f"{run}.lenient.json")
    verdicts = {k: (v.get("verdict") or {}).get("score") or 0 for k, v in lines.items()}
    if lenient_file.exists():
        data = json.loads(lenient_file.read_text())
        verdicts = {(t, a): r["official"] for a, rs in data["results"].items() for t, r in rs.items()}
    jobs = sorted(k for k in lines if not args.tasks or k[0] in args.tasks.split(","))
    out_file = L.OUT_DIR / f"{run}.dbt_checks.json"
    done = {}
    if args.resummarize:
        jobs = []
    if out_file.exists() and (args.tasks or args.resummarize):
        done = {(r["task"], r["arm"]): r for r in json.loads(out_file.read_text())["results"]}
    with ThreadPoolExecutor(args.concurrency) as pool:
        for r in pool.map(lambda k: safe_check(run, k[1], k[0], lines[k]), jobs):
            done[(r["task"], r["arm"])] = r
            fails = [
                f"{t['type']}:{t['model']}.{t['column']}"
                for t in r.get("tests") or []
                if t["on_solver_model"] and t["status"] in ("fail", "warn")
            ]
            print(
                f"{r['arm']}/{r['task']} (official {verdicts.get((r['task'], r['arm']))}): "
                f"{len(r.get('tests') or [])} tests, failing on solver models {fails} "
                f"{r.get('error') or ''}{' FATAL' if r.get('dbt_fatal') else ''}",
                flush=True,
            )
    results = list(done.values())
    specs = L.eval_specs()
    for r in results:
        gold_annotate(r, specs)
    arms = sorted({r["arm"] for r in results})
    summary = {arm: summarize(results, verdicts, arm) for arm in arms}
    L.OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_file.write_text(json.dumps({"run": run, "summary": summary, "results": results}, indent=1, default=str))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
