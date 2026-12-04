"""Derive each task's as-of date from the gold, and verify the frozen clock, by rebuilding the shipped project.

    python -m benchmarks.spider2_dbt.clock_calibrate --tasks pendo001,shopify001 [--dates 2024-08-25:2024-09-16]

For every task and candidate date (plus ``real``: the machine's clock, unfrozen), a scratch copy of the prepared
project (``data/spider2_dbt/prep/<task>/project``, the shipped project with its starting .duckdb, with the models the
preparation had to disable disabled again and seeds loaded) is rebuilt with ``dbt run`` under the frozen clock
(``frozen_dbt.py``). No solver code is involved: every model is the project's own (or a package's). Each rebuilt table
that the gold database also holds is compared with the gold's table (the evaluator's matching on every column, order
ignored), and so are the task's evaluated tables. The dates on which every clock-dependent table (one whose match
changes with the date) matches the gold are the gold's as-of window; on start-pass tasks this is also the check that
the frozen clock reproduces the gold-equivalent tables. Results go to
``data/spider2_dbt/lenient/clock_calibration/<task>.json`` and a summary is printed. Runs in the data venv.
"""

import argparse
import datetime as dt
import json
import os
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from benchmarks.spider2_dbt import lenient as L

OUT = L.OUT_DIR / "clock_calibration"


def ensure_data_venv() -> None:
    if Path(sys.prefix).resolve() != L.DATA_VENV.resolve():
        os.chdir(L.REPO_ROOT)
        os.execv(
            str(L.DATA_PYTHON), [str(L.DATA_PYTHON), "-m", "benchmarks.spider2_dbt.clock_calibrate", *sys.argv[1:]]
        )


def start_project(task: str, dest: Path) -> dict:
    """The prepared project with its starting database, its disabled models disabled again."""
    prep = json.loads((L.PREP_DIR / task / "prep.json").read_text())
    shutil.rmtree(dest, ignore_errors=True)
    shutil.copytree(
        L.PREP_DIR / task / "project",
        dest,
        symlinks=True,
        ignore=shutil.ignore_patterns("target", "logs", "*.duckdb.wal", ".user.yml"),
    )
    for d in prep["build"]["disabled"]:
        path = dest / d["file"]
        if path.exists():
            path.rename(path.with_name(path.name + ".disabled"))
    return prep


def dbt(project: Path, date: str, args: list[str]) -> str:
    if date == "real":
        proc = subprocess.run(
            [str(L.DATA_VENV / "bin" / "dbt"), *args, "--profiles-dir", "."],
            cwd=project,
            env={**os.environ, **L.DBT_ENV},
            capture_output=True,
            text=True,
            timeout=1800,
        )
        return proc.stdout + proc.stderr
    return L.frozen_dbt(project, date, args)[1]


def one(task: str, date: str) -> dict:
    scratch = L.OUT_DIR / "scratch" / "calibrate" / f"{task}_{date}"
    prep = start_project(task, scratch)
    if prep.get("seeds"):
        dbt(scratch, date, ["seed"])
    dbt(scratch, date, ["run"])
    built = []
    f = scratch / "target" / "run_results.json"
    if f.exists():
        for r in json.loads(f.read_text()).get("results", []):
            if r.get("status") == "success" and r.get("relation_name"):
                built.append(r["relation_name"].split(".")[-1].strip('"'))
    spec = L.eval_specs().get(task)
    gold = L.gold_file(task, spec) if spec else None
    out: dict = {"date": date, "built": len(built), "tables": {}, "evaluated": None}
    db = next(iter(sorted(scratch.glob("*.duckdb"))), None)
    if gold and db:
        import duckdb

        con = duckdb.connect(str(gold), read_only=True)
        gold_tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
        con.close()
        for t in built:
            if t in gold_tables:
                try:
                    c = L.compare_table(gold, db, t, [], True)
                    out["tables"][t] = {
                        "match": all(c["official"]),
                        "rows": [c["gold_rows"], c["pred_rows"]],
                        "unmatched": [n for n, ok in zip(c["columns"], c["official"]) if not ok],
                    }
                except Exception as e:
                    out["tables"][t] = {"error": f"{type(e).__name__}: {str(e)[:150]}"}
        try:
            tabs = L.compare_db(task, spec, gold, db)
            out["evaluated"] = {t["table"]: all(t["official"]) for t in tabs}
        except Exception as e:
            out["evaluated"] = {"error": str(e)[:150]}
    shutil.rmtree(scratch, ignore_errors=True)
    return out


def dates(spec: str) -> list[str]:
    a, b = spec.split(":")
    d0, d1 = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
    return [(d0 + dt.timedelta(days=i)).isoformat() for i in range((d1 - d0).days + 1)]


def main() -> None:
    ensure_data_venv()
    p = argparse.ArgumentParser()
    p.add_argument("--tasks", required=True)
    p.add_argument("--dates", default="2024-08-25:2024-09-16", help="from:to, plus 'real' (the unfrozen clock)")
    p.add_argument("--extra-dates", default="", help="comma-separated extra instants (e.g. '2024-09-10 11:29:24')")
    p.add_argument("--concurrency", type=int, default=6)
    args = p.parse_args()
    ds = dates(args.dates) + [d for d in args.extra_dates.split(",") if d] + ["real"]
    OUT.mkdir(parents=True, exist_ok=True)
    for task in args.tasks.split(","):
        with ThreadPoolExecutor(args.concurrency) as pool:
            results = list(pool.map(lambda d: one(task, d), ds))
        tables = sorted({t for r in results for t in r["tables"]})
        varying = [t for t in tables if len({json.dumps(r["tables"].get(t, {}).get("match")) for r in results}) > 1]
        window = [r["date"] for r in results if all(r["tables"].get(t, {}).get("match") for t in varying)]
        summary = {
            "task": task,
            "clock_tables": varying,
            "window": window,
            "static_tables": {t: results[0]["tables"][t].get("match") for t in tables if t not in varying},
            "runs": results,
        }
        (OUT / f"{task}.json").write_text(json.dumps(summary, indent=1))
        print(f"{task}: clock-dependent tables {varying}; all match on {window if len(window) < 30 else 'every date'}")
        print(
            f"   evaluated tables per date: "
            + "; ".join(f"{r['date']} {r['evaluated']}" for r in results if r["date"] in (window[:1] + ["real"]))
        )


if __name__ == "__main__":
    main()
