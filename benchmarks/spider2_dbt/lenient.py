"""Lenient pass and partial credit for a Spider2-dbt run, beside the official score (which this never changes).

    python -m benchmarks.spider2_dbt.lenient data/spider2_dbt/runs/<run>.jsonl [--no-clock] [--no-null-zero]
        [--no-surrogate-keys] [--rebuild-only] [--force-rebuild] [--concurrency N]
    python -m benchmarks.spider2_dbt.lenient --compare <run>.lenient.json <other run>.lenient.json ...
        (the per-arm table and the paired comparison across the arms of several scored runs, e.g. a third arm run
        under its own name; writes nothing)

Runs in the data venv (duckdb 1.1.3, pandas, dbt 1.9); started with another Python it re-executes itself there. Reads
the run's submissions (and work folders, for the frozen-clock rebuild) read-only, and writes
``<run>.lenient.json`` beside the run file, ``data/spider2_dbt/lenient/<run>.report.txt`` (the printed tables) and the
rebuilt databases under ``data/spider2_dbt/lenient/rebuilt/<run>/<arm>/<task>/``.

Official matching (the evaluator's ``duckdb_match``): for every evaluated table (``condition_tabs``) and every
evaluated gold column of it (``condition_cols``), some column of the produced table must hold the same values: same
length, NULL equals NULL, numbers within 0.01, anything else equal; with ``ignore_orders`` each column is sorted on its
own first. A missing table fails the task. The per-column re-implementation here is checked against the run's own
verdicts (``verdict_disagreements`` in the summary).

Lenient pass: the official matching with exactly three relaxations, each switchable, each recorded when it made the
difference:

- ``clock``: the clock frozen at the gold's build date (``lenient_clock.tsv``: per task the as-of instant and how it
  was derived). ``rebuild``: ``dbt run`` on a copy of the solver's final work folder with DuckDB's clock functions
  shadowed (``frozen_dbt.py``), scored instead of the submission. ``clip``: the produced rows of the named table are
  cut at the gold's last value of the named date column. Applied to the solver's result only, never to the gold.
  Views are not affected: they read the clock when queried, for the gold and the solver alike.
- ``null_zero``: in a gold column and a produced column that are both numeric (DuckDB types), NULL and 0 are the same
  value. Nothing else (not NULL and '', not NULL and false).
- ``surrogate_keys``: the gold columns listed with decision ``skip`` in ``lenient_keys.tsv`` (opaque hash ids whose yml
  description gives no recipe) are not compared. A task passes through it only when every other evaluated column
  matches.

Partial credit (official matching, submission as is): per task the share of evaluated gold columns that some produced
column matches; a missing table counts all its columns unmatched, and so does a table whose row count differs (the
evaluator compares whole columns, so no column can match). The row-count mismatches are reported apart, and
``share_equal_rows`` is the share over the tables present with the gold's row count only (no row alignment is ever
invented).
"""

import argparse
import itertools
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = Path(__file__).resolve().parent
DATA = REPO_ROOT / "data" / "spider2_dbt"
SPIDER2_DBT = DATA / "Spider2" / "spider2-dbt"
EXAMPLES = SPIDER2_DBT / "examples"
GOLD = SPIDER2_DBT / "evaluation_suite" / "gold"
DATA_VENV = DATA / "venv"
DATA_PYTHON = DATA_VENV / "bin" / "python"
REFERENCE = DATA / "reference" / "reference.json"
WORK_DIR = DATA / "work"
PREP_DIR = DATA / "prep"
OUT_DIR = DATA / "lenient"
CLOCK_FILE = PKG_DIR / "lenient_clock.tsv"
KEYS_FILE = PKG_DIR / "lenient_keys.tsv"
FROZEN_DBT = PKG_DIR / "frozen_dbt.py"
DBT_ENV = {"DBT_SEND_ANONYMOUS_USAGE_STATS": "false", "DBT_USE_COLORS": "false", "DBT_PARTIAL_PARSE": "false"}

RELAXATIONS = ("clock", "null_zero", "surrogate_keys")
TOL = 1e-2
NUMERIC = re.compile(
    r"^(TINYINT|SMALLINT|INTEGER|BIGINT|HUGEINT|UTINYINT|USMALLINT|UINTEGER|UBIGINT|UHUGEINT|"
    r"FLOAT|REAL|DOUBLE|DECIMAL.*|NUMERIC.*|INT\d*)$",
    re.I,
)
SHARE_BINS = (
    ("0%", 0, 0),
    ("1-49%", 1e-9, 0.495),
    ("50-89%", 0.495, 0.895),
    ("90-99%", 0.895, 0.99999),
    ("100%", 1, 1),
)


def ensure_data_venv() -> None:
    """Re-execute in the data venv (its duckdb reads the task files; newer versions do not)."""
    if Path(sys.prefix).resolve() != DATA_VENV.resolve():
        os.chdir(REPO_ROOT)
        os.execv(str(DATA_PYTHON), [str(DATA_PYTHON), "-m", "benchmarks.spider2_dbt.lenient", *sys.argv[1:]])


# ---------------------------------------------------------------------------------------------------------------------
# Task data


def eval_specs() -> dict[str, dict]:
    with open(GOLD / "spider2_eval.jsonl") as f:
        return {
            json.loads(line)["instance_id"]: json.loads(line)["evaluation"]["parameters"] for line in f if line.strip()
        }


def gold_file(task: str, spec: dict) -> Optional[Path]:
    """The gold .duckdb spider2_eval.jsonl names, or the only one in the folder (the three aliased tasks)."""
    folder = GOLD / task
    if not folder.is_dir():
        return None
    named = folder / spec["gold"]
    if named.exists():
        return named
    files = sorted(folder.glob("*.duckdb"))
    return files[0] if len(files) == 1 else None


def all_tasks() -> list[str]:
    with open(EXAMPLES / "spider2-dbt.jsonl") as f:
        return [json.loads(line)["instance_id"] for line in f if line.strip()]


def run_lines(run_file: Path) -> dict[tuple[str, str], dict]:
    """The run's lines keyed (task, arm); a later line for the same pair wins."""
    lines = {}
    with open(run_file) as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                lines[(entry["task"], entry["arm"])] = entry
    return lines


def read_tsv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = [line.rstrip("\n").split("\t") for line in path.read_text().splitlines() if line.strip()]
    header, body = rows[0], [r for r in rows[1:] if not r[0].startswith("#")]
    return [dict(zip(header, r + [""] * (len(header) - len(r)))) for r in body]


def clock_table() -> dict[str, dict]:
    """lenient_clock.tsv: task -> {as_of, method (rebuild | clip | none), clip (table.column, ...), evidence}."""
    return {r["task"]: r for r in read_tsv(CLOCK_FILE) if r.get("method") in ("rebuild", "clip")}


def key_skips() -> dict[str, dict[str, set[str]]]:
    """lenient_keys.tsv rows with decision skip: task -> table -> gold column names."""
    out: dict[str, dict[str, set[str]]] = {}
    for r in read_tsv(KEYS_FILE):
        if r.get("decision") == "skip":
            out.setdefault(r["task"], {}).setdefault(r["table"], set()).add(r["column"])
    return out


# ---------------------------------------------------------------------------------------------------------------------
# Column matching (the evaluator's vectors_match, per column)


def _isna(x) -> bool:
    import pandas as pd

    r = pd.isna(x)
    return bool(r) if isinstance(r, bool) or not hasattr(r, "__len__") else False


def _key(x):
    return (x is None, str(x), isinstance(x, (int, float)))


def vectors_equal(v1: list, v2: list) -> bool:
    """The evaluator's vectors_match on vectors already sorted (or in row order when order counts)."""
    import pandas as pd

    try:
        if len(v1) != len(v2):
            return False
        for a, b in zip(v1, v2):
            if pd.isna(a) and pd.isna(b):
                continue
            elif isinstance(a, (int, float)) and isinstance(b, (int, float)):
                if not math.isclose(float(a), float(b), abs_tol=TOL):
                    return False
            elif a != b:
                return False
        return True
    except Exception:
        return False


def _null_to_zero(v: list) -> list:
    zero = next(
        (type(x)(0) for x in v if isinstance(x, (int, float)) and not _isna(x) and not isinstance(x, bool)), 0.0
    )
    return [zero if (x is None or _isna(x)) else x for x in v]


def load_table(db: Path, table: str, where: Optional[str] = None):
    """(DataFrame, {column: duckdb type}) as the evaluator reads it (SELECT * on a read-only connection)."""
    import duckdb

    con = duckdb.connect(database=str(db), read_only=True)
    try:
        df = con.execute(f"SELECT * FROM {table}" + (f" WHERE {where}" if where else "")).fetchdf()
        types = {r[0]: r[1] for r in con.execute(f"DESCRIBE SELECT * FROM {table}").fetchall()}
    finally:
        con.close()
    return df, types


def compare_table(
    gold_db: Path,
    pred_db: Optional[Path],
    table: str,
    cols: list[int],
    ignore_order: bool,
    clip: Optional[tuple[str, str]] = None,
) -> dict:
    """Per evaluated gold column: matched officially, and matched with NULL = 0 in numeric columns.

    clip: (column, gold's last value) to cut the produced rows at (the clock relaxation's fallback).
    """
    gold, gtypes = load_table(gold_db, table)
    gold_cols = gold.iloc[:, cols] if cols else gold
    names = list(gold_cols.columns)
    out: dict = {"table": table, "columns": names, "gold_rows": len(gold)}
    try:
        if pred_db is None:
            raise FileNotFoundError("no result file")
        where = f"\"{clip[0]}\" <= '{clip[1]}'" if clip else None
        pred, ptypes = load_table(pred_db, table, where)
    except Exception as e:
        out.update(
            missing=f"{type(e).__name__}: {str(e)[:200]}",
            pred_rows=None,
            official=[False] * len(names),
            null_zero=[False] * len(names),
        )
        return out
    out["pred_rows"] = len(pred)
    t_gold = gold_cols.transpose().values.tolist()
    t_pred = pred.transpose().values.tolist()
    if ignore_order:
        t_gold_s = [sorted(v, key=_key) for v in t_gold]
        t_pred_s = [sorted(v, key=_key) for v in t_pred]
    else:
        t_gold_s, t_pred_s = t_gold, t_pred
    gnum = [bool(NUMERIC.match(str(gtypes.get(n, "")))) for n in names]
    pnum = [bool(NUMERIC.match(str(ptypes.get(c, "")))) for c in pred.columns]
    pred_nz: dict[int, list] = {}
    official, null_zero, partners = [], [], []
    for i, gv in enumerate(t_gold_s):
        hit = next((j for j, pv in enumerate(t_pred_s) if vectors_equal(gv, pv)), None)
        official.append(hit is not None)
        nz = hit is not None
        if not nz and gnum[i] and len(gv) == len(pred):
            g0 = _null_to_zero(t_gold[i])
            g0 = sorted(g0, key=_key) if ignore_order else g0
            for j, pv in enumerate(t_pred):
                if not pnum[j]:
                    continue
                if j not in pred_nz:
                    p0 = _null_to_zero(pv)
                    pred_nz[j] = sorted(p0, key=_key) if ignore_order else p0
                if vectors_equal(g0, pred_nz[j]):
                    nz = True
                    hit = j
                    break
        null_zero.append(nz)
        partners.append(pred.columns[hit] if hit is not None else None)
    out.update(official=official, null_zero=null_zero, matched_by=partners)
    return out


def compare_db(
    task: str, spec: dict, gold_db: Path, pred_db: Optional[Path], clip: Optional[dict[str, tuple[str, str]]] = None
) -> list[dict]:
    tabs = spec.get("condition_tabs")
    if tabs is None:
        import duckdb

        con = duckdb.connect(str(gold_db), read_only=True)
        tabs = [r[0] for r in con.execute("SHOW TABLES").fetchall()]
        con.close()
    cols = spec.get("condition_cols") or [[] for _ in tabs]
    orders = spec.get("ignore_orders") or [False] * len(tabs)
    return [compare_table(gold_db, pred_db, t, c or [], o, (clip or {}).get(t)) for t, c, o in zip(tabs, cols, orders)]


# ---------------------------------------------------------------------------------------------------------------------
# Frozen-clock rebuild


def rebuilt_db(run: str, arm: str, task: str) -> Optional[Path]:
    folder = OUT_DIR / "rebuilt" / run / arm / task
    record = folder / "rebuild.json"
    if not record.exists():
        return None
    info = json.loads(record.read_text())
    db = folder / info["db"] if info.get("db") else None
    return db if db and db.exists() else None


def frozen_dbt(
    project: Path, instant: str, args: list[str], timeout: float = 1800
) -> tuple[Optional[int], str, float]:
    start = time.monotonic()
    try:
        proc = subprocess.run(
            [str(DATA_PYTHON), "-I", str(FROZEN_DBT), instant, *args, "--profiles-dir", "."],
            cwd=project,
            env={**os.environ, **DBT_ENV},
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return proc.returncode, proc.stdout + proc.stderr, time.monotonic() - start
    except subprocess.TimeoutExpired as e:
        return None, f"timed out: {e}", time.monotonic() - start


def run_results(project: Path) -> dict:
    """{ok, error, skipped} model counts and errors from target/run_results.json."""
    out: dict = {"ok": 0, "error": {}, "skipped": 0}
    f = project / "target" / "run_results.json"
    if not f.exists():
        return {"fatal": True}
    for r in json.loads(f.read_text()).get("results", []):
        if not r.get("unique_id", "").startswith("model."):
            continue
        status = r.get("status")
        if status == "success":
            out["ok"] += 1
        elif status == "skipped":
            out["skipped"] += 1
        else:
            out["error"][r["unique_id"].split(".")[-1]] = " ".join((r.get("message") or "").split())[:300]
    return out


def rebuild_one(run: str, arm: str, task: str, instant: str, force: bool = False) -> dict:
    """dbt run with the frozen clock on a scratch copy of the arm's final work folder; keeps only the .duckdb."""
    out = OUT_DIR / "rebuilt" / run / arm / task
    record_file = out / "rebuild.json"
    if record_file.exists() and not force:
        record = json.loads(record_file.read_text())
        if record.get("as_of") == instant:
            return record
    work = WORK_DIR / run / arm / task
    record = {"task": task, "arm": arm, "as_of": instant, "db": None}
    if not work.is_dir():
        record["error"] = "no work folder"
    else:
        scratch = OUT_DIR / "scratch" / run / arm / task
        shutil.rmtree(scratch, ignore_errors=True)
        shutil.copytree(
            work, scratch, symlinks=True, ignore=shutil.ignore_patterns("target", "logs", "*.duckdb.wal", ".user.yml")
        )
        rc, output, secs = frozen_dbt(scratch, instant, ["run"])
        record.update(returncode=rc, seconds=round(secs, 1), dbt=run_results(scratch))
        if record["dbt"].get("fatal"):
            record["dbt"]["output"] = output[-1500:]
        dbs = sorted(scratch.glob("*.duckdb"))
        if dbs:
            out.mkdir(parents=True, exist_ok=True)
            shutil.move(str(dbs[0]), out / dbs[0].name)
            record["db"] = dbs[0].name
        shutil.rmtree(scratch, ignore_errors=True)
    out.mkdir(parents=True, exist_ok=True)
    record_file.write_text(json.dumps(record, indent=1))
    return record


# ---------------------------------------------------------------------------------------------------------------------
# Scoring


def task_result(
    task: str,
    arm: str,
    spec: Optional[dict],
    line: Optional[dict],
    run: str,
    relax: dict[str, bool],
    clock: dict[str, dict],
    skips: dict[str, dict[str, set[str]]],
) -> dict:
    res: dict = {"task": task, "arm": arm, "verdict": ((line or {}).get("verdict") or {}).get("score")}
    gold_db = gold_file(task, spec) if spec else None
    if gold_db is None:
        res.update(
            official=0,
            lenient=0,
            error="no gold",
            share=0.0,
            share_equal_rows=None,
            n_cols=0,
            matched_cols=0,
            rowcount_mismatch=[],
            missing_tables=[],
        )
        return res
    sub = (line or {}).get("submission")
    sub_db = Path(sub) if sub and Path(sub).exists() else None
    try:
        tables = compare_db(task, spec, gold_db, sub_db)
    except Exception as e:  # the gold itself cannot be read (chinook001: the evaluated tables are not in it)
        res.update(
            official=0,
            lenient=0,
            error=f"gold: {type(e).__name__}: {str(e)[:200]}",
            share=0.0,
            share_equal_rows=None,
            n_cols=0,
            matched_cols=0,
            rowcount_mismatch=[],
            missing_tables=[],
        )
        return res

    # Partial credit (official matching on the submission)
    n = sum(len(t["columns"]) for t in tables)
    matched = sum(sum(t["official"]) for t in tables)
    eq = [t for t in tables if not t.get("missing") and t["pred_rows"] == t["gold_rows"]]
    eq_n = sum(len(t["columns"]) for t in eq)
    res.update(
        n_cols=n,
        matched_cols=matched,
        share=matched / n if n else 0.0,
        missing_tables=[t["table"] for t in tables if t.get("missing")],
        rowcount_mismatch=[
            {"table": t["table"], "gold": t["gold_rows"], "pred": t["pred_rows"]}
            for t in tables
            if not t.get("missing") and t["pred_rows"] != t["gold_rows"]
        ],
        share_equal_rows=(sum(sum(t["official"]) for t in eq) / eq_n) if eq_n else None,
    )
    res["official"] = int(all(all(t["official"]) for t in tables))
    res["tables"] = [
        {k: t.get(k) for k in ("table", "gold_rows", "pred_rows", "missing")}
        | {"unmatched": [c for c, ok in zip(t["columns"], t["official"]) if not ok]}
        for t in tables
    ]

    # Lenient variants: the clock relaxation swaps the compared tables; the other two read the per-column flags
    variants = {False: tables}
    entry = clock.get(task)
    if relax["clock"] and entry:
        try:
            if entry["method"] == "rebuild":
                db = rebuilt_db(run, arm, task)
                variants[True] = compare_db(task, spec, gold_db, db)
                res["clock"] = {"method": "rebuild", "as_of": entry["as_of"], "rebuilt": db is not None}
            else:
                clips = {}
                for item in entry["clip"].split(","):
                    tab, col = item.strip().split(".")
                    last = load_table(gold_db, f'(select max("{col}") as m from {tab})')[0].iloc[0, 0]
                    clips[tab] = (col, str(last))
                variants[True] = compare_db(task, spec, gold_db, sub_db, clips)
                res["clock"] = {"method": "clip", "clip": {t: list(v) for t, v in clips.items()}}
        except Exception as e:
            res["clock"] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
    task_skips = skips.get(task, {}) if relax["surrogate_keys"] else {}

    def passes(use_clock: bool, use_nz: bool, use_keys: bool) -> tuple[bool, list[str]]:
        skipped = []
        for t in variants[use_clock]:
            flags = t["null_zero"] if use_nz else t["official"]
            for c, ok in zip(t["columns"], flags):
                if ok:
                    continue
                if use_keys and not t.get("missing") and c in task_skips.get(t["table"], ()):
                    skipped.append(f"{t['table']}.{c}")
                    continue
                return False, []
        return True, skipped

    enabled = [r for r in RELAXATIONS if relax[r] and (r != "clock" or True in variants)]
    res["lenient"] = res["official"]
    res["lenient_via"] = []
    if res["official"]:
        # The relaxed result must still pass (the rebuild could differ for other reasons)
        if "clock" in enabled and not passes(True, relax["null_zero"], relax["surrogate_keys"])[0]:
            res["lenient_regression"] = "the frozen-clock rebuild fails where the submission passes"
            res["lenient"] = 0
        return res
    minimal: list[tuple[str, ...]] = []
    for size in range(1, len(enabled) + 1):
        for combo in itertools.combinations(enabled, size):
            if any(set(m) <= set(combo) for m in minimal):
                continue
            ok, skipped = passes("clock" in combo, "null_zero" in combo, "surrogate_keys" in combo)
            if ok:
                minimal.append(combo)
                if "surrogate_keys" in combo:
                    res["skipped_key_columns"] = skipped
    if minimal:
        res["lenient"] = 1
        res["lenient_via"] = ["+".join(m) for m in minimal]
    return res


def summarize(results: list[dict], ref: dict, tasks: list[str]) -> dict:
    scorable, start = set(ref["scorable"]), set(ref["start_pass"])
    sets = {
        "all": tasks,
        "scorable": [t for t in tasks if t in scorable],
        "excl_start_pass": [t for t in tasks if t not in start],
    }
    by_task = {r["task"]: r for r in results}
    out: dict = {}
    for name, ts in sets.items():
        rs = [by_task[t] for t in ts]
        out[name] = {
            "n": len(ts),
            "official": sum(r["official"] for r in rs),
            "lenient": sum(r["lenient"] for r in rs),
            "mean_share": round(sum(r["share"] for r in rs) / len(rs), 4) if rs else None,
            "share_bins": {b: sum(lo <= r["share"] <= hi for r in rs) for b, lo, hi in SHARE_BINS},
        }
    eqs = [r["share_equal_rows"] for r in results if r.get("share_equal_rows") is not None]
    out["share_equal_rows"] = {"tasks": len(eqs), "mean": round(sum(eqs) / len(eqs), 4) if eqs else None}
    out["rowcount_mismatch_tasks"] = sum(bool(r.get("rowcount_mismatch")) for r in results)
    out["missing_table_tasks"] = sum(bool(r.get("missing_tables")) for r in results)
    out["extra_lenient"] = {r["task"]: r["lenient_via"] for r in results if r["lenient"] and not r["official"]}
    out["lenient_regressions"] = {r["task"]: r["lenient_regression"] for r in results if r.get("lenient_regression")}
    out["verdict_disagreements"] = [
        r["task"] for r in results if r.get("verdict") is not None and r["verdict"] != r["official"]
    ]
    return out


def paired(results: dict[str, dict[str, dict]], arms: list[str], tasks: list[str]) -> dict:
    out: dict = {}
    for a, b in itertools.combinations(arms, 2):
        for score in ("official", "lenient"):
            ra, rb = results[a], results[b]
            out[f"{a}_vs_{b}_{score}"] = {
                f"only_{a}": [t for t in tasks if ra[t][score] and not rb[t][score]],
                f"only_{b}": [t for t in tasks if rb[t][score] and not ra[t][score]],
                "both": sum(bool(ra[t][score] and rb[t][score]) for t in tasks),
            }
        better = [t for t in tasks if ra[t]["share"] > rb[t]["share"] + 1e-9]
        worse = [t for t in tasks if rb[t]["share"] > ra[t]["share"] + 1e-9]
        out[f"{a}_vs_{b}_share"] = {
            f"higher_{a}": better,
            f"higher_{b}": worse,
            "mean_diff": round(sum(ra[t]["share"] - rb[t]["share"] for t in tasks) / len(tasks), 4),
        }
    return out


def report(data: dict) -> str:
    arms, s, tasks = data["arms"], data["summary"], data["tasks"]
    lines = [
        f"Spider2-dbt run {data['run']}: official, lenient and partial-credit scores "
        f"(relaxations on: {', '.join(r for r in RELAXATIONS if data['relaxations'][r]) or 'none'})",
        "",
    ]
    head = (
        f"{'arm':<10} {'denominator':<22} {'official':>9} {'lenient':>9} {'col share':>10}"
        "   share bins (0 / 1-49 / 50-89 / 90-99 / 100%)"
    )
    lines.append(head)
    for arm in arms:
        for name, label in (("all", "all 68"), ("scorable", "scorable"), ("excl_start_pass", "excl. start-pass")):
            x = s[arm][name]
            bins = " / ".join(str(v) for v in x["share_bins"].values())
            lines.append(
                f"{arm:<10} {label + ' (' + str(x['n']) + ')':<22} {x['official']:>9} {x['lenient']:>9} "
                f"{x['mean_share'] * 100:>9.1f}%   {bins}"
            )
        e = s[arm]["share_equal_rows"]
        lines.append(
            f"{'':<10} row-count mismatch in {s[arm]['rowcount_mismatch_tasks']} tasks, missing table in "
            f"{s[arm]['missing_table_tasks']}; share over equal-row-count tables only: "
            f"{(e['mean'] or 0) * 100:.1f}% over {e['tasks']} tasks"
        )
    lines += ["", "Extra lenient passes (relaxation(s) each one needed; alternatives separated by |):"]
    for arm in arms:
        extra = s[arm]["extra_lenient"]
        lines.append(f"  {arm}: " + (", ".join(f"{t} [{' | '.join(v)}]" for t, v in sorted(extra.items())) or "none"))
        if s[arm]["lenient_regressions"]:
            lines.append(f"  {arm} lenient regressions: {s[arm]['lenient_regressions']}")
        if s[arm]["verdict_disagreements"]:
            lines.append(
                f"  {arm} official recomputation differs from the run's verdict: {s[arm]['verdict_disagreements']}"
            )
    lines += ["", "Paired comparison (tasks only one arm passes):"]
    for k, v in data["paired"].items():
        lines.append(
            f"  {k}: "
            + "; ".join(f"{kk} {vv if isinstance(vv, (int, float)) else (len(vv), vv)}" for kk, vv in v.items())
        )
    lines += ["", "Per task (official / lenient / column share; * = start-pass, - = not scorable)"]
    lines.append(f"{'task':<32} " + " ".join(f"{a[:9]:>22}" for a in arms))
    ref = data["reference"]
    for t in sorted(tasks):
        mark = "*" if t in ref["start_pass"] else ("-" if t not in ref["scorable"] else " ")
        cells = []
        for a in arms:
            r = data["results"][a][t]
            cells.append(f"{r['official']} / {r['lenient']} / {r['share'] * 100:5.1f}%")
        lines.append(f"{t + ' ' + mark:<32} " + " ".join(f"{c:>22}" for c in cells))
    return "\n".join(lines)


def compare(files: list[Path]) -> None:
    """The arm table and paired comparison over the arms of several scored runs (the first run's tasks)."""
    merged: dict = {"results": {}, "summary": {}, "arms": []}
    for f in files:
        d = json.loads(f.read_text())
        for arm in d["arms"]:
            name = arm if arm not in merged["arms"] else f"{d['run']}:{arm}"
            merged["arms"].append(name)
            merged["results"][name] = d["results"][arm]
            merged["summary"][name] = d["summary"][arm]
        merged.setdefault("tasks", d["tasks"])
        merged.setdefault("reference", d["reference"])
        merged.setdefault("relaxations", d["relaxations"])
    merged["run"] = " + ".join(json.loads(f.read_text())["run"] for f in files)
    merged["paired"] = paired(merged["results"], merged["arms"], merged["tasks"])
    print(report(merged))


def main() -> None:
    if sys.argv[1:2] == ["--compare"]:
        compare([Path(a) for a in sys.argv[2:]])
        return
    ensure_data_venv()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("run_file", type=Path)
    for r in RELAXATIONS:
        p.add_argument(f"--no-{r.replace('_', '-')}", action="store_true", help=f"switch off the {r} relaxation")
    p.add_argument("--rebuild-only", action="store_true", help="only run the frozen-clock rebuilds")
    p.add_argument("--force-rebuild", action="store_true")
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--tasks", help="comma-separated subset (the summary still uses the full denominators)")
    args = p.parse_args()
    relax = {r: not getattr(args, f"no_{r}") for r in RELAXATIONS}
    run_file = args.run_file.resolve()
    run = run_file.name.removesuffix(".jsonl")
    lines = run_lines(run_file)
    arms = sorted(
        {a for _, a in lines},
        key=lambda a: (
            ("harness", "baseline", "sqlground").index(a) if a in ("harness", "baseline", "sqlground") else 9
        ),
    )
    tasks = all_tasks()
    selected = args.tasks.split(",") if args.tasks else tasks
    specs, ref = eval_specs(), json.loads(REFERENCE.read_text())
    clock, skips = clock_table(), key_skips()

    if relax["clock"]:
        jobs = [
            (arm, t)
            for t, e in clock.items()
            if e["method"] == "rebuild" and t in selected
            for arm in arms
            if (t, arm) in lines
        ]
        with ThreadPoolExecutor(args.concurrency) as pool:
            for rec in pool.map(
                lambda j: rebuild_one(run, j[0], j[1], clock[j[1]]["as_of"], args.force_rebuild), jobs
            ):
                dbt = rec.get("dbt") or {}
                print(
                    f"rebuild {rec['arm']}/{rec['task']} at {rec['as_of']}: ok {dbt.get('ok')} errors "
                    f"{len(dbt.get('error') or {})} skipped {dbt.get('skipped')} ({rec.get('seconds')}s)",
                    flush=True,
                )
        if args.rebuild_only:
            return

    results: dict[str, dict[str, dict]] = {}
    for arm in arms:
        results[arm] = {}
        with ThreadPoolExecutor(args.concurrency) as pool:
            for r in pool.map(
                lambda t: task_result(t, arm, specs.get(t), lines.get((t, arm)), run, relax, clock, skips), selected
            ):
                results[arm][r["task"]] = r
                print(
                    f"{arm}/{r['task']}: official {r['official']} (run verdict {r['verdict']}) lenient {r['lenient']}"
                    f" {r.get('lenient_via') or ''} share {r['share']:.3f}",
                    flush=True,
                )
    data = {
        "run": run,
        "arms": arms,
        "tasks": selected,
        "relaxations": relax,
        "clock_table": {t: {k: v for k, v in e.items()} for t, e in clock.items()},
        "key_skips": {t: {tab: sorted(c) for tab, c in v.items()} for t, v in skips.items()},
        "reference": {k: ref[k] for k in ("scorable", "start_pass")},
        "summary": {arm: summarize(list(results[arm].values()), ref, selected) for arm in arms},
        "paired": paired(results, arms, selected),
        "results": results,
    }
    text = report(data)
    if not args.tasks:
        out = run_file.with_name(f"{run}.lenient.json")
        out.write_text(json.dumps(data, indent=1, default=str))
        OUT_DIR.mkdir(parents=True, exist_ok=True)
        (OUT_DIR / f"{run}.report.txt").write_text(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
