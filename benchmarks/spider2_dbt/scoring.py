"""Scoring with the Spider2-dbt evaluator: per-task verdicts, the reference task sets, and the official evaluate.py.

- Per-task verdicts come from score_tasks.py, which calls the evaluator's own duckdb_match in the data venv.
- The reference sets (computed once, cached in data/spider2_dbt/reference/reference.json): `scorable`, the tasks whose
  gold file scores 1 against itself (with the three file-name aliases), and `start_pass`, the tasks whose untouched
  starting .duckdb already scores 1.
- evaluate.py itself can be run on a submission folder (--official), against data/spider2_dbt/reference/gold_aliased/,
  a folder of symlinks to the gold files that adds the three aliased names.
"""

import json
import re
from pathlib import Path
from typing import Optional

from benchmarks.spider2_dbt.common import (
    DATA_PYTHON,
    EVAL_SUITE,
    EXAMPLES,
    PKG_DIR,
    REFERENCE_DIR,
    load_tasks,
    run_proc,
    write_json,
)

GOLD = EVAL_SUITE / "gold"
# Tasks whose gold scores 0 or 1 against itself from one evaluation to the next (f1001: 0, 1, 1 in three runs of the
# same gold file), so no answer passes reliably: left out of the scorable set
UNSTABLE_GOLD = {"f1001"}


async def score(jobs: list[dict], timeout: Optional[float] = None) -> dict[str, dict]:
    """Verdicts for [{"task", "result"}], keyed by task."""
    REFERENCE_DIR.mkdir(parents=True, exist_ok=True)
    jobs_file = REFERENCE_DIR / f"jobs_{abs(hash(json.dumps(jobs)))}.json"
    jobs_file.write_text(json.dumps(jobs))
    try:
        proc = await run_proc(
            [str(DATA_PYTHON), "-I", str(PKG_DIR / "score_tasks.py"), str(EVAL_SUITE), str(jobs_file)],
            cwd=EVAL_SUITE,
            timeout=timeout,
        )
    finally:
        jobs_file.unlink(missing_ok=True)
    verdicts = {}
    for line in proc.output.splitlines():
        if line.startswith("{"):
            entry = json.loads(line)
            verdicts[entry["task"]] = entry
    missing = [j["task"] for j in jobs if j["task"] not in verdicts]
    if missing:
        raise RuntimeError(f"score_tasks.py gave no verdict for {missing}: {proc.output[-1500:]}")
    return verdicts


def gold_file(task: str) -> Optional[Path]:
    folder = GOLD / task
    if not folder.is_dir():
        return None
    spec = {json.loads(line)["instance_id"]: json.loads(line) for line in open(GOLD / "spider2_eval.jsonl")}
    named = folder / spec[task]["evaluation"]["parameters"]["gold"]
    if named.exists():
        return named
    files = sorted(folder.glob("*.duckdb"))
    return files[0] if len(files) == 1 else None


async def reference(force: bool = False) -> dict:
    """The scorable and start_pass task sets (cached)."""
    out = REFERENCE_DIR / "reference.json"
    if out.exists() and not force:
        return json.loads(out.read_text())
    tasks = [t["instance_id"] for t in load_tasks()]
    gold_jobs = [{"task": t, "result": str(gold_file(t)) if gold_file(t) else None} for t in tasks]
    start_jobs = []
    for t in tasks:
        files = sorted((EXAMPLES / t).glob("*.duckdb"))
        start_jobs.append({"task": t, "result": str(files[0]) if files else None})
    gold = await score(gold_jobs)
    start = await score(start_jobs)
    not_scorable = {t: v["error"] or "gold does not match itself" for t, v in gold.items() if v["score"] != 1}
    not_scorable.update({t: "the evaluator's verdict on its gold against itself varies" for t in UNSTABLE_GOLD})
    ref = {
        "tasks": len(tasks),
        "scorable": sorted(t for t in tasks if t not in not_scorable),
        "not_scorable": not_scorable,
        "start_pass": sorted(t for t, v in start.items() if v["score"] == 1),
    }
    write_json(out, ref)
    return ref


def summarize(verdicts: dict[str, int], ref: dict, run_tasks: list[str]) -> dict:
    """The three headline numbers for one arm, plus the score on the tasks that were run."""
    passes = {t for t, s in verdicts.items() if s == 1}
    scorable, start_pass = set(ref["scorable"]), set(ref["start_pass"])
    return {
        "passes": sorted(passes),
        "official": f"{len(passes)}/{ref['tasks']}",
        "scorable": f"{len(passes & scorable)}/{len(scorable)}",
        "excluding_start_pass": f"{len(passes - start_pass)}/{ref['tasks'] - len(start_pass)}",
        "on_tasks_run": f"{len(passes & set(run_tasks))}/{len(run_tasks)}",
    }


def aliased_gold_dir() -> Path:
    """A gold folder for evaluate.py: symlinks to every gold file, plus the file names spider2_eval.jsonl expects."""
    out = REFERENCE_DIR / "gold_aliased"
    out.mkdir(parents=True, exist_ok=True)
    link = out / "spider2_eval.jsonl"
    if not link.exists():
        link.symlink_to(GOLD / "spider2_eval.jsonl")
    for line in open(GOLD / "spider2_eval.jsonl"):
        entry = json.loads(line)
        task = entry["instance_id"]
        if not (GOLD / task).is_dir():
            continue
        (out / task).mkdir(exist_ok=True)
        for f in (GOLD / task).iterdir():
            if not (out / task / f.name).exists():
                (out / task / f.name).symlink_to(f)
        named = out / task / entry["evaluation"]["parameters"]["gold"]
        real = gold_file(task)
        if not named.exists() and real is not None:
            named.symlink_to(real)
    return out


def write_metadata(submission: Path, answers: dict[str, Optional[str]]) -> None:
    """results_metadata.jsonl listing every task, so evaluate.py's denominator is the full task count."""
    submission.mkdir(parents=True, exist_ok=True)
    with open(submission / "results_metadata.jsonl", "w") as f:
        for task in load_tasks():
            tid = task["instance_id"]
            name = answers.get(tid) or "missing.duckdb"
            f.write(json.dumps({"instance_id": tid, "answer_type": "file", "answer_or_path": name}) + "\n")


async def official(submission: Path) -> dict:
    """Run evaluate.py on a submission folder and parse its final score line and the tasks it lists as passing."""
    gold = aliased_gold_dir()
    proc = await run_proc(
        [str(DATA_PYTHON), "-u", "evaluate.py", "--result_dir", str(submission), "--gold_dir", str(gold)],
        cwd=EVAL_SUITE,
    )
    (submission / "evaluate.log").write_text(proc.output)
    lines = proc.output.splitlines()
    score_line = next((line for line in reversed(lines) if re.fullmatch(r"[0-9.]+ \d+ \d+", line.strip())), None)
    tasks = {t["instance_id"] for t in load_tasks()}
    tail = proc.output[proc.output.rfind("100%") :] if "100%" in proc.output else proc.output
    passed = sorted(t for t in tasks if re.search(rf"^{re.escape(t)}$", tail, re.M))
    return {"score_line": score_line, "passes": passed, "returncode": proc.returncode}
