"""Spider2-dbt: the Basejump agent (harness) against the same model called directly (baseline).

Both arms get the same task brief and the same outer loop: the solver answers with complete files, the runner writes
them into the task's work folder, runs `dbt run` on DuckDB and sends the errors back, for up to --max-rounds rounds.
Then the work folder's .duckdb is copied into a submission folder in the evaluator's layout and scored. See README.md.

Run from the repo root:

    .venv/bin/python -m benchmarks.spider2_dbt.run_benchmark --arm both --run-name <name>
    .venv/bin/python -m benchmarks.spider2_dbt.run_benchmark --score-only data/spider2_dbt/runs/<name>.jsonl
"""

import argparse
import asyncio
import importlib.metadata
import json
import shutil
import subprocess
import time
import traceback
from typing import Any, Optional
from datetime import datetime, timezone
from pathlib import Path

from benchmarks.spider2_dbt import prompts, scoring
from benchmarks.spider2_dbt.common import (
    HTTP_STATS,
    RUNS_DIR,
    SUBMISSIONS_DIR,
    WORK_DIR,
    install_http_counter,
    load_tasks,
    write_json,
)
from benchmarks.spider2_dbt.models import (
    GPT6_ASTRA,
    DirectModel,
    ModelConfig,
    default_deployment,
    resource_for,
)
from benchmarks.spider2_dbt.prepare import dbt_run, make_work_folder, prepare_mirror, prepare_task
from benchmarks.spider2_dbt.sqlground_check import SqlGroundStep
from benchmarks.spider2_dbt.sqlground_check import feedback_text as sqlground_feedback

ARMS = ("harness", "baseline", "sqlground", "replay")
# The arms --arm both and --arm all run
BOTH = ["harness", "baseline"]
ALL = ["harness", "baseline", "sqlground"]


def sql_ground_build() -> str:
    """Which sql-ground the venv has: its version, and the editable path when installed from a local checkout."""
    try:
        dist = importlib.metadata.distribution("sql-ground")
    except importlib.metadata.PackageNotFoundError:
        return "not installed"
    direct = dist.read_text("direct_url.json")
    url = json.loads(direct).get("url") if direct else None
    commit = ""
    if url and url.startswith("file://"):
        proc = subprocess.run(
            ["git", "-C", url.removeprefix("file://"), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
        )
        commit = f" at {proc.stdout.strip()}" if proc.returncode == 0 else ""
    try:
        sqlglot = f", sqlglot {importlib.metadata.version('sqlglot')}"
    except importlib.metadata.PackageNotFoundError:
        sqlglot = ""
    return f"{dist.version}" + (f" from {url}{commit}" if url else "") + sqlglot


def core_commit() -> str:
    """The repo commit the run's basejump-core is at (it is installed editable from basejump-core/), with "+dirty"
    when basejump-core/ has uncommitted changes."""
    from benchmarks.spider2_dbt.common import REPO_ROOT

    head = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True
    )
    last = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "log", "-1", "--format=%h", "--", "basejump-core"],
        capture_output=True,
        text=True,
    )
    dirty = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--", "basejump-core"], capture_output=True, text=True
    )
    return f"HEAD {head.stdout.strip()}, last basejump-core change {last.stdout.strip()}" + (
        " +dirty" if dirty.stdout.strip() else ""
    )


def token_totals(calls: list[dict]) -> dict:
    out: dict = {}
    for call in calls:
        role = call.get("role", "large")
        bucket = out.setdefault(role, {"calls": 0, "input": 0, "output": 0, "cached": 0, "reasoning": 0})
        bucket["calls"] += 1
        for key in ("input", "output", "cached", "reasoning"):
            bucket[key] += call.get(key) or 0
    return out


def compact_run(summary: dict, limit: int = 600) -> dict:
    return {
        "ok": len(summary.get("ok") or []),
        "error": {k: prompts.trim(v, limit) for k, v in (summary.get("error") or {}).items()},
        "skipped": summary.get("skipped") or [],
        "fatal": prompts.trim(summary["fatal"], 1500) if summary.get("fatal") else None,
        "timed_out": summary.get("timed_out", False),
    }


class Runner:
    def __init__(self, args: argparse.Namespace, config: ModelConfig):
        self.args = args
        self.config = config
        self.run_file = RUNS_DIR / f"{args.run_name}.jsonl"
        self.prep_locks: dict[str, asyncio.Lock] = {}
        self.index_lock = asyncio.Lock()
        self.write_lock = asyncio.Lock()
        self.harness_env: Any = None
        self.prep_seconds: dict[str, float] = {}

    async def prep(self, task: str) -> dict:
        lock = self.prep_locks.setdefault(task, asyncio.Lock())
        async with lock:
            start = time.monotonic()
            record = await prepare_task(task, timeout=self.args.dbt_timeout)
            self.prep_seconds.setdefault(task, round(time.monotonic() - start, 1))
            return record

    async def write_line(self, line: dict) -> None:
        async with self.write_lock:
            self.run_file.parent.mkdir(parents=True, exist_ok=True)
            with open(self.run_file, "a") as f:
                f.write(json.dumps(line, default=str) + "\n")

    async def run_task(self, task: dict, arm: str) -> dict:
        tid = task["instance_id"]
        line: dict = {
            "task": tid,
            "arm": arm,
            "run": self.args.run_name,
            "model": self.config.model if arm != "replay" else "none (replay)",
            "deployment": self.config.deployment if arm != "replay" else None,
            "plumbing": self.args.plumbing,
            "started": datetime.now(timezone.utc).isoformat(),
            "exception": None,
        }
        t0 = time.monotonic()
        try:
            record = await self.prep(tid)
            # Preparation is cached on disk: the time it took when it was built, and what this run spent on it
            line["prep_seconds_when_built"] = record.get("prep_seconds")
            prep_seconds = self.prep_seconds[tid]
            missing = [m["name"] for m in record["missing_models"]]
            line["missing_models"] = missing
            work = make_work_folder(tid, record, WORK_DIR / self.args.run_name / arm / tid)
            logs = WORK_DIR / self.args.run_name / arm / f"{tid}.rounds"
            if logs.exists():
                shutil.rmtree(logs)
            logs.mkdir(parents=True)
            brief = prompts.task_brief(task, record)
            system = prompts.system_prompt(arm, order_by_hint=self.args.order_by_hint)
            solver: Any
            ground: Optional[SqlGroundStep] = None
            if arm == "replay":
                first = brief
                solver = ReplaySolver(Path(self.args.replay), tid)
            elif arm in ("baseline", "sqlground"):
                # The sqlground arm is the baseline, plus the sql-ground check after each round's dbt run
                pack, pack_info = prompts.context_pack(record, work, self.args.context_budget)
                line["context_pack"] = pack_info
                first = brief + "\n\n" + pack
                solver = BaselineSolver(self.config, system)
                if arm == "sqlground":
                    ground = SqlGroundStep(record, self.args.sqlground_timeout)
            else:
                from benchmarks.spider2_dbt import harness

                t_mirror = time.monotonic()
                mirror = await prepare_mirror(tid, record, self.args.mirror_row_cap)
                async with self.index_lock:
                    conn = await harness.ensure_connection(self.harness_env, tid, record, mirror)
                line["mirror"] = {
                    "db": mirror["db"],
                    "loaded": mirror["report"].get("loaded"),
                    "skipped": mirror["report"].get("skipped"),
                    "capped": mirror["report"].get("capped"),
                    "manifest_relations_rewritten": mirror.get("manifest_relations_rewritten"),
                }
                line["connection"] = {k: v for k, v in conn.items() if k != "key"}
                prep_seconds += round(time.monotonic() - t_mirror, 1)
                first = brief
                mode = self.args.harness_pack
                if mode == "off":
                    line["context_pack"] = {"mode": "off", "included": "off", "tokens": 0}
                else:
                    # The baseline's pack, same builder and budget: in the system prompt after the tool instructions
                    # (system) or after the brief like the baseline (user); what did not fit is named, for the tools
                    pack, pack_info = prompts.context_pack(record, work, self.args.context_budget)
                    where = "below" if mode == "system" else "in the task message"
                    system += "\n" + prompts.harness_pack_note(pack_info, where)
                    if mode == "system":
                        system += "\n\n" + pack
                    else:
                        first = brief + "\n\n" + pack
                    included = "truncated" if pack_info["truncated"] else "whole"
                    line["context_pack"] = {**pack_info, "mode": mode, "included": included}
                solver = harness.HarnessSolver(
                    env=self.harness_env,
                    conn_id=conn["conn_id"],
                    system=system,
                    max_tool_calls=self.args.max_tool_calls,
                    sql_checks=self.args.harness_checks,
                )
            (logs / "system.md").write_text(system)
            line["prep_seconds"] = prep_seconds
            line["brief_tokens"] = prompts.count_tokens(first)
            t_solve = time.monotonic()
            rounds = []
            files_written: list[str] = []
            prompt = first
            summary: dict = {}
            for round_no in range(1, self.args.max_rounds + 1):
                (logs / f"round{round_no}_prompt.md").write_text(prompt)
                error = None
                t_round = time.monotonic()
                try:
                    answer = await solver.ask(prompt, round_no)
                except Exception as e:
                    error = f"{type(e).__name__}: {str(e)[:500]}"
                    answer = ""
                    solver.note_failed_round(prompts.NO_ANSWER)
                llm_seconds = round(time.monotonic() - t_round, 1)
                (logs / f"round{round_no}_answer.md").write_text(answer or f"(error) {error}")
                files = prompts.parse_files(answer)
                written, refused = prompts.write_files(work, files)
                files_written += [f for f in written if f not in files_written]
                t_dbt = time.monotonic()
                summary, output = await dbt_run(work, self.args.dbt_timeout)
                (logs / f"round{round_no}_dbt.log").write_text(output)
                produced = prompts.missing_produced(missing, summary)
                clean = not summary["error"] and not summary["fatal"] and not summary["timed_out"]
                rounds.append(
                    {
                        "round": round_no,
                        "error": error,
                        "answer_chars": len(answer),
                        "files_written": written,
                        "files_refused": refused,
                        "llm_seconds": llm_seconds,
                        "dbt_seconds": round(time.monotonic() - t_dbt, 1),
                        "dbt": compact_run(summary),
                        "missing_produced": produced,
                    }
                )
                extra = ""
                if ground is not None:
                    check, fed = await ground.after_round(work, files_written, summary)
                    # Findings of the last round are recorded but reach no model (no extra call is made)
                    check["sent"] = bool(fed) and round_no < self.args.max_rounds
                    rounds[-1]["sqlground"] = check
                    write_json(logs / f"round{round_no}_sqlground.json", check)
                    if fed:
                        # A round with sql-ground findings is not finished, like a round with dbt errors
                        clean = False
                        extra = sqlground_feedback(fed, self.args.feedback_chars)
                if clean and produced is not False and written:
                    break
                if round_no < self.args.max_rounds:
                    prompt = prompts.feedback(summary, missing, written, refused, self.args.feedback_chars, extra)
                    if error:
                        prompt = f"Your previous attempt ended without an answer ({error}).\n\n" + prompt
            line["solve_seconds"] = round(time.monotonic() - t_solve, 1)
            line["rounds_used"] = len(rounds)
            line["rounds"] = rounds
            line["files_written"] = files_written
            line["all_missing_produced"] = prompts.missing_produced(missing, summary)
            line["final_dbt_clean"] = bool(summary) and not summary["error"] and not summary["fatal"]
            if ground is not None:
                checks = [r["sqlground"] for r in rounds if "sqlground" in r]
                fed_types: dict[str, int] = {}
                for c in checks:
                    if c["sent"]:
                        for k, v in c["fed_back_by_type"].items():
                            fed_types[k] = fed_types.get(k, 0) + v
                line["sqlground"] = {
                    "calibration": ground.calibration,
                    "rounds_with_feedback_sent": sum(1 for c in checks if c["sent"]),
                    "fed_back_by_type": fed_types,
                    "blocking_left_at_end": len(ground.last_fed),
                    # Calibration included (it runs within the first round's check)
                    "seconds": round(sum(c["seconds"] for c in checks), 1),
                }
            calls = solver.calls
            line["llm_calls"] = len(calls)
            line["tokens"] = token_totals(calls)
            if arm == "harness":
                from benchmarks.spider2_dbt import harness

                line["tokens"]["embeddings"] = {
                    "chat_tokens": solver.embedding_tokens,
                    "index_tokens": 0 if conn.get("reused") else conn.get("index_embedding_tokens"),
                    "index_calls": 0 if conn.get("reused") else conn.get("index_embedding_calls"),
                }
                line["tool_trace"] = harness.trace_summary(solver.trace)
                write_json(logs / "trace.json", solver.trace)
            # The submission: the work folder's database, whatever state it is in
            db_file = record.get("duckdb_file")
            if db_file and (work / db_file).exists():
                dest = SUBMISSIONS_DIR / self.args.run_name / arm / tid / db_file
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(work / db_file, dest)
                line["submission"] = str(dest)
            else:
                line["submission"] = None
        except Exception as e:
            line["exception"] = f"{type(e).__name__}: {e}"
            line["traceback"] = traceback.format_exc()[-3000:]
        line["wall_seconds"] = round(time.monotonic() - t0, 1)
        await self.write_line(line)
        status = (
            "EXC " + line["exception"][:200]
            if line["exception"]
            else (
                f"rounds {line.get('rounds_used')} clean {line.get('final_dbt_clean')} "
                f"produced {line.get('all_missing_produced')}"
            )
        )
        print(f"[{arm}] {tid}: {status} ({line['wall_seconds']}s)", flush=True)
        return line

    async def prepare_only(self, tasks: list[dict], arms: list[str]) -> None:
        """Build every task's preparation (and for the harness its mirror and indexed connection), no model calls."""
        out = RUNS_DIR / "prepare_only.jsonl"
        semaphore = asyncio.Semaphore(self.args.concurrency)

        async def one(task: dict) -> None:
            tid = task["instance_id"]
            async with semaphore:
                entry: dict = {"task": tid, "exception": None}
                t0 = time.monotonic()
                try:
                    record = await self.prep(tid)
                    run = record["build"]["run"] or {}
                    entry.update(
                        prep_seconds_when_built=record.get("prep_seconds"),
                        missing=len(record["missing_models"]),
                        unparsable_yml=len(record["unparsable_yml"]),
                        deps_rc=record["deps"] and record["deps"]["rc"],
                        built=len(run.get("ok") or []),
                        failed=len(run.get("error") or {}),
                        fatal=bool(run.get("fatal")),
                        tables=len(record["schema"]["tables"]),
                    )
                    if "harness" in arms:
                        from benchmarks.spider2_dbt import harness

                        t1 = time.monotonic()
                        mirror = await prepare_mirror(tid, record, self.args.mirror_row_cap)
                        entry["mirror_seconds"] = round(time.monotonic() - t1, 1)
                        entry["mirror"] = {
                            k: mirror["report"].get(k) for k in ("loaded", "skipped", "capped", "error")
                        }
                        async with self.index_lock:
                            conn = await harness.ensure_connection(self.harness_env, tid, record, mirror)
                        entry["index"] = {k: conn.get(k) for k in ("tables_indexed", "has_dbt_code", "seconds")}
                except Exception as e:
                    entry["exception"] = f"{type(e).__name__}: {str(e)[:500]}"
                entry["seconds"] = round(time.monotonic() - t0, 1)
                with open(out, "a") as f:
                    f.write(json.dumps(entry, default=str) + "\n")
                print(json.dumps(entry, default=str)[:400], flush=True)

        if "harness" in arms:
            from benchmarks.spider2_dbt import harness

            async with harness.HarnessSession(self.config) as env:
                self.harness_env = env
                await asyncio.gather(*(one(t) for t in tasks))
        else:
            await asyncio.gather(*(one(t) for t in tasks))

    async def run(self, tasks: list[dict], arms: list[str]) -> None:
        done = set()
        if self.run_file.exists():
            for raw in self.run_file.read_text().splitlines():
                if raw.strip():
                    entry = json.loads(raw)
                    done.add((entry["task"], entry["arm"]))
        jobs = [(t, a) for t in tasks for a in arms if (t["instance_id"], a) not in done]
        print(f"{len(jobs)} task/arm pairs to run ({len(done)} already in {self.run_file})", flush=True)
        meta = self.run_file.with_suffix(".meta.json")
        if not meta.exists():
            write_json(
                meta,
                {
                    "run": self.args.run_name,
                    "started": datetime.now(timezone.utc).isoformat(),
                    "model": self.config.__dict__,
                    "plumbing": self.args.plumbing,
                    "sql_ground": sql_ground_build(),
                    "basejump_core": importlib.metadata.version("basejump-core"),
                    "basejump_core_commit": core_commit(),
                    "harness_mode": (
                        {"sql_checks": self.args.harness_checks, "pack": self.args.harness_pack}
                        if "harness" in arms
                        else None
                    ),
                    "args": {k: v for k, v in vars(self.args).items()},
                },
            )
        semaphore = asyncio.Semaphore(self.args.concurrency)

        async def one(task, arm):
            async with semaphore:
                return await self.run_task(task, arm)

        if "harness" in arms and jobs:
            from benchmarks.spider2_dbt import harness

            async with harness.HarnessSession(self.config) as env:
                self.harness_env = env
                await asyncio.gather(*(one(t, a) for t, a in jobs))
        else:
            await asyncio.gather(*(one(t, a) for t, a in jobs))


class ReplaySolver:
    """A fixed answer per round, read from <dir>/<task>.md (round 1) and <dir>/<task>.round<N>.md: checks the
    write-files -> dbt run -> submission -> evaluate path with a known answer, no model involved."""

    calls: list[dict] = []

    def __init__(self, folder: Path, task: str):
        self.folder = folder
        self.task = task

    async def ask(self, prompt: str, round_no: int) -> str:
        path = self.folder / (f"{self.task}.md" if round_no == 1 else f"{self.task}.round{round_no}.md")
        return path.read_text() if path.exists() else ""

    def note_failed_round(self, text: str) -> None:
        return None


class BaselineSolver:
    """The baseline: the conversation so far sent to the model directly, one call per round."""

    def __init__(self, config: ModelConfig, system: str):
        self.model = DirectModel(config)
        self.messages: list[dict] = [{"role": "system", "content": system}]

    @property
    def calls(self) -> list[dict]:
        return [{**c, "role": "large"} for c in self.model.calls]

    async def ask(self, prompt: str, round_no: int) -> str:
        self.messages.append({"role": "user", "content": prompt})
        answer = await self.model.chat(self.messages)
        self.messages.append({"role": "assistant", "content": answer})
        return answer

    def note_failed_round(self, text: str) -> None:
        self.messages.append({"role": "assistant", "content": text})


async def score_run(run_file: Path, official: bool) -> dict:
    """Score every arm of a run file, add each line's verdict, and write <run>.scores.json."""
    lines = [json.loads(raw) for raw in run_file.read_text().splitlines() if raw.strip()]
    ref = await scoring.reference()
    results: dict = {"run": run_file.stem, "reference": {k: ref[k] for k in ("tasks", "not_scorable")}}
    for arm in ARMS:
        arm_lines = [entry for entry in lines if entry["arm"] == arm]
        if not arm_lines:
            continue
        jobs = [{"task": entry["task"], "result": entry.get("submission")} for entry in arm_lines]
        verdicts = await scoring.score(jobs)
        for entry in arm_lines:
            entry["verdict"] = verdicts[entry["task"]]
        scores = {t: v["score"] for t, v in verdicts.items()}
        results[arm] = scoring.summarize(scores, ref, [entry["task"] for entry in arm_lines])
        results[arm]["models"] = sorted({entry["model"] for entry in arm_lines})
        if official:
            submission = SUBMISSIONS_DIR / run_file.stem / arm
            answers: dict[str, Optional[str]] = {
                entry["task"]: Path(entry["submission"]).name for entry in arm_lines if entry.get("submission")
            }
            scoring.write_metadata(submission, answers)
            results[arm]["evaluate_py"] = await scoring.official(submission)
    tmp = run_file.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(entry, default=str) + "\n" for entry in lines))
    tmp.replace(run_file)
    write_json(run_file.with_suffix(".scores.json"), results)
    return results


def print_scores(results: dict) -> None:
    for arm in ARMS:
        if arm not in results:
            continue
        r = results[arm]
        print(
            f"{arm:9s} models {','.join(r['models'])}: official {r['official']} | scorable {r['scorable']} | "
            f"excluding the start passes {r['excluding_start_pass']} | on the tasks run {r['on_tasks_run']}"
        )
        print(f"          passes: {', '.join(r['passes']) or '-'}")
        if "evaluate_py" in r:
            print(f"          evaluate.py: {r['evaluate_py']['score_line']} passes {r['evaluate_py']['passes']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--arm",
        choices=["harness", "baseline", "sqlground", "both", "all", "replay"],
        default="both",
        help="both: harness and baseline; all: harness, baseline and sqlground",
    )
    parser.add_argument("--replay", default=None, help="With --arm replay: folder of answer files <task>.md")
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--tasks", default=None, help="Comma-separated task ids")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N tasks (after --tasks)")
    parser.add_argument("--concurrency", type=int, default=6, help="Task/arm pairs solved in parallel")
    parser.add_argument("--model", default=GPT6_ASTRA, help="The model of both arms (an AIModelSchema value)")
    parser.add_argument("--deployment", default=None, help="Azure deployment name (default: per model)")
    parser.add_argument("--plumbing", action="store_true", help="Label the run as a plumbing run, not a result")
    parser.add_argument("--max-rounds", type=int, default=3)
    parser.add_argument("--max-tool-calls", type=int, default=30, help="Harness tool-call limit per round")
    parser.add_argument(
        "--harness-checks",
        choices=["none", "sql_ground", "full"],
        default="full",
        help="The harness agent's SQL checks (DataChatAgent sql_checks)",
    )
    parser.add_argument(
        "--harness-pack",
        choices=["system", "user", "off"],
        default="system",
        help="Where the harness gets the baseline's context pack: its system prompt, the round 1 message, or not",
    )
    parser.add_argument("--max-output-tokens", type=int, default=32000, help="Both arms; also the floor for tools")
    parser.add_argument("--llm-timeout", type=float, default=600, help="Seconds per model call, both arms")
    parser.add_argument("--context-budget", type=int, default=60000, help="Baseline context pack, in tokens")
    parser.add_argument("--feedback-chars", type=int, default=8000, help="Cap on the dbt feedback per round")
    parser.add_argument(
        "--sqlground-timeout", type=float, default=600, help="Seconds per sql-ground check (sqlground arm)"
    )
    parser.add_argument("--dbt-timeout", type=float, default=900, help="Seconds per dbt command")
    parser.add_argument("--mirror-row-cap", type=int, default=2_000_000, help="Rows per table in the Postgres mirror")
    parser.add_argument(
        "--order-by-hint",
        action="store_true",
        help="Tell the harness agent not to use ORDER BY in run_sql (for sql-ground builds without the ORDER BY fix)",
    )
    parser.add_argument("--score-only", default=None, help="Score a saved run file and print the summary")
    parser.add_argument("--official", action="store_true", help="Also run the official evaluate.py when scoring")
    parser.add_argument("--no-score", action="store_true", help="Do not score after running")
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="Only build the cached preparation (and the harness's mirror and index); log to runs/prepare_only.jsonl",
    )
    args = parser.parse_args()

    if args.score_only:
        print_scores(asyncio.run(score_run(Path(args.score_only), args.official)))
        return
    if not args.run_name and not args.prepare_only:
        parser.error("--run-name is required unless --score-only or --prepare-only is given")
    tasks = load_tasks()
    if args.tasks:
        wanted = [t.strip() for t in args.tasks.split(",") if t.strip()]
        by_id = {t["instance_id"]: t for t in tasks}
        unknown = [t for t in wanted if t not in by_id]
        if unknown:
            parser.error(f"unknown tasks: {unknown}")
        tasks = [by_id[t] for t in wanted]
    if args.limit:
        tasks = tasks[: args.limit]
    arms = {"both": BOTH, "all": ALL}.get(args.arm, [args.arm])
    config = ModelConfig(
        model=args.model,
        deployment=args.deployment or default_deployment(args.model),
        max_output_tokens=args.max_output_tokens,
        timeout=args.llm_timeout,
        resource=resource_for(args.model),
    )
    if args.model != GPT6_ASTRA and not args.plumbing:
        parser.error("models other than gpt-6-astra are for plumbing runs only: add --plumbing")
    print(f"model {config.label()}{' [PLUMBING RUN]' if args.plumbing else ''}; sql-ground {sql_ground_build()}")
    runner = Runner(args, config)
    if args.prepare_only:
        asyncio.run(runner.prepare_only(tasks, arms))
        return
    install_http_counter()
    t0 = time.monotonic()
    asyncio.run(runner.run(tasks, arms))
    # Model API requests of this invocation by endpoint and status (429: rate limited), appended per invocation
    http = {"finished": datetime.now(timezone.utc).isoformat(), "seconds": round(time.monotonic() - t0, 1)}
    http.update({"concurrency": args.concurrency, "requests": HTTP_STATS})
    with open(runner.run_file.with_suffix(".http.jsonl"), "a") as f:
        f.write(json.dumps(http) + "\n")
    print("model API requests by status:", json.dumps(HTTP_STATS))
    if not args.no_score:
        print_scores(asyncio.run(score_run(runner.run_file, args.official)))


if __name__ == "__main__":
    main()
