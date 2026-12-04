"""Paths, task list, environment and subprocess helpers shared by the Spider2-dbt runner's modules."""

import asyncio
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from dotenv import dotenv_values

REPO_ROOT = Path(__file__).resolve().parents[2]
PKG_DIR = Path(__file__).resolve().parent
DATA = REPO_ROOT / "data" / "spider2_dbt"
SPIDER2_DBT = DATA / "Spider2" / "spider2-dbt"
EXAMPLES = SPIDER2_DBT / "examples"
EVAL_SUITE = SPIDER2_DBT / "evaluation_suite"
DATA_VENV = DATA / "venv"
DBT = DATA_VENV / "bin" / "dbt"
DATA_PYTHON = DATA_VENV / "bin" / "python"
PREP_DIR = DATA / "prep"
RUNS_DIR = DATA / "runs"
WORK_DIR = DATA / "work"
SUBMISSIONS_DIR = DATA / "submissions"
REFERENCE_DIR = DATA / "reference"

ENV = dotenv_values(REPO_ROOT / ".env")


def load_tasks() -> list[dict]:
    """The 68 tasks of examples/spider2-dbt.jsonl, in file order: {"instance_id", "instruction", "type"}."""
    with open(EXAMPLES / "spider2-dbt.jsonl") as f:
        return [json.loads(line) for line in f if line.strip()]


def pg_env() -> dict[str, str]:
    """libpq variables for the local Postgres of the repo's .env (values are passed on, never printed)."""
    return {
        "PGHOST": ENV.get("BASEJUMP_LOCAL_DB_HOST") or "localhost",
        "PGPORT": ENV.get("BASEJUMP_LOCAL_DB_PORT") or "5432",
        "PGUSER": ENV.get("BASEJUMP_LOCAL_DB_USER") or "",
        "PGPASSWORD": ENV.get("BASEJUMP_LOCAL_DB_PASSWORD") or "",
    }


@dataclass
class Proc:
    returncode: Optional[int]
    output: str
    seconds: float
    timed_out: bool = False


async def run_proc(cmd: list[str], cwd: Path, env: Optional[dict] = None, timeout: Optional[float] = None) -> Proc:
    """Run a command, stdout and stderr together, killing it after timeout seconds."""
    start = time.monotonic()
    proc = await asyncio.create_subprocess_exec(
        *cmd,
        cwd=str(cwd),
        env={**os.environ, **(env or {})},
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        out, _ = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError:
        proc.kill()
        out, _ = await proc.communicate()
        return Proc(None, out.decode(errors="replace"), time.monotonic() - start, timed_out=True)
    return Proc(proc.returncode, out.decode(errors="replace"), time.monotonic() - start)


DBT_ENV = {"DBT_SEND_ANONYMOUS_USAGE_STATS": "false", "DBT_USE_COLORS": "false", "DBT_PARTIAL_PARSE": "false"}


async def run_dbt(args: list[str], project: Path, timeout: Optional[float] = None) -> Proc:
    """The data venv's dbt (dbt-core 1.9, dbt-duckdb 1.9, duckdb 1.1.3) on a project with its own profiles.yml."""
    return await run_proc([str(DBT), *args, "--profiles-dir", "."], cwd=project, env=DBT_ENV, timeout=timeout)


async def run_duck(args: list[str], timeout: Optional[float] = None) -> dict:
    """Run duck.py in the data venv and parse its JSON output."""
    proc = await run_proc(
        [str(DATA_PYTHON), "-I", str(PKG_DIR / "duck.py"), *args], cwd=DATA, env=pg_env(), timeout=timeout
    )
    if proc.returncode != 0:
        raise RuntimeError(f"duck.py {args[0]} failed: {proc.output[-1500:]}")
    return json.loads(proc.output.strip().splitlines()[-1])


def duckdb_file(project: Path) -> Optional[str]:
    """The name of the task's .duckdb file in a project folder, if it has one."""
    files = sorted(f.name for f in project.iterdir() if f.suffix == ".duckdb")
    return files[0] if files else None


HTTP_STATS: dict[str, dict[str, int]] = {}


def install_http_counter() -> None:
    """Count every model API request by endpoint kind and HTTP status, retries included (429s are rate limits).

    Wraps httpx.AsyncClient.send, which the openai SDK uses for both arms (and llama-index's OpenAI and embedding
    classes through it). Requests are attributed to the run, not to a task.
    """
    import httpx

    if getattr(httpx.AsyncClient.send, "_counted", False):
        return
    original = httpx.AsyncClient.send

    async def send(self, request, *args, **kwargs):
        path = request.url.path
        kind = next((k for k in ("responses", "chat/completions", "embeddings") if path.rstrip("/").endswith(k)), None)
        response = await original(self, request, *args, **kwargs)
        if kind:
            bucket = HTTP_STATS.setdefault(kind, {})
            bucket[str(response.status_code)] = bucket.get(str(response.status_code), 0) + 1
        return response

    send._counted = True  # type: ignore[attr-defined]
    httpx.AsyncClient.send = send  # type: ignore[method-assign]


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1, default=str))
    tmp.replace(path)
