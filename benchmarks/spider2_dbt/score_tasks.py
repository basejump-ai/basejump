"""Score result DuckDB files with the Spider2-dbt evaluator's own duckdb_match, one verdict per task.

Runs in the data venv (data/spider2_dbt/venv), which has the evaluator's dependencies, as
``python -I score_tasks.py <evaluation_suite> <jobs.json>``. jobs.json is a list of {"task", "result"} (result: path of
the result .duckdb, or null). Prints one JSON object per task: {"task", "score", "gold", "error"}.

The gold file is the one spider2_eval.jsonl names. Three tasks (social_media001, xero_new001, xero_new002) name a
file that is not in their gold folder; when the folder holds exactly one .duckdb, that file is used (the alias fix).
Tasks without a gold folder or file score 0 with an error, as does a missing result file, so the official
denominator stays the number of tasks scored.
"""

import json
import os
import sys


def main() -> None:
    suite, jobs_path = sys.argv[1], sys.argv[2]
    sys.path.insert(0, suite)
    from eval_utils import duckdb_match  # type: ignore[import-not-found]  # noqa: E402  (the evaluator's module)

    gold_dir = os.path.join(suite, "gold")
    specs = {}
    with open(os.path.join(gold_dir, "spider2_eval.jsonl")) as f:
        for line in f:
            if line.strip():
                entry = json.loads(line)
                specs[entry["instance_id"]] = entry["evaluation"]
    with open(jobs_path) as f:
        jobs = json.load(f)
    for job in jobs:
        task, result = job["task"], job["result"]
        out: dict = {"task": task, "score": 0, "gold": None, "error": None}
        spec = specs.get(task)
        folder = os.path.join(gold_dir, task)
        if spec is None:
            out["error"] = "no evaluation entry"
        elif not os.path.isdir(folder):
            out["error"] = "no gold folder"
        else:
            params = dict(spec["parameters"])
            gold: str | None = os.path.join(folder, params["gold"])
            if not os.path.exists(str(gold)):
                files = sorted(f for f in os.listdir(folder) if f.endswith(".duckdb"))
                gold = os.path.join(folder, files[0]) if len(files) == 1 else None
            out["gold"] = os.path.relpath(gold, gold_dir) if gold else None
            if gold is None:
                out["error"] = "no gold file"
            elif not result or not os.path.exists(result):
                out["error"] = "no result file"
            else:
                params["gold"] = gold
                try:
                    out["score"] = int(duckdb_match(result, **params))
                except Exception as e:  # evaluate.py scores an exception as 0 too
                    out["error"] = f"{type(e).__name__}: {str(e)[:300]}"
        print(json.dumps(out), flush=True)


if __name__ == "__main__":
    main()
