"""Write lenient_keys.tsv: the evaluated gold columns the lenient score may skip as unspecified surrogate keys

    python -m benchmarks.spider2_dbt.surrogate_keys      (data venv; rewrites benchmarks/spider2_dbt/lenient_keys.tsv)

A column is listed when it is an evaluated gold column whose non-NULL values are (at least 90%) opaque generated ids:
32-64 hex digits (md5 / sha) or UUIDs. Its decision is ``skip`` only when all of these hold, mechanically:

- generated: none of its values occurs in any VARCHAR column of the task's starting database, leaving out the task's
  evaluated tables (an id copied from the source data, even a hashed one, is data the solver can reproduce, not a key
  the model makes up; the nine start-pass databases already hold the gold tables themselves);
- no recipe: the column's description in the project's yml (the model entry of the evaluated table) does not say how
  it is built (no md5 / hash / sha / concat / combination / composite / generate_surrogate_key / ``||``), or there is
  no description. Naming the inputs ("based on account id and date") without the function is not a recipe.

Every other candidate is written with decision ``keep`` and the reason, so the list can be reviewed. The lenient score
skips a ``skip`` column only when everything else in the task matches (see lenient.py).
"""

import re
import sys
from pathlib import Path

import yaml

from benchmarks.spider2_dbt import lenient as L

HEX = re.compile(r"^[0-9a-f]{32,64}$", re.I)
UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.I)
RECIPE = re.compile(r"md5|hash|sha\d|sha-|concat|combination|combining|combined|composite|surrogate_key|\|\|", re.I)
COLUMNS = ["task", "table", "column", "kind", "values", "in_start_db", "description", "recipe", "decision", "reason"]


def descriptions(task: str) -> dict[str, dict[str, str]]:
    """model name -> column name (lowercased) -> description, from every yml under the project's models."""
    out: dict[str, dict[str, str]] = {}
    for f in (L.EXAMPLES / task).rglob("*.yml"):
        if "dbt_packages" in f.parts or "target" in f.parts:
            continue
        try:
            doc = yaml.safe_load(f.read_text())
        except Exception:
            continue
        for m in (doc or {}).get("models", []) or []:
            if isinstance(m, dict) and m.get("name"):
                cols = out.setdefault(m["name"], {})
                for c in m.get("columns", []) or []:
                    if isinstance(c, dict) and c.get("name"):
                        cols[str(c["name"]).lower()] = " ".join(str(c.get("description") or "").split())
    return out


def start_values(task: str, leave_out: set[str]) -> set[str]:
    import duckdb

    files = sorted((L.EXAMPLES / task).glob("*.duckdb"))
    if not files:
        return set()
    con = duckdb.connect(str(files[0]), read_only=True)
    values: set[str] = set()
    for schema, table, col in con.execute(
        "select table_schema, table_name, column_name from information_schema.columns where data_type = 'VARCHAR'"
    ).fetchall():
        if table in leave_out:
            continue
        try:
            values.update(
                r[0]
                for r in con.execute(f'select distinct "{col}" from "{schema}"."{table}"').fetchall()
                if r[0] is not None
            )
        except Exception:
            pass
    con.close()
    return values


def main() -> None:
    if Path(sys.prefix).resolve() != L.DATA_VENV.resolve():
        import os

        os.chdir(L.REPO_ROOT)
        os.execv(str(L.DATA_PYTHON), [str(L.DATA_PYTHON), "-m", "benchmarks.spider2_dbt.surrogate_keys"])
    specs = L.eval_specs()
    rows = []
    for task in L.all_tasks():
        spec = specs.get(task)
        gold = L.gold_file(task, spec) if spec else None
        if not gold or not spec.get("condition_tabs"):
            continue
        desc, start = None, None
        for tab, cols in zip(spec["condition_tabs"], spec["condition_cols"]):
            try:
                df, _ = L.load_table(gold, tab)
            except Exception:
                continue
            sel = df.iloc[:, cols] if cols else df
            for c in sel.columns:
                vals = [x for x in df[c].tolist() if isinstance(x, str)]
                if not vals:
                    continue
                kinds = ["uuid" if UUID.match(x) else "hex" if HEX.match(x) else None for x in vals]
                if sum(k is not None for k in kinds) < 0.9 * len(vals):
                    continue
                kind = max({"uuid", "hex"}, key=kinds.count)
                if desc is None:
                    desc, start = descriptions(task), start_values(task, set(spec["condition_tabs"]))
                found = sum(x in start for x in set(vals)) / len(set(vals))
                text = desc.get(tab, {}).get(c.lower(), "")
                recipe = bool(RECIPE.search(text))
                if found > 0:
                    decision, reason = "keep", f"{found:.0%} of its values are in the starting database (source data)"
                elif recipe:
                    decision, reason = "keep", "the yml description gives a recipe"
                else:
                    decision, reason = "skip", "generated opaque id, no recipe in the yml description"
                rows.append(
                    [
                        task,
                        tab,
                        c,
                        kind,
                        str(len(vals)),
                        f"{found:.2f}",
                        text.replace("\t", " ") or "(none)",
                        "y" if recipe else "n",
                        decision,
                        reason,
                    ]
                )
    lines = ["\t".join(COLUMNS)] + ["\t".join(r) for r in rows]
    (L.PKG_DIR / "lenient_keys.tsv").write_text("\n".join(lines) + "\n")
    for r in rows:
        print(f"{r[8]:<5} {r[0]}.{r[1]}.{r[2]} ({r[3]}, in start db {r[5]}): {r[9]} | {r[6][:120]}")


if __name__ == "__main__":
    main()
