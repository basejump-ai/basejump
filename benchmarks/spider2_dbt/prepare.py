"""Per-task preparation, cached under data/spider2_dbt/prep/<task>/ so both arms start from byte-identical state.

Shared by both arms (prepare_task):

1. project/   a copy of examples/<task>/ (never modified afterwards), with `dbt deps` run when packages.yml declares
              packages and dbt_packages/ is missing or has an empty package folder
2. analysis   the missing models (declared in a models .yml with no .sql), with their yml spec; a text fallback for
              yml files that do not parse; the file tree, dbt_project.yml, sources and macro signatures
3. build      in scratch/ (a throwaway copy): `dbt seed` when the project has seed files, then `dbt run`, disabling
              (renaming to .sql.disabled) every model that refs a model that does not exist until the project
              compiles, so the missing models and their descendants are left out. The resulting .duckdb is
              built/<file>.duckdb, the starting database of every work folder, and the per-model outcome is the
              baseline build state both arms are told about. target/manifest.json (v12, with compiled code) is kept.

Harness arm only (prepare_mirror): built/<file>.duckdb is copied into Postgres database spider2_<task> (a read-only
mirror for the agent to explore, tables over the row cap cut to their first rows), and the manifest's database names
are rewritten from the DuckDB catalog to spider2_<task> so Basejump's dbt overlay matches its relations.
"""

import hashlib
import json
import re
import shutil
import time
from pathlib import Path
from typing import Optional

import yaml  # type: ignore[import-untyped]

from benchmarks.spider2_dbt.common import (
    EXAMPLES,
    PREP_DIR,
    duckdb_file,
    run_dbt,
    run_duck,
    write_json,
)

# Bump when the cached preparation's content changes, so old caches are rebuilt
PREP_VERSION = 3
SKIP_DIRS = {"target", "logs", "dbt_packages", "dbt_modules", "__pycache__", ".git"}
MAX_DISABLE_ROUNDS = 60


# ---------------------------------------------------------------------------------------------------------------------
# Project analysis


def load_yaml(path: Path):
    try:
        return yaml.safe_load(path.read_text(errors="replace")) or {}
    except Exception as e:
        return {"__error__": str(e).splitlines()[0][:200]}


def project_config(project: Path) -> dict:
    config = load_yaml(project / "dbt_project.yml")
    return config if isinstance(config, dict) else {}


def walk(base: Path, suffixes: tuple[str, ...]):
    if not base.is_dir():
        return
    for path in sorted(base.rglob("*")):
        if path.is_file() and path.suffix in suffixes and not (set(path.relative_to(base).parts) & SKIP_DIRS):
            yield path


def model_entries_from_text(text: str) -> list[tuple[str, str]]:
    """The (name, text) of each model entry of a models yml that yaml cannot parse, by indentation."""
    lines = text.splitlines()
    entries: list[tuple[str, str]] = []
    in_models = False
    indent: Optional[int] = None
    current: list[str] = []
    name = None
    for line in lines:
        if re.match(r"^\S", line):
            in_models = line.rstrip().startswith("models:")
            if current and name:
                entries.append((name, "\n".join(current)))
            current, name = [], None
            continue
        if not in_models:
            continue
        m = re.match(r"^(\s*)-\s+name:\s*['\"]?([\w.]+)", line)
        if m and (indent is None or len(m.group(1)) == indent):
            indent = len(m.group(1))
            if current and name:
                entries.append((name, "\n".join(current)))
            current, name = [line], m.group(2)
        elif name:
            current.append(line)
    if current and name:
        entries.append((name, "\n".join(current)))
    return entries


def analyze(project: Path) -> dict:
    """Missing models, sources, macros and the file tree of a task project."""
    config = project_config(project)
    model_paths = config.get("model-paths") or config.get("source-paths") or ["models"]
    macro_paths = config.get("macro-paths") or ["macros"]
    seed_paths = config.get("seed-paths") or config.get("data-paths") or ["seeds"]
    code = {}
    for mp in model_paths:
        for path in walk(project / mp, (".sql", ".py")):
            code[path.stem.lower()] = str(path.relative_to(project))
    missing: dict[str, dict] = {}
    sources = []
    unparsable = []
    for mp in model_paths:
        for path in walk(project / mp, (".yml", ".yaml")):
            rel = str(path.relative_to(project))
            data = load_yaml(path)
            if "__error__" in data:
                unparsable.append({"file": rel, "error": data["__error__"]})
                for name, text in model_entries_from_text(path.read_text(errors="replace")):
                    if name.lower() not in code and name.lower() not in missing:
                        missing[name.lower()] = {"name": name, "yml": rel, "spec": text, "from_text": True}
                continue
            if not isinstance(data, dict):
                continue
            for entry in data.get("models") or []:
                if isinstance(entry, dict) and entry.get("name"):
                    name = str(entry["name"])
                    if name.lower() not in code and name.lower() not in missing:
                        spec = yaml.safe_dump(entry, sort_keys=False, allow_unicode=True, width=118)
                        missing[name.lower()] = {"name": name, "yml": rel, "spec": spec, "from_text": False}
            for source in data.get("sources") or []:
                if isinstance(source, dict):
                    sources.append(
                        {
                            "name": source.get("name"),
                            "schema": source.get("schema"),
                            "database": source.get("database"),
                            "file": rel,
                            "tables": [
                                t.get("identifier") or t.get("name") if isinstance(t, dict) else t
                                for t in source.get("tables") or []
                            ],
                        }
                    )
    macros = []
    for mp in macro_paths:
        for path in walk(project / mp, (".sql",)):
            for m in re.finditer(r"{%-?\s*macro\s+(\w+)\s*\(([^)]*)\)", path.read_text(errors="replace")):
                macros.append(f"{m.group(1)}({' '.join(m.group(2).split())})  [{path.relative_to(project)}]")
    seeds = [str(p.relative_to(project)) for sp in seed_paths for p in walk(project / sp, (".csv",))]
    packages = (
        sorted(p.name for p in (project / "dbt_packages").iterdir()) if (project / "dbt_packages").is_dir() else []
    )
    return {
        "model_paths": model_paths,
        "missing_models": list(missing.values()),
        "unparsable_yml": unparsable,
        "sources": sources,
        "macros": macros,
        "seeds": seeds,
        "packages": packages,
        "file_tree": file_tree(project),
        "dbt_project_yml": (project / "dbt_project.yml").read_text(errors="replace"),
    }


def file_tree(project: Path, collapse: int = 15) -> str:
    """The project's files, one per line; a folder with more than `collapse` files is summarized by extension.

    dbt_packages/ is listed as its package names only. target/ and logs/ are left out.
    """
    lines = []
    for folder in sorted([project, *[p for p in project.rglob("*") if p.is_dir()]]):
        rel = folder.relative_to(project)
        if set(rel.parts) & {"target", "logs", "__pycache__", ".git"}:
            continue
        if rel.parts and rel.parts[0] in ("dbt_packages", "dbt_modules"):
            if len(rel.parts) == 1:
                lines.append(f"{rel}/ (installed packages: {', '.join(sorted(p.name for p in folder.iterdir()))})")
            continue
        files = sorted(p.name for p in folder.iterdir() if p.is_file() and not p.name.endswith(".wal"))
        if not files:
            continue
        prefix = "" if not rel.parts else f"{rel}/"
        if len(files) > collapse:
            by_ext: dict[str, int] = {}
            for name in files:
                by_ext[Path(name).suffix or name] = by_ext.get(Path(name).suffix or name, 0) + 1
            summary = ", ".join(f"{n} {ext}" for ext, n in sorted(by_ext.items()))
            lines.append(f"{prefix} ({len(files)} files: {summary}; e.g. {files[0]}, {files[-1]})")
        else:
            lines.extend(prefix + name for name in files)
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------------------------
# dbt runs


def run_summary(project: Path, output: str, timed_out: bool = False) -> dict:
    """The per-model outcome of the last dbt command, from target/run_results.json (deleted before each run).

    When dbt fails before running models (parse or compile errors of the whole project), there are no run results and
    its output from "Encountered an error" on is kept instead (warnings and timestamps removed).
    """
    results_file = project / "target" / "run_results.json"
    summary: dict = {"ok": [], "error": {}, "skipped": [], "fatal": None, "timed_out": timed_out}
    if results_file.exists():
        for result in json.loads(results_file.read_text()).get("results", []):
            uid = result.get("unique_id", "")
            if not uid.startswith("model."):
                continue
            name = uid.split(".")[-1]
            status = result.get("status")
            if status == "success":
                summary["ok"].append(name)
            elif status == "skipped":
                summary["skipped"].append(name)
            else:
                summary["error"][name] = " ".join((result.get("message") or status or "").split())
    else:
        lines = [re.sub(r"^\S*\d\d:\d\d:\d\d\s+", "", line) for line in output.splitlines()]
        start = next((i for i, line in enumerate(lines) if line.startswith("Encountered an error")), None)
        if start is None:
            keep = [line for line in lines if re.search(r"error|Error|ERROR|not found|Could not", line)]
        else:
            keep = [line for line in lines[start:] if line.strip() and "[WARNING]" not in line]
        summary["fatal"] = "\n".join(keep[:60])[:4000] or ("dbt timed out" if timed_out else output[-2000:])
    return summary


async def dbt_run(project: Path, timeout: float) -> tuple[dict, str]:
    results_file = project / "target" / "run_results.json"
    results_file.unlink(missing_ok=True)
    proc = await run_dbt(["run"], project, timeout=timeout)
    return run_summary(project, proc.output, proc.timed_out), proc.output


def needs_deps(project: Path) -> bool:
    packages = project / "packages.yml"
    if not packages.exists() or "package" not in packages.read_text() and "git" not in packages.read_text():
        return False
    folder = project / "dbt_packages"
    if not folder.is_dir():
        return True
    # A vendored dbt_packages/ with an empty package folder (git packages) needs a fresh `dbt deps`
    return any(p.is_dir() and not (p / "dbt_project.yml").exists() for p in folder.iterdir())


async def baseline_build(project: Path, scratch: Path, has_seeds: bool, timeout: float) -> dict:
    """Build what can be built as shipped, in a scratch copy, leaving out models that ref models that do not exist."""
    if scratch.exists():
        shutil.rmtree(scratch)
    shutil.copytree(project, scratch)
    build: dict = {"seed": None, "disabled": [], "run": None}
    if has_seeds:
        proc = await run_dbt(["seed"], scratch, timeout=timeout)
        build["seed"] = {"rc": proc.returncode, "errors": run_summary(scratch, proc.output)["error"]}
    output = ""
    for _ in range(MAX_DISABLE_ROUNDS):
        summary, output = await dbt_run(scratch, timeout)
        # A model (of the project or of a package) or an exposure that depends on a node that does not exist: disable
        # its file (an exposure's whole yml file) and run again
        m = re.search(
            r"(?:Model|Exposure|Metric|Snapshot|Analysis) '(\w+)\.([\w]+)\.[^']+' \(([^)]+)\) depends on a node named "
            r"'([^']+)'",
            output,
        )
        if summary["fatal"] is None or not m:
            break
        package_dir = scratch / "dbt_packages" / m.group(2)
        path = scratch / m.group(3)
        if not path.exists() and (package_dir / m.group(3)).exists():
            path = package_dir / m.group(3)
        if not path.exists():
            break
        path.rename(path.with_name(path.name + ".disabled"))
        build["disabled"].append({"file": str(path.relative_to(scratch)), "needs": m.group(4)})
    build["run"] = summary
    (scratch / "build.log").write_text(output)
    return build


# ---------------------------------------------------------------------------------------------------------------------
# Entry points


async def prepare_task(task: str, timeout: float = 1800, force: bool = False) -> dict:
    """Prepare a task once (cached) and return its prep record; see the module docstring."""
    folder = PREP_DIR / task
    record_file = folder / "prep.json"
    if record_file.exists() and not force:
        cached = json.loads(record_file.read_text())
        if cached.get("version") == PREP_VERSION:
            return cached
    if folder.exists():
        shutil.rmtree(folder)
    started = time.monotonic()
    project = folder / "project"
    shutil.copytree(
        EXAMPLES / task, project, ignore=shutil.ignore_patterns("target", "logs", "*.duckdb.wal", ".user.yml")
    )
    record: dict = {"version": PREP_VERSION, "task": task, "deps": None}
    if needs_deps(project):
        if (project / "dbt_packages").exists():
            shutil.rmtree(project / "dbt_packages")
        proc = await run_dbt(["deps"], project, timeout=timeout)
        record["deps"] = {"rc": proc.returncode, "output": proc.output[-1500:] if proc.returncode else ""}
    shutil.rmtree(project / "target", ignore_errors=True)
    shutil.rmtree(project / "logs", ignore_errors=True)
    record.update(analyze(project))
    record["duckdb_file"] = duckdb_file(project)
    scratch = folder / "scratch"
    record["build"] = await baseline_build(project, scratch, bool(record["seeds"]), timeout)
    built = folder / "built"
    built.mkdir()
    db_name = record["duckdb_file"] or duckdb_file(scratch)
    record["duckdb_file"] = db_name
    if db_name and (scratch / db_name).exists():
        shutil.copy2(scratch / db_name, built / db_name)
        record["schema"] = await run_duck(["schema", str(built / db_name)])
    else:
        record["schema"] = {"catalog": None, "tables": []}
    manifest = scratch / "target" / "manifest.json"
    if manifest.exists():
        shutil.copy2(manifest, folder / "manifest.json")
    record["has_manifest"] = manifest.exists()
    record["dbt_nodes"] = manifest_nodes(json.loads(manifest.read_text())) if manifest.exists() else None
    # The scratch copy (with its disabled models and build artifacts) is not needed again
    shutil.rmtree(scratch / "dbt_packages", ignore_errors=True)
    record["prep_seconds"] = round(time.monotonic() - started, 1)
    write_json(record_file, record)
    return record


def manifest_nodes(manifest: dict) -> dict:
    """The models (of the project and its packages) and sources the manifest knows, for ref() and source()."""
    models = []
    for node in (manifest.get("nodes") or {}).values():
        if node.get("resource_type") in ("model", "seed", "snapshot"):
            config = node.get("config") or {}
            models.append(
                {
                    "name": node["name"],
                    "type": node["resource_type"],
                    "package": node.get("package_name"),
                    "path": node.get("original_file_path"),
                    "materialized": config.get("materialized"),
                    "enabled": config.get("enabled", True),
                }
            )
    sources = [
        {"source": node.get("source_name"), "table": node.get("name"), "package": node.get("package_name")}
        for node in (manifest.get("sources") or {}).values()
    ]
    project = (manifest.get("metadata") or {}).get("project_name")
    return {
        "project": project,
        "models": sorted(models, key=lambda m: (m["package"] != project, m["package"] or "", m["name"])),
        "sources": sorted(
            sources, key=lambda s: (s["package"] != project, s["package"] or "", s["source"], s["table"])
        ),
    }


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rewrite_manifest(manifest: dict, catalog: str, database: str) -> int:
    """Point the manifest's relations in the DuckDB catalog at the Postgres mirror database. Returns the count."""
    changed = 0
    quoted_catalog = f'"{catalog}".'
    for section in ("nodes", "sources"):
        for node in (manifest.get(section) or {}).values():
            if str(node.get("database") or "").casefold() != catalog.casefold():
                continue
            node["database"] = database
            if node.get("schema"):
                node["schema"] = node["schema"].lower()
            relation = node.get("relation_name")
            if relation and relation.startswith(quoted_catalog):
                node["relation_name"] = f'"{database}".' + relation[len(quoted_catalog) :].lower()
            changed += 1
    return changed


async def prepare_mirror(task: str, record: dict, row_cap: int, timeout: float = 7200) -> dict:
    """Load the built database into Postgres spider2_<task> (cached on the built file's hash) and rewrite the manifest.

    Returns {"db", "sha", "report", "manifest"}: manifest is the path of the rewritten manifest, or None without one.
    """
    folder = PREP_DIR / task
    database = f"spider2_{task}"
    mirror_file = folder / "mirror.json"
    built = folder / "built" / (record.get("duckdb_file") or "")
    if not built.is_file():
        mirror = {"db": database, "sha": None, "row_cap": row_cap, "report": {"error": "no built database"}}
    else:
        sha = file_sha256(built)
        cached = json.loads(mirror_file.read_text()) if mirror_file.exists() else {}
        if cached.get("sha") == sha and cached.get("row_cap") == row_cap and cached.get("report", {}).get("loaded"):
            mirror = cached
        else:
            report = await run_duck(["mirror", str(built), database, str(row_cap)], timeout=timeout)
            report["loaded"] = len(report["loaded"])
            mirror = {"db": database, "sha": sha, "row_cap": row_cap, "report": report}
    mirror["manifest"] = None
    if record.get("has_manifest") and record["schema"].get("catalog"):
        manifest = json.loads((folder / "manifest.json").read_text())
        mirror["manifest_relations_rewritten"] = rewrite_manifest(manifest, record["schema"]["catalog"], database)
        out = folder / "manifest_pg.json"
        out.write_text(json.dumps(manifest))
        mirror["manifest"] = str(out)
    write_json(mirror_file, mirror)
    return mirror


def make_work_folder(task: str, record: dict, work: Path) -> Path:
    """A fresh copy of the prepared project with the built database, for one arm of one run."""
    if work.exists():
        shutil.rmtree(work)
    folder = PREP_DIR / task
    shutil.copytree(folder / "project", work, ignore=shutil.ignore_patterns("*.duckdb"))
    if record.get("duckdb_file") and (folder / "built" / record["duckdb_file"]).exists():
        shutil.copy2(folder / "built" / record["duckdb_file"], work / record["duckdb_file"])
    return work
