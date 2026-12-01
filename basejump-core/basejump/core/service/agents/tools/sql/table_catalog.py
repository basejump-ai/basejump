"""The catalog of the tables a connection may use, as plain data, and the text the AI is shown of it.

Nothing here touches a database or a vector index: the table retriever tool loads the tables and passes them in.
"""

import re
from dataclasses import dataclass
from typing import Optional, Sequence, Union

# About 4 characters per token. A catalog larger than this is summarized by schema instead of listed.
CATALOG_TOKEN_BUDGET = 15_000
CHARS_PER_TOKEN = 4
MAX_DESCRIPTION_CHARS = 200
# Tables named alike except for a trailing run of this many digits or more are date or number shards of one table
FAMILY_SUFFIX_PATTERN = re.compile(r"^(.*\D)(\d{4,})$")
FAMILY_WILDCARD = "*"
# A family of this many tables or fewer has all of its members named where its members are described
MAX_FAMILY_MEMBERS_NAMED = 5
# The most members of a family named as its best matches in a search result
MAX_BEST_MATCHES = 3


@dataclass(frozen=True)
class CatalogTable:
    """A table the connection is permitted to use"""

    # The full table name the AI sees and queries, with the jinja of a templated schema rendered
    name: str
    # The full table name as it is stored in the database and in the vector index
    stored_name: str
    description: Optional[str] = None
    # The name still has jinja in it after rendering, so the AI can't query it
    unresolved_jinja: bool = False

    @property
    def schema_name(self) -> str:
        return self.name.rpartition(".")[0]

    @property
    def short_name(self) -> str:
        return self.name.rpartition(".")[2]


@dataclass(frozen=True)
class TableFamily:
    """Tables of one schema whose names differ only by a trailing number, such as EVENTS_20210107"""

    # The shared part of the full table names followed by the wildcard, such as ANALYTICS.EVENTS_*
    name: str
    # In the order of their numbers
    members: tuple[CatalogTable, ...]


CatalogItem = Union[CatalogTable, TableFamily]


@dataclass(frozen=True)
class SearchResult:
    """A line of a table search: a table, or the tables of a family that were found"""

    # The name of the table, or of the family
    name: str
    # The score of the table, or of the family's best match
    score: float
    description: Optional[str] = None
    # The short names of the members of the family that matched best, best first. Empty for a table.
    best_matches: tuple[str, ...] = ()


def estimate_tokens(text: str) -> int:
    return len(text) // CHARS_PER_TOKEN


def group_tables(tables: Sequence[CatalogTable]) -> list[CatalogItem]:
    """Collapse each family of two or more tables into one item, and sort the items by name.

    A table with a numeric suffix and no siblings stays a table.
    """
    shards: dict[tuple[str, str], list[tuple[int, CatalogTable]]] = {}
    for table in tables:
        match = FAMILY_SUFFIX_PATTERN.match(table.short_name)
        if match:
            shards.setdefault((table.schema_name, match.group(1)), []).append((int(match.group(2)), table))
    items: list[CatalogItem] = []
    in_family: set[str] = set()
    for (schema_name, prefix), numbered in shards.items():
        if len(numbered) < 2:
            continue
        members = tuple(table for _, table in sorted(numbered, key=lambda pair: (pair[0], pair[1].name)))
        family_name = f"{schema_name}.{prefix}" if schema_name else prefix
        items.append(TableFamily(name=family_name + FAMILY_WILDCARD, members=members))
        in_family.update(table.name for table in members)
    items += [table for table in tables if table.name not in in_family]
    return sorted(items, key=lambda item: (item.name.lower(), item.name))


def filter_tables(
    tables: Sequence[CatalogTable], schema_name: Optional[str] = None, name_contains: Optional[str] = None
) -> list[CatalogTable]:
    """The tables in the schema (exact name, any case) whose full names contain the text (any case)"""
    filtered = list(tables)
    if schema_name and schema_name.strip():
        schema_lowered = schema_name.strip().lower()
        filtered = [table for table in filtered if table.schema_name.lower() == schema_lowered]
    if name_contains and name_contains.strip():
        text_lowered = name_contains.strip().lower()
        filtered = [table for table in filtered if text_lowered in table.name.lower()]
    return filtered


def _match_name(name: str, *namings: Sequence[tuple[str, CatalogItem]]) -> Optional[CatalogItem]:
    """The item with exactly this name or, when there is none, the only item with this name in another case.

    Each naming is the items under one kind of name. An earlier naming wins over a later one that matches as well.
    """
    for named in namings:
        for item_name, item in named:
            if item_name == name:
                return item
    lowered = name.lower()
    for named in namings:
        any_case = {id(item): item for item_name, item in named if item_name.lower() == lowered}
        if any_case:
            # A name that reads as several items is not guessed at
            return next(iter(any_case.values())) if len(any_case) == 1 else None
    return None


def resolve_table_names(names: Sequence[str], tables: Sequence[CatalogTable]) -> tuple[list[CatalogItem], list[str]]:
    """Match names given by the AI to the tables of the catalog.

    A name is matched exactly and, when nothing has exactly that name, in any letter case. A name that reads as
    several tables that differ only in case matches none of them. A name ending in the wildcard is matched to the
    family of that name. Returns the matches in the order asked for, without duplicates, and the names that match
    nothing. Only tables of the catalog can be matched, so a table the connection is not permitted to use is not
    found.
    """
    # The rendered name is the one the AI is shown, so it wins over a stored name that reads the same
    rendered: list[tuple[str, CatalogItem]] = [(table.name, table) for table in tables]
    stored: list[tuple[str, CatalogItem]] = [(table.stored_name, table) for table in tables]
    families: list[tuple[str, CatalogItem]] = [
        (item.name, item) for item in group_tables(tables) if isinstance(item, TableFamily)
    ]
    found: list[CatalogItem] = []
    not_found: list[str] = []
    seen: set[str] = set()
    for name in names:
        cleaned = str(name).strip()
        if not cleaned:
            continue
        match: Optional[CatalogItem]
        if cleaned.endswith(FAMILY_WILDCARD):
            match = _match_name(cleaned, families)
        else:
            match = _match_name(cleaned, rendered, stored)
        if match is None:
            if cleaned not in not_found:
                not_found.append(cleaned)
        elif match.name not in seen:
            seen.add(match.name)
            found.append(match)
    return found, not_found


def columns_of(table_info: str) -> str:
    """The part of a stored table info that lists the columns, which tables of one structure have in common"""
    return table_info.partition("\ncolumns:")[2] or table_info


def group_members_by_columns(
    family: TableFamily, table_info: dict[str, str]
) -> tuple[list[tuple[CatalogTable, ...]], list[CatalogTable]]:
    """The members of a family grouped by their stored columns, and the members that have no table info stored.

    The largest group is first, and groups of one size and the members of a group are in the order of the family.
    """
    groups: dict[str, list[CatalogTable]] = {}
    missing = []
    for member in family.members:
        if member.stored_name not in table_info:
            missing.append(member)
            continue
        groups.setdefault(columns_of(table_info[member.stored_name]), []).append(member)
    # The sort keeps the order of the family among groups of one size
    return sorted((tuple(group) for group in groups.values()), key=len, reverse=True), missing


def format_member_names(members: Sequence[CatalogTable], family: TableFamily) -> str:
    """The short names of some members of a family: all of a few, the first and last of a run, or the first few"""
    short_names = [member.short_name for member in members]
    if len(short_names) <= MAX_FAMILY_MEMBERS_NAMED:
        return ", ".join(short_names)
    position_of = {member.name: position for position, member in enumerate(family.members)}
    positions = [position_of[member.name] for member in members]
    if positions[-1] - positions[0] == len(positions) - 1:
        # Consecutive members of the family, so the first and last name say which they are
        return f"{short_names[0]} ... {short_names[-1]}"
    named = ", ".join(short_names[:MAX_FAMILY_MEMBERS_NAMED])
    return f"{named} and {len(short_names) - MAX_FAMILY_MEMBERS_NAMED} more"


def format_family_members(family: TableFamily) -> str:
    """The short names of the members of a small family, or the first and last of a large one"""
    return format_member_names(family.members, family)


def collapse_search_hits(
    hits: Sequence[tuple[CatalogTable, float]],
    catalog_tables: Sequence[CatalogTable],
    searched_tables: Sequence[CatalogTable],
    top_k: int,
) -> list[SearchResult]:
    """Group the hits of a search that are of one family into one result, and keep the best top_k results.

    Families are those of the whole catalog, so a table is of the same family here as in the listed catalog. Only
    the hits are shown though, and a family of which a single member was searched is shown as that table.
    """
    family_of: dict[str, TableFamily] = {}
    for item in group_tables(catalog_tables):
        if isinstance(item, TableFamily):
            family_of.update({member.name: item for member in item.members})
    searched_cts: dict[str, int] = {}
    for table in searched_tables:
        if table.name in family_of:
            family_name = family_of[table.name].name
            searched_cts[family_name] = searched_cts.get(family_name, 0) + 1
    grouped: dict[str, list[tuple[CatalogTable, float]]] = {}
    for table, score in sorted(hits, key=lambda hit: hit[1], reverse=True):
        family = family_of.get(table.name)
        collapse = family is not None and searched_cts.get(family.name, 0) > 1
        grouped.setdefault(family.name if family is not None and collapse else table.name, []).append((table, score))
    results = []
    for name, group in grouped.items():
        best_table, best_score = group[0]
        if name == best_table.name:
            results.append(SearchResult(name=name, score=best_score, description=best_table.description))
            continue
        description = next((table.description for table, _ in group if table.description), None)
        best_matches = tuple(table.short_name for table, _ in group[:MAX_BEST_MATCHES])
        results.append(SearchResult(name=name, score=best_score, description=description, best_matches=best_matches))
    return results[:top_k]


def format_description(description: Optional[str]) -> str:
    """The description on a single line, cut to the most characters a catalog line gives it"""
    if not description:
        return ""
    single_line = " ".join(description.split())
    if len(single_line) > MAX_DESCRIPTION_CHARS:
        single_line = single_line[: MAX_DESCRIPTION_CHARS - 3].rstrip() + "..."
    return single_line


def format_catalog_item(item: CatalogItem) -> str:
    if isinstance(item, CatalogTable):
        line = item.name
        description = format_description(item.description)
    else:
        first, last = item.members[0].short_name, item.members[-1].short_name
        separator = ", " if len(item.members) == 2 else " ... "
        line = f"{item.name} ({len(item.members)} tables, {first}{separator}{last})"
        description = next(
            (format_description(member.description) for member in item.members if member.description), ""
        )
    return f"{line} - {description}" if description else line


def render_catalog(
    tables: Sequence[CatalogTable],
    schema_name: Optional[str] = None,
    name_contains: Optional[str] = None,
    token_budget: int = CATALOG_TOKEN_BUDGET,
    search_tool: Optional[str] = None,
) -> str:
    """The catalog as one line per table or family of tables.

    A catalog over the token budget is not listed. A table count for each schema is returned instead, for the AI to
    pick what to narrow the catalog down to.
    """
    filters = []
    if schema_name and schema_name.strip():
        filters.append(f"schema_name={schema_name.strip()}")
    if name_contains and name_contains.strip():
        filters.append(f"name_contains={name_contains.strip()}")
    filters_text = f" matching {', '.join(filters)}" if filters else ""
    search_text = f" or use {search_tool} to search for tables by meaning" if search_tool else ""
    filtered = filter_tables(tables=tables, schema_name=schema_name, name_contains=name_contains)
    if not filtered:
        if not filters:
            return "There are no tables."
        schema_names = sorted({table.schema_name for table in tables if table.schema_name}, key=str.lower)
        schemas_text = f" The schemas are: {', '.join(schema_names)}." if schema_names else ""
        return f"No tables found{filters_text}.{schemas_text} Call again with other filters{search_text}."
    items = group_tables(filtered)
    table_ct = f"{len(filtered)} table{'s' if len(filtered) != 1 else ''}"
    header = f"{table_ct}{filters_text}, one per line"
    if any(isinstance(item, TableFamily) for item in items):
        header += " (tables that differ only by a trailing number are shown as one line ending in *)"
    catalog = "\n".join([header + ":"] + [format_catalog_item(item) for item in items])
    if estimate_tokens(catalog) <= token_budget:
        return catalog
    schema_cts: dict[str, int] = {}
    for table in filtered:
        schema_cts[table.schema_name] = schema_cts.get(table.schema_name, 0) + 1
    summary = [f"{table_ct}{filters_text} is too many to list. Here is the number of tables in each schema:"]
    for schema, count in sorted(schema_cts.items(), key=lambda pair: pair[0].lower()):
        summary.append(f"{schema or '(no schema)'}: {count} table{'s' if count != 1 else ''}")
    summary.append(f"Call again with schema_name and/or name_contains to list fewer tables{search_text}.")
    return "\n".join(summary)
