"""A grep-like search across the stored dbt code of the models a connection may query, for the dbt code search tool.

The pattern comes from the LLM and is run on the server, so the search is bounded in every direction: the pattern's
length and the counts it repeats by are capped, every match runs under a shared time limit (the regex package's
timeout, which also stops catastrophic backtracking), and the reply is cut to fixed numbers of lines, models and
characters, saying what was left out. Nothing here touches the database: the caller passes the code it may search.
"""

import bisect
import re
import time
from dataclasses import dataclass, field
from typing import Iterable, Optional

import regex

from basejump.core.service.agents.tools.sql import table_catalog

MAX_PATTERN_CHARS = 200
# The counted repeats of a pattern ({n}, {m,n}) multiplied together. The regex package's compile time grows with
# this product and compiling can't be interrupted, so a pattern over it is refused: (?:a{9999}){9999} takes minutes
# to compile, while 10,000 compiles in milliseconds
MAX_REPEAT_PRODUCT = 10_000
NEWLINE = re.compile("\n")
COUNTED_REPEAT = re.compile(r"\{(\d*)(?:,(\d*))?\}")
# All the matching of one search, across every model, shares this time limit. The regex package checks it every so
# many steps, so a search can run up to about twice as long
SEARCH_TIME_LIMIT_SECONDS = 1.0
DEFAULT_CONTEXT_LINES = 1
MAX_CONTEXT_LINES = 3
# Matching lines shown per model, and models shown per reply
MAX_MATCHES_PER_MODEL = 5
MAX_MODELS_SHOWN = 10
# About 4 characters per token, estimated as get_table_schemas does. The first block of lines is always shown, and
# the rest only while the reply stays within this
SEARCH_TOKEN_BUDGET = 2_500
# A line longer than this is shown in part, around its match: compiled SQL can be a single very long line
MAX_LINE_CHARS = 240
LINE_CHARS_BEFORE_MATCH = 80
MAX_LEFT_OUT_NAMED = 10


class PatternError(ValueError):
    """A pattern that can't be searched for. The message is written for the LLM."""


@dataclass
class SearchableModel:
    """The code of a relation the connection may query, and how the reply names it."""

    name: str
    table_name: str
    code: str
    file_path: Optional[str] = None
    resource_type: str = "model"


@dataclass
class ModelMatches:
    model: SearchableModel
    lines: list[str]
    # Zero-based indexes of the matching lines, and where the first match on each starts
    matches: dict[int, int] = field(default_factory=dict)


@dataclass
class SearchOutcome:
    found: list[ModelMatches]
    searched: int
    timed_out: bool = False


@dataclass
class CompiledSearch:
    """The pattern to match each line against, and the same pattern over a model's whole code, which finds the lines
    that can match without a call per line (see search_models). whole is None when the two could disagree, and then
    every line is searched on its own."""

    line: regex.Pattern
    whole: Optional[regex.Pattern]


# A pattern with any of these can match a line on its own but not inside the whole code: lookarounds and inline
# flags start with (?, and \A, \Z and \z match only at the ends of the text searched
WHOLE_CODE_UNSAFE = ("(?", "\\A", "\\Z", "\\z", "\\G")


def compile_pattern(pattern: str, is_regex: bool, case_sensitive: bool) -> CompiledSearch:
    """Compile the LLM's pattern, as a regular expression or as plain text. Raises PatternError with a message for
    the LLM when it can't be searched for."""
    if not pattern:
        raise PatternError("The pattern is empty. Pass the text to search for in pattern.")
    if len(pattern) > MAX_PATTERN_CHARS:
        raise PatternError(
            f"The pattern is {len(pattern):,} characters long, and at most {MAX_PATTERN_CHARS} are allowed. Search "
            "for a shorter, distinctive part of the code instead."
        )
    flags = regex.V0 | (0 if case_sensitive else regex.IGNORECASE)
    if not is_regex:
        escaped = regex.escape(pattern)
        return CompiledSearch(line=regex.compile(escaped, flags), whole=regex.compile(escaped, flags))
    product = 1
    for low, high in COUNTED_REPEAT.findall(pattern):
        product *= max(int(low or 0), int(high or 0), 1)
    if product > MAX_REPEAT_PRODUCT:
        raise PatternError(
            f"The pattern repeats too much: its {{n}} counts multiply to more than {MAX_REPEAT_PRODUCT:,}. Use "
            "smaller counts, or + and *."
        )
    try:
        line = regex.compile(pattern, flags)
        # With MULTILINE, ^ and $ match at the start and end of every line, as they do on a line on its own
        whole = None if any(part in pattern for part in WHOLE_CODE_UNSAFE) else regex.compile(pattern, flags | regex.M)
    except (regex.error, ValueError, OverflowError, RecursionError, IndexError, KeyError) as e:
        raise PatternError(
            f"The pattern is not a valid regular expression ({e}). Fix it, or pass regex=false to search for the "
            "text exactly as written."
        ) from e
    try:
        matches_nothing = line.search("", timeout=0.1) is not None
    except TimeoutError:
        matches_nothing = False
    if matches_nothing:
        raise PatternError(
            "The pattern matches an empty string, so it matches every line. Make it require some text, for example "
            "with + instead of *."
        )
    return CompiledSearch(line=line, whole=whole)


def search_models(
    models: list[SearchableModel],
    compiled: CompiledSearch,
    time_limit: Optional[float] = None,
) -> SearchOutcome:
    """Find the matching lines of each model, one line at a time like grep, within the time limit.

    A pattern can't match across lines. Each model's whole code is searched first, which finds every line that can
    match in a few calls: whatever matches inside a line also starts a match there (see WHOLE_CODE_UNSAFE), and a
    match that spans lines makes each of them a candidate, since it can hide the matches that start inside it. Only
    the candidate lines are then searched on their own. The search stops when the time limit is reached, and the
    outcome says so and how many models were searched by then.
    """
    deadline = time.monotonic() + (SEARCH_TIME_LIMIT_SECONDS if time_limit is None else time_limit)

    def remaining() -> float:
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError
        return left

    found: list[ModelMatches] = []
    for searched, model in enumerate(models):
        # Numbered as editors number them, with \r\n ending a line as \n does
        code = model.code.replace("\r\n", "\n")
        code = code[:-1] if code.endswith("\n") else code
        lines = code.split("\n")
        try:
            if compiled.whole is None:
                candidates: Iterable[int] = range(len(lines))
            else:
                line_starts: list[int] = []
                candidate_set: set[int] = set()
                # concurrent releases the GIL while matching, so the worker's other threads go on
                for count, match in enumerate(compiled.whole.finditer(code, timeout=remaining(), concurrent=True)):
                    if not line_starts:
                        line_starts = [0] + [newline.end() for newline in NEWLINE.finditer(code)]
                    first = bisect.bisect_right(line_starts, match.start()) - 1
                    last = bisect.bisect_right(line_starts, max(match.end() - 1, match.start())) - 1
                    candidate_set.update(range(first, last + 1))
                    if count % 1000 == 999:
                        remaining()
                candidates = sorted(candidate_set)
            matches = {}
            for index in candidates:
                match = compiled.line.search(lines[index], timeout=remaining(), concurrent=True)
                if match is not None:
                    matches[index] = match.start()
        except TimeoutError:
            return SearchOutcome(found=found, searched=searched, timed_out=True)
        if matches:
            found.append(ModelMatches(model=model, lines=lines, matches=matches))
    return SearchOutcome(found=found, searched=len(models))


def show_line(line: str, match_start: Optional[int]) -> str:
    """A line as the reply shows it: whole when short, else a part around its match marked with ellipses."""
    line = line.rstrip()
    if len(line) <= MAX_LINE_CHARS:
        return line
    start = max(0, (match_start or 0) - LINE_CHARS_BEFORE_MATCH)
    end = start + MAX_LINE_CHARS
    return ("..." if start else "") + line[start:end] + ("..." if end < len(line) else "")


def hunks(found: ModelMatches, context_lines: int) -> list[list[int]]:
    """The blocks of line indexes to show for a model: its first MAX_MATCHES_PER_MODEL matching lines with their
    context, merged where they touch or overlap. A matching line that falls in the context of another is shown as a
    match there, and counts towards the cap."""
    blocks: list[list[int]] = []
    shown_matches = 0
    for index in sorted(found.matches):
        if shown_matches >= MAX_MATCHES_PER_MODEL:
            break
        start, end = max(0, index - context_lines), min(len(found.lines), index + context_lines + 1)
        if blocks and start <= blocks[-1][-1] + 1:
            new_lines = list(range(blocks[-1][-1] + 1, end))
            blocks[-1] += new_lines
        else:
            new_lines = list(range(start, end))
            blocks.append(new_lines)
        shown_matches += sum(1 for line in new_lines if line in found.matches)
    return blocks


def render_hunk(found: ModelMatches, block: list[int]) -> str:
    """grep's format: a matching line is number:text and a context line number-text."""
    rendered = []
    for index in block:
        is_match = index in found.matches
        separator = ":" if is_match else "-"
        rendered.append(f"{index + 1}{separator}{show_line(found.lines[index], found.matches.get(index))}")
    return "\n".join(rendered)


def describe_search(pattern: str, is_regex: bool, case_sensitive: bool, compiled_code: bool) -> str:
    kind = "regular expression" if is_regex else "text"
    case = "matching case" if case_sensitive else "ignoring case"
    code = "the compiled SQL" if compiled_code else "the dbt code as written"
    return f"{kind} {pattern!r} ({case}) in {code}"


def format_results(
    outcome: SearchOutcome,
    search: str,
    context_lines: int,
    dbt_code_tool: str,
    narrow_hint: str,
    scope: str = "",
) -> str:
    """The reply for a search that found something: the matching lines grouped by model, within the budgets, then
    exactly what was left out and how to narrow the search."""
    total_lines = sum(len(found.matches) for found in outcome.found)
    lines = [
        f"Found {search} on {total_lines} line(s) of {len(outcome.found)} of the {outcome.searched} model(s) "
        f"searched{scope}. Lines are number:text for a match and number-text for context. Pass a model's table to "
        f"{dbt_code_tool} to read it whole."
    ]
    tokens = table_catalog.estimate_tokens(lines[0])
    budget_used_up = False
    lines_left_out_in_shown_models = False
    left_out_models: list[ModelMatches] = []
    for position, found in enumerate(outcome.found):
        if budget_used_up or position >= MAX_MODELS_SHOWN:
            left_out_models.append(found)
            continue
        file_part = f" ({found.model.file_path})" if found.model.file_path else ""
        heading = f"\n{found.model.resource_type} {found.model.name}{file_part}, table {found.model.table_name}:"
        rendered: list[str] = []
        shown_lines: set[int] = set()
        for block in hunks(found, context_lines):
            hunk = render_hunk(found, block)
            cost = table_catalog.estimate_tokens(hunk) + (0 if rendered else table_catalog.estimate_tokens(heading))
            # The first block of the reply is always shown, so a reply never holds only notes
            if len(lines) > 1 or rendered:
                if tokens + cost > SEARCH_TOKEN_BUDGET:
                    budget_used_up = True
                    break
            tokens += cost
            rendered.append(hunk)
            shown_lines.update(block)
        if not rendered:
            left_out_models.append(found)
            continue
        lines.append(heading)
        lines.append("\n--\n".join(rendered))
        more = sum(1 for index in found.matches if index not in shown_lines)
        if more:
            lines_left_out_in_shown_models = True
            lines.append(f"... and {more} more matching line(s) in this model, not shown.")
    if left_out_models:
        more_lines = sum(len(found.matches) for found in left_out_models)
        names = [found.model.name for found in left_out_models]
        listed = ", ".join(names[:MAX_LEFT_OUT_NAMED])
        if len(names) > MAX_LEFT_OUT_NAMED:
            listed += f", ... and {len(names) - MAX_LEFT_OUT_NAMED} more"
        lines.append(
            f"\nLeft out to keep this reply short: {more_lines} more matching line(s) in {len(left_out_models)} more "
            f"model(s): {listed}. {narrow_hint}"
        )
    elif lines_left_out_in_shown_models:
        lines.append(f"\n{narrow_hint}")
    return "\n".join(lines)
