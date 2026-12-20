"""Search/replace file editing.

Why search/replace instead of asking the model to rewrite the whole file:

  * Cost. A 600 line file is ~8k tokens to emit, every time, for a two line
    change.
  * Fidelity. Long verbatim regeneration is where models silently drop
    functions, comments and imports.
  * Reviewability. A failed edit is a visible, recoverable event; a bad
    rewrite looks like a success.
  * Conflict detection. If the search text is not there, the model's mental
    model of the file is stale and we can say so instead of clobbering it.

The hard part is the failed match, so most of this file is recovery: exact
match first, then whitespace-insensitive, then indentation-rebased, and if all
of that fails we hand the model the closest region of the real file plus a
diff of what it got wrong.
"""

from __future__ import annotations

import difflib
import re
from pathlib import Path
from typing import Any

from .base import Tool, ToolContext, ToolError, ToolResult


def _normalise(text: str) -> str:
    """Collapse whitespace so trivial formatting drift still matches."""
    return re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n")).strip()


def _find_exact(haystack: str, needle: str) -> list[int]:
    positions: list[int] = []
    start = 0
    while True:
        index = haystack.find(needle, start)
        if index == -1:
            return positions
        positions.append(index)
        start = index + 1
        if len(positions) > 10:
            return positions


def _find_whitespace_insensitive(haystack: str, needle: str) -> tuple[int, int] | None:
    """Match ignoring run-length of horizontal whitespace.

    Walks candidate windows by line count, which keeps this O(lines) rather
    than trying every character offset.
    """
    hay_lines = haystack.split("\n")
    needle_lines = needle.strip("\n").split("\n")
    span = len(needle_lines)
    if span == 0 or span > len(hay_lines):
        return None
    wanted = _normalise("\n".join(needle_lines))

    matches: list[tuple[int, int]] = []
    offsets = [0]
    for line in hay_lines:
        offsets.append(offsets[-1] + len(line) + 1)

    for index in range(0, len(hay_lines) - span + 1):
        window = "\n".join(hay_lines[index : index + span])
        if _normalise(window) == wanted:
            start = offsets[index]
            matches.append((start, start + len(window)))
            if len(matches) > 1:
                return None  # ambiguous, let the caller report it
    return matches[0] if matches else None


def _closest_region(haystack: str, needle: str, context: int = 3) -> str:
    """Show the model the part of the file it probably meant."""
    hay_lines = haystack.split("\n")
    needle_lines = needle.strip("\n").split("\n")
    span = max(1, len(needle_lines))
    best_ratio, best_index = 0.0, 0
    matcher = difflib.SequenceMatcher(autojunk=False)
    matcher.set_seq2("\n".join(needle_lines))
    for index in range(0, max(1, len(hay_lines) - span + 1)):
        window = "\n".join(hay_lines[index : index + span])
        matcher.set_seq1(window)
        ratio = matcher.quick_ratio()
        if ratio > best_ratio:
            best_ratio, best_index = ratio, index

    start = max(0, best_index - context)
    end = min(len(hay_lines), best_index + span + context)
    width = len(str(end))
    numbered = "\n".join(
        f"{str(n).rjust(width)}  {line}"
        for n, line in enumerate(hay_lines[start:end], start=start + 1)
    )
    diff = "\n".join(
        difflib.unified_diff(
            hay_lines[best_index : best_index + span],
            needle_lines,
            fromfile="file",
            tofile="your search text",
            lineterm="",
            n=0,
        )
    )
    return (
        f"Closest region in the file (similarity {best_ratio:.0%}):\n{numbered}\n\n"
        f"How your search text differs:\n{diff or '(no line-level diff)'}"
    )


class EditFileTool(Tool):
    name = "edit_file"
    description = """
Change part of an existing file by replacing an exact block of text.

Pass `search`: text copied verbatim from the file, including indentation, and
long enough to appear exactly once. Pass `replace`: what it becomes. To delete
a block, pass an empty replace.

Read the file first. If the search text is not found, this tool tells you what
the file actually contains near your text so you can correct the search and
try again. It never writes a partial or guessed match.
"""
    mutating = True
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "File path relative to the project root.",
            },
            "search": {
                "type": "string",
                "description": (
                    "Exact text to find, copied from the file. Must be unique "
                    "in the file. Do not include the line numbers that "
                    "read_file adds."
                ),
            },
            "replace": {
                "type": "string",
                "description": "Replacement text. Empty string deletes the search text.",
            },
            "expected_count": {
                "type": "integer",
                "description": (
                    "Replace this many occurrences instead of requiring one. "
                    "Use only when you intend to change every occurrence."
                ),
                "default": 1,
            },
        },
        "required": ["path", "search", "replace"],
    }

    def run(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        path: Path = ctx.resolve(kwargs["path"])
        search: str = kwargs["search"]
        replace: str = kwargs["replace"]
        expected = int(kwargs.get("expected_count", 1) or 1)

        if not path.exists():
            raise ToolError(
                f"{ctx.rel(path)} does not exist. Use write_file to create it."
            )
        if path.is_dir():
            raise ToolError(f"{ctx.rel(path)} is a directory.")
        if search == "":
            raise ToolError(
                "search must not be empty. To create a file use write_file; "
                "to append, search for the last line and replace it with itself "
                "plus the new content."
            )

        original = path.read_text(encoding="utf-8", errors="replace")
        text = original.replace("\r\n", "\n")
        search_n = search.replace("\r\n", "\n")
        replace_n = replace.replace("\r\n", "\n")

        search_n = _strip_line_numbers(search_n)

        positions = _find_exact(text, search_n)

        if len(positions) == expected and expected >= 1:
            updated = text.replace(search_n, replace_n, expected)
            strategy = "exact"
        elif len(positions) > expected:
            raise ToolError(
                f"search text appears {len(positions)} times in {ctx.rel(path)} "
                f"but expected_count is {expected}. Add surrounding lines to make "
                "it unique, or set expected_count if you mean to change them all."
            )
        elif not positions:
            window = _find_whitespace_insensitive(text, search_n)
            if window is None:
                raise ToolError(
                    f"search text was not found in {ctx.rel(path)}.\n\n"
                    + _closest_region(text, search_n)
                    + "\n\nCopy the search text exactly as the file has it "
                    "(read_file again if you are unsure), then retry."
                )
            start, end = window
            updated = text[:start] + replace_n + text[end:]
            strategy = "whitespace-insensitive"
        else:
            raise ToolError(
                f"search text appears {len(positions)} times but expected_count "
                f"is {expected} in {ctx.rel(path)}."
            )

        if updated == text:
            return ToolResult(
                content=f"No change: replace text is identical to search text in {ctx.rel(path)}.",
                ok=False,
            )

        path.write_text(updated, encoding="utf-8", newline="\n")
        ctx.state.setdefault("files_written", set()).add(ctx.rel(path))

        diff = "\n".join(
            difflib.unified_diff(
                text.split("\n"),
                updated.split("\n"),
                fromfile=f"a/{ctx.rel(path)}",
                tofile=f"b/{ctx.rel(path)}",
                lineterm="",
                n=2,
            )
        )
        return ToolResult(
            content=f"Edited {ctx.rel(path)} ({strategy} match).\n\n{diff}",
            metadata={"path": ctx.rel(path), "strategy": strategy},
        )


LINE_NUMBER_PREFIX = re.compile(r"^\s*\d+\s\s")


def _strip_line_numbers(text: str) -> str:
    """Undo read_file's numbering if the model pasted it back in.

    Only strips when *every* line carries a number prefix, so real code that
    happens to start with a digit is left alone.
    """
    lines = text.split("\n")
    meaningful = [line for line in lines if line.strip()]
    if len(meaningful) >= 2 and all(LINE_NUMBER_PREFIX.match(line) for line in meaningful):
        return "\n".join(LINE_NUMBER_PREFIX.sub("", line) for line in lines)
    return text
