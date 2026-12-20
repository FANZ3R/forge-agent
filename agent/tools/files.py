"""File tools: list, read, write.

read_file returns numbered lines. That is not cosmetic: numbered output makes
the model quote exact context back into edit_file, and makes its own
explanations ("line 42 is the bug") checkable.
"""

from __future__ import annotations

import fnmatch
import os
from pathlib import Path
from typing import Any

from .base import Tool, ToolContext, ToolError, ToolResult

#  Directories that are never interesting to a coding agent and burn context.
SKIP_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", ".venv", "venv", "env",
    "node_modules", ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "dist", "build", ".tox", ".idea", ".vscode", ".forge", "traces",
    ".next", ".cache", "site-packages",
}
BINARY_SUFFIXES = {
    ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".ico", ".webp", ".pdf",
    ".zip", ".gz", ".tar", ".7z", ".rar", ".exe", ".dll", ".so", ".dylib",
    ".pyc", ".pyo", ".class", ".jar", ".bin", ".wasm", ".mp3", ".mp4",
    ".woff", ".woff2", ".ttf", ".otf", ".sqlite", ".db",
}
MAX_READ_BYTES = 400_000


#  Hidden directories are noise, with a couple of exceptions that hold code.
KEEP_HIDDEN_DIRS = {".github", ".claude"}


def _keep_dir(name: str) -> bool:
    if name in SKIP_DIRS:
        return False
    if name.startswith("."):
        return name in KEEP_HIDDEN_DIRS
    return True


def _is_probably_binary(path: Path) -> bool:
    if path.suffix.lower() in BINARY_SUFFIXES:
        return True
    try:
        with path.open("rb") as handle:
            return b"\x00" in handle.read(4096)
    except OSError:
        return False


class ListFilesTool(Tool):
    name = "list_files"
    description = """
List files and directories in the project, recursively.

Use this first, before guessing a path. Build directories, caches and version
control folders are skipped automatically. Returns one relative path per line,
directories marked with a trailing slash.
"""
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "Directory to list, relative to the project root. Defaults to the root.",
                "default": ".",
            },
            "pattern": {
                "type": "string",
                "description": "Optional glob filter on the file name, e.g. '*.py'.",
            },
            "max_depth": {
                "type": "integer",
                "description": "How many directory levels to descend. Default 4.",
                "default": 4,
            },
            "limit": {
                "type": "integer",
                "description": "Maximum number of entries to return. Default 300.",
                "default": 300,
            },
        },
    }

    def run(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        root = ctx.resolve(kwargs.get("path") or ".")
        pattern = kwargs.get("pattern")
        max_depth = int(kwargs.get("max_depth", 4))
        limit = int(kwargs.get("limit", 300))

        if not root.exists():
            raise ToolError(f"{ctx.rel(root)} does not exist")
        if root.is_file():
            return ToolResult(content=ctx.rel(root))

        base_depth = len(root.resolve().parts)
        entries: list[str] = []
        truncated = False

        for current, dirnames, filenames in os.walk(root):
            current_path = Path(current)
            depth = len(current_path.resolve().parts) - base_depth
            dirnames[:] = sorted(d for d in dirnames if _keep_dir(d))
            if depth >= max_depth:
                dirnames[:] = []
            for dirname in dirnames:
                entries.append(ctx.rel(current_path / dirname) + "/")
            for filename in sorted(filenames):
                if pattern and not fnmatch.fnmatch(filename, pattern):
                    continue
                entries.append(ctx.rel(current_path / filename))
            if len(entries) > limit:
                truncated = True
                break

        entries = entries[:limit]
        if not entries:
            return ToolResult(
                content=f"No entries under {ctx.rel(root)}"
                + (f" matching {pattern!r}" if pattern else "")
            )
        body = "\n".join(entries)
        if truncated:
            body += f"\n... [more than {limit} entries; narrow with path or pattern]"
        return ToolResult(content=body, metadata={"count": len(entries)})


class ReadFileTool(Tool):
    name = "read_file"
    description = """
Read a text file from the project and return its contents with line numbers.

Always read a file before editing it: edit_file needs the exact current text.
For a large file, pass start_line and end_line to read only the part you need
instead of burning context on the whole thing.
"""
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "File path relative to the project root.",
            },
            "start_line": {
                "type": "integer",
                "description": "First line to return, 1-based. Default 1.",
            },
            "end_line": {
                "type": "integer",
                "description": "Last line to return, inclusive. Default: end of file.",
            },
        },
        "required": ["path"],
    }

    def run(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        path = ctx.resolve(kwargs["path"])
        if not path.exists():
            hint = _suggest_similar(ctx, path)
            raise ToolError(f"{ctx.rel(path)} does not exist.{hint}")
        if path.is_dir():
            raise ToolError(
                f"{ctx.rel(path)} is a directory. Use list_files to see what is in it."
            )
        if _is_probably_binary(path):
            raise ToolError(f"{ctx.rel(path)} looks like a binary file; refusing to read it.")
        if path.stat().st_size > MAX_READ_BYTES:
            raise ToolError(
                f"{ctx.rel(path)} is {path.stat().st_size} bytes, too large to read whole. "
                "Pass start_line and end_line, or use search_code to find the part you need."
            )

        text = path.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        total = len(lines)

        start = max(1, int(kwargs.get("start_line") or 1))
        end = int(kwargs.get("end_line") or total)
        end = min(end, total)
        if start > total:
            raise ToolError(
                f"start_line {start} is past the end of {ctx.rel(path)} ({total} lines)."
            )

        width = len(str(end))
        body = "\n".join(
            f"{str(number).rjust(width)}  {line}"
            for number, line in enumerate(lines[start - 1 : end], start=start)
        )
        header = f"{ctx.rel(path)} (lines {start}-{end} of {total})"
        ctx.state.setdefault("files_read", set()).add(ctx.rel(path))
        return ToolResult(
            content=f"{header}\n{body}" if body else f"{header}\n(empty)",
            metadata={"lines": total},
        )


class WriteFileTool(Tool):
    name = "write_file"
    description = """
Create a new file, or overwrite an existing one completely.

Prefer edit_file for changes to a file that already exists: overwriting a file
you have not read destroys work and hides mistakes. Use write_file for brand
new files, or when a file genuinely needs to be replaced end to end.
Parent directories are created for you.
"""
    mutating = True
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": "File path relative to the project root.",
            },
            "content": {
                "type": "string",
                "description": "The complete contents to write.",
            },
        },
        "required": ["path", "content"],
    }

    def run(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        path = ctx.resolve(kwargs["path"])
        content = kwargs["content"]
        existed = path.exists()

        if existed and path.is_dir():
            raise ToolError(f"{ctx.rel(path)} is a directory.")
        if existed and ctx.rel(path) not in ctx.state.get("files_read", set()):
            raise ToolError(
                f"{ctx.rel(path)} already exists and you have not read it in this run. "
                "Call read_file first, then use edit_file to change only what needs changing. "
                "If you really mean to replace the whole file, read it first."
            )

        path.parent.mkdir(parents=True, exist_ok=True)
        if not content.endswith("\n"):
            content += "\n"
        path.write_text(content, encoding="utf-8", newline="\n")
        ctx.state.setdefault("files_read", set()).add(ctx.rel(path))
        ctx.state.setdefault("files_written", set()).add(ctx.rel(path))

        verb = "Overwrote" if existed else "Created"
        return ToolResult(
            content=f"{verb} {ctx.rel(path)} ({len(content.splitlines())} lines).",
            metadata={"path": ctx.rel(path), "created": not existed},
        )


def _suggest_similar(ctx: ToolContext, missing: Path) -> str:
    """Did-you-mean, so a wrong path costs one step instead of five.

    Matching is on the file NAME, not the whole path, and with no prefix
    filter: the common mistakes are a transposition (mian.py), a wrong
    directory (src/main.py vs main.py) and a wrong extension, and a prefix
    glob catches none of them.
    """
    import difflib

    target = missing.name
    candidates: dict[str, str] = {}  # name -> relative path
    for found in ctx.workspace.rglob("*"):
        if len(candidates) >= 2000:
            break
        if any(part in SKIP_DIRS for part in found.parts):
            continue
        if found.is_file():
            candidates.setdefault(found.name, ctx.rel(found))

    #  An exact file name in another directory is the best possible hint.
    if target in candidates:
        return f" There is a file with that name at: {candidates[target]}."

    close = difflib.get_close_matches(target, list(candidates), n=3, cutoff=0.6)
    if close:
        return " Did you mean: " + ", ".join(candidates[name] for name in close) + "?"
    return " Use list_files to see what exists."
