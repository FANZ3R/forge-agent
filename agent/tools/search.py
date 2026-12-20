"""Code search.

Uses ripgrep when it is on PATH because it is an order of magnitude faster and
already understands .gitignore. Falls back to a pure-Python walk so the agent
still works on a machine without rg, which matters for the "runs anywhere"
claim of this project.
"""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

from .base import Tool, ToolContext, ToolError, ToolResult
from .files import SKIP_DIRS, _is_probably_binary

RG = shutil.which("rg")


class SearchCodeTool(Tool):
    name = "search_code"
    description = """
Search the project for a regular expression and return matching lines with
their file and line number.

This is the fastest way to locate a symbol, a call site or an error string.
Prefer it over reading files one by one. Narrow with `glob` (for example
'*.py') when a pattern is common.
"""
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "pattern": {
                "type": "string",
                "description": "Regular expression to search for.",
            },
            "path": {
                "type": "string",
                "description": "Directory or file to search in. Defaults to the project root.",
                "default": ".",
            },
            "glob": {
                "type": "string",
                "description": "Only search files matching this glob, e.g. '*.py'.",
            },
            "case_sensitive": {
                "type": "boolean",
                "description": "Default false (case-insensitive).",
                "default": False,
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum matching lines to return. Default 80.",
                "default": 80,
            },
        },
        "required": ["pattern"],
    }

    def run(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        pattern = kwargs["pattern"]
        root = ctx.resolve(kwargs.get("path") or ".")
        glob = kwargs.get("glob")
        case_sensitive = bool(kwargs.get("case_sensitive", False))
        max_results = int(kwargs.get("max_results", 80))

        try:
            re.compile(pattern)
        except re.error as exc:
            raise ToolError(
                f"{pattern!r} is not a valid regular expression: {exc}. "
                "Escape special characters such as ( ) [ ] . * + ? with a backslash."
            ) from None

        if not root.exists():
            raise ToolError(f"{ctx.rel(root)} does not exist")

        if RG:
            lines = self._ripgrep(ctx, pattern, root, glob, case_sensitive, max_results)
        else:
            lines = self._python(ctx, pattern, root, glob, case_sensitive, max_results)

        if not lines:
            return ToolResult(
                content=(
                    f"No matches for {pattern!r} under {ctx.rel(root)}"
                    + (f" in files matching {glob!r}" if glob else "")
                    + ". Try a shorter or less specific pattern."
                ),
                metadata={"matches": 0},
            )

        body = "\n".join(lines[:max_results])
        if len(lines) > max_results:
            body += f"\n... [{len(lines) - max_results} more matches; narrow the pattern]"
        return ToolResult(content=body, metadata={"matches": len(lines)})

    def _ripgrep(
        self,
        ctx: ToolContext,
        pattern: str,
        root: Path,
        glob: str | None,
        case_sensitive: bool,
        max_results: int,
    ) -> list[str]:
        cmd = [
            RG, "--line-number", "--no-heading", "--color", "never",
            "--max-columns", "300", "--max-count", str(max_results),
        ]
        if not case_sensitive:
            cmd.append("--ignore-case")
        if glob:
            cmd += ["--glob", glob]
        for skip in sorted(SKIP_DIRS):
            cmd += ["--glob", f"!{skip}/"]
        cmd += ["--regexp", pattern, str(root)]

        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True, timeout=60, cwd=str(ctx.workspace)
            )
        except subprocess.TimeoutExpired:
            raise ToolError("search timed out after 60s; use a more specific pattern") from None
        if proc.returncode not in (0, 1):
            raise ToolError(f"ripgrep failed: {proc.stderr.strip()[:300]}")

        out: list[str] = []
        for raw in proc.stdout.splitlines():
            file_part, sep, rest = raw.partition(":")
            if not sep:
                continue
            try:
                out.append(f"{ctx.rel(Path(file_part))}:{rest}")
            except Exception:
                out.append(raw)
        return out

    def _python(
        self,
        ctx: ToolContext,
        pattern: str,
        root: Path,
        glob: str | None,
        case_sensitive: bool,
        max_results: int,
    ) -> list[str]:
        import fnmatch

        flags = 0 if case_sensitive else re.IGNORECASE
        regex = re.compile(pattern, flags)
        out: list[str] = []
        targets = [root] if root.is_file() else sorted(root.rglob("*"))

        for candidate in targets:
            if not candidate.is_file():
                continue
            if any(part in SKIP_DIRS for part in candidate.parts):
                continue
            if glob and not fnmatch.fnmatch(candidate.name, glob):
                continue
            if _is_probably_binary(candidate):
                continue
            try:
                text = candidate.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            for number, line in enumerate(text.splitlines(), start=1):
                if regex.search(line):
                    out.append(f"{ctx.rel(candidate)}:{number}:{line[:300]}")
                    if len(out) >= max_results * 2:
                        return out
        return out
