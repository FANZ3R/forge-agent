"""The built-in tool set.

Seven tools, deliberately. Every extra tool is extra tokens in every single
request and one more chance for the model to pick wrong. The set covers the
whole edit-run-fix cycle: see the repo, find code, read it, change it, create
files, run things, check tests.
"""

from __future__ import annotations

from .base import Tool, ToolContext, ToolError, ToolRegistry, ToolResult
from .edit import EditFileTool
from .files import ListFilesTool, ReadFileTool, WriteFileTool
from .search import SearchCodeTool
from .shell import RunCommandTool, RunTestsTool


def default_tools() -> list[Tool]:
    return [
        ListFilesTool(),
        SearchCodeTool(),
        ReadFileTool(),
        EditFileTool(),
        WriteFileTool(),
        RunCommandTool(),
        RunTestsTool(),
    ]


def default_registry() -> ToolRegistry:
    return ToolRegistry(default_tools())


def read_only_registry() -> ToolRegistry:
    """For exploration or review runs where nothing may change."""
    return ToolRegistry([ListFilesTool(), SearchCodeTool(), ReadFileTool()])


__all__ = [
    "EditFileTool",
    "ListFilesTool",
    "ReadFileTool",
    "RunCommandTool",
    "RunTestsTool",
    "SearchCodeTool",
    "Tool",
    "ToolContext",
    "ToolError",
    "ToolRegistry",
    "ToolResult",
    "WriteFileTool",
    "default_registry",
    "default_tools",
    "read_only_registry",
]
