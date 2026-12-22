"""Tool interface, argument validation and the registry.

Design rules learned the hard way and encoded here:

1. A tool never raises at the model. Anything the model got wrong - unknown
   tool, missing argument, bad path, failed match - comes back as a normal
   tool message describing the problem and how to fix it. That is the whole
   error-recovery strategy: the model is the retry loop.

2. Descriptions are prompt engineering, not documentation. Each one says what
   the tool does, when to use it instead of a sibling, and what it returns.

3. Every path is resolved inside the workspace. A tool cannot touch anything
   above it, and that is checked after resolving symlinks.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

JSON_TYPES = {
    "string": str,
    "integer": int,
    "number": (int, float),
    "boolean": bool,
    "array": list,
    "object": dict,
}


class ToolError(Exception):
    """A failure the model should see and may be able to fix."""


@dataclass
class ToolContext:
    """Everything a tool is allowed to reach."""

    workspace: Path
    sandbox: Any = None
    approve: Callable[[str, str], bool] | None = None
    max_output_chars: int = 8000
    #  Scratch space shared across one run, e.g. "files I have already read".
    state: dict[str, Any] = field(default_factory=dict)

    def resolve(self, raw_path: str) -> Path:
        """Resolve a model-supplied path and refuse to leave the workspace."""
        if raw_path is None or str(raw_path).strip() == "":
            raise ToolError("path must not be empty")
        candidate = Path(str(raw_path).strip())
        if candidate.is_absolute():
            resolved = candidate.resolve()
        else:
            resolved = (self.workspace / candidate).resolve()
        workspace = self.workspace.resolve()
        try:
            resolved.relative_to(workspace)
        except ValueError:
            raise ToolError(
                f"path {raw_path!r} is outside the workspace "
                f"({workspace}). Use a path relative to the project root."
            ) from None
        return resolved

    def rel(self, path: Path) -> str:
        try:
            return path.resolve().relative_to(self.workspace.resolve()).as_posix()
        except ValueError:
            return str(path)


@dataclass
class ToolResult:
    content: str
    ok: bool = True
    #  Not sent to the model; used by traces and the eval harness.
    metadata: dict[str, Any] = field(default_factory=dict)


class Tool(abc.ABC):
    name: str = ""
    description: str = ""
    #  JSON Schema for the arguments object.
    parameters: dict[str, Any] = {"type": "object", "properties": {}}
    #  Tools that change the workspace or run code are marked so the CLI can
    #  display them differently and the sandbox can gate them.
    mutating: bool = False

    @abc.abstractmethod
    def run(self, ctx: ToolContext, **kwargs: Any) -> ToolResult | str:
        """Execute. Raise ToolError for anything the model should retry."""

    # -- schema -------------------------------------------------------------

    def schema(self) -> dict[str, Any]:
        """The shape both Ollama and OpenAI-compatible APIs expect."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description.strip(),
                "parameters": self.parameters,
            },
        }

    # -- validation ---------------------------------------------------------

    def validate(self, arguments: dict[str, Any]) -> dict[str, Any]:
        """Check arguments against the schema.

        Returns a cleaned argument dict, or raises ToolError with a message
        written for the model rather than for a human.
        """
        schema = self.parameters or {}
        properties: dict[str, Any] = schema.get("properties", {}) or {}
        required: list[str] = schema.get("required", []) or []

        missing = [key for key in required if key not in arguments]
        if missing:
            raise ToolError(
                f"missing required argument(s): {', '.join(missing)}. "
                f"Expected keys: {', '.join(properties) or '(none)'}."
            )

        unknown = [key for key in arguments if key not in properties]
        if unknown and not schema.get("additionalProperties", False):
            raise ToolError(
                f"unknown argument(s): {', '.join(unknown)}. "
                f"Valid keys are: {', '.join(properties) or '(none)'}."
            )

        cleaned: dict[str, Any] = {}
        for key, value in arguments.items():
            spec = properties.get(key, {})
            expected = spec.get("type")
            if expected and expected in JSON_TYPES and value is not None:
                python_type = JSON_TYPES[expected]
                if expected == "number" and isinstance(value, bool):
                    raise ToolError(f"argument {key!r} must be a number, got boolean")
                if not isinstance(value, python_type):
                    #  Models commonly send "3" where 3 was wanted. Coerce the
                    #  safe cases and complain about the rest.
                    coerced = _coerce(value, expected)
                    if coerced is None:
                        raise ToolError(
                            f"argument {key!r} must be of type {expected}, "
                            f"got {type(value).__name__} ({value!r})"
                        )
                    value = coerced
            enum = spec.get("enum")
            if enum and value not in enum:
                raise ToolError(
                    f"argument {key!r} must be one of {enum}, got {value!r}"
                )
            cleaned[key] = value

        for key, spec in properties.items():
            if key not in cleaned and "default" in spec:
                cleaned[key] = spec["default"]

        return cleaned


def _coerce(value: Any, expected: str) -> Any:
    try:
        if expected == "string":
            return str(value)
        if expected == "integer" and isinstance(value, str) and value.strip().lstrip("-").isdigit():
            return int(value.strip())
        if expected == "number" and isinstance(value, str):
            return float(value.strip())
        if expected == "boolean" and isinstance(value, str):
            lowered = value.strip().lower()
            if lowered in {"true", "yes", "1"}:
                return True
            if lowered in {"false", "no", "0"}:
                return False
    except (TypeError, ValueError):
        return None
    return None


class ToolRegistry:
    """Name -> Tool, plus schema export and dispatch."""

    def __init__(self, tools: list[Tool] | None = None):
        self._tools: dict[str, Tool] = {}
        for tool in tools or []:
            self.register(tool)

    def register(self, tool: Tool) -> None:
        if not tool.name:
            raise ValueError(f"{type(tool).__name__} has no name")
        if tool.name in self._tools:
            raise ValueError(f"duplicate tool name: {tool.name}")
        self._tools[tool.name] = tool

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self):
        return iter(self._tools.values())

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            available = ", ".join(sorted(self._tools)) or "(none)"
            raise ToolError(
                f"unknown tool {name!r}. Available tools: {available}. "
                "Call one of those, or answer directly if no tool is needed."
            )
        return self._tools[name]

    def names(self) -> list[str]:
        return sorted(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.schema() for tool in self._tools.values()]

    def execute(
        self, name: str, arguments: dict[str, Any], ctx: ToolContext
    ) -> ToolResult:
        """Dispatch one call, converting every failure into a tool message."""
        try:
            tool = self.get(name)
            cleaned = tool.validate(arguments)
            result = tool.run(ctx, **cleaned)
        except ToolError as exc:
            return ToolResult(content=f"ERROR: {exc}", ok=False)
        except Exception as exc:  # defensive: a tool bug must not kill the run
            return ToolResult(
                content=f"ERROR: {type(exc).__name__}: {exc}",
                ok=False,
                metadata={"unexpected": True},
            )

        if isinstance(result, str):
            result = ToolResult(content=result)
        if len(result.content) > ctx.max_output_chars:
            kept = ctx.max_output_chars
            result.metadata["truncated_from"] = len(result.content)
            head = result.content[: kept // 2]
            tail = result.content[-kept // 2 :]
            result.content = (
                f"{head}\n\n... [truncated {len(result.content) - kept} characters] ...\n\n{tail}"
            )
        return result
