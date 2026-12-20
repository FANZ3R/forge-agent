"""Command execution and test running, through the sandbox."""

from __future__ import annotations

from typing import Any

from ..sandbox import Sandbox, SandboxDenied
from .base import Tool, ToolContext, ToolError, ToolResult


class RunCommandTool(Tool):
    name = "run_command"
    description = """
Run a shell command in the project directory and return its exit code,
stdout and stderr.

Use it to run tests, linters, builds and short scripts. The command runs with
a timeout, inside the project directory only, and with API keys removed from
the environment. Dangerous commands are refused outright; anything outside a
known-safe set needs operator approval, which may be declined.

Prefer the most specific command: `pytest tests/test_x.py -q` beats `pytest`.
"""
    mutating = True
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "command": {
                "type": "string",
                "description": "The command line to run, e.g. 'pytest -q'.",
            },
            "cwd": {
                "type": "string",
                "description": "Directory to run in, relative to the project root. Default: the root.",
            },
            "timeout": {
                "type": "integer",
                "description": "Seconds before the command is killed. Default comes from config.",
            },
        },
        "required": ["command"],
    }

    def run(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        sandbox: Sandbox | None = ctx.sandbox
        if sandbox is None:
            raise ToolError("no sandbox is configured, so commands cannot be run")

        command = str(kwargs["command"]).strip()
        if not command:
            raise ToolError("command must not be empty")

        try:
            result = sandbox.run(
                command,
                cwd=kwargs.get("cwd"),
                timeout=kwargs.get("timeout"),
            )
        except SandboxDenied as exc:
            raise ToolError(str(exc)) from None

        ctx.state.setdefault("commands", []).append(command)
        return ToolResult(
            content=result.render(),
            ok=result.ok,
            metadata={
                "exit_code": result.exit_code,
                "timed_out": result.timed_out,
                "duration_s": round(result.duration_s, 2),
            },
        )


class RunTestsTool(Tool):
    name = "run_tests"
    description = """
Run the project's test suite and report whether it passed.

This is how you check that a change actually works, and it is the definition
of done for most tasks: keep working until this reports success. It
auto-detects pytest, npm test, go test or cargo test when no command is given.
"""
    mutating = True
    parameters: dict[str, Any] = {
        "type": "object",
        "properties": {
            "target": {
                "type": "string",
                "description": "Optional file, directory or test id to limit the run to.",
            },
            "command": {
                "type": "string",
                "description": "Override the auto-detected test command entirely.",
            },
        },
    }

    def run(self, ctx: ToolContext, **kwargs: Any) -> ToolResult:
        sandbox: Sandbox | None = ctx.sandbox
        if sandbox is None:
            raise ToolError("no sandbox is configured, so tests cannot be run")

        command = kwargs.get("command") or self._detect(ctx, kwargs.get("target"))
        try:
            result = sandbox.run(command)
        except SandboxDenied as exc:
            raise ToolError(str(exc)) from None

        ctx.state["last_test_passed"] = result.ok
        ctx.state.setdefault("test_runs", []).append(
            {"command": command, "passed": result.ok}
        )
        verdict = "TESTS PASSED" if result.ok else "TESTS FAILED"
        return ToolResult(
            content=f"{verdict}\n{result.render()}",
            ok=result.ok,
            metadata={"passed": result.ok, "command": command},
        )

    def _detect(self, ctx: ToolContext, target: str | None) -> str:
        root = ctx.workspace
        suffix = f" {target}" if target else ""
        if (root / "pytest.ini").exists() or (root / "tests").is_dir() or any(
            root.glob("test_*.py")
        ) or (root / "pyproject.toml").exists():
            return f"python -m pytest -q{suffix}"
        if (root / "package.json").exists():
            return f"npm test --silent{suffix}"
        if (root / "go.mod").exists():
            return f"go test ./...{suffix}"
        if (root / "Cargo.toml").exists():
            return f"cargo test{suffix}"
        if (root / "Makefile").exists():
            return "make test"
        raise ToolError(
            "could not detect a test command for this project. "
            "Pass `command` explicitly, for example 'python -m pytest -q'."
        )
