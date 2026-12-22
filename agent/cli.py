"""Terminal UI.

Boilerplate on purpose: argument parsing and rendering carry no interview
value and no design decisions. The interesting code is in loop.py, tools/ and
sandbox.py.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from .config import Config, find_dotenv
from .loop import Agent
from .providers.base import Provider
from .providers.mock import MockProvider, say
from .providers.router import Router, build_chain
from .sandbox import Sandbox, cli_approver
from .tools import default_registry, read_only_registry
from .trace import Tracer

try:
    from rich.console import Console
    from rich.panel import Panel
    from rich.syntax import Syntax
    from rich.table import Table

    RICH = True
except ImportError:  # pragma: no cover - rich is optional
    RICH = False
    Console = None  # type: ignore


class Renderer:
    """Prints agent events. Uses rich when available, plain text otherwise."""

    ICONS = {
        "list_files": "ls",
        "search_code": "search",
        "read_file": "read",
        "edit_file": "edit",
        "write_file": "write",
        "run_command": "run",
        "run_tests": "test",
    }

    def __init__(self, verbose: bool = False, quiet: bool = False):
        self.verbose = verbose
        self.quiet = quiet
        self.console = Console() if RICH else None

    def _print(self, text: str, style: str | None = None) -> None:
        if self.quiet:
            return
        if self.console:
            self.console.print(text, style=style, highlight=False)
        else:
            print(_strip_markup(text))

    def __call__(self, kind: str, data: dict[str, Any]) -> None:
        if kind == "run_start":
            self._print(f"[bold]task[/bold] {data['task']}", None)
            self._print(
                f"[dim]tools: {', '.join(data['tools'])}  max steps: {data['max_steps']}[/dim]"
            )
        elif kind == "assistant" and data.get("content"):
            self._print(f"\n[cyan]{data['content'].strip()}[/cyan]")
        elif kind == "tool_call":
            label = self.ICONS.get(data["name"], data["name"])
            args = _short_args(data["arguments"])
            self._print(f"  [yellow]{label}[/yellow] {args}")
        elif kind == "tool_result":
            if not data["ok"]:
                first = data["content"].splitlines()[0] if data["content"] else ""
                self._print(f"    [red]{first[:200]}[/red]")
            elif self.verbose:
                body = data["content"]
                body = body if len(body) < 2000 else body[:2000] + "\n..."
                self._print(f"[dim]{body}[/dim]")
        elif kind == "error":
            self._print(f"[red]error: {data['message']}[/red]")


def _short_args(arguments: dict[str, Any]) -> str:
    parts = []
    for key, value in arguments.items():
        text = str(value).replace("\n", " ")
        if len(text) > 70:
            text = text[:70] + "..."
        parts.append(f"{key}={text}")
    return " ".join(parts)


def _strip_markup(text: str) -> str:
    import re

    return re.sub(r"\[/?[a-zA-Z ]+\]", "", text)


def make_provider(name: str | None, config: Config) -> Provider:
    if name == "mock":
        return MockProvider(script=[say("mock provider: nothing to do")])
    chain = build_chain(config)
    if name:
        chain = [p for p in chain if p.name == name]
        if not chain:
            raise SystemExit(
                f"provider {name!r} is not configured or has no API key. "
                f"Configured order: {[p.name for p in config.providers]}"
            )
    return Router(chain)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="forge",
        description="A coding agent that reads a repo, edits it and runs its tests.",
    )
    parser.add_argument("task", nargs="*", help="What the agent should do.")
    parser.add_argument("-C", "--cwd", default=".", help="Project directory.")
    parser.add_argument("-p", "--provider", help="Force one provider: ollama, groq, nvidia, zai, mock.")
    parser.add_argument("-m", "--model", help="Override the model id for that provider.")
    parser.add_argument("-s", "--max-steps", type=int, help="Step limit for the run.")
    parser.add_argument(
        "--approval",
        choices=["ask", "allow", "deny"],
        help="What to do with commands outside the safe list.",
    )
    parser.add_argument("--read-only", action="store_true", help="Disable editing and command tools.")
    parser.add_argument("--plan", action="store_true", help="Ask the model to plan before acting.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Print full tool output.")
    parser.add_argument("-q", "--quiet", action="store_true", help="Print only the final answer.")
    parser.add_argument("--json", action="store_true", help="Print the run result as JSON.")
    parser.add_argument("--no-trace", action="store_true", help="Do not write a trace file.")
    parser.add_argument("--mcp", action="append", default=[],
                        help="Attach an MCP server: 'name=command args'. Repeatable.")
    parser.add_argument("--doctor", action="store_true", help="Check the environment and exit.")
    parser.add_argument("--list-tools", action="store_true", help="Print the tool schemas and exit.")
    return parser


def doctor(config: Config) -> int:
    from .providers.router import build_provider

    print(f"workspace      : {config.workspace}")
    print(f"provider order : {[p.name for p in config.providers]}")
    print(f"approval mode  : {config.approval_mode}")
    print(f"token budget   : {config.token_budget}  num_ctx: {config.num_ctx}")
    print(f"trace dir      : {config.trace_dir}")
    print("")
    any_ok = False
    for spec in config.providers:
        if not spec.usable:
            print(f"  {spec.name:<8} not configured (no API key or model)")
            continue
        provider = build_provider(spec, config)
        ok = provider.health()
        any_ok = any_ok or ok
        print(f"  {spec.name:<8} {'reachable' if ok else 'UNREACHABLE':<12} {spec.model}")
    print("")
    import shutil

    print(f"  ripgrep  {'found' if shutil.which('rg') else 'not found (python fallback in use)'}")
    print(f"  docker   {'found' if shutil.which('docker') else 'not found (subprocess sandbox in use)'}")
    if not any_ok:
        print("\nNo provider is reachable. Start Ollama, or add an API key to .env.")
        return 1
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    #  Resolve the .env BEFORE chdir. The agent is normally pointed at some
    #  other directory, and that directory has no .env of ours; loading after
    #  the chdir silently falls back to every default, which looks like the
    #  wrong model being configured rather than the wrong file being read.
    env_file = find_dotenv()
    workspace = Path(args.cwd).resolve()
    os.chdir(workspace)
    config = Config.from_env(workspace, env_file=env_file)
    if args.approval:
        config.approval_mode = args.approval
    if args.max_steps:
        config.max_steps = args.max_steps
    if args.model and args.provider:
        for spec in config.providers:
            if spec.name == args.provider:
                spec.model = args.model
    if args.no_trace:
        config.trace_dir = None

    if args.doctor:
        return doctor(config)

    registry = read_only_registry() if args.read_only else default_registry()

    for spec in args.mcp:
        _attach_mcp(registry, spec)

    if args.list_tools:
        print(json.dumps(registry.schemas(), indent=2))
        return 0

    task = " ".join(args.task).strip()
    if not task:
        if sys.stdin.isatty():
            return _repl(config, registry, args)
        task = sys.stdin.read().strip()
    if not task:
        print("nothing to do. Pass a task, or pipe one in.", file=sys.stderr)
        return 2

    provider = make_provider(args.provider, config)
    renderer = Renderer(verbose=args.verbose, quiet=args.quiet or args.json)
    agent = Agent(
        provider,
        config=config,
        registry=registry,
        sandbox=Sandbox(
            workspace=workspace,
            timeout=config.command_timeout,
            approval_mode=config.approval_mode,
            approve=cli_approver,
        ),
        tracer=Tracer(directory=config.trace_dir),
        on_event=renderer,
        plan_first=args.plan,
    )

    result = agent.run(task)

    if args.json:
        print(json.dumps(
            {
                "answer": result.answer,
                "stop_reason": result.stop_reason,
                "steps": result.steps,
                "files_changed": result.files_changed,
                "commands_run": result.commands_run,
                "tests_passed": result.tests_passed,
                "trace": result.trace,
            },
            indent=2,
        ))
    else:
        print("")
        if RICH:
            Console().print(Panel(result.answer, title=f"{result.stop_reason} in {result.steps} steps"))
        else:
            print(f"--- {result.stop_reason} in {result.steps} steps ---")
            print(result.answer)
        if result.files_changed:
            print("files changed: " + ", ".join(result.files_changed))
        if result.trace.get("trace_file"):
            print(f"trace: {result.trace['trace_file']}")

    return 0 if result.ok else 1


def _repl(config: Config, registry: Any, args: Any) -> int:
    """Interactive mode: keep one agent, feed it tasks."""
    provider = make_provider(args.provider, config)
    renderer = Renderer(verbose=args.verbose)
    print("forge interactive. Type a task, or 'exit'.\n")
    while True:
        try:
            task = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if task in {"exit", "quit", ":q"}:
            return 0
        if not task:
            continue
        agent = Agent(
            provider,
            config=config,
            registry=registry,
            tracer=Tracer(directory=config.trace_dir),
            on_event=renderer,
            plan_first=args.plan,
        )
        result = agent.run(task)
        print(f"\n{result.answer}\n")


def _attach_mcp(registry: Any, spec: str) -> None:
    from .mcp_client import attach_mcp_server

    name, _, command = spec.partition("=")
    if not command:
        raise SystemExit(f"--mcp expects 'name=command args', got {spec!r}")
    attach_mcp_server(registry, name=name, command=command)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
