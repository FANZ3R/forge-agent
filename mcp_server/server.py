"""Our own MCP server.

It exposes the agent's code-intelligence capability to *any* MCP client -
Claude Desktop, our own agent, an IDE - without any of them importing our
code. That is the N+M argument made concrete.

All three MCP primitives are here on purpose, because the distinction is the
first thing an interview asks about:

  * tools     - model controlled. The model decides to call them.
  * resources - application controlled. The client decides what to load into
                context; they are addressed by URI and have no side effects.
  * prompts   - user controlled. Named templates a user picks from a menu.

Transport: stdio by default (the server is a child process of the client, one
process per client, no network surface at all), or streamable HTTP when the
server has to be remote. Choosing stdio for a local tool server is a security
decision as much as a convenience one.

Run it:
    python -m mcp_server.server                     # stdio, read only
    python -m mcp_server.server --allow-write       # also expose edits
    python -m mcp_server.server --http --port 8787  # remote transport
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

#  SDK compatibility. In mcp 2.x FastMCP was renamed to MCPServer; the
#  decorator API (.tool / .resource / .prompt / .run) is the same, so one
#  shim covers both majors and the rest of this file does not care.
try:
    from mcp.server.mcpserver import MCPServer as _ServerClass  # mcp >= 2

    MCP_MAJOR = 2
except ImportError:  # pragma: no cover - mcp 1.x
    try:
        from mcp.server.fastmcp import FastMCP as _ServerClass

        MCP_MAJOR = 1
    except ImportError:
        print(
            "The 'mcp' package is required to run the server: pip install mcp",
            file=sys.stderr,
        )
        raise

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.sandbox import Sandbox, SandboxDenied  # noqa: E402
from agent.tools import ToolContext  # noqa: E402
from agent.tools.edit import EditFileTool  # noqa: E402
from agent.tools.files import ListFilesTool, ReadFileTool, WriteFileTool  # noqa: E402
from agent.tools.search import SearchCodeTool  # noqa: E402
from mcp_server.code_intel import find_definition, repo_map  # noqa: E402

ROOT = Path(os.environ.get("FORGE_MCP_ROOT", os.getcwd())).resolve()
ALLOW_WRITE = os.environ.get("FORGE_MCP_ALLOW_WRITE", "").lower() in {"1", "true", "yes"}

mcp = _ServerClass(
    "forge-code-intel",
    instructions=(
        "Code intelligence for a single project directory: a map of every "
        "declaration, definition lookup, fast regex search and file reading. "
        "Call project_map first to see what exists before reading files."
    ),
)

_ctx = ToolContext(
    workspace=ROOT,
    sandbox=Sandbox(workspace=ROOT, approval_mode="deny"),
    max_output_chars=20000,
)
_list = ListFilesTool()
_read = ReadFileTool()
_search = SearchCodeTool()
_edit = EditFileTool()
_write = WriteFileTool()


def _run(tool, **kwargs) -> str:
    """Adapt a forge Tool to an MCP tool return value."""
    from agent.tools.base import ToolError

    try:
        cleaned = tool.validate(kwargs)
        result = tool.run(_ctx, **cleaned)
    except ToolError as exc:
        return f"ERROR: {exc}"
    except SandboxDenied as exc:
        return f"REFUSED: {exc}"
    return result if isinstance(result, str) else result.content


# ---------------------------------------------------------------------------
# Tools (model controlled)
# ---------------------------------------------------------------------------


@mcp.tool()
def list_project_files(path: str = ".", pattern: str = "", max_depth: int = 4) -> str:
    """List files and directories in the project, skipping build and VCS folders.

    Args:
        path: Directory relative to the project root.
        pattern: Optional glob on the file name, e.g. '*.py'.
        max_depth: How many levels to descend.
    """
    kwargs = {"path": path, "max_depth": max_depth}
    if pattern:
        kwargs["pattern"] = pattern
    return _run(_list, **kwargs)


@mcp.tool()
def read_project_file(path: str, start_line: int = 0, end_line: int = 0) -> str:
    """Read a text file from the project, returned with line numbers.

    Args:
        path: File path relative to the project root.
        start_line: First line to return (1-based). 0 means the beginning.
        end_line: Last line to return, inclusive. 0 means the end of the file.
    """
    kwargs: dict = {"path": path}
    if start_line:
        kwargs["start_line"] = start_line
    if end_line:
        kwargs["end_line"] = end_line
    return _run(_read, **kwargs)


@mcp.tool()
def search_project(pattern: str, glob: str = "", max_results: int = 80) -> str:
    """Search the project for a regular expression, ripgrep-backed.

    Args:
        pattern: Regular expression to find.
        glob: Optional file-name glob to narrow the search, e.g. '*.py'.
        max_results: Maximum matching lines to return.
    """
    kwargs: dict = {"pattern": pattern, "max_results": max_results}
    if glob:
        kwargs["glob"] = glob
    return _run(_search, **kwargs)


@mcp.tool()
def project_map(suffixes: str = "", max_files: int = 200) -> str:
    """A map of every class and function in the project, with line numbers.

    Call this before reading files: it shows what exists and where, at a
    fraction of the tokens of reading the files themselves.

    Args:
        suffixes: Comma separated extensions to include, e.g. '.py,.ts'. Empty means all known languages.
        max_files: Maximum number of files to include in the map.
    """
    wanted = [s.strip() for s in suffixes.split(",") if s.strip()] or None
    return repo_map(ROOT, suffixes=wanted, max_files=max_files)


@mcp.tool()
def where_defined(symbol: str) -> str:
    """Find where a class or function is defined.

    Args:
        symbol: Exact name of the class or function.
    """
    return find_definition(ROOT, symbol)


def register_write_tools() -> None:
    """Editing tools are opt-in.

    A server that can only read is a much smaller thing to trust, and most
    clients attach a code-intel server for reading. Writing is enabled with
    --allow-write or FORGE_MCP_ALLOW_WRITE=1.
    """

    @mcp.tool()
    def edit_project_file(path: str, search: str, replace: str) -> str:
        """Replace an exact block of text in a file.

        Args:
            path: File path relative to the project root.
            search: Exact text to find; must appear exactly once.
            replace: Replacement text. Empty deletes the block.
        """
        return _run(_edit, path=path, search=search, replace=replace)

    @mcp.tool()
    def write_project_file(path: str, content: str) -> str:
        """Create a new file, or overwrite one that has already been read.

        Args:
            path: File path relative to the project root.
            content: Complete contents of the file.
        """
        return _run(_write, path=path, content=content)


_WRITE_TOOLS_REGISTERED = False

if ALLOW_WRITE:
    register_write_tools()
    _WRITE_TOOLS_REGISTERED = True


# ---------------------------------------------------------------------------
# Resources (application controlled): addressed by URI, no side effects
# ---------------------------------------------------------------------------


@mcp.resource("project://map")
def resource_map() -> str:
    """The repository map, as a loadable context document."""
    return repo_map(ROOT)


@mcp.resource("project://file/{path}")
def resource_file(path: str) -> str:
    """The raw contents of one project file."""
    target = (ROOT / path).resolve()
    try:
        target.relative_to(ROOT)
    except ValueError:
        return f"ERROR: {path} is outside the project root"
    if not target.is_file():
        return f"ERROR: {path} is not a file"
    return target.read_text(encoding="utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Prompts (user controlled): templates a user picks from a menu
# ---------------------------------------------------------------------------


@mcp.prompt()
def investigate_bug(symptom: str) -> str:
    """Template: localise a bug from a symptom."""
    return (
        f"A user reports: {symptom}\n\n"
        "Use project_map to see what exists, then search_project for the terms "
        "in the report, then read only the functions that matter. Name the "
        "file and line you believe is responsible and say why, before "
        "proposing a change."
    )


@mcp.prompt()
def review_file(path: str) -> str:
    """Template: review one file for correctness."""
    return (
        f"Read {path} with read_project_file and review it for correctness.\n"
        "Report only problems you can point at a specific line for. "
        "For each one give the line, what goes wrong, and the smallest fix."
    )


def main() -> None:
    global ROOT, _WRITE_TOOLS_REGISTERED

    parser = argparse.ArgumentParser(description="forge MCP server")
    parser.add_argument("--root", default=str(ROOT), help="Project directory to serve.")
    parser.add_argument("--allow-write", action="store_true", help="Expose editing tools too.")
    parser.add_argument("--http", action="store_true", help="Use streamable HTTP instead of stdio.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()

    ROOT = Path(args.root).resolve()
    _ctx.workspace = ROOT
    _ctx.sandbox = Sandbox(workspace=ROOT, approval_mode="deny")

    if args.allow_write and not _WRITE_TOOLS_REGISTERED:
        register_write_tools()
        _WRITE_TOOLS_REGISTERED = True

    if args.http:
        if MCP_MAJOR >= 2:
            mcp.run(transport="streamable-http", host=args.host, port=args.port)
        else:  # pragma: no cover - mcp 1.x keeps transport settings on the object
            mcp.settings.host = args.host
            mcp.settings.port = args.port
            mcp.run(transport="streamable-http")
    else:
        #  stdio: the server is a child process of one client. No port, no
        #  listening socket, no auth problem. This is the right default for a
        #  tool server that reads local source.
        mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
