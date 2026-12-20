"""Code intelligence: a repository map.

The problem: an agent that has to read whole files to find out what exists
spends its context on imports and boilerplate. The fix used by every serious
coding agent is a repo map - every file reduced to its declarations.

tree-sitter does this properly. It parses incrementally, is error tolerant
(so a file mid-edit still maps), and has a grammar per language. We query the
concrete syntax tree for definition nodes and print their signature line.

When tree-sitter is not installed the regex fallback still produces a usable
map for the common languages. Degrading instead of failing matters: this tool
is the first thing an agent calls.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

SKIP_DIRS = {
    ".git", "__pycache__", ".venv", "venv", "node_modules", "dist", "build",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", ".tox", "target",
    ".next", ".cache", "site-packages", ".forge", "traces",
}

LANGUAGE_BY_SUFFIX = {
    ".py": "python",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".go": "go",
    ".rs": "rust",
    ".java": "java",
    ".rb": "ruby",
    ".c": "c",
    ".h": "c",
    ".cpp": "cpp",
    ".hpp": "cpp",
}

#  One pattern per language, matching a declaration's first line.
REGEX_RULES: dict[str, list[tuple[str, str]]] = {
    "python": [
        (r"^\s*class\s+(\w+)", "class"),
        (r"^\s*(?:async\s+)?def\s+(\w+)", "def"),
    ],
    "javascript": [
        (r"^\s*(?:export\s+)?class\s+(\w+)", "class"),
        (r"^\s*(?:export\s+)?(?:async\s+)?function\s+(\w+)", "function"),
        (r"^\s*(?:export\s+)?const\s+(\w+)\s*=\s*(?:async\s*)?\(", "const fn"),
    ],
    "typescript": [
        (r"^\s*(?:export\s+)?(?:abstract\s+)?class\s+(\w+)", "class"),
        (r"^\s*(?:export\s+)?interface\s+(\w+)", "interface"),
        (r"^\s*(?:export\s+)?type\s+(\w+)", "type"),
        (r"^\s*(?:export\s+)?(?:async\s+)?function\s+(\w+)", "function"),
    ],
    "go": [
        (r"^\s*func\s+(?:\([^)]*\)\s*)?(\w+)", "func"),
        (r"^\s*type\s+(\w+)", "type"),
    ],
    "rust": [
        (r"^\s*(?:pub\s+)?fn\s+(\w+)", "fn"),
        (r"^\s*(?:pub\s+)?struct\s+(\w+)", "struct"),
        (r"^\s*(?:pub\s+)?enum\s+(\w+)", "enum"),
        (r"^\s*impl(?:<[^>]*>)?\s+(\w+)", "impl"),
    ],
    "java": [
        (r"^\s*(?:public|private|protected)?\s*(?:final\s+)?class\s+(\w+)", "class"),
        (r"^\s*(?:public|private|protected)\s+[\w<>\[\], ]+\s+(\w+)\s*\(", "method"),
    ],
    "ruby": [
        (r"^\s*class\s+(\w+)", "class"),
        (r"^\s*def\s+(\w+)", "def"),
    ],
    "c": [(r"^[\w\*\s]+\s+(\w+)\s*\([^;]*\)\s*\{", "function")],
    "cpp": [
        (r"^\s*class\s+(\w+)", "class"),
        (r"^[\w\*:&\s<>]+\s+(\w+)\s*\([^;]*\)\s*\{", "function"),
    ],
}

#  tree-sitter node types that introduce a named definition.
TS_DEFINITION_NODES = {
    "python": {"class_definition", "function_definition"},
    "javascript": {"class_declaration", "function_declaration", "method_definition"},
    "typescript": {
        "class_declaration", "function_declaration", "method_definition",
        "interface_declaration", "type_alias_declaration",
    },
    "go": {"function_declaration", "method_declaration", "type_declaration"},
    "rust": {"function_item", "struct_item", "enum_item", "impl_item", "trait_item"},
}


@dataclass
class Symbol:
    kind: str
    name: str
    line: int
    signature: str

    def render(self) -> str:
        return f"  {self.line:>5}  {self.signature.strip()[:140]}"


def _iter_source_files(root: Path, suffixes: Iterable[str] | None = None) -> list[Path]:
    wanted = set(suffixes) if suffixes else set(LANGUAGE_BY_SUFFIX)
    files: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        if any(part in SKIP_DIRS for part in path.parts):
            continue
        if path.suffix.lower() in wanted:
            files.append(path)
    return sorted(files)


# -- tree-sitter path --------------------------------------------------------


def _tree_sitter_parser(language: str):
    """Return a Parser for `language`, or None if unavailable."""
    try:
        from tree_sitter import Language, Parser
    except ImportError:
        return None

    module_names = {
        "python": "tree_sitter_python",
        "javascript": "tree_sitter_javascript",
        "typescript": "tree_sitter_typescript",
        "go": "tree_sitter_go",
        "rust": "tree_sitter_rust",
    }
    module_name = module_names.get(language)
    if not module_name:
        return None
    try:
        module = __import__(module_name)
        raw = module.language_typescript() if language == "typescript" else module.language()
        parser = Parser(Language(raw))
        return parser
    except Exception:
        return None


def _symbols_tree_sitter(path: Path, language: str) -> list[Symbol] | None:
    parser = _tree_sitter_parser(language)
    if parser is None:
        return None
    try:
        source = path.read_bytes()
        tree = parser.parse(source)
    except Exception:
        return None

    wanted = TS_DEFINITION_NODES.get(language, set())
    lines = source.decode("utf-8", errors="replace").splitlines()
    found: list[Symbol] = []

    def walk(node) -> None:
        if node.type in wanted:
            name_node = node.child_by_field_name("name")
            name = (
                source[name_node.start_byte : name_node.end_byte].decode(
                    "utf-8", errors="replace"
                )
                if name_node
                else "<anonymous>"
            )
            line_number = node.start_point[0] + 1
            signature = lines[line_number - 1] if line_number - 1 < len(lines) else name
            found.append(Symbol(node.type, name, line_number, signature))
        for child in node.children:
            walk(child)

    walk(tree.root_node)
    return found


# -- regex fallback ----------------------------------------------------------


def _symbols_regex(path: Path, language: str) -> list[Symbol]:
    rules = REGEX_RULES.get(language, [])
    if not rules:
        return []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    found: list[Symbol] = []
    for number, line in enumerate(text.splitlines(), start=1):
        if len(line) > 400:
            continue
        for pattern, kind in rules:
            match = re.match(pattern, line)
            if match:
                found.append(Symbol(kind, match.group(1), number, line))
                break
    return found


def file_symbols(path: Path) -> list[Symbol]:
    language = LANGUAGE_BY_SUFFIX.get(path.suffix.lower())
    if not language:
        return []
    via_ts = _symbols_tree_sitter(path, language)
    if via_ts is not None and via_ts:
        return via_ts
    return _symbols_regex(path, language)


def repo_map(
    root: str | Path,
    *,
    suffixes: Iterable[str] | None = None,
    max_files: int = 200,
    max_symbols_per_file: int = 40,
) -> str:
    """A compact map of every declaration in the project."""
    root_path = Path(root).resolve()
    if not root_path.is_dir():
        return f"{root_path} is not a directory"

    files = _iter_source_files(root_path, suffixes)
    if not files:
        return f"No source files found under {root_path}"

    truncated_files = files[:max_files]
    backend = "tree-sitter" if _tree_sitter_parser("python") else "regex fallback"
    out: list[str] = [
        f"Repository map of {root_path.name} ({len(files)} source files, parser: {backend})",
        "",
    ]
    total_symbols = 0

    for path in truncated_files:
        symbols = file_symbols(path)
        if not symbols:
            continue
        total_symbols += len(symbols)
        rel = path.relative_to(root_path).as_posix()
        out.append(f"{rel}")
        for symbol in symbols[:max_symbols_per_file]:
            out.append(symbol.render())
        if len(symbols) > max_symbols_per_file:
            out.append(f"  ... {len(symbols) - max_symbols_per_file} more")
        out.append("")

    if len(files) > max_files:
        out.append(f"... {len(files) - max_files} more files not shown")
    out.insert(1, f"{total_symbols} declarations shown")
    return "\n".join(out)


def find_definition(root: str | Path, symbol: str) -> str:
    """Where is this name defined?"""
    root_path = Path(root).resolve()
    hits: list[str] = []
    for path in _iter_source_files(root_path):
        for found in file_symbols(path):
            if found.name == symbol:
                rel = path.relative_to(root_path).as_posix()
                hits.append(f"{rel}:{found.line}: {found.signature.strip()[:160]}")
    if not hits:
        return f"No definition of {symbol!r} found. Try search_code for a text search."
    return "\n".join(hits)
