"""Tool validation, path safety, and the search/replace editor."""

from __future__ import annotations

import pytest

from agent.sandbox import Sandbox
from agent.tools import ToolContext, ToolRegistry, default_registry
from agent.tools.base import ToolError


@pytest.fixture
def workspace(tmp_path):
    (tmp_path / "main.py").write_text(
        "def add(a, b):\n    return a - b\n\n\ndef sub(a, b):\n    return a - b\n",
        encoding="utf-8",
    )
    (tmp_path / "pkg").mkdir()
    (tmp_path / "pkg" / "util.py").write_text("VALUE = 1\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def ctx(workspace):
    return ToolContext(
        workspace=workspace,
        sandbox=Sandbox(workspace=workspace, approval_mode="allow", timeout=30),
    )


@pytest.fixture
def registry():
    return default_registry()


# -- dispatch and validation -------------------------------------------------


def test_unknown_tool_lists_the_real_ones(registry, ctx):
    result = registry.execute("delete_everything", {}, ctx)
    assert not result.ok
    assert "unknown tool" in result.content
    assert "read_file" in result.content


def test_missing_required_argument_is_explained(registry, ctx):
    result = registry.execute("read_file", {}, ctx)
    assert not result.ok
    assert "missing required argument" in result.content
    assert "path" in result.content


def test_unknown_argument_is_rejected_with_the_valid_keys(registry, ctx):
    result = registry.execute("read_file", {"path": "main.py", "mode": "rb"}, ctx)
    assert not result.ok
    assert "unknown argument" in result.content


def test_string_integers_are_coerced(registry, ctx):
    result = registry.execute("read_file", {"path": "main.py", "start_line": "2"}, ctx)
    assert result.ok
    assert "return a - b" in result.content


def test_uncoercible_type_is_reported(registry, ctx):
    result = registry.execute("read_file", {"path": "main.py", "start_line": "two"}, ctx)
    assert not result.ok
    assert "must be of type integer" in result.content


def test_a_tool_that_raises_does_not_kill_the_run(ctx):
    from agent.tools.base import Tool

    class Exploding(Tool):
        name = "boom"
        description = "always fails"
        parameters = {"type": "object", "properties": {}}

        def run(self, ctx, **kwargs):
            raise ZeroDivisionError("nope")

    registry = ToolRegistry([Exploding()])
    result = registry.execute("boom", {}, ctx)
    assert not result.ok
    assert "ZeroDivisionError" in result.content


# -- path safety -------------------------------------------------------------


def test_paths_cannot_escape_the_workspace(ctx):
    with pytest.raises(ToolError) as excinfo:
        ctx.resolve("../../../etc/passwd")
    assert "outside the workspace" in str(excinfo.value)


def test_absolute_path_outside_workspace_is_refused(ctx, tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside") / "secret.txt"
    outside.write_text("secret", encoding="utf-8")
    with pytest.raises(ToolError):
        ctx.resolve(str(outside))


def test_missing_file_suggests_a_close_match(registry, ctx):
    result = registry.execute("read_file", {"path": "mian.py"}, ctx)
    assert not result.ok
    assert "does not exist" in result.content
    assert "main.py" in result.content, "a transposed name should be suggested"


def test_right_name_wrong_directory_is_pointed_at(registry, ctx):
    result = registry.execute("read_file", {"path": "src/util.py"}, ctx)
    assert not result.ok
    assert "pkg/util.py" in result.content


# -- read / list / search ----------------------------------------------------


def test_read_file_numbers_lines(registry, ctx):
    result = registry.execute("read_file", {"path": "main.py"}, ctx)
    assert result.ok
    assert "1  def add(a, b):" in result.content
    assert "lines 1-6 of 6" in result.content


def test_list_files_skips_noise(registry, ctx, workspace):
    (workspace / "__pycache__").mkdir()
    (workspace / "__pycache__" / "junk.pyc").write_text("x", encoding="utf-8")
    result = registry.execute("list_files", {}, ctx)
    assert "main.py" in result.content
    assert "__pycache__" not in result.content


def test_search_code_finds_a_symbol(registry, ctx):
    result = registry.execute("search_code", {"pattern": r"def add"}, ctx)
    assert result.ok
    assert "main.py" in result.content


def test_bad_regex_is_explained(registry, ctx):
    result = registry.execute("search_code", {"pattern": "def add("}, ctx)
    assert not result.ok
    assert "not a valid regular expression" in result.content


# -- editing -----------------------------------------------------------------


def test_edit_applies_an_exact_match(registry, ctx, workspace):
    result = registry.execute(
        "edit_file",
        {"path": "main.py", "search": "def add(a, b):\n    return a - b", "replace": "def add(a, b):\n    return a + b"},
        ctx,
    )
    assert result.ok
    assert "return a + b" in (workspace / "main.py").read_text(encoding="utf-8")


def test_ambiguous_search_is_refused_rather_than_guessed(registry, ctx, workspace):
    result = registry.execute(
        "edit_file", {"path": "main.py", "search": "    return a - b", "replace": "    return 0"}, ctx
    )
    assert not result.ok
    assert "appears 2 times" in result.content
    assert "return a - b" in (workspace / "main.py").read_text(encoding="utf-8")


def test_failed_match_shows_the_real_file(registry, ctx):
    result = registry.execute(
        "edit_file",
        {"path": "main.py", "search": "def add(a, b):\n    return a * b", "replace": "x"},
        ctx,
    )
    assert not result.ok
    assert "was not found" in result.content
    assert "Closest region" in result.content


def test_whitespace_drift_still_matches(registry, ctx, workspace):
    result = registry.execute(
        "edit_file",
        {"path": "main.py", "search": "def  add(a,   b):\n     return a - b", "replace": "def add(a, b):\n    return a + b"},
        ctx,
    )
    assert result.ok
    assert "whitespace-insensitive" in result.content


def test_pasted_line_numbers_are_stripped(registry, ctx, workspace):
    result = registry.execute(
        "edit_file",
        {"path": "main.py", "search": "1  def add(a, b):\n2      return a - b", "replace": "def add(a, b):\n    return a + b"},
        ctx,
    )
    assert result.ok, result.content
    assert "return a + b" in (workspace / "main.py").read_text(encoding="utf-8")


def test_edit_returns_a_diff(registry, ctx):
    result = registry.execute(
        "edit_file",
        {"path": "pkg/util.py", "search": "VALUE = 1", "replace": "VALUE = 2"},
        ctx,
    )
    assert result.ok
    assert "-VALUE = 1" in result.content
    assert "+VALUE = 2" in result.content


# -- writing -----------------------------------------------------------------


def test_write_refuses_to_clobber_an_unread_file(registry, ctx):
    result = registry.execute("write_file", {"path": "main.py", "content": "x = 1"}, ctx)
    assert not result.ok
    assert "have not read it" in result.content


def test_write_allows_overwrite_after_a_read(registry, ctx, workspace):
    registry.execute("read_file", {"path": "main.py"}, ctx)
    result = registry.execute("write_file", {"path": "main.py", "content": "x = 1"}, ctx)
    assert result.ok
    assert (workspace / "main.py").read_text(encoding="utf-8") == "x = 1\n"


def test_write_creates_parent_directories(registry, ctx, workspace):
    result = registry.execute(
        "write_file", {"path": "a/b/c.py", "content": "print(1)"}, ctx
    )
    assert result.ok
    assert (workspace / "a" / "b" / "c.py").exists()


# -- truncation --------------------------------------------------------------


def test_huge_tool_output_is_truncated(ctx, workspace):
    from agent.tools.base import Tool

    class Noisy(Tool):
        name = "noisy"
        description = "prints a lot"
        parameters = {"type": "object", "properties": {}}

        def run(self, ctx, **kwargs):
            return "x" * 50_000

    ctx.max_output_chars = 1000
    registry = ToolRegistry([Noisy()])
    result = registry.execute("noisy", {}, ctx)
    assert len(result.content) < 1500
    assert "truncated" in result.content
