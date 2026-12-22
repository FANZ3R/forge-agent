"""The LangGraph port mirrors the raw loop, and adds interrupts.

These assert the port is a faithful twin of loop.Agent (same tools, same
edit lands) and that the framework features we ported for - checkpointing and
a human-in-the-loop interrupt before any tool runs - actually work.
"""

from __future__ import annotations

import pytest

from agent.config import Config
from agent.providers.mock import MockProvider, call, say
from agent.sandbox import Sandbox

pytest.importorskip("langgraph")

from agent.graph import LangGraphAgent  # noqa: E402  (after importorskip)


@pytest.fixture
def project(tmp_path):
    (tmp_path / "main.py").write_text(
        "def add(a, b):\n    return a - b\n", encoding="utf-8"
    )
    return tmp_path


@pytest.fixture
def config(project):
    return Config(workspace=project, trace_dir=None, approval_mode="allow", max_steps=20)


def graph_with(script, config, **kwargs):
    return LangGraphAgent(
        MockProvider(script=script),
        config=config,
        sandbox=Sandbox(workspace=config.workspace, approval_mode="allow", timeout=20),
        **kwargs,
    )


# -- faithful twin of the raw loop ------------------------------------------


def test_a_reply_without_tool_calls_ends_the_run(config):
    agent = graph_with([say("Nothing to do.")], config)
    state = agent.run("hello", thread_id="t1")
    assert agent.answer(state) == "Nothing to do."
    assert state["steps"] == 1


def test_tool_results_are_fed_back_and_the_loop_continues(config, project):
    agent = graph_with(
        [
            call("read_file", path="main.py"),
            call(
                "edit_file",
                path="main.py",
                search="    return a - b",
                replace="    return a + b",
            ),
            say("Fixed the operator."),
        ],
        config,
    )
    state = agent.run("fix add", thread_id="t2")
    assert agent.answer(state) == "Fixed the operator."
    assert "return a + b" in (project / "main.py").read_text(encoding="utf-8")


def test_the_transcript_alternates_assistant_and_tool(config):
    agent = graph_with([call("list_files"), say("done")], config)
    state = agent.run("look", thread_id="t3")
    roles = [m.role for m in state["messages"]]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    #  tool_call_id on the tool message matches the assistant's tool call.
    assert state["messages"][3].tool_call_id == state["messages"][2].tool_calls[0].id


# -- the reason we ported: interrupts + checkpointing -----------------------


def test_interrupt_pauses_before_any_tool_runs(config, project):
    """With interrupt_before_tools the graph stops before editing anything."""
    agent = graph_with(
        [
            call(
                "edit_file",
                path="main.py",
                search="    return a - b",
                replace="    return a + b",
            ),
            say("Fixed."),
        ],
        config,
        interrupt_before_tools=True,
    )
    agent.start("fix add", thread_id="hil")

    #  Paused: the file is untouched and the pending call is visible.
    assert "return a - b" in (project / "main.py").read_text(encoding="utf-8")
    pending = agent.pending_tool_calls("hil")
    assert [c.name for c in pending] == ["edit_file"]

    #  Approve by resuming. Now the edit lands and the run finishes.
    state = agent.resume(thread_id="hil")
    assert agent.answer(state) == "Fixed."
    assert "return a + b" in (project / "main.py").read_text(encoding="utf-8")


def test_checkpointer_remembers_the_thread(config):
    agent = graph_with([call("list_files"), say("done")], config)
    agent.run("look", thread_id="mem")
    snapshot = agent.graph.get_state({"configurable": {"thread_id": "mem"}})
    #  State survived in the checkpointer and the run is finished (no next node).
    assert snapshot.values["steps"] == 2
    assert snapshot.next == ()
