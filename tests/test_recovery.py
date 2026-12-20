"""Recovering a tool call a small model emitted as prose.

Observed for real with qwen2.5-coder:1.5b: the model writes the call it wants
inside a ```json fence instead of emitting it through the chat template, so
the runtime reports no tool calls and the agent stops on step 1 having done
nothing.
"""

from __future__ import annotations

from agent.config import Config
from agent.loop import Agent
from agent.messages import Message, recover_tool_calls_from_text

VALID = frozenset({"read_file", "list_files", "edit_file"})


# -- the three shapes models actually emit -----------------------------------


def test_recovers_from_a_json_fence():
    text = '```json\n{"name": "read_file", "arguments": {"path": "calc.py"}}\n```'
    calls, remaining = recover_tool_calls_from_text(text, VALID)
    assert len(calls) == 1
    assert calls[0].name == "read_file"
    assert calls[0].arguments == {"path": "calc.py"}
    assert remaining == ""


def test_recovers_from_a_tool_call_tag():
    text = '<tool_call>{"name": "list_files", "arguments": {}}</tool_call>'
    calls, _ = recover_tool_calls_from_text(text, VALID)
    assert [c.name for c in calls] == ["list_files"]


def test_recovers_from_a_bare_object():
    text = 'I will do this:\n{"name": "read_file", "arguments": {"path": "a.py"}}'
    calls, remaining = recover_tool_calls_from_text(text, VALID)
    assert len(calls) == 1
    assert "I will do this" in remaining


def test_recovers_the_openai_function_wrapper():
    text = '```json\n{"function": {"name": "read_file", "arguments": {"path": "a.py"}}}\n```'
    calls, _ = recover_tool_calls_from_text(text, VALID)
    assert [c.name for c in calls] == ["read_file"]


def test_recovers_stringified_arguments():
    text = '{"name": "read_file", "arguments": "{\\"path\\": \\"a.py\\"}"}'
    calls, _ = recover_tool_calls_from_text(text, VALID)
    assert calls[0].arguments == {"path": "a.py"}


def test_recovers_several_calls():
    text = (
        '```json\n{"name": "list_files", "arguments": {}}\n```\n'
        'then\n```json\n{"name": "read_file", "arguments": {"path": "a.py"}}\n```'
    )
    calls, _ = recover_tool_calls_from_text(text, VALID)
    assert [c.name for c in calls] == ["list_files", "read_file"]


# -- what must NOT be recovered ---------------------------------------------


def test_an_unknown_tool_name_is_not_executed():
    text = '```json\n{"name": "rm_rf", "arguments": {"path": "/"}}\n```'
    calls, remaining = recover_tool_calls_from_text(text, VALID)
    assert calls == []
    assert remaining == text


def test_discussing_json_does_not_become_an_execution():
    text = 'The config file looks like {"name": "my-project", "version": "1.0"}.'
    calls, _ = recover_tool_calls_from_text(text, VALID)
    assert calls == []


def test_a_plain_answer_is_left_alone():
    text = "I fixed the sign bug in calc.py and the tests pass."
    calls, remaining = recover_tool_calls_from_text(text, VALID)
    assert calls == []
    assert remaining == text


def test_broken_json_is_not_recovered():
    text = '```json\n{"name": "read_file", "arguments": {"path": \n```'
    calls, _ = recover_tool_calls_from_text(text, VALID)
    assert calls == []


# -- end to end in the loop --------------------------------------------------


def test_the_loop_executes_a_prose_tool_call(tmp_path):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    config = Config(workspace=tmp_path, trace_dir=None, approval_mode="deny")

    from agent.providers.mock import MockProvider

    provider = MockProvider(
        script=[
            Message(
                role="assistant",
                content='```json\n{"name": "read_file", "arguments": {"path": "calc.py"}}\n```',
            ),
            Message(role="assistant", content="calc.py subtracts instead of adding."),
        ]
    )
    result = Agent(provider, config=config).run("look at calc.py")

    assert result.steps == 2, "the run should not have stopped on step 1"
    tool_messages = [m for m in result.messages if m.role == "tool"]
    assert tool_messages, "the recovered call was never executed"
    assert "return a - b" in tool_messages[0].content


def test_a_genuine_answer_still_ends_the_run(tmp_path):
    config = Config(workspace=tmp_path, trace_dir=None)

    from agent.providers.mock import MockProvider

    provider = MockProvider(script=[Message(role="assistant", content="All done.")])
    result = Agent(provider, config=config).run("anything")
    assert result.steps == 1
    assert result.stop_reason == "answered"
