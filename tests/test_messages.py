"""The provider dialect difference, pinned by tests.

This is the gotcha that costs an afternoon when you switch providers:
Ollama's native API hands back tool arguments as a dict, every
OpenAI-compatible endpoint hands back a JSON string.
"""

from __future__ import annotations

import json

from agent.messages import Message, ToolCall, assistant, system, tool_result, user


def test_ollama_dialect_arguments_are_a_dict():
    payload = {"function": {"name": "read_file", "arguments": {"path": "main.py"}}}
    call = ToolCall.from_wire(payload)
    assert call.name == "read_file"
    assert call.arguments == {"path": "main.py"}
    assert call.parse_error is None


def test_openai_dialect_arguments_are_a_json_string():
    payload = {
        "id": "call_1",
        "function": {"name": "read_file", "arguments": '{"path": "main.py"}'},
    }
    call = ToolCall.from_wire(payload)
    assert call.arguments == {"path": "main.py"}
    assert call.id == "call_1"


def test_broken_json_becomes_a_parse_error_not_an_exception():
    payload = {"function": {"name": "edit_file", "arguments": '{"path": "a.py", '}}
    call = ToolCall.from_wire(payload)
    assert call.parse_error is not None
    assert call.arguments == {}
    assert "a.py" in (call.raw_arguments or "")


def test_non_object_json_is_rejected():
    call = ToolCall.from_wire({"function": {"name": "x", "arguments": "[1, 2]"}})
    assert call.parse_error is not None
    assert "object" in call.parse_error


def test_empty_arguments_are_allowed():
    call = ToolCall.from_wire({"function": {"name": "list_files", "arguments": ""}})
    assert call.arguments == {}
    assert call.parse_error is None


def test_tool_result_addressing_differs_by_dialect():
    call = ToolCall(name="read_file", arguments={}, id="call_7")
    message = tool_result(call, "contents")

    openai_wire = message.to_wire("openai")
    assert openai_wire["tool_call_id"] == "call_7"
    assert "name" not in openai_wire

    ollama_wire = message.to_wire("ollama")
    assert ollama_wire["name"] == "read_file"


def test_assistant_tool_calls_serialise_as_json_strings_for_openai():
    call = ToolCall(name="edit_file", arguments={"path": "a.py"})
    wire = assistant("", [call]).to_wire("openai")
    assert json.loads(wire["tool_calls"][0]["function"]["arguments"]) == {"path": "a.py"}


def test_assistant_tool_calls_stay_dicts_for_ollama():
    """The outbound half of the dialect difference.

    Sending a JSON string here makes Ollama's chat template fail to render
    with 400 "Value looks like object, but can't find closing '}' symbol",
    and only on the second step, once a tool call is in the history.
    """
    call = ToolCall(name="edit_file", arguments={"path": "a.py"})
    wire = assistant("", [call]).to_wire("ollama")
    arguments = wire["tool_calls"][0]["function"]["arguments"]
    assert isinstance(arguments, dict)
    assert arguments == {"path": "a.py"}


def test_a_round_trip_through_each_dialect_preserves_arguments():
    original = ToolCall(name="edit_file", arguments={"path": "a.py", "n": 3})
    for dialect in ("openai", "ollama"):
        back = ToolCall.from_wire(original.to_wire(dialect))
        assert back.name == original.name
        assert back.arguments == original.arguments
        assert back.parse_error is None


def test_signature_is_stable_regardless_of_key_order():
    a = ToolCall(name="t", arguments={"x": 1, "y": 2})
    b = ToolCall(name="t", arguments={"y": 2, "x": 1})
    assert a.signature() == b.signature()


def test_system_and_user_messages_are_pinned():
    assert system("s").pinned
    assert user("u").pinned
    assert not Message(role="assistant", content="a").pinned
