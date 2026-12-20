"""Context management: elide, then summarise, never drop the task."""

from __future__ import annotations

from agent.context import ContextManager, conversation_tokens, estimate_tokens
from agent.messages import Message, ToolCall, assistant, system, tool_result, user


def build_transcript(turns: int, payload: int = 3000) -> list[Message]:
    messages: list[Message] = [system("SYSTEM RULES"), user("THE ORIGINAL TASK")]
    for index in range(turns):
        call = ToolCall(name="read_file", arguments={"path": f"file_{index}.py"})
        messages.append(assistant(f"reading file {index}", [call]))
        messages.append(tool_result(call, "x" * payload))
    return messages


def test_a_small_transcript_is_untouched():
    messages = build_transcript(1, payload=50)
    manager = ContextManager(budget=100_000)
    assert manager.fit(messages) is messages


def test_old_tool_output_is_elided_before_anything_is_dropped():
    messages = build_transcript(12)
    manager = ContextManager(budget=4000, keep_recent=6)
    fitted = manager.fit(messages)
    elided = [m for m in fitted if "removed to save context" in m.content]
    assert elided, "expected old tool output to be stubbed out"


def test_the_system_prompt_and_task_always_survive():
    messages = build_transcript(60)
    manager = ContextManager(budget=1500, keep_recent=4)
    fitted = manager.fit(messages)
    assert fitted[0].content == "SYSTEM RULES"
    assert fitted[1].content == "THE ORIGINAL TASK"


def test_compaction_actually_shrinks_the_transcript():
    messages = build_transcript(60)
    before = conversation_tokens(messages)
    fitted = ContextManager(budget=2000, keep_recent=4).fit(messages)
    assert conversation_tokens(fitted) < before


def test_a_dropped_block_leaves_a_summary_note():
    messages = build_transcript(60)
    fitted = ContextManager(budget=1200, keep_recent=4).fit(messages)
    notes = [m for m in fitted if m.role == "system" and "Summary of earlier steps" in m.content]
    assert len(notes) == 1
    assert "read_file" in notes[0].content


def test_the_cut_never_orphans_a_tool_message():
    """An orphan tool_call_id is a hard 400 on OpenAI-compatible endpoints."""
    messages = build_transcript(40)
    fitted = ContextManager(budget=1200, keep_recent=5).fit(messages)
    pending: set[str] = set()
    for message in fitted:
        if message.role == "assistant":
            pending = {c.id for c in message.tool_calls}
        elif message.role == "tool":
            assert message.tool_call_id in pending, "tool result without its assistant turn"


def test_the_mechanical_summary_cannot_hallucinate():
    from agent.context import _mechanical_summary

    call = ToolCall(name="run_command", arguments={"command": "pytest -q"})
    dropped = [assistant("thinking", [call]), tool_result(call, "ERROR: boom")]
    note = _mechanical_summary(dropped)
    assert "run_command x1" in note
    assert "pytest -q" in note
    assert "1 tool call(s) returned an error" in note


def test_a_custom_summariser_is_used_when_given():
    manager = ContextManager(budget=1000, keep_recent=4, summarise=lambda msgs: "LLM SUMMARY")
    fitted = manager.fit(build_transcript(40))
    assert any("LLM SUMMARY" in m.content for m in fitted)


def test_a_broken_summariser_falls_back_instead_of_crashing():
    def explode(_messages):
        raise RuntimeError("summariser down")

    manager = ContextManager(budget=1000, keep_recent=4, summarise=explode)
    fitted = manager.fit(build_transcript(40))
    assert any("Summary of earlier steps" in m.content for m in fitted)


def test_token_estimate_is_monotonic():
    assert estimate_tokens("a" * 100) < estimate_tokens("a" * 1000)
