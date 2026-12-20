"""Rejecting tool output the model invented.

Observed with qwen2.5-coder:3b. After a failed edit and a failing test run it
ended its turn with:

    <tool_response>
    Changed line 2 from `return a - b` to `return a + b`.
    </tool_response>

It had changed nothing. This is worse than an ordinary failure, because the
run reports success and the answer reads like work.
"""

from __future__ import annotations

from agent.config import Config
from agent.loop import FABRICATION_CORRECTION_LIMIT, Agent
from agent.messages import Message, ToolCall, strip_fabricated_tool_output
from agent.providers.mock import MockProvider

FAKE = "<tool_response>\nChanged line 2 from `return a - b` to `return a + b`.\n</tool_response>"


# -- detection ---------------------------------------------------------------


def test_a_tool_response_block_is_detected():
    cleaned, blocks = strip_fabricated_tool_output(FAKE)
    assert len(blocks) == 1
    assert cleaned == ""


def test_surrounding_prose_survives():
    cleaned, blocks = strip_fabricated_tool_output(f"I fixed it.\n{FAKE}\nDone.")
    assert len(blocks) == 1
    assert "I fixed it." in cleaned
    assert "Done." in cleaned
    assert "tool_response" not in cleaned


def test_the_other_envelope_names_are_caught():
    for tag in ("tool_result", "function_results", "observation"):
        text = f"<{tag}>it worked</{tag}>"
        _, blocks = strip_fabricated_tool_output(text)
        assert blocks, tag


def test_detection_is_case_insensitive():
    _, blocks = strip_fabricated_tool_output("<TOOL_RESPONSE>x</TOOL_RESPONSE>")
    assert blocks


def test_an_ordinary_answer_is_untouched():
    text = "I changed calc.py to add instead of subtract, and pytest reports 1 passed."
    cleaned, blocks = strip_fabricated_tool_output(text)
    assert blocks == []
    assert cleaned == text


def test_code_containing_angle_brackets_is_untouched():
    text = "The fix is `if a < b and b > c:` on line 4."
    cleaned, blocks = strip_fabricated_tool_output(text)
    assert blocks == []
    assert cleaned == text


# -- loop behaviour ----------------------------------------------------------


def _config(tmp_path):
    (tmp_path / "calc.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    return Config(workspace=tmp_path, trace_dir=None, approval_mode="deny")


def test_the_model_is_told_and_gets_another_chance(tmp_path):
    provider = MockProvider(
        script=[
            Message(role="assistant", content=FAKE),
            Message(role="assistant", content="Sorry - I did not actually change anything."),
        ]
    )
    result = Agent(provider, config=_config(tmp_path)).run("fix calc.py")

    assert result.steps == 2, "the fabricated answer should not have ended the run"
    assert result.stop_reason == "answered"
    assert "did not actually change" in result.answer
    #  It was told, in a message it can read.
    nudges = [m for m in result.messages if m.role == "user" and "tool-result block" in m.content]
    assert len(nudges) == 1


def test_a_persistent_fabricator_is_reported_not_believed(tmp_path):
    provider = MockProvider(
        responder=lambda messages, tools: Message(role="assistant", content=FAKE)
    )
    result = Agent(provider, config=_config(tmp_path)).run("fix calc.py")

    assert result.stop_reason == "fabricated"
    assert not result.ok
    assert "did not do" in result.answer
    assert result.steps == FABRICATION_CORRECTION_LIMIT + 1


def test_the_invented_text_never_reaches_the_answer(tmp_path):
    provider = MockProvider(
        responder=lambda messages, tools: Message(
            role="assistant", content=f"All done.\n{FAKE}"
        )
    )
    result = Agent(provider, config=_config(tmp_path)).run("fix calc.py")
    assert "Changed line 2" not in result.answer
    assert "<tool_response>" not in result.answer


def test_a_real_tool_call_alongside_a_fake_block_still_runs(tmp_path):
    """The fabrication guard must not swallow genuine work."""
    provider = MockProvider(
        script=[
            Message(
                role="assistant",
                content=FAKE,
                tool_calls=[ToolCall(name="read_file", arguments={"path": "calc.py"})],
            ),
            Message(role="assistant", content="calc.py subtracts."),
        ]
    )
    result = Agent(provider, config=_config(tmp_path)).run("look")
    tool_messages = [m for m in result.messages if m.role == "tool"]
    assert tool_messages, "the real tool call was dropped"
    assert "return a - b" in tool_messages[0].content
