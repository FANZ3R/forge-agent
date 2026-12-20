"""The loop: stop conditions, error recovery and fallback."""

from __future__ import annotations

import pytest

from agent.config import Config, ProviderConfig
from agent.loop import Agent
from agent.messages import Message, ToolCall
from agent.providers.base import ProviderError
from agent.providers.mock import MockProvider, call, say
from agent.providers.router import Router
from agent.sandbox import Sandbox


@pytest.fixture
def project(tmp_path):
    (tmp_path / "main.py").write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def config(project):
    return Config(workspace=project, trace_dir=None, approval_mode="allow", max_steps=20)


def agent_with(script, config, **kwargs):
    return Agent(
        MockProvider(script=script),
        config=config,
        sandbox=Sandbox(workspace=config.workspace, approval_mode="allow", timeout=20),
        **kwargs,
    )


# -- the happy path ----------------------------------------------------------


def test_a_reply_without_tool_calls_ends_the_run(config):
    result = agent_with([say("Nothing to do.")], config).run("hello")
    assert result.stop_reason == "answered"
    assert result.steps == 1
    assert result.answer == "Nothing to do."
    assert result.ok


def test_tool_results_are_fed_back_and_the_loop_continues(config, project):
    result = agent_with(
        [
            call("read_file", path="main.py"),
            call("edit_file", path="main.py", search="    return a - b", replace="    return a + b"),
            say("Fixed the operator."),
        ],
        config,
    ).run("fix add")
    assert result.stop_reason == "answered"
    assert result.files_changed == ["main.py"]
    assert "return a + b" in (project / "main.py").read_text(encoding="utf-8")


def test_the_transcript_alternates_assistant_and_tool(config):
    result = agent_with([call("list_files"), say("done")], config).run("look")
    roles = [m.role for m in result.messages]
    assert roles == ["system", "user", "assistant", "tool", "assistant"]
    assert result.messages[3].tool_call_id == result.messages[2].tool_calls[0].id


# -- stop conditions ---------------------------------------------------------


def test_max_steps_stops_the_run(config):
    forever = MockProvider(responder=lambda messages, tools: Message(
        role="assistant", tool_calls=[ToolCall(name="list_files", arguments={"path": "."})]
    ))
    agent = Agent(forever, config=config)
    result = agent.run("spin", max_steps=5)
    assert result.stop_reason in {"max_steps", "loop_detected"}
    assert result.steps <= 5


def test_an_identical_repeated_call_is_interrupted(config):
    same = MockProvider(responder=lambda messages, tools: Message(
        role="assistant", tool_calls=[ToolCall(name="read_file", arguments={"path": "main.py"})]
    ))
    result = Agent(same, config=config).run("read it forever", max_steps=30)
    assert result.stop_reason == "loop_detected"
    assert result.steps < 30


def test_repeated_failures_stop_the_run(config):
    broken = MockProvider(responder=lambda messages, tools: Message(
        role="assistant",
        tool_calls=[ToolCall(name="read_file", arguments={"path": f"missing_{len(messages)}.py"})],
    ))
    result = Agent(broken, config=config).run("read nothing", max_steps=40)
    assert result.stop_reason in {"stuck", "loop_detected"}


# -- error recovery ----------------------------------------------------------


def test_an_unknown_tool_is_reported_and_the_model_recovers(config):
    result = agent_with(
        [call("summon_demon", target="x"), call("list_files"), say("recovered")],
        config,
    ).run("try a bad tool")
    assert result.stop_reason == "answered"
    assert result.answer == "recovered"
    error_messages = [m.content for m in result.messages if m.role == "tool"]
    assert any("unknown tool" in m for m in error_messages)


def test_malformed_arguments_become_a_tool_message(config):
    bad = Message(
        role="assistant",
        tool_calls=[ToolCall.from_wire({"function": {"name": "read_file", "arguments": "{bro"}})],
    )
    result = agent_with([bad, say("recovered")], config).run("send broken json")
    tool_messages = [m.content for m in result.messages if m.role == "tool"]
    assert any("valid JSON object" in m for m in tool_messages)
    assert result.stop_reason == "answered"


def test_a_failed_edit_tells_the_model_what_the_file_holds(config):
    result = agent_with(
        [
            call("edit_file", path="main.py", search="def add(a, b):\n    return a * b", replace="x"),
            say("gave up"),
        ],
        config,
    ).run("bad edit")
    tool_messages = [m.content for m in result.messages if m.role == "tool"]
    assert any("Closest region" in m for m in tool_messages)


# -- provider fallback -------------------------------------------------------


def test_the_router_falls_through_to_the_next_provider():
    failing = MockProvider(name="first", fail_times=1)
    working = MockProvider(name="second", script=[say("hi")])
    router = Router([failing, working])
    completion = router.chat([])
    assert completion.provider == "second"


def test_a_non_retryable_failure_stops_the_chain():
    class Fatal(MockProvider):
        def chat(self, messages, tools=None, **options):
            raise ProviderError("bad payload", provider="fatal", retryable=False)

    never = MockProvider(name="never", script=[say("should not be reached")])
    with pytest.raises(ProviderError):
        Router([Fatal(name="fatal"), never]).chat([])
    assert never.calls == []


def test_every_provider_failing_is_reported_clearly():
    router = Router([MockProvider(name="a", fail_times=5), MockProvider(name="b", fail_times=5)])
    with pytest.raises(ProviderError) as excinfo:
        router.chat([])
    assert "every provider failed" in str(excinfo.value)


def test_an_empty_chain_is_a_clear_error():
    with pytest.raises(ValueError) as excinfo:
        Router([])
    assert "no usable providers" in str(excinfo.value)


def test_provider_error_ends_the_run_without_crashing(config):
    result = Agent(MockProvider(fail_times=1), config=config).run("anything")
    assert result.stop_reason == "provider_error"
    assert result.error is not None
    assert not result.ok


# -- config ------------------------------------------------------------------


def test_unusable_providers_are_skipped_when_building_the_chain():
    from agent.providers.router import build_chain

    config = Config(
        providers=[
            ProviderConfig("groq", "openai", "m", "https://x", api_key=""),
            ProviderConfig("ollama", "ollama", "qwen", "http://localhost:11434"),
        ]
    )
    chain = build_chain(config)
    assert [p.name for p in chain] == ["ollama"]
