"""A scriptable provider.

This exists so the loop, the tools, the sandbox and the eval harness can all
be tested deterministically with no model and no network. It is also the
honest baseline in the eval report: "what score does a scripted agent get".

Two modes:
  * script  - a list of replies, returned in order.
  * callable - a function (messages, tools) -> Message, for reactive fakes.
"""

from __future__ import annotations

import time
from typing import Any, Callable

from ..messages import Message, ToolCall
from .base import Completion, Provider, ProviderError

Reply = Message | Callable[[list[Message], list[dict[str, Any]] | None], Message]


class MockProvider(Provider):
    dialect = "openai"

    def __init__(
        self,
        script: list[Reply] | None = None,
        *,
        responder: Callable[[list[Message], list[dict[str, Any]] | None], Message]
        | None = None,
        name: str = "mock",
        model: str = "mock-1",
        fail_times: int = 0,
    ):
        self.script = list(script or [])
        self.responder = responder
        self.name = name
        self.model = model
        self.calls: list[list[Message]] = []
        self._fail_times = fail_times

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        **options: Any,
    ) -> Completion:
        self.calls.append(list(messages))

        if self._fail_times > 0:
            self._fail_times -= 1
            raise ProviderError(
                f"{self.name}: scripted failure", provider=self.name, retryable=True
            )

        started = time.perf_counter()
        if self.responder is not None:
            message = self.responder(messages, tools)
        elif self.script:
            item = self.script.pop(0)
            message = item(messages, tools) if callable(item) else item
        else:
            message = Message(role="assistant", content="done")

        return Completion(
            message=message,
            provider=self.name,
            model=self.model,
            prompt_tokens=sum(len(m.content) // 4 for m in messages),
            completion_tokens=len(message.content) // 4,
            latency_s=time.perf_counter() - started,
        )


def say(text: str) -> Message:
    """Shorthand: a plain assistant reply with no tool calls (ends the loop)."""
    return Message(role="assistant", content=text)


def call(name: str, **arguments: Any) -> Message:
    """Shorthand: an assistant turn that requests exactly one tool."""
    return Message(
        role="assistant",
        content="",
        tool_calls=[ToolCall(name=name, arguments=arguments)],
    )
