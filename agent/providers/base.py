"""Provider interface.

A provider turns (messages, tool schemas) into one assistant Message. That is
the whole contract. Everything above this line is provider agnostic.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Any

from ..messages import Message


class ProviderError(RuntimeError):
    """Raised when a provider cannot produce a reply.

    `retryable` tells the router whether moving to the next provider is
    sensible (network, rate limit, 5xx) or pointless (a bug in our payload).
    """

    def __init__(self, message: str, *, provider: str, retryable: bool = True):
        super().__init__(message)
        self.provider = provider
        self.retryable = retryable


@dataclass
class Completion:
    message: Message
    provider: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_s: float = 0.0
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class Provider(abc.ABC):
    name: str = "provider"
    model: str = ""
    dialect: str = "openai"

    @abc.abstractmethod
    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        **options: Any,
    ) -> Completion:
        """Send one turn and return the assistant reply."""

    def health(self) -> bool:
        """Cheap reachability probe. Default: assume reachable."""
        return True

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"<{type(self).__name__} {self.name}:{self.model}>"
