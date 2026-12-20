"""Model routing and fallback.

Try providers in order. A retryable failure (network, 429, 5xx, missing key)
moves to the next one. A non-retryable failure (our payload is wrong) stops
immediately, because every other provider would reject it too.

Why hand-rolled instead of LangChain's with_fallbacks: the whole point of the
project is that the loop has no framework in it, and the behaviour we want
(record which provider served each step, distinguish retryable from fatal) is
twenty lines.
"""

from __future__ import annotations

from typing import Any, Callable

from ..config import Config, ProviderConfig
from ..messages import Message
from .base import Completion, Provider, ProviderError
from .mock import MockProvider
from .ollama import OllamaProvider
from .openai_compat import OpenAICompatProvider


def build_provider(spec: ProviderConfig, config: Config) -> Provider:
    if spec.kind == "ollama":
        return OllamaProvider(
            model=spec.model,
            base_url=spec.base_url,
            num_ctx=config.num_ctx,
            temperature=config.temperature,
            name=spec.name,
        )
    if spec.kind == "openai":
        return OpenAICompatProvider(
            model=spec.model,
            base_url=spec.base_url,
            api_key=spec.api_key,
            name=spec.name,
            temperature=config.temperature,
        )
    raise ValueError(f"unknown provider kind: {spec.kind}")


def build_chain(config: Config) -> list[Provider]:
    """Materialise the configured provider order, skipping unusable entries."""
    chain: list[Provider] = []
    for spec in config.providers:
        if spec.name == "mock":
            chain.append(MockProvider())
            continue
        if not spec.usable:
            continue
        chain.append(build_provider(spec, config))
    return chain


class Router(Provider):
    """A Provider that is itself a chain of providers."""

    name = "router"

    def __init__(
        self,
        providers: list[Provider],
        *,
        on_fallback: Callable[[str, ProviderError], None] | None = None,
    ):
        if not providers:
            raise ValueError(
                "no usable providers. Start Ollama, or put an API key in .env, "
                "or run with --provider mock."
            )
        self.providers = providers
        self.on_fallback = on_fallback
        self.last_used: Provider = providers[0]

    @property
    def model(self) -> str:  # type: ignore[override]
        return self.last_used.model

    @property
    def dialect(self) -> str:  # type: ignore[override]
        return self.last_used.dialect

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        **options: Any,
    ) -> Completion:
        errors: list[str] = []
        for provider in self.providers:
            try:
                completion = provider.chat(messages, tools, **options)
            except ProviderError as exc:
                errors.append(f"{provider.name}: {exc}")
                if self.on_fallback:
                    self.on_fallback(provider.name, exc)
                if not exc.retryable:
                    raise
                continue
            self.last_used = provider
            return completion

        raise ProviderError(
            "every provider failed:\n  " + "\n  ".join(errors),
            provider="router",
            retryable=False,
        )
