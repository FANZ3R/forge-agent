"""Ollama native provider (POST /api/chat).

Notes that cost real debugging time, kept here on purpose:

  * `arguments` comes back as a dict, not a JSON string. ToolCall.from_wire
    handles both, but this is where the difference originates.
  * The default context window is small and an agent fills it in a few steps,
    so num_ctx is sent on every request.
  * stream must be False or the response body is newline-delimited JSON.
"""

from __future__ import annotations

import time
from typing import Any

import requests

from ..messages import Message, ToolCall
from .base import Completion, Provider, ProviderError


class OllamaProvider(Provider):
    dialect = "ollama"

    def __init__(
        self,
        model: str,
        base_url: str = "http://localhost:11434",
        *,
        num_ctx: int = 32768,
        temperature: float = 0.0,
        timeout: int = 600,
        name: str = "ollama",
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.num_ctx = num_ctx
        self.temperature = temperature
        self.timeout = timeout
        self.name = name

    def health(self) -> bool:
        try:
            resp = requests.get(f"{self.base_url}/api/tags", timeout=5)
            return resp.status_code == 200
        except requests.RequestException:
            return False

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        **options: Any,
    ) -> Completion:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [m.to_wire("ollama") for m in messages],
            "stream": False,
            "options": {
                "temperature": options.get("temperature", self.temperature),
                "num_ctx": options.get("num_ctx", self.num_ctx),
            },
        }
        if tools:
            payload["tools"] = tools

        started = time.perf_counter()
        try:
            resp = requests.post(
                f"{self.base_url}/api/chat", json=payload, timeout=self.timeout
            )
        except requests.RequestException as exc:
            raise ProviderError(
                f"ollama unreachable at {self.base_url}: {exc}",
                provider=self.name,
                retryable=True,
            ) from exc

        if resp.status_code >= 400:
            raise ProviderError(
                f"ollama returned {resp.status_code}: {resp.text[:400]}",
                provider=self.name,
                retryable=resp.status_code >= 500 or resp.status_code == 429,
            )

        try:
            body = resp.json()
        except ValueError as exc:
            raise ProviderError(
                f"ollama returned non-JSON body: {resp.text[:200]}",
                provider=self.name,
            ) from exc

        raw_message = body.get("message") or {}
        calls = [
            ToolCall.from_wire(tc) for tc in (raw_message.get("tool_calls") or [])
        ]
        message = Message(
            role="assistant",
            content=raw_message.get("content") or "",
            tool_calls=calls,
        )

        return Completion(
            message=message,
            provider=self.name,
            model=self.model,
            prompt_tokens=int(body.get("prompt_eval_count") or 0),
            completion_tokens=int(body.get("eval_count") or 0),
            latency_s=time.perf_counter() - started,
            raw=body,
        )
