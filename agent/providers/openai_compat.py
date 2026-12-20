"""One provider class for every OpenAI-compatible endpoint.

NVIDIA NIM, Groq and Z.ai all speak POST /chat/completions with a Bearer
token. The only differences are the base URL, the model id and which HTTP
errors they prefer. So there is one class and three configurations.

Here `arguments` arrives as a JSON string; ToolCall.from_wire parses it and
records a parse_error instead of raising when the model emits broken JSON.
"""

from __future__ import annotations

import time
from typing import Any

import requests

from ..messages import Message, ToolCall
from .base import Completion, Provider, ProviderError

#  Status codes where trying the next provider is the right move.
RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 529}


class OpenAICompatProvider(Provider):
    dialect = "openai"

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str,
        *,
        name: str = "openai",
        temperature: float = 0.0,
        max_tokens: int | None = None,
        timeout: int = 180,
    ):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.name = name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def health(self) -> bool:
        if not self.api_key:
            return False
        try:
            resp = requests.get(
                f"{self.base_url}/models",
                headers={"Authorization": f"Bearer {self.api_key}"},
                timeout=10,
            )
            return resp.status_code < 400
        except requests.RequestException:
            return False

    def chat(
        self,
        messages: list[Message],
        tools: list[dict[str, Any]] | None = None,
        **options: Any,
    ) -> Completion:
        if not self.api_key:
            raise ProviderError(
                f"{self.name}: no API key configured",
                provider=self.name,
                retryable=True,
            )

        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [m.to_wire("openai") for m in messages],
            "temperature": options.get("temperature", self.temperature),
            "stream": False,
        }
        max_tokens = options.get("max_tokens", self.max_tokens)
        if max_tokens:
            payload["max_tokens"] = max_tokens
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = options.get("tool_choice", "auto")

        started = time.perf_counter()
        try:
            resp = requests.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers={
                    "Authorization": f"Bearer {self.api_key}",
                    "Content-Type": "application/json",
                },
                timeout=self.timeout,
            )
        except requests.RequestException as exc:
            raise ProviderError(
                f"{self.name} unreachable: {exc}", provider=self.name, retryable=True
            ) from exc

        if resp.status_code >= 400:
            raise ProviderError(
                f"{self.name} returned {resp.status_code}: {resp.text[:400]}",
                provider=self.name,
                retryable=resp.status_code in RETRYABLE_STATUS,
            )

        try:
            body = resp.json()
        except ValueError as exc:
            raise ProviderError(
                f"{self.name} returned non-JSON body: {resp.text[:200]}",
                provider=self.name,
            ) from exc

        choices = body.get("choices") or []
        if not choices:
            raise ProviderError(
                f"{self.name} returned no choices: {str(body)[:300]}",
                provider=self.name,
                retryable=True,
            )

        raw_message = choices[0].get("message") or {}
        calls = [
            ToolCall.from_wire(tc) for tc in (raw_message.get("tool_calls") or [])
        ]
        message = Message(
            role="assistant",
            content=raw_message.get("content") or "",
            tool_calls=calls,
        )

        usage = body.get("usage") or {}
        return Completion(
            message=message,
            provider=self.name,
            model=self.model,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            latency_s=time.perf_counter() - started,
            raw=body,
        )
