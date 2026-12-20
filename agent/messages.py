"""Message and tool-call types shared by every provider.

The single most provider-specific thing in tool calling is the shape of the
arguments:

  * Ollama's native /api/chat returns `arguments` as a **dict**.
  * OpenAI-compatible endpoints (/v1/chat/completions, NIM, Groq, Z.ai) return
    `arguments` as a **JSON string** that still needs json.loads.

Every provider normalises into the ToolCall below, so the loop never has to
care which endpoint produced it.
"""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    id: str = field(default_factory=lambda: f"call_{uuid.uuid4().hex[:12]}")
    #  Set when the model emitted something we could not parse into arguments.
    #  The loop turns this into a tool-role error message instead of crashing.
    parse_error: str | None = None
    raw_arguments: str | None = None

    @classmethod
    def from_wire(cls, payload: dict[str, Any]) -> "ToolCall":
        """Build a ToolCall from either provider dialect."""
        function = payload.get("function") or {}
        name = function.get("name") or payload.get("name") or ""
        raw = function.get("arguments", payload.get("arguments"))
        call_id = payload.get("id") or f"call_{uuid.uuid4().hex[:12]}"

        if isinstance(raw, dict):
            return cls(name=name, arguments=raw, id=call_id)

        if raw in (None, ""):
            return cls(name=name, arguments={}, id=call_id)

        if isinstance(raw, str):
            try:
                parsed = json.loads(raw)
            except json.JSONDecodeError as exc:
                return cls(
                    name=name,
                    arguments={},
                    id=call_id,
                    parse_error=f"arguments were not valid JSON: {exc}",
                    raw_arguments=raw,
                )
            if not isinstance(parsed, dict):
                return cls(
                    name=name,
                    arguments={},
                    id=call_id,
                    parse_error=(
                        "arguments must decode to a JSON object, "
                        f"got {type(parsed).__name__}"
                    ),
                    raw_arguments=raw,
                )
            return cls(name=name, arguments=parsed, id=call_id)

        return cls(
            name=name,
            arguments={},
            id=call_id,
            parse_error=f"unsupported arguments type {type(raw).__name__}",
            raw_arguments=repr(raw),
        )

    def to_wire(self) -> dict[str, Any]:
        """Shape an assistant tool call for the transcript we send back."""
        return {
            "id": self.id,
            "type": "function",
            "function": {
                "name": self.name,
                "arguments": json.dumps(self.arguments, ensure_ascii=False),
            },
        }

    def signature(self) -> str:
        """Stable identity used by the loop's repeat detector."""
        return f"{self.name}:{json.dumps(self.arguments, sort_keys=True)}"


@dataclass
class Message:
    role: Role
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    #  Bookkeeping for the context manager; never sent on the wire.
    pinned: bool = False

    def to_wire(self, dialect: str) -> dict[str, Any]:
        """Serialise for a provider.

        dialect is "ollama" or "openai". They differ in how a tool result is
        addressed: OpenAI matches on tool_call_id, Ollama's native API matches
        positionally and takes an optional tool name.
        """
        if self.role == "assistant":
            out: dict[str, Any] = {"role": "assistant", "content": self.content or ""}
            if self.tool_calls:
                out["tool_calls"] = [tc.to_wire() for tc in self.tool_calls]
            return out

        if self.role == "tool":
            if dialect == "openai":
                return {
                    "role": "tool",
                    "tool_call_id": self.tool_call_id or "",
                    "content": self.content,
                }
            out = {"role": "tool", "content": self.content}
            if self.name:
                out["name"] = self.name
            if self.tool_call_id:
                out["tool_call_id"] = self.tool_call_id
            return out

        return {"role": self.role, "content": self.content}


def system(content: str) -> Message:
    return Message(role="system", content=content, pinned=True)


def user(content: str) -> Message:
    return Message(role="user", content=content, pinned=True)


def assistant(content: str = "", tool_calls: list[ToolCall] | None = None) -> Message:
    return Message(role="assistant", content=content, tool_calls=tool_calls or [])


def tool_result(call: ToolCall, content: str) -> Message:
    return Message(
        role="tool",
        content=content,
        tool_call_id=call.id,
        name=call.name,
    )
