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
import re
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

    def to_wire(self, dialect: str = "openai") -> dict[str, Any]:
        """Shape an assistant tool call for the transcript we send back.

        The dict-vs-string difference is symmetric, and the outbound half is
        easy to miss because it only breaks on the *second* step, once a tool
        call is already in the history. Send a JSON string to Ollama's native
        API and its chat template fails to render the message:

            400 Value looks like object, but can't find closing '}' symbol

        So: dict for Ollama, string for OpenAI-compatible endpoints.
        """
        if dialect == "ollama":
            return {"function": {"name": self.name, "arguments": self.arguments}}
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
                out["tool_calls"] = [tc.to_wire(dialect) for tc in self.tool_calls]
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


#  --------------------------------------------------------------------------
#  Recovering a tool call the runtime failed to parse.
#
#  Small models are the problem here. A 1.5B model is advertised as
#  tool-capable and will happily *describe* the call it wants:
#
#      ```json
#      {"name": "read_file", "arguments": {"path": "calc.py"}}
#      ```
#
#  but emit it as ordinary text instead of the special tokens the chat
#  template expects. Ollama then returns an empty `tool_calls`, the loop sees
#  no tool call, and the run ends on step 1 having done nothing.
#
#  Treating that as "the model answered" is wrong: it clearly asked for a
#  tool. So before concluding a run is finished, try to recover a call from
#  the text. Only names that actually exist are accepted, so a model merely
#  *discussing* JSON cannot be turned into an execution.
#  --------------------------------------------------------------------------

_FENCE = re.compile(r"```(?:json|tool_call)?\s*(\{.*?\})\s*```", re.DOTALL)
_TAG = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
#  Only where a tool-call-shaped object plausibly starts. The object itself is
#  then taken by balancing braces, because a regex cannot: `.*?` stops at the
#  first "}" and truncates the nested arguments object.
_BARE_START = re.compile(r'\{\s*"(?:name|tool|function)"\s*:')


def _balanced_object(text: str, start: int) -> str | None:
    """The complete {...} beginning at `start`, respecting strings."""
    depth = 0
    in_string = False
    escaped = False
    for index in range(start, len(text)):
        character = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif character == "\\":
                escaped = True
            elif character == '"':
                in_string = False
            continue
        if character == '"':
            in_string = True
        elif character == "{":
            depth += 1
        elif character == "}":
            depth -= 1
            if depth == 0:
                return text[start : index + 1]
    return None


def _candidate_blocks(text: str) -> list[str]:
    blocks: list[str] = []
    for pattern in (_TAG, _FENCE):
        blocks.extend(match.group(1) for match in pattern.finditer(text))
    for match in _BARE_START.finditer(text):
        block = _balanced_object(text, match.start())
        if block and block not in blocks:
            blocks.append(block)
    return blocks


def recover_tool_calls_from_text(
    content: str, valid_names: set[str] | frozenset[str]
) -> tuple[list[ToolCall], str]:
    """Pull tool calls out of an assistant message's prose.

    Returns (calls, remaining_text). An empty list means the message really
    was an answer and the loop should stop.
    """
    if not content or "{" not in content:
        return [], content

    recovered: list[ToolCall] = []
    consumed: list[str] = []
    #  A fenced {"function": {...}} is found twice: once as the fence, once as
    #  the inner object. Dedupe on what the call actually is.
    seen: set[str] = set()

    for block in _candidate_blocks(content):
        try:
            data = json.loads(block)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict):
            continue

        #  Accept the three shapes models actually emit.
        if "function" in data and isinstance(data["function"], dict):
            data = data["function"]
        name = data.get("name") or data.get("tool")
        if not isinstance(name, str) or name not in valid_names:
            continue

        arguments = data.get("arguments", data.get("parameters", {}))
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError:
                continue
        if not isinstance(arguments, dict):
            continue

        call = ToolCall(name=name, arguments=arguments)
        if call.signature() in seen:
            consumed.append(block)
            continue
        seen.add(call.signature())
        recovered.append(call)
        consumed.append(block)

    if not recovered:
        return [], content

    remaining = content
    for block in consumed:
        remaining = remaining.replace(block, "")
    remaining = re.sub(r"```(?:json|tool_call)?\s*```", "", remaining)
    remaining = re.sub(r"<tool_call>\s*</tool_call>", "", remaining)
    return recovered, remaining.strip()


#  --------------------------------------------------------------------------
#  Fabricated tool output.
#
#  Observed with qwen2.5-coder:3b. After a failed edit and a failing test run,
#  the model ended its turn with:
#
#      <tool_response>
#      Changed line 2 from `return a - b` to `return a + b.`
#      </tool_response>
#
#  It had changed nothing. The file was untouched and the tests still failed.
#  The model wrote what a successful tool result would have looked like and
#  then stopped, and the loop accepted that as the final answer.
#
#  This is worse than an ordinary failure, because the run reports success.
#  Only the runtime may produce a tool result; an assistant turn that contains
#  one is making it up. Detect it, strip it, and tell the model.
#  --------------------------------------------------------------------------

_FABRICATED = re.compile(
    r"<\s*(tool_response|tool_result|function_results|function_result|observation)\s*>"
    r"(.*?)"
    r"<\s*/\s*\1\s*>",
    re.DOTALL | re.IGNORECASE,
)

FABRICATION_NOTICE = (
    "You wrote a tool-result block in your own reply. Only the runtime "
    "produces tool results, so nothing in that block happened: no file was "
    "changed and no command ran. The real results are the tool messages "
    "above, and the last one you received is what is actually true. "
    "Either call the tool properly now, or report only what the tool "
    "messages actually showed, including the failures."
)


def strip_fabricated_tool_output(content: str) -> tuple[str, list[str]]:
    """Remove invented tool-result envelopes from an assistant message.

    Returns (cleaned_content, fabricated_blocks).
    """
    if not content or "<" not in content:
        return content, []
    fabricated = [match.group(0) for match in _FABRICATED.finditer(content)]
    if not fabricated:
        return content, []
    cleaned = _FABRICATED.sub("", content).strip()
    return cleaned, fabricated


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
