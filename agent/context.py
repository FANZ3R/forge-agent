"""Context window management.

An agent fills a context window faster than a chat does, because every tool
result is appended forever. Three mechanisms, in increasing order of
desperation:

1. Per-result truncation (in ToolRegistry.execute) - a 50k line test log never
   enters the transcript whole.
2. Elision - old tool results are replaced by a one line stub. The assistant's
   reasoning and the edits it made stay; the raw file dumps it has already
   acted on do not.
3. Summarisation - when even that is not enough, the oldest block of turns is
   folded into a single system note. Summarisation is lossy, so it is last.

The system prompt and the original task are pinned and never dropped: losing
the task is how agents start confidently solving a different problem.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from .messages import Message

#  Rough and deliberately cheap. A real tokeniser would be a dependency per
#  model family, and we only need this to decide when to compact.
CHARS_PER_TOKEN = 3.6


def estimate_tokens(text: str) -> int:
    return int(len(text) / CHARS_PER_TOKEN) + 1


def message_tokens(message: Message) -> int:
    total = estimate_tokens(message.content or "")
    for call in message.tool_calls:
        total += estimate_tokens(call.name) + estimate_tokens(str(call.arguments))
    return total + 4  # role and framing overhead


def conversation_tokens(messages: list[Message]) -> int:
    return sum(message_tokens(m) for m in messages)


ELIDED = "[earlier tool output removed to save context; re-read the file if you need it]"


@dataclass
class ContextManager:
    budget: int = 24000
    #  Always keep this many of the most recent messages untouched.
    keep_recent: int = 12
    #  Optional LLM-backed summariser: (messages) -> str.
    summarise: Callable[[list[Message]], str] | None = None

    def fit(self, messages: list[Message]) -> list[Message]:
        """Return a transcript that fits the budget."""
        if conversation_tokens(messages) <= self.budget:
            return messages

        working = self._elide_old_tool_output(messages)
        if conversation_tokens(working) <= self.budget:
            return working

        working = self._drop_old_turns(working)
        return working

    # -- stage 2 ------------------------------------------------------------

    def _elide_old_tool_output(self, messages: list[Message]) -> list[Message]:
        cutoff = max(0, len(messages) - self.keep_recent)
        out: list[Message] = []
        for index, message in enumerate(messages):
            if (
                index < cutoff
                and message.role == "tool"
                and not message.pinned
                and len(message.content) > 400
            ):
                stub = Message(
                    role="tool",
                    content=f"{message.content[:200]}\n{ELIDED}",
                    tool_call_id=message.tool_call_id,
                    name=message.name,
                )
                out.append(stub)
            else:
                out.append(message)
        return out

    # -- stage 3 ------------------------------------------------------------

    def _drop_old_turns(self, messages: list[Message]) -> list[Message]:
        """Fold the oldest unpinned middle of the transcript into a note.

        Tool messages are never separated from the assistant turn that
        requested them: an orphan tool_call_id is a hard API error on
        OpenAI-compatible endpoints.
        """
        pinned_head = [m for m in messages if m.pinned]
        tail = messages[len(pinned_head) :] if messages[: len(pinned_head)] == pinned_head else []
        if not tail:
            pinned_head = [m for m in messages if m.pinned]
            tail = [m for m in messages if not m.pinned]

        keep = self._align_to_turn(tail, self.keep_recent)
        dropped = tail[: len(tail) - len(keep)]
        if not dropped:
            return messages

        if self.summarise is not None:
            try:
                note = self.summarise(dropped)
            except Exception:
                note = _mechanical_summary(dropped)
        else:
            note = _mechanical_summary(dropped)

        bridge = Message(
            role="system",
            content=(
                "Summary of earlier steps in this run (the full transcript was "
                f"dropped to stay inside the context window):\n{note}"
            ),
        )
        return [*pinned_head, bridge, *keep]

    @staticmethod
    def _align_to_turn(messages: list[Message], keep_recent: int) -> list[Message]:
        """Move the cut point back until it does not split a tool exchange."""
        if keep_recent >= len(messages):
            return list(messages)
        start = len(messages) - keep_recent
        while start > 0 and messages[start].role == "tool":
            start -= 1
        return messages[start:]


def _mechanical_summary(dropped: list[Message]) -> str:
    """A summary that cannot hallucinate: it only counts what happened."""
    tool_counts: dict[str, int] = {}
    files: set[str] = set()
    commands: list[str] = []
    errors = 0
    for message in dropped:
        for call in message.tool_calls:
            tool_counts[call.name] = tool_counts.get(call.name, 0) + 1
            path = call.arguments.get("path")
            if isinstance(path, str):
                files.add(path)
            command = call.arguments.get("command")
            if isinstance(command, str):
                commands.append(command)
        if message.role == "tool" and message.content.startswith("ERROR"):
            errors += 1

    lines = []
    if tool_counts:
        lines.append(
            "- tool calls: "
            + ", ".join(f"{name} x{count}" for name, count in sorted(tool_counts.items()))
        )
    if files:
        lines.append("- files touched: " + ", ".join(sorted(files)[:15]))
    if commands:
        lines.append("- commands run: " + "; ".join(commands[-5:]))
    if errors:
        lines.append(f"- {errors} tool call(s) returned an error")
    last_assistant = next(
        (m.content for m in reversed(dropped) if m.role == "assistant" and m.content),
        "",
    )
    if last_assistant:
        lines.append(f"- last reasoning: {last_assistant[:400]}")
    return "\n".join(lines) or "- (no significant activity)"
