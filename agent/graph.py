"""The same agent, expressed as a LangGraph graph.

This is the last Phase 1 item: port the raw `while` loop in `loop.py` to
LangGraph. The point is not to replace the raw loop - that stays the honest,
framework-free core of the project - but to show *what a framework buys you*
once the loop is understood from scratch.

The raw loop is:

    while True:
        reply = llm(messages, tools)
        if not reply.tool_calls: return reply.content
        for call in reply.tool_calls: run(call)

As a graph that is two nodes and one decision:

    START -> call_model -> (tool_calls? ) -> run_tools -> call_model
                              (no)         -> END

Everything below the orchestration is reused unchanged: the same `Provider`,
the same `ToolRegistry`, the same `Sandbox`, the same message helpers and the
same small-model recovery/fabrication guards. Porting the loop does not mean
rewriting the agent; it means expressing the control flow as a graph so that
three things come for free:

  * **State** - an explicit, typed `AgentState` instead of local variables.
  * **Checkpointing** - a `MemorySaver` persists state per `thread_id`, so a
    run can be inspected, resumed, or forked.
  * **Interrupts** - `interrupt_before=["run_tools"]` pauses the graph before
    any tool executes, which is exactly the human-in-the-loop approval gate
    our sandbox does by hand. The caller inspects the pending tool calls,
    then resumes with `invoke(None, config)`.

Interview one-liner: "I wrote the loop by hand first, then ported it to
LangGraph. The framework did not change the mechanism - model emits a tool
request, my code runs it, result goes back - it gave me a typed state object,
a checkpointer so I can pause and resume a run, and a one-line interrupt for
human approval before a tool fires."
"""

from __future__ import annotations

import operator
from pathlib import Path
from typing import Annotated, Any, TypedDict

from .config import Config
from .context import ContextManager
from .messages import (
    FABRICATION_NOTICE,
    Message,
    recover_tool_calls_from_text,
    strip_fabricated_tool_output,
    system,
    tool_result,
    user,
)
from .prompts import build_system_prompt
from .providers.base import Provider
from .sandbox import Sandbox, cli_approver
from .tools import ToolContext, ToolRegistry, default_registry

try:
    from langgraph.checkpoint.memory import MemorySaver
    from langgraph.graph import END, START, StateGraph

    LANGGRAPH = True
except ImportError:  # pragma: no cover - langgraph is an optional extra
    LANGGRAPH = False


def _make_checkpointer() -> "MemorySaver":
    """A MemorySaver that knows how to serialise our own message types.

    The checkpointer stores state with msgpack. Our `Message`/`ToolCall` are
    plain dataclasses, not types LangGraph ships with, so newer versions warn
    (and will soon refuse) to deserialise them unless we allow the module
    explicitly. We register the two types rather than silence the warning, so
    the checkpoint round-trips honestly. Older langgraph lacks the argument,
    so fall back to a default saver.
    """
    allowed = [("agent.messages", "Message"), ("agent.messages", "ToolCall")]
    try:
        from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

        return MemorySaver(serde=JsonPlusSerializer(allowed_msgpack_modules=allowed))
    except (ImportError, TypeError):  # pragma: no cover - version dependent
        return MemorySaver()


class AgentState(TypedDict):
    """What flows between nodes.

    `messages` uses `operator.add` as its reducer: a node returns only the new
    messages it produced, and LangGraph appends them to the running list. This
    is the same append-only transcript the raw loop keeps in a local variable,
    made explicit so the checkpointer can serialise it.
    """

    messages: Annotated[list[Message], operator.add]
    steps: int


class LangGraphAgent:
    """Graph-shaped twin of `loop.Agent`.

    Same provider, tools and sandbox; LangGraph owns the control flow. Build
    with `interrupt_before_tools=True` to pause before every tool executes.
    """

    def __init__(
        self,
        provider: Provider,
        *,
        config: Config | None = None,
        registry: ToolRegistry | None = None,
        sandbox: Sandbox | None = None,
        context_manager: ContextManager | None = None,
        interrupt_before_tools: bool = False,
    ):
        if not LANGGRAPH:
            raise RuntimeError(
                "langgraph is not installed. Install the extra: "
                'pip install -e ".[graph]"'
            )
        self.config = config or Config.from_env()
        self.provider = provider
        self.registry = registry or default_registry()
        self.workspace = Path(self.config.workspace).resolve()
        self.sandbox = sandbox or Sandbox(
            workspace=self.workspace,
            timeout=self.config.command_timeout,
            approval_mode=self.config.approval_mode,
            approve=cli_approver,
        )
        self.context = context_manager or ContextManager(budget=self.config.token_budget)
        self.schemas = self.registry.schemas()
        self.ctx = ToolContext(
            workspace=self.workspace,
            sandbox=self.sandbox,
            approve=self.sandbox.approve,
            max_output_chars=self.config.max_tool_output_chars,
        )
        self.checkpointer = _make_checkpointer()
        self.graph = self._build(interrupt_before_tools)

    # -- graph construction -------------------------------------------------

    def _build(self, interrupt_before_tools: bool):
        builder: Any = StateGraph(AgentState)
        builder.add_node("call_model", self._call_model)
        builder.add_node("run_tools", self._run_tools)
        builder.add_edge(START, "call_model")
        builder.add_conditional_edges(
            "call_model",
            self._should_continue,
            {"tools": "run_tools", "end": END},
        )
        builder.add_edge("run_tools", "call_model")
        return builder.compile(
            checkpointer=self.checkpointer,
            interrupt_before=["run_tools"] if interrupt_before_tools else [],
        )

    # -- nodes --------------------------------------------------------------

    def _call_model(self, state: AgentState) -> dict[str, Any]:
        """One LLM turn. Returns only the new assistant message to append.

        We fit a *copy* of the transcript to the token budget for the request,
        but return just the reply: the reducer appends it to the full state, so
        compaction never truncates what the checkpointer stores.
        """
        messages = self.context.fit(list(state["messages"]))
        completion = self.provider.chat(messages, self.schemas)
        reply = completion.message

        #  Same guards as the raw loop: recover a tool call the model wrote as
        #  prose, and strip any invented tool-result block before it is stored.
        if not reply.tool_calls and reply.content:
            recovered, remaining = recover_tool_calls_from_text(
                reply.content, frozenset(self.registry.names())
            )
            if recovered:
                reply.tool_calls = recovered
                reply.content = remaining
        if reply.content:
            cleaned, _fabricated = strip_fabricated_tool_output(reply.content)
            reply.content = cleaned

        return {"messages": [reply], "steps": state.get("steps", 0) + 1}

    def _run_tools(self, state: AgentState) -> dict[str, Any]:
        """Execute every tool call in the last assistant message."""
        last = state["messages"][-1]
        results: list[Message] = []
        for call in last.tool_calls:
            if call.parse_error:
                content = (
                    f"ERROR: could not read the arguments of your call to "
                    f"{call.name!r}: {call.parse_error}. "
                    f"You sent: {str(call.raw_arguments)[:300]}. "
                    "Send the arguments as a single valid JSON object."
                )
            else:
                result = self.registry.execute(call.name, call.arguments, self.ctx)
                content = result.content
            results.append(tool_result(call, content))
        return {"messages": results}

    # -- edge ---------------------------------------------------------------

    def _should_continue(self, state: AgentState) -> str:
        last = state["messages"][-1]
        return "tools" if last.tool_calls else "end"

    # -- public -------------------------------------------------------------

    def _initial_state(self, task: str) -> AgentState:
        return {
            "messages": [
                system(
                    build_system_prompt(
                        workspace=str(self.workspace),
                        tool_names=self.registry.names(),
                    )
                ),
                user(task),
            ],
            "steps": 0,
        }

    def _run_config(self, thread_id: str, max_steps: int | None) -> dict[str, Any]:
        limit = max_steps or self.config.max_steps
        #  A super-step here is call_model (+ run_tools). The recursion limit
        #  counts node visits, so budget roughly two per agent step plus slack.
        return {
            "configurable": {"thread_id": thread_id},
            "recursion_limit": 2 * limit + 2,
        }

    def run(
        self,
        task: str,
        *,
        max_steps: int | None = None,
        thread_id: str = "default",
    ) -> dict[str, Any]:
        """Run to completion and return the final state.

        The last message's content is the answer. `files_changed` and friends
        live on `self.ctx.state`, exactly as in the raw loop.
        """
        final = self.graph.invoke(
            self._initial_state(task), self._run_config(thread_id, max_steps)
        )
        return final

    def start(
        self,
        task: str,
        *,
        max_steps: int | None = None,
        thread_id: str = "default",
    ) -> dict[str, Any]:
        """Run until the first interrupt (requires interrupt_before_tools).

        Returns the state at the pause. Inspect `pending_tool_calls(thread_id)`
        to see what is about to run, then call `resume(thread_id)` to proceed.
        """
        return self.graph.invoke(
            self._initial_state(task), self._run_config(thread_id, max_steps)
        )

    def resume(
        self, *, thread_id: str = "default", max_steps: int | None = None
    ) -> dict[str, Any]:
        """Continue a graph that is paused at an interrupt."""
        return self.graph.invoke(None, self._run_config(thread_id, max_steps))

    def pending_tool_calls(self, thread_id: str = "default") -> list[Any]:
        """Tool calls the graph is about to execute, when paused before run_tools."""
        snapshot = self.graph.get_state({"configurable": {"thread_id": thread_id}})
        if not snapshot.next or "run_tools" not in snapshot.next:
            return []
        messages = snapshot.values.get("messages", [])
        return list(messages[-1].tool_calls) if messages else []

    def answer(self, state: dict[str, Any]) -> str:
        messages = state.get("messages", [])
        return messages[-1].content.strip() if messages else ""


__all__ = ["AgentState", "LangGraphAgent", "LANGGRAPH"]
