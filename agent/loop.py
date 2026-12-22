"""The agent loop.

This is the whole idea of the project, and it is small on purpose:

    while True:
        reply = llm(messages, tools)
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content          # the model answered: we are done
        for call in reply.tool_calls:
            messages.append(tool_result(call, run(call)))

Everything else in this file is the difference between a demo and something
that survives a real repository:

  * malformed tool calls become tool messages, not exceptions
  * unknown tools get a list of the real ones
  * identical repeated calls are detected and interrupted
  * a run that stops making progress is stopped on purpose
  * the context is compacted before every request
  * every step is traced

The model never calls a tool. It emits structured text asking for one; the
runtime parses it; this file executes it; the result goes back as a tool
message. That is the entire mechanism.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from .config import Config
from .context import ContextManager
from .messages import (
    FABRICATION_NOTICE,
    Message,
    ToolCall,
    assistant,
    recover_tool_calls_from_text,
    strip_fabricated_tool_output,
    system,
    tool_result,
    user,
)
from .prompts import build_system_prompt
from .providers.base import Completion, Provider, ProviderError
from .sandbox import Sandbox, cli_approver
from .tools import ToolContext, ToolRegistry, default_registry
from .trace import Tracer

#  How many times the same call may repeat before we intervene / give up.
REPEAT_WARN_AT = 2
REPEAT_ABORT_AT = 4
#  How many consecutive failing tool results before we call it stuck.
CONSECUTIVE_ERROR_LIMIT = 6
#  How many times we tell the model that it invented a tool result before
#  giving up on it. Two: once is usually a slip, three is a losing argument.
FABRICATION_CORRECTION_LIMIT = 2


@dataclass
class RunResult:
    answer: str
    stop_reason: str
    steps: int
    messages: list[Message]
    trace: dict[str, Any] = field(default_factory=dict)
    files_changed: list[str] = field(default_factory=list)
    commands_run: list[str] = field(default_factory=list)
    tests_passed: bool | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.stop_reason == "answered" and self.error is None

    def __str__(self) -> str:  # pragma: no cover - display only
        return f"[{self.stop_reason} after {self.steps} steps] {self.answer}"


class Agent:
    def __init__(
        self,
        provider: Provider,
        *,
        config: Config | None = None,
        registry: ToolRegistry | None = None,
        sandbox: Sandbox | None = None,
        tracer: Tracer | None = None,
        context_manager: ContextManager | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        plan_first: bool = False,
        extra_system: str = "",
    ):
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
        self.tracer = tracer or Tracer(directory=self.config.trace_dir)
        self.context = context_manager or ContextManager(budget=self.config.token_budget)
        self.on_event = on_event
        self.plan_first = plan_first
        self.extra_system = extra_system

    # -- public -------------------------------------------------------------

    def run(self, task: str, *, max_steps: int | None = None) -> RunResult:
        limit = max_steps or self.config.max_steps
        ctx = ToolContext(
            workspace=self.workspace,
            sandbox=self.sandbox,
            approve=self.sandbox.approve,
            max_output_chars=self.config.max_tool_output_chars,
        )
        messages: list[Message] = [
            system(
                build_system_prompt(
                    workspace=str(self.workspace),
                    tool_names=self.registry.names(),
                    extra=self.extra_system,
                    plan_first=self.plan_first,
                )
            ),
            user(task),
        ]
        schemas = self.registry.schemas()

        self._emit("run_start", {"task": task, "max_steps": limit, "tools": self.registry.names()})
        self.tracer.emit("run_start", 0, task=task, workspace=str(self.workspace), max_steps=limit)

        seen: dict[str, int] = {}
        consecutive_errors = 0
        answer = ""
        stop_reason = "max_steps"
        error: str | None = None
        step = 0
        fabrications = 0
        corrections_used = 0

        for step in range(1, limit + 1):
            invented_output = False
            messages = self.context.fit(messages)

            try:
                completion = self._call_model(messages, schemas, step)
            except ProviderError as exc:
                error = str(exc)
                stop_reason = "provider_error"
                self._emit("error", {"message": error})
                self.tracer.emit("error", step, message=error)
                break

            reply = completion.message

            #  Small models often describe the call in prose instead of
            #  emitting it as a tool call. Recover it before deciding the run
            #  is over, otherwise the agent "answers" on step 1 having done
            #  nothing. See recover_tool_calls_from_text.
            if not reply.tool_calls and reply.content:
                recovered, remaining = recover_tool_calls_from_text(
                    reply.content, frozenset(self.registry.names())
                )
                if recovered:
                    reply.tool_calls = recovered
                    reply.content = remaining
                    self.tracer.emit(
                        "recovered_tool_calls",
                        step,
                        names=[c.name for c in recovered],
                    )

            #  A reply that contains a tool-result block is claiming work the
            #  runtime never did. Never let that reach the user as an answer.
            if reply.content:
                cleaned, fabricated = strip_fabricated_tool_output(reply.content)
                if fabricated:
                    reply.content = cleaned
                    fabrications += 1
                    invented_output = True
                    self.tracer.emit(
                        "fabricated_tool_output",
                        step,
                        count=len(fabricated),
                        preview=fabricated[0][:300],
                    )
                    self._emit(
                        "fabrication",
                        {"step": step, "blocks": len(fabricated)},
                    )

            messages.append(reply)

            if reply.content:
                self._emit("assistant", {"content": reply.content, "step": step})

            # -- stop condition 1: the model answered -----------------------
            if not reply.tool_calls:
                #  Do not accept an answer built on invented tool output.
                #  Push back once or twice, then stop and say so, rather than
                #  reporting a success that did not happen.
                if invented_output and corrections_used < FABRICATION_CORRECTION_LIMIT:
                    corrections_used += 1
                    messages.append(Message(role="user", content=FABRICATION_NOTICE))
                    self.tracer.emit("fabrication_correction", step, attempt=corrections_used)
                    continue

                answer = reply.content.strip()
                if invented_output:
                    #  It kept inventing results after being told twice. Say
                    #  so, rather than handing back a confident fiction.
                    stop_reason = "fabricated"
                    answer = (
                        "The model reported work it did not do: it wrote tool-result "
                        "blocks that the runtime never produced, and did not stop after "
                        "being corrected. Treat its account of what changed as unreliable "
                        "and check the files and the trace."
                        + (f"\n\nWhat it said after the invented blocks were removed:\n{answer}" if answer else "")
                    )
                else:
                    stop_reason = "answered"
                break

            step_had_error = False
            aborted = False

            for call in reply.tool_calls:
                signature = call.signature()
                seen[signature] = seen.get(signature, 0) + 1
                repeats = seen[signature]

                self._emit("tool_call", {"name": call.name, "arguments": call.arguments, "step": step})
                self.tracer.tool_call(step, name=call.name, arguments=call.arguments)

                # -- stop condition 2: the model is looping -----------------
                if repeats >= REPEAT_ABORT_AT:
                    messages.append(
                        tool_result(
                            call,
                            "ERROR: you have now made this exact call "
                            f"{repeats} times. Stopping to avoid a loop. "
                            "Report what you have established so far.",
                        )
                    )
                    stop_reason = "loop_detected"
                    aborted = True
                    break

                if call.parse_error:
                    content = (
                        f"ERROR: could not read the arguments of your call to "
                        f"{call.name!r}: {call.parse_error}. "
                        f"You sent: {str(call.raw_arguments)[:300]}. "
                        "Send the arguments as a single valid JSON object."
                    )
                    result_ok = False
                else:
                    result = self.registry.execute(call.name, call.arguments, ctx)
                    content = result.content
                    result_ok = result.ok

                if repeats == REPEAT_WARN_AT and result_ok:
                    content += (
                        "\n\n[note: this is the second identical call. "
                        "The answer has not changed. Use it and move on.]"
                    )

                messages.append(tool_result(call, content))
                self.tracer.tool_result(step, name=call.name, ok=result_ok, content=content)
                self._emit(
                    "tool_result",
                    {"name": call.name, "ok": result_ok, "content": content, "step": step},
                )
                step_had_error = step_had_error or not result_ok

            if aborted:
                answer = reply.content.strip()
                break

            # -- stop condition 3: nothing is working -----------------------
            consecutive_errors = consecutive_errors + 1 if step_had_error else 0
            if consecutive_errors >= CONSECUTIVE_ERROR_LIMIT:
                stop_reason = "stuck"
                answer = reply.content.strip()
                self.tracer.emit("stuck", step, consecutive_errors=consecutive_errors)
                break

        result = RunResult(
            answer=answer or "(the agent stopped without a final answer)",
            stop_reason=stop_reason,
            steps=min(step, limit),
            messages=messages,
            trace=self.tracer.summary(),
            files_changed=sorted(ctx.state.get("files_written", set())),
            commands_run=list(ctx.state.get("commands", [])),
            tests_passed=ctx.state.get("last_test_passed"),
            error=error,
        )
        self.tracer.emit(
            "run_end",
            result.steps,
            stop_reason=stop_reason,
            files_changed=result.files_changed,
            tests_passed=result.tests_passed,
        )
        self._emit("run_end", {"stop_reason": stop_reason, "steps": result.steps})
        return result

    # -- internals ----------------------------------------------------------

    def _call_model(
        self, messages: list[Message], schemas: list[dict[str, Any]], step: int
    ) -> Completion:
        started = time.perf_counter()
        completion = self.provider.chat(messages, schemas)
        self.tracer.llm_call(
            step,
            provider=completion.provider,
            model=completion.model,
            prompt_tokens=completion.prompt_tokens,
            completion_tokens=completion.completion_tokens,
            total_tokens=completion.total_tokens,
            latency_s=round(completion.latency_s or (time.perf_counter() - started), 3),
            tool_calls=[tc.name for tc in completion.message.tool_calls],
        )
        return completion

    def _emit(self, kind: str, data: dict[str, Any]) -> None:
        if self.on_event:
            try:
                self.on_event(kind, data)
            except Exception:
                pass


def build_agent(
    config: Config | None = None,
    *,
    provider: Provider | None = None,
    registry: ToolRegistry | None = None,
    **kwargs: Any,
) -> Agent:
    """Convenience constructor used by the CLI, the evals and the tests."""
    from .providers.router import Router, build_chain

    config = config or Config.from_env()
    if provider is None:
        provider = Router(build_chain(config))
    return Agent(provider, config=config, registry=registry, **kwargs)


__all__ = ["Agent", "RunResult", "build_agent", "assistant", "user", "ToolCall"]
