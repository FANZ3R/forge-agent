"""Two scripted baselines that need no model at all.

Why a harness needs these: a number is only meaningful next to the floor and
the ceiling.

  * null_solver  - looks around and gives up. If it scores above 0, the tasks
                   are passing for free and the suite is broken.
  * oracle_solver - applies the task's known-good patch. If it scores below
                   100, the grader, the hidden tests or the runner is broken,
                   not the model.

Running both before trusting any model score is the cheapest way to catch a
broken eval, and a broken eval is worse than no eval.
"""

from __future__ import annotations

from agent.messages import Message, ToolCall
from agent.providers.mock import MockProvider

from .task import Task


def null_solver(_task: Task | None = None) -> MockProvider:
    """Explores, changes nothing, reports honestly. Expected score: 0."""
    return MockProvider(
        name="null",
        model="null-baseline",
        script=[
            Message(role="assistant", tool_calls=[ToolCall(name="list_files", arguments={})]),
            Message(
                role="assistant",
                content="I looked at the project but made no change.",
            ),
        ],
    )


def oracle_solver(task: Task) -> MockProvider:
    """Writes the known-good patch. Expected score: 100.

    It goes through read_file first because write_file refuses to overwrite a
    file the agent has not read - the same guardrail a real model faces.
    """
    if not task.solution:
        return null_solver(task)

    script: list[Message] = []
    for path, content in task.solution.items():
        if path in task.files:
            script.append(
                Message(
                    role="assistant",
                    tool_calls=[ToolCall(name="read_file", arguments={"path": path})],
                )
            )
        script.append(
            Message(
                role="assistant",
                tool_calls=[
                    ToolCall(name="write_file", arguments={"path": path, "content": content})
                ],
            )
        )
    script.append(
        Message(role="assistant", tool_calls=[ToolCall(name="run_tests", arguments={})])
    )
    script.append(
        Message(
            role="assistant",
            content="Applied the reference patch and ran the visible tests.",
        )
    )
    return MockProvider(name="oracle", model="oracle-baseline", script=script)


def scripted_solver(task: Task | None = None) -> MockProvider:
    """Backwards-compatible alias used by the CLI's 'mock' label."""
    return null_solver(task)
