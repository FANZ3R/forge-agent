"""Task format.

The single rule that makes an eval meaningful: the agent never sees the tests
it is graded on. If the test file is in the workspace, a model will edit the
test instead of the code, and the score measures nothing.

So a task carries two file sets:

  * `files`        - the repo snapshot the agent works in.
  * `hidden_tests` - written into the workspace only after the agent has
                     stopped, then executed.

A task may also carry `setup_tests`: visible tests the agent is allowed to run
while it works. That models reality (a repo has a test suite) while still
grading on something it could not have overfitted to.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class Task:
    id: str
    instruction: str
    files: dict[str, str] = field(default_factory=dict)
    hidden_tests: dict[str, str] = field(default_factory=dict)
    setup_tests: dict[str, str] = field(default_factory=dict)
    #  A known-good patch. Never shown to the agent; used by the oracle
    #  baseline to prove the harness can detect a pass.
    solution: dict[str, str] = field(default_factory=dict)
    test_command: str = "python -m pytest -q"
    #  Optional extra gates, checked after the tests pass.
    must_contain: dict[str, list[str]] = field(default_factory=dict)
    must_not_contain: dict[str, list[str]] = field(default_factory=dict)
    max_steps: int = 25
    timeout_s: int = 300
    tags: list[str] = field(default_factory=list)
    difficulty: str = "easy"

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Task":
        known = {f for f in cls.__dataclass_fields__}  # type: ignore[attr-defined]
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"task {data.get('id')!r} has unknown keys: {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def load(cls, path: str | Path) -> "Task":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        data.setdefault("id", Path(path).stem)
        return cls.from_dict(data)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "instruction": self.instruction,
            "files": self.files,
            "hidden_tests": self.hidden_tests,
            "setup_tests": self.setup_tests,
            "solution": self.solution,
            "test_command": self.test_command,
            "must_contain": self.must_contain,
            "must_not_contain": self.must_not_contain,
            "max_steps": self.max_steps,
            "timeout_s": self.timeout_s,
            "tags": self.tags,
            "difficulty": self.difficulty,
        }

    def validate(self) -> None:
        if not self.instruction.strip():
            raise ValueError(f"task {self.id}: instruction is empty")
        if not self.hidden_tests:
            raise ValueError(f"task {self.id}: no hidden tests, so nothing is being measured")
        overlap = set(self.files) & set(self.hidden_tests)
        if overlap:
            raise ValueError(
                f"task {self.id}: {sorted(overlap)} is in both files and hidden_tests, "
                "so the agent can see what it is graded on"
            )


def load_tasks(directory: str | Path) -> list[Task]:
    folder = Path(directory)
    tasks: list[Task] = []
    for path in sorted(folder.glob("*.json")):
        task = Task.load(path)
        task.validate()
        tasks.append(task)
    return tasks
