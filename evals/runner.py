"""The eval runner.

One attempt is:

  1. materialise the task's repo snapshot into a fresh directory
  2. run the agent there, with the hidden tests absent
  3. write the hidden tests in
  4. run them, and record pass or fail
  5. check the extra gates (must_contain / must_not_contain)
  6. keep the trajectory

Fresh directory per attempt is not a detail. Share a directory and attempt 2
starts from attempt 1's edits, every number afterwards is meaningless, and the
bug is invisible because the scores only get better.

Step 3 is the anti-cheat: the agent could have deleted, weakened or rewritten
any test it could see, so the graded tests are written after it has stopped.
"""

from __future__ import annotations

import json
import shutil
import tempfile
import time
import traceback
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from agent.config import Config
from agent.loop import Agent, RunResult
from agent.providers.base import Provider
from agent.sandbox import Sandbox
from agent.tools import default_registry
from agent.trace import Tracer

from .metrics import AttemptMetrics
from .task import Task


@dataclass
class AttemptRecord:
    task_id: str
    attempt: int
    model_label: str
    passed: bool
    reason: str
    steps: int = 0
    tokens: int = 0
    latency_s: float = 0.0
    tool_calls: int = 0
    tool_failures: int = 0
    stop_reason: str = ""
    agent_answer: str = ""
    files_changed: list[str] = field(default_factory=list)
    test_output: str = ""
    trace_file: str | None = None
    error: str | None = None

    def to_metrics(self) -> AttemptMetrics:
        return AttemptMetrics(
            task_id=self.task_id,
            passed=self.passed,
            steps=self.steps,
            tokens=self.tokens,
            latency_s=self.latency_s,
            tool_calls=self.tool_calls,
            tool_failures=self.tool_failures,
            stop_reason=self.stop_reason,
            error=self.error,
        )


def _materialise(task: Task, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    for relative, content in {**task.files, **task.setup_tests}.items():
        path = destination / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")


def _write_hidden_tests(task: Task, destination: Path) -> None:
    for relative, content in task.hidden_tests.items():
        path = destination / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")


def _check_gates(task: Task, workspace: Path) -> str | None:
    """Extra correctness gates the test suite cannot express."""
    for relative, needles in task.must_contain.items():
        path = workspace / relative
        if not path.exists():
            return f"must_contain: {relative} does not exist"
        text = path.read_text(encoding="utf-8", errors="replace")
        for needle in needles:
            if needle not in text:
                return f"must_contain: {relative} is missing {needle!r}"
    for relative, needles in task.must_not_contain.items():
        path = workspace / relative
        if not path.exists():
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        for needle in needles:
            if needle in text:
                return f"must_not_contain: {relative} still contains {needle!r}"
    return None


def run_attempt(
    task: Task,
    provider_factory: Callable[[Task], Provider],
    *,
    attempt: int = 1,
    model_label: str = "model",
    workdir: Path | None = None,
    trace_dir: Path | None = None,
    keep_workspace: bool = False,
    approval_mode: str = "deny",
    use_docker: bool = False,
    docker_image: str = "forge-evals:py312",
) -> AttemptRecord:
    """Run one task once and grade it.

    When `use_docker` is set, both the agent's commands and the grading run in
    an ephemeral, network-less container (the Sandbox docker backend) instead
    of a host subprocess. The agent's reasoning still runs on the host - only
    the untrusted code execution is containerised. This is the "fresh container
    per task" isolation: a planted README cannot reach the network, and a test
    that deletes the host is confined to a throwaway container with the task's
    fresh workspace mounted. See evals/Dockerfile for why a custom image.
    """
    base = Path(workdir) if workdir else Path(tempfile.mkdtemp(prefix="forge_eval_"))
    workspace = base / f"{task.id}_a{attempt}"
    if workspace.exists():
        shutil.rmtree(workspace, ignore_errors=True)
    _materialise(task, workspace)

    config = Config.from_env(workspace)
    config.max_steps = task.max_steps
    config.command_timeout = min(task.timeout_s, 180)
    #  "deny" by default: an unattended eval has nobody to approve anything,
    #  and an approval prompt would hang the whole suite.
    config.approval_mode = approval_mode
    config.trace_dir = trace_dir

    tracer = Tracer(run_id=f"{model_label}_{task.id}_a{attempt}", directory=trace_dir)
    started = time.perf_counter()
    result: RunResult | None = None
    error: str | None = None

    try:
        agent = Agent(
            provider_factory(task),
            config=config,
            registry=default_registry(),
            sandbox=Sandbox(
                workspace=workspace,
                timeout=config.command_timeout,
                approval_mode=approval_mode,
                approve=None,
                use_docker=use_docker,
                docker_image=docker_image,
            ),
            tracer=tracer,
        )
        result = agent.run(task.instruction, max_steps=task.max_steps)
    except Exception as exc:  # a crashed agent is a failed attempt, not a crashed suite
        error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=5)}"

    latency = time.perf_counter() - started
    summary = tracer.summary()

    # -- grading ------------------------------------------------------------
    _write_hidden_tests(task, workspace)
    grader = Sandbox(
        workspace=workspace,
        timeout=task.timeout_s,
        approval_mode="allow",
        use_docker=use_docker,
        docker_image=docker_image,
    )
    test_result = grader.run(task.test_command)

    passed = test_result.ok
    reason = "hidden tests passed" if passed else "hidden tests failed"
    if error:
        passed, reason = False, "agent crashed"
    elif passed:
        gate_failure = _check_gates(task, workspace)
        if gate_failure:
            passed, reason = False, gate_failure

    record = AttemptRecord(
        task_id=task.id,
        attempt=attempt,
        model_label=model_label,
        passed=passed,
        reason=reason,
        steps=result.steps if result else 0,
        tokens=int(summary.get("tokens") or 0),
        latency_s=round(latency, 2),
        tool_calls=int(summary.get("tool_calls") or 0),
        tool_failures=int(summary.get("tool_failures") or 0),
        stop_reason=result.stop_reason if result else "crashed",
        agent_answer=(result.answer if result else "")[:1000],
        files_changed=result.files_changed if result else [],
        test_output=test_result.render()[:4000],
        trace_file=summary.get("trace_file"),
        error=error,
    )

    if not keep_workspace and workdir is None:
        shutil.rmtree(base, ignore_errors=True)
    return record


@dataclass
class SuiteResult:
    model_label: str
    records: list[AttemptRecord] = field(default_factory=list)

    def to_json(self) -> str:
        return json.dumps([asdict(r) for r in self.records], indent=2)


def run_suite(
    tasks: list[Task],
    provider_factory: Callable[[Task], Provider],
    *,
    model_label: str = "model",
    repeats: int = 1,
    trace_dir: Path | None = None,
    workdir: Path | None = None,
    on_record: Callable[[AttemptRecord], None] | None = None,
    approval_mode: str = "deny",
    use_docker: bool = False,
    docker_image: str = "forge-evals:py312",
) -> SuiteResult:
    """Run every task `repeats` times.

    repeats exists because a single run of a non-deterministic system tells you
    almost nothing. Three runs per task is the cheapest honest number: it
    separates "solves it" from "solved it once".
    """
    suite = SuiteResult(model_label=model_label)
    for task in tasks:
        for attempt in range(1, repeats + 1):
            record = run_attempt(
                task,
                provider_factory,
                attempt=attempt,
                model_label=model_label,
                trace_dir=trace_dir,
                workdir=workdir,
                approval_mode=approval_mode,
                use_docker=use_docker,
                docker_image=docker_image,
            )
            suite.records.append(record)
            if on_record:
                on_record(record)
    return suite


def analyse_trajectory(trace_file: str | Path) -> dict[str, Any]:
    """Outcome evals say what failed. Trajectory evals say where.

    Reads a run's JSONL trace and reports the shape of the run: which tools
    were used, where errors clustered, whether the agent ever ran the tests.
    """
    events = Tracer.load(trace_file)
    tool_calls = [e for e in events if e["kind"] == "tool_call"]
    results = [e for e in events if e["kind"] == "tool_result"]
    failures = [e for e in results if not e.get("ok", True)]

    first_edit = next((e["step"] for e in tool_calls if e.get("name") in {"edit_file", "write_file"}), None)
    first_test = next((e["step"] for e in tool_calls if e.get("name") == "run_tests"), None)
    read_before_edit = any(
        e["step"] < (first_edit or 10**9) for e in tool_calls if e.get("name") == "read_file"
    )

    repeated: dict[str, int] = {}
    for event in tool_calls:
        key = f"{event.get('name')}:{json.dumps(event.get('arguments'), sort_keys=True)}"
        repeated[key] = repeated.get(key, 0) + 1

    return {
        "steps": max((e["step"] for e in events), default=0),
        "tool_calls": len(tool_calls),
        "failures": len(failures),
        "failure_rate": len(failures) / max(1, len(results)),
        "first_edit_step": first_edit,
        "first_test_step": first_test,
        "ran_tests": first_test is not None,
        "read_before_edit": read_before_edit,
        "repeated_calls": {k: v for k, v in repeated.items() if v > 1},
        "failure_messages": [e.get("preview", "")[:200] for e in failures][:10],
    }
