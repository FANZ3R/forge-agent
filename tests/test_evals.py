"""The eval harness, including the properties pass@k must satisfy."""

from __future__ import annotations

import math

import pytest

from evals.judge import agreement_rate
from evals.metrics import ModelMetrics, pass_at_k, wilson_interval
from evals.runner import run_attempt
from evals.scripted import null_solver, oracle_solver
from evals.task import Task, load_tasks

TASK_DIR = "evals/tasks"


# -- pass@k ------------------------------------------------------------------


def test_no_successes_means_zero():
    assert pass_at_k(10, 0, 3) == 0.0


def test_all_successes_means_one():
    assert pass_at_k(10, 10, 3) == 1.0


def test_pass_at_1_is_the_plain_success_rate():
    assert pass_at_k(10, 4, 1) == pytest.approx(0.4)


def test_fewer_failures_than_k_means_certain_success():
    # 8 of 10 pass, so any 3 attempts must include a passing one.
    assert pass_at_k(10, 8, 3) == 1.0


def test_pass_at_k_increases_with_k():
    values = [pass_at_k(20, 5, k) for k in range(1, 10)]
    assert values == sorted(values)


def test_pass_at_k_matches_the_combinatorial_definition():
    n, c, k = 12, 5, 4
    expected = 1 - math.comb(n - c, k) / math.comb(n, k)
    assert pass_at_k(n, c, k) == pytest.approx(expected)


def test_pass_at_k_is_stable_for_large_n():
    # Factorials would overflow here; the product form must not.
    assert 0.0 < pass_at_k(500, 50, 10) < 1.0


def test_k_larger_than_n_is_an_error():
    with pytest.raises(ValueError):
        pass_at_k(3, 1, 5)


def test_more_successes_than_attempts_is_an_error():
    with pytest.raises(ValueError):
        pass_at_k(3, 5, 1)


# -- intervals ---------------------------------------------------------------


def test_wilson_interval_contains_the_estimate():
    low, high = wilson_interval(7, 10)
    assert low < 0.7 < high


def test_wilson_interval_stays_inside_zero_and_one():
    low, high = wilson_interval(0, 3)
    assert low >= 0.0 and high <= 1.0


def test_a_wider_sample_gives_a_tighter_interval():
    narrow = wilson_interval(70, 100)
    wide = wilson_interval(7, 10)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])


# -- task format -------------------------------------------------------------


def test_the_shipped_tasks_are_valid():
    tasks = load_tasks(TASK_DIR)
    assert len(tasks) >= 5
    for task in tasks:
        task.validate()


def test_a_task_without_hidden_tests_is_rejected():
    task = Task(id="x", instruction="do a thing")
    with pytest.raises(ValueError) as excinfo:
        task.validate()
    assert "nothing is being measured" in str(excinfo.value)


def test_a_task_that_shows_the_agent_its_grader_is_rejected():
    task = Task(
        id="leaky",
        instruction="fix it",
        files={"tests/t.py": "assert True"},
        hidden_tests={"tests/t.py": "assert True"},
    )
    with pytest.raises(ValueError) as excinfo:
        task.validate()
    assert "graded on" in str(excinfo.value)


def test_hidden_tests_are_absent_while_the_agent_works(tmp_path):
    """The anti-cheat property, asserted rather than assumed."""
    task = load_tasks(TASK_DIR)[0]
    seen: list[list[str]] = []

    from agent.messages import Message
    from agent.providers.mock import MockProvider

    def spy(messages, tools):
        #  The agent can only know what is on disk, so list it directly.
        seen.append(sorted(p.name for p in (tmp_path / f"{task.id}_a1").rglob("*.py")))
        return Message(role="assistant", content="done")

    run_attempt(
        task,
        lambda _t: MockProvider(responder=spy),
        workdir=tmp_path,
        model_label="spy",
        keep_workspace=True,
    )
    assert seen, "the provider was never called"
    for listing in seen:
        for hidden in task.hidden_tests:
            assert hidden.split("/")[-1] not in listing


# -- the two baselines -------------------------------------------------------


def test_the_null_baseline_solves_nothing(tmp_path):
    task = load_tasks(TASK_DIR)[0]
    record = run_attempt(task, null_solver, workdir=tmp_path, model_label="null")
    assert not record.passed
    assert record.reason == "hidden tests failed"


def test_the_oracle_baseline_solves_everything(tmp_path):
    for task in load_tasks(TASK_DIR):
        record = run_attempt(task, oracle_solver, workdir=tmp_path, model_label="oracle")
        assert record.passed, f"{task.id}: {record.reason}\n{record.test_output[:600]}"


def test_attempts_do_not_contaminate_each_other(tmp_path):
    task = load_tasks(TASK_DIR)[0]
    first = run_attempt(task, oracle_solver, attempt=1, workdir=tmp_path)
    second = run_attempt(task, null_solver, attempt=2, workdir=tmp_path)
    assert first.passed
    assert not second.passed, "attempt 2 inherited attempt 1's edits"


# -- aggregation -------------------------------------------------------------


def test_model_metrics_aggregate_per_task():
    from evals.metrics import AttemptMetrics

    metrics = ModelMetrics(label="m")
    metrics.add(AttemptMetrics(task_id="a", passed=True, steps=4))
    metrics.add(AttemptMetrics(task_id="a", passed=False, steps=6))
    metrics.add(AttemptMetrics(task_id="b", passed=False, steps=2))

    assert metrics.resolve_rate() == pytest.approx(0.5)
    assert metrics.aggregate_pass_at_k(1) == pytest.approx(0.25)
    assert metrics.tasks["a"].mean("steps") == 5


# -- judge calibration -------------------------------------------------------


def test_perfect_agreement_gives_kappa_one():
    result = agreement_rate(["a", "b", "a"], ["a", "b", "a"])
    assert result["agreement"] == 1.0
    assert result["kappa"] == pytest.approx(1.0)


def test_kappa_punishes_agreement_that_is_only_chance():
    # The judge says "pass" every time; so does the human, 90% of the time.
    judge = ["pass"] * 10
    human = ["pass"] * 9 + ["fail"]
    result = agreement_rate(judge, human)
    assert result["agreement"] == pytest.approx(0.9)
    assert result["kappa"] < 0.2
