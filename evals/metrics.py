"""Metrics.

pass@k, derived rather than copied.

A task is attempted n times, of which c succeed. pass@k is the probability
that at least one of k attempts drawn at random from those n succeeds.

The naive estimator - run k times, report whether any passed - is biased and
has huge variance at small n. The unbiased one computes the probability of
the complement: that all k drawn attempts come from the n-c failures.

    P(all k fail) = C(n-c, k) / C(n, k)
    pass@k        = 1 - C(n-c, k) / C(n, k)

Sanity checks the formula must satisfy, which is how you remember it:
  * c = 0        -> C(n,k)/C(n,k) = 1, so pass@k = 0.
  * c = n        -> C(0,k) = 0, so pass@k = 1.
  * k = 1        -> 1 - (n-c)/n = c/n, the plain success rate.
  * n - c < k    -> C(n-c,k) = 0, so pass@k = 1: too few failures to fill k.

Computed with a product rather than factorials, because C(200, 5) overflows
float and the product form is numerically stable:

    C(n-c, k) / C(n, k) = prod_{i=0}^{k-1} (n-c-i) / (n-i)
"""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass, field
from typing import Iterable, Sequence


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased estimator of pass@k from n attempts with c successes."""
    if k <= 0:
        raise ValueError("k must be positive")
    if n <= 0:
        raise ValueError("n must be positive")
    if c < 0 or c > n:
        raise ValueError("c must be between 0 and n")
    if k > n:
        raise ValueError(f"cannot estimate pass@{k} from only {n} attempts")
    if n - c < k:
        return 1.0
    product = 1.0
    for i in range(k):
        product *= (n - c - i) / (n - i)
    return 1.0 - product


def wilson_interval(successes: int, trials: int, z: float = 1.96) -> tuple[float, float]:
    """Confidence interval for a success rate.

    Wilson rather than normal approximation because eval runs are small and
    the rates sit near 0 or 1, where the normal interval leaves [0, 1].
    """
    if trials == 0:
        return (0.0, 0.0)
    p = successes / trials
    denominator = 1 + z**2 / trials
    centre = (p + z**2 / (2 * trials)) / denominator
    margin = (
        z * math.sqrt(p * (1 - p) / trials + z**2 / (4 * trials**2))
    ) / denominator
    return (max(0.0, centre - margin), min(1.0, centre + margin))


@dataclass
class AttemptMetrics:
    task_id: str
    passed: bool
    steps: int = 0
    tokens: int = 0
    latency_s: float = 0.0
    tool_calls: int = 0
    tool_failures: int = 0
    stop_reason: str = ""
    error: str | None = None


@dataclass
class TaskMetrics:
    task_id: str
    attempts: list[AttemptMetrics] = field(default_factory=list)

    @property
    def n(self) -> int:
        return len(self.attempts)

    @property
    def c(self) -> int:
        return sum(1 for a in self.attempts if a.passed)

    def pass_at(self, k: int) -> float | None:
        if k > self.n:
            return None
        return pass_at_k(self.n, self.c, k)

    def mean(self, field_name: str) -> float:
        values = [getattr(a, field_name) for a in self.attempts]
        return statistics.fmean(values) if values else 0.0

    def stdev(self, field_name: str) -> float:
        values = [getattr(a, field_name) for a in self.attempts]
        return statistics.pstdev(values) if len(values) > 1 else 0.0


@dataclass
class ModelMetrics:
    """Everything one model scored across the whole task set."""

    label: str
    tasks: dict[str, TaskMetrics] = field(default_factory=dict)

    def add(self, attempt: AttemptMetrics) -> None:
        self.tasks.setdefault(attempt.task_id, TaskMetrics(attempt.task_id)).attempts.append(attempt)

    @property
    def all_attempts(self) -> list[AttemptMetrics]:
        return [a for t in self.tasks.values() for a in t.attempts]

    def resolve_rate(self) -> float:
        """Share of tasks solved at least once."""
        if not self.tasks:
            return 0.0
        return sum(1 for t in self.tasks.values() if t.c > 0) / len(self.tasks)

    def aggregate_pass_at_k(self, k: int) -> float | None:
        """Mean of per-task pass@k, the standard way it is reported."""
        values = [t.pass_at(k) for t in self.tasks.values()]
        usable = [v for v in values if v is not None]
        if not usable:
            return None
        return statistics.fmean(usable)

    def summary(self, ks: Sequence[int] = (1, 3)) -> dict[str, float | None]:
        attempts = self.all_attempts
        successes = sum(1 for a in attempts if a.passed)
        low, high = wilson_interval(successes, len(attempts))
        out: dict[str, float | None] = {
            "tasks": len(self.tasks),
            "attempts": len(attempts),
            "successes": successes,
            "resolve_rate": self.resolve_rate(),
            "ci_low": low,
            "ci_high": high,
            "mean_steps": statistics.fmean([a.steps for a in attempts]) if attempts else 0.0,
            "mean_tokens": statistics.fmean([a.tokens for a in attempts]) if attempts else 0.0,
            "mean_latency_s": statistics.fmean([a.latency_s for a in attempts]) if attempts else 0.0,
            "tool_failure_rate": (
                sum(a.tool_failures for a in attempts) / max(1, sum(a.tool_calls for a in attempts))
            ),
        }
        for k in ks:
            out[f"pass@{k}"] = self.aggregate_pass_at_k(k)
        return out


def format_table(rows: Iterable[dict], columns: Sequence[str]) -> str:
    """A plain-text table, no dependency."""
    rows = list(rows)
    widths = {c: max(len(c), *(len(_fmt(r.get(c))) for r in rows)) if rows else len(c) for c in columns}
    header = "  ".join(c.ljust(widths[c]) for c in columns)
    rule = "  ".join("-" * widths[c] for c in columns)
    body = "\n".join(
        "  ".join(_fmt(r.get(c)).ljust(widths[c]) for c in columns) for r in rows
    )
    return f"{header}\n{rule}\n{body}"


def _fmt(value) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)
