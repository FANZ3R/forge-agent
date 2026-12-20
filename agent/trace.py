"""Trajectory logging.

One JSONL file per run. Every LLM call and every tool call is a line. This is
the thing that makes failures explainable instead of mysterious, and it is
what the eval harness reads to do trajectory analysis.

Deliberately not OpenTelemetry or Langfuse: the format is three fields and a
payload, it has no dependencies, and `jq` reads it. An OTel exporter can be
layered on top later by subscribing to the same events.
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field, is_dataclass
from pathlib import Path
from typing import Any, Callable


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return _jsonable(asdict(value))
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)


@dataclass
class Event:
    kind: str
    step: int
    at: float = field(default_factory=time.time)
    data: dict[str, Any] = field(default_factory=dict)

    def to_json(self) -> str:
        return json.dumps(
            {
                "kind": self.kind,
                "step": self.step,
                "at": round(self.at, 3),
                **_jsonable(self.data),
            },
            ensure_ascii=False,
        )


class Tracer:
    """Collects events in memory and, optionally, appends them to a file."""

    def __init__(
        self,
        run_id: str | None = None,
        directory: str | Path | None = None,
        *,
        subscribers: list[Callable[[Event], None]] | None = None,
    ):
        self.run_id = run_id or f"run_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        self.events: list[Event] = []
        self.subscribers = list(subscribers or [])
        self.path: Path | None = None
        self.started = time.time()
        if directory:
            folder = Path(directory)
            folder.mkdir(parents=True, exist_ok=True)
            self.path = folder / f"{self.run_id}.jsonl"

    def emit(self, kind: str, step: int, **data: Any) -> Event:
        event = Event(kind=kind, step=step, data=data)
        self.events.append(event)
        if self.path is not None:
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(event.to_json() + "\n")
        for subscriber in self.subscribers:
            try:
                subscriber(event)
            except Exception:
                pass  # observability must never break the run
        return event

    # -- convenience --------------------------------------------------------

    def llm_call(self, step: int, *, provider: str, model: str, **extra: Any) -> None:
        self.emit("llm_call", step, provider=provider, model=model, **extra)

    def tool_call(self, step: int, *, name: str, arguments: dict[str, Any]) -> None:
        self.emit("tool_call", step, name=name, arguments=arguments)

    def tool_result(
        self, step: int, *, name: str, ok: bool, content: str, **extra: Any
    ) -> None:
        self.emit(
            "tool_result",
            step,
            name=name,
            ok=ok,
            preview=content[:600],
            length=len(content),
            **extra,
        )

    # -- reading back -------------------------------------------------------

    def summary(self) -> dict[str, Any]:
        tool_calls = [e for e in self.events if e.kind == "tool_call"]
        results = [e for e in self.events if e.kind == "tool_result"]
        llm_calls = [e for e in self.events if e.kind == "llm_call"]
        tokens = sum(int(e.data.get("total_tokens") or 0) for e in llm_calls)
        failures = [e for e in results if not e.data.get("ok", True)]
        by_tool: dict[str, int] = {}
        for event in tool_calls:
            name = str(event.data.get("name"))
            by_tool[name] = by_tool.get(name, 0) + 1
        return {
            "run_id": self.run_id,
            "duration_s": round(time.time() - self.started, 2),
            "llm_calls": len(llm_calls),
            "tool_calls": len(tool_calls),
            "tool_failures": len(failures),
            "tokens": tokens,
            "tools_used": by_tool,
            "providers": sorted({str(e.data.get("provider")) for e in llm_calls}),
            "trace_file": str(self.path) if self.path else None,
        }

    @staticmethod
    def load(path: str | Path) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out
