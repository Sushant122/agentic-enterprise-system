"""Structured observability for agent runs.

Every agent step and tool call is recorded as a `TraceEvent` with enough
detail to reconstruct exactly what happened in a run after the fact --
which agent ran, what it read/wrote, which tools it called, how long it
took, and whether it succeeded. `Tracer.print_timeline` gives a
human-readable view; `to_json` gives a machine-readable one for feeding
into a real tracing backend (LangSmith/Phoenix/etc. would consume this
same event shape).
"""
from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass, field


@dataclass
class TraceEvent:
    event_id: str
    run_id: str
    kind: str  # "agent_start" | "agent_end" | "tool_call" | "permission_denied" | "retry" | "human_approval_requested" | "human_approval_granted"
    actor: str  # agent name or "system"
    detail: dict
    timestamp: float = field(default_factory=time.time)
    duration_ms: float | None = None


class Tracer:
    def __init__(self, run_id: str | None = None):
        self.run_id = run_id or str(uuid.uuid4())[:8]
        self.events: list[TraceEvent] = []
        self._open_spans: dict[str, float] = {}

    def log(self, kind: str, actor: str, detail: dict | None = None) -> None:
        self.events.append(
            TraceEvent(event_id=str(uuid.uuid4())[:8], run_id=self.run_id, kind=kind, actor=actor, detail=detail or {})
        )

    def start_span(self, actor: str) -> None:
        self._open_spans[actor] = time.time()
        self.log("agent_start", actor)

    def end_span(self, actor: str, detail: dict | None = None) -> None:
        started = self._open_spans.pop(actor, time.time())
        duration_ms = round((time.time() - started) * 1000, 2)
        self.events.append(
            TraceEvent(
                event_id=str(uuid.uuid4())[:8],
                run_id=self.run_id,
                kind="agent_end",
                actor=actor,
                detail=detail or {},
                duration_ms=duration_ms,
            )
        )

    def print_timeline(self) -> None:
        print(f"--- trace: run {self.run_id} ---")
        for e in self.events:
            dur = f" ({e.duration_ms}ms)" if e.duration_ms is not None else ""
            print(f"  [{e.kind}]{dur} {e.actor}: {e.detail}")

    def to_json(self) -> str:
        return json.dumps([asdict(e) for e in self.events], indent=2, default=str)
