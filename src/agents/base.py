"""Shared agent interface.

Every agent gets the same three collaborators injected: the shared
short-term memory (blackboard), a `ToolExecutor` (which enforces
permissions and writes trace events), and the `Tracer` itself for
explicit span timing. Concrete agents implement `run`; `execute` wraps it
with a trace span so every agent's timing shows up in the run's timeline
automatically.
"""
from __future__ import annotations

from dataclasses import dataclass

from memory import ShortTermMemory
from tools import ToolExecutor
from tracing import Tracer


@dataclass
class AgentContext:
    memory: ShortTermMemory
    tools: ToolExecutor
    tracer: Tracer


class Agent:
    name: str = "agent"
    role: str = "agent"

    def run(self, ctx: AgentContext) -> dict:
        raise NotImplementedError

    def execute(self, ctx: AgentContext) -> dict:
        ctx.tracer.start_span(self.name)
        try:
            result = self.run(ctx)
            ctx.tracer.end_span(self.name, {"status": "ok"})
            return result
        except Exception as exc:  # noqa: BLE001 - deliberately broad: every agent failure must be traced
            ctx.tracer.end_span(self.name, {"status": "error", "error": str(exc)})
            raise
