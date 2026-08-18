"""Runs the full agent pipeline and owns the two control-flow patterns
that make it more than a fixed sequence of function calls:

- **Self-correction**: if the Verification Agent reports `needs_retry`,
  the orchestrator adjusts `analysis_params` on the blackboard and
  re-runs the Analysis Agent, up to `max_retries` times. The Analysis
  Agent itself has no retry logic -- it just reads whatever parameters
  are on the blackboard, which is what makes the loop safe to bound here.
- **Human-in-the-loop**: if the Verification Agent reports
  `needs_human_approval`, the orchestrator serializes the run state to a
  checkpoint file and returns a `pending_approval` result instead of
  proceeding. A separate process (or a human, hours later) calls
  `resume(run_id, approved_by=...)` to continue from exactly that point --
  the pipeline doesn't need to be re-run from the start.

    Planner -> Data -> Research -> [Analysis <-> Verification]* -> Report
                                          ^ self-correction loop
                                          | (bounded by max_retries)
                                    needs_human_approval
                                          |
                                          v
                                   checkpoint + pause
                                          |
                                 resume(run_id, approved_by)
                                          |
                                          v
                                        Report
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from agents.analysis_agent import AnalysisAgent
from agents.base import AgentContext
from agents.data_agent import DataAgent
from agents.planner import PlannerAgent
from agents.report_agent import ReportAgent
from agents.research_agent import ResearchAgent
from agents.verification_agent import VerificationAgent
from memory import LongTermMemory, ShortTermMemory
from permissions import PermissionManager
from tools import ToolExecutor
from tracing import Tracer

CHECKPOINT_DIR = Path(__file__).resolve().parent.parent / "data" / "checkpoints"
_NON_SERIALIZABLE_MEMORY_KEYS = {"long_term_memory"}


@dataclass
class RunResult:
    run_id: str
    status: str  # "completed" | "pending_approval"
    report: dict | None
    tracer: Tracer
    checkpoint_path: str | None = None
    pending_reasons: list[str] | None = None


class Orchestrator:
    def __init__(self, long_term_memory_path: str | Path, max_retries: int = 2):
        self.permissions = PermissionManager.default()
        self.long_term = LongTermMemory(long_term_memory_path)
        self.max_retries = max_retries
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    def run(self, user_request: str) -> RunResult:
        tracer = Tracer()
        memory = ShortTermMemory()
        memory.write("user_request", user_request)
        memory.write("long_term_memory", self.long_term)
        memory.write("retry_count", 0)
        ctx = AgentContext(memory=memory, tools=ToolExecutor(self.permissions, tracer), tracer=tracer)

        PlannerAgent().execute(ctx)
        DataAgent().execute(ctx)
        ResearchAgent().execute(ctx)

        return self._run_verification_loop(ctx)

    def resume(self, run_id: str, approved_by: str) -> RunResult:
        checkpoint_path = CHECKPOINT_DIR / f"{run_id}.json"
        saved = json.loads(checkpoint_path.read_text(encoding="utf-8"))

        tracer = Tracer(run_id=run_id)
        memory = ShortTermMemory()
        for key, value in saved["memory"].items():
            memory.write(key, value)
        memory.write("long_term_memory", self.long_term)

        tracer.log("human_approval_granted", "system", {"approved_by": approved_by, "reasons": saved["pending_reasons"]})

        ctx = AgentContext(memory=memory, tools=ToolExecutor(self.permissions, tracer), tracer=tracer)
        report = ReportAgent().execute(ctx)
        self._record_long_term(report)
        checkpoint_path.unlink(missing_ok=True)
        return RunResult(run_id=run_id, status="completed", report=report, tracer=tracer)

    def _run_verification_loop(self, ctx: AgentContext) -> RunResult:
        while True:
            AnalysisAgent().execute(ctx)
            verification = VerificationAgent().execute(ctx)
            status = verification["status"]

            if status == "verified":
                report = ReportAgent().execute(ctx)
                self._record_long_term(report)
                return RunResult(run_id=ctx.tracer.run_id, status="completed", report=report, tracer=ctx.tracer)

            if status == "needs_retry":
                retry_count = ctx.memory.read("retry_count", 0)
                if retry_count >= self.max_retries:
                    return self._checkpoint_for_approval(ctx, verification["reasons"] + ["Max self-correction retries exhausted."])
                ctx.memory.write("analysis_params", verification["suggested_analysis_params"])
                ctx.memory.write("retry_count", retry_count + 1)
                ctx.tracer.log("retry", "orchestrator", {"attempt": retry_count + 1, "new_params": verification["suggested_analysis_params"]})
                continue

            if status == "needs_human_approval":
                return self._checkpoint_for_approval(ctx, verification["reasons"])

            raise ValueError(f"Unknown verification status: {status}")

    def _checkpoint_for_approval(self, ctx: AgentContext, reasons: list[str]) -> RunResult:
        ctx.tracer.log("human_approval_requested", "orchestrator", {"reasons": reasons})
        snapshot = {k: v for k, v in ctx.memory.snapshot().items() if k not in _NON_SERIALIZABLE_MEMORY_KEYS}
        checkpoint = {"run_id": ctx.tracer.run_id, "memory": snapshot, "pending_reasons": reasons}
        path = CHECKPOINT_DIR / f"{ctx.tracer.run_id}.json"
        path.write_text(json.dumps(checkpoint, indent=2, default=str), encoding="utf-8")
        return RunResult(
            run_id=ctx.tracer.run_id,
            status="pending_approval",
            report=None,
            tracer=ctx.tracer,
            checkpoint_path=str(path),
            pending_reasons=reasons,
        )

    def _record_long_term(self, report: dict) -> None:
        self.long_term.record_run(
            {
                "target_month": report["target_month"],
                "total_complaints": report["total_complaints"],
                "top_categories": [s["category"] for s in report["sections"]],
            }
        )
