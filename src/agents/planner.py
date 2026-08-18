"""Planner Agent: turns a free-text request into a concrete, ordered plan
the rest of the pipeline executes.

Deliberately rule-based rather than an LLM call: for this domain the set
of request shapes is small (an analysis-and-report request, scoped to a
time period), so a couple of regexes reliably extract the parameters that
matter (target month, requested top-N) without the latency, cost, or
occasional-malformed-JSON risk of asking a model to emit a plan.
"""
from __future__ import annotations

import re
from datetime import datetime, timezone

from agents.base import Agent, AgentContext

_MONTH_RE = re.compile(r"\b(20\d{2}-\d{2})\b")
_TOP_N_RE = re.compile(r"\btop\s+(\d+)\b", re.IGNORECASE)


class PlannerAgent(Agent):
    name = "planner"
    role = "planner"

    def run(self, ctx: AgentContext) -> dict:
        request: str = ctx.memory.read("user_request", "")

        month_match = _MONTH_RE.search(request)
        target_month = month_match.group(1) if month_match else datetime.now(timezone.utc).strftime("%Y-%m")

        top_n_match = _TOP_N_RE.search(request)
        top_n = int(top_n_match.group(1)) if top_n_match else 3

        plan = {
            "target_month": target_month,
            "top_n_problems": top_n,
            "steps": [
                "data_agent: load complaint records for the target month",
                "research_agent: retrieve known-issue context for the categories found",
                "analysis_agent: rank complaint categories and identify top problems",
                "verification_agent: sanity-check the analysis, request approval if flagged",
                "report_agent: synthesize the final report with recommended actions",
            ],
        }
        ctx.memory.write("plan", plan)
        return plan
