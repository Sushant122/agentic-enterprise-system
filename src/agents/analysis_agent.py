"""Analysis Agent: ranks complaint categories into the top N problems.

Reads `analysis_params` from the blackboard rather than taking arguments
directly -- that's what lets the Verification Agent drive a
self-correction retry (bump `min_support` and re-run this agent) without
the orchestrator needing a special-cased retry code path per agent.
"""
from __future__ import annotations

from collections import Counter

from agents.base import Agent, AgentContext

SEVERITY_WEIGHT = {"low": 1, "medium": 2, "high": 3, "critical": 5}
DEFAULT_MIN_SUPPORT = 2


class AnalysisAgent(Agent):
    name = "analysis_agent"
    role = "analysis_agent"

    def run(self, ctx: AgentContext) -> dict:
        records: list[dict] = ctx.memory.read("complaint_records", [])
        params: dict = ctx.memory.read("analysis_params", {"min_support": DEFAULT_MIN_SUPPORT})
        min_support = params["min_support"]

        counts = Counter(r["category"] for r in records)
        priority_scores = {
            category: count * sum(SEVERITY_WEIGHT.get(r["severity"], 1) for r in records if r["category"] == category) / max(count, 1)
            for category, count in counts.items()
        }

        eligible = {c: s for c, s in priority_scores.items() if counts[c] >= min_support}
        low_support = {c: n for c, n in counts.items() if n < min_support}

        plan = ctx.memory.read("plan")
        top_n = plan["top_n_problems"] if plan else 3
        ranked = sorted(eligible.items(), key=lambda kv: kv[1], reverse=True)[:top_n]

        top_problems = [
            {"category": category, "complaint_count": counts[category], "priority_score": round(score, 2)}
            for category, score in ranked
        ]

        analysis = {
            "total_complaints": len(records),
            "category_counts": dict(counts),
            "top_problems": top_problems,
            "excluded_low_support": low_support,
            "min_support_used": min_support,
        }
        ctx.memory.write("analysis", analysis)
        return analysis
