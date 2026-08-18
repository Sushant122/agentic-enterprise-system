"""Verification Agent: the quality gate between analysis and reporting.

Returns one of three statuses that the orchestrator acts on directly:

- "needs_retry"          -> a fixable analysis problem (e.g. every category
                             got excluded by the support threshold). The
                             orchestrator loosens `analysis_params` and
                             re-runs the Analysis Agent -- this is the
                             self-correction loop, bounded by
                             `Orchestrator.max_retries`.
- "needs_human_approval" -> not fixable by re-running analysis (e.g. the
                             #1 and #2 problems are within a whisker of
                             each other, or overall volume is too low to
                             be confident). The orchestrator pauses the
                             run here rather than guessing.
- "verified"             -> proceed to the Report Agent.

This agent never edits the analysis itself, only judges it -- keeping
"did we do this right" separate from "what did we find" is what makes the
self-correction loop safe to bound and retry without side effects
compounding across attempts.
"""
from __future__ import annotations

from agents.base import Agent, AgentContext

MIN_TOTAL_COMPLAINTS_FOR_CONFIDENCE = 5
CLOSE_SCORE_MARGIN_PCT = 10.0


class VerificationAgent(Agent):
    name = "verification_agent"
    role = "verification_agent"

    def run(self, ctx: AgentContext) -> dict:
        analysis: dict = ctx.memory.read("analysis", {})
        top_problems = analysis.get("top_problems", [])
        retries_so_far = ctx.memory.read("retry_count", 0)

        if not top_problems and analysis.get("excluded_low_support") and retries_so_far == 0:
            result = {
                "status": "needs_retry",
                "reasons": ["All categories were excluded by the min_support threshold; retrying with a lower threshold."],
                "suggested_analysis_params": {"min_support": 1},
            }
            ctx.memory.write("verification", result)
            return result

        if analysis.get("total_complaints", 0) < MIN_TOTAL_COMPLAINTS_FOR_CONFIDENCE:
            result = {
                "status": "needs_human_approval",
                "reasons": [
                    f"Only {analysis.get('total_complaints', 0)} complaints this period "
                    f"(below the confidence threshold of {MIN_TOTAL_COMPLAINTS_FOR_CONFIDENCE}) "
                    "-- a human should confirm the report is still worth publishing."
                ],
            }
            ctx.memory.write("verification", result)
            return result

        if len(top_problems) >= 2:
            top, second = top_problems[0]["priority_score"], top_problems[1]["priority_score"]
            if top > 0 and abs(top - second) / top * 100 < CLOSE_SCORE_MARGIN_PCT:
                result = {
                    "status": "needs_human_approval",
                    "reasons": [
                        f"Top two problems ('{top_problems[0]['category']}' and '{top_problems[1]['category']}') "
                        f"are within {CLOSE_SCORE_MARGIN_PCT}% priority score of each other -- "
                        "a human should confirm which should be reported as the primary issue."
                    ],
                }
                ctx.memory.write("verification", result)
                return result

        result = {"status": "verified", "reasons": ["Analysis passed all automated checks."]}
        ctx.memory.write("verification", result)
        return result
