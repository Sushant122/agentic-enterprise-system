"""Report Agent: synthesizes the final report from the analysis, the
research context, and (for trend commentary) long-term memory of past
runs.

Same split as the ClaimIQ decision agent in the companion project: the
*content* of the report (which problems, which recommended actions, which
citations) is assembled deterministically from the blackboard. An LLM, if
`ANTHROPIC_API_KEY` is set, is only used to smooth the deterministic
bullet points into readable prose -- it cannot introduce a problem or
recommendation that wasn't already in the data. Without a key, the
template output below is what ships, and it's already a complete report.
"""
from __future__ import annotations

import os

from agents.base import Agent, AgentContext

_STANDARD_ACTIONS: dict[str, str] = {
    "billing": "Audit the billing rule that most frequently triggers overcharges this period, and issue proactive refunds where confirmed.",
    "shipping": "Review carrier SLA performance for the affected routes and add a proactive delay notification to the order-tracking flow.",
    "product_defects": "Flag the affected SKU/batch for quality review and check whether other complaints share the same manufacturing lot.",
    "customer_support": "Review call/chat transcripts for the flagged period to identify a common resolution gap and update the support playbook.",
    "account_access": "Check for a correlated authentication-service incident in the same window before treating this as independent complaints.",
}


def _recommended_action(category: str) -> str:
    return _STANDARD_ACTIONS.get(category, f"Assign an owner to investigate the root cause of the increase in '{category}' complaints.")


class ReportAgent(Agent):
    name = "report_agent"
    role = "report_agent"

    def run(self, ctx: AgentContext) -> dict:
        analysis = ctx.memory.read("analysis")
        research = ctx.memory.read("research_context", {})
        plan = ctx.memory.read("plan")
        long_term = ctx.memory.read("long_term_memory")

        sections = []
        for problem in analysis["top_problems"]:
            category = problem["category"]
            citations = research.get(category, [])
            history = long_term.top_category_history(category) if long_term else []
            trend_note = (
                f"This category was also a top problem in {len(history)} prior run(s)."
                if history else "This is the first time this category has appeared as a top problem."
            )
            sections.append(
                {
                    "category": category,
                    "complaint_count": problem["complaint_count"],
                    "priority_score": problem["priority_score"],
                    "recommended_action": _recommended_action(category),
                    "citations": [c["doc_id"] for c in citations],
                    "trend_note": trend_note,
                }
            )

        report_text = self._template_report(plan, analysis, sections)
        prose = self._llm_prose(plan, analysis, sections)

        report = {
            "target_month": plan["target_month"],
            "total_complaints": analysis["total_complaints"],
            "sections": sections,
            "report_text": prose or report_text,
            "generated_with_llm": prose is not None,
        }
        ctx.memory.write("report", report)
        return report

    @staticmethod
    def _template_report(plan: dict, analysis: dict, sections: list[dict]) -> str:
        lines = [
            f"CUSTOMER COMPLAINTS REPORT -- {plan['target_month']}",
            f"Total complaints analyzed: {analysis['total_complaints']}",
            "",
        ]
        for i, s in enumerate(sections, start=1):
            lines.append(f"{i}. {s['category'].replace('_', ' ').title()} ({s['complaint_count']} complaints, priority {s['priority_score']})")
            lines.append(f"   Recommended action: {s['recommended_action']}")
            if s["citations"]:
                lines.append(f"   Supporting evidence: {', '.join(s['citations'])}")
            lines.append(f"   {s['trend_note']}")
            lines.append("")
        return "\n".join(lines)

    @staticmethod
    def _llm_prose(plan: dict, analysis: dict, sections: list[dict]) -> str | None:
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            return None
        try:
            import anthropic
        except ImportError:
            return None

        facts = "\n".join(
            f"- {s['category']}: {s['complaint_count']} complaints, recommended action: {s['recommended_action']}, "
            f"citations: {s['citations']}, {s['trend_note']}"
            for s in sections
        )
        prompt = (
            f"Write a short executive-summary style customer complaints report for {plan['target_month']} "
            f"({analysis['total_complaints']} total complaints). Use exactly these findings, do not invent new ones:\n{facts}\n\n"
            "Keep it under 200 words, and reference citation IDs where given."
        )
        client = anthropic.Anthropic(api_key=api_key)
        response = client.messages.create(model="claude-sonnet-5", max_tokens=500, messages=[{"role": "user", "content": prompt}])
        return response.content[0].text
