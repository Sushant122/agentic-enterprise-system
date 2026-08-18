"""Research Agent: for every complaint category present this month, pulls
supporting context (known root causes, past resolutions) from the
internal knowledge base via hybrid search.

Runs before the ranking step (Analysis Agent) rather than after, so that
by the time a category is confirmed as a top problem, its supporting
context has already been retrieved -- the Report Agent doesn't need to go
back and search again for the categories that made the cut.

The search query is built from real complaint text for that category
(a couple of example complaints), not just the category label. That
matters in practice: a query like "billing customer complaints
resolution" shares almost no vocabulary with the knowledge base articles
themselves and retrieval quality suffers for it, whereas actual complaint
text ("charged twice for my subscription") shares real terms with the
matching article ("subscription", "charge") and near-zero terms with the
others -- which is what actually makes the ranking discriminate cleanly.
"""
from __future__ import annotations

from agents.base import Agent, AgentContext

SAMPLE_COMPLAINTS_PER_CATEGORY = 2


class ResearchAgent(Agent):
    name = "research_agent"
    role = "research_agent"

    def run(self, ctx: AgentContext) -> dict:
        records: list[dict] = ctx.memory.read("complaint_records", [])
        categories = sorted({r["category"] for r in records})

        context_by_category: dict[str, list[dict]] = {}
        for category in categories:
            sample_texts = [r["text"] for r in records if r["category"] == category][:SAMPLE_COMPLAINTS_PER_CATEGORY]
            query = category.replace("_", " ") + " " + " ".join(sample_texts)
            hits = ctx.tools.execute(
                caller_role=self.role,
                tool_name="search_knowledge_base",
                query=query,
                top_k=2,
            )
            context_by_category[category] = hits

        ctx.memory.write("research_context", context_by_category)
        return {"categories_researched": categories}
