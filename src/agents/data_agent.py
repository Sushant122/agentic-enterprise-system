"""Data Agent: pulls the raw complaint records the plan asked for.

Its only job is fetching, not interpreting -- it calls the `load_complaints`
tool (which enforces `data:read` permission) and hands the raw records to
the blackboard for the Analysis Agent. Keeping fetch and analysis in
separate agents means the permission boundary lines up with a real
separation of concerns: this agent could be swapped for one hitting a
live database without the analysis logic changing at all.
"""
from __future__ import annotations

from agents.base import Agent, AgentContext


class DataAgent(Agent):
    name = "data_agent"
    role = "data_agent"

    def run(self, ctx: AgentContext) -> dict:
        plan = ctx.memory.read("plan")
        records = ctx.tools.execute(
            caller_role=self.role, tool_name="load_complaints", month=plan["target_month"]
        )
        ctx.memory.write("complaint_records", records)
        return {"record_count": len(records)}
