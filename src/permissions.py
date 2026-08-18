"""Role-based permission checks for tool calls.

Each agent runs under a named role; each tool declares the scope it
requires. `PermissionManager.check` is called by the tool executor before
*every* call, so a compromised or misconfigured agent physically cannot
invoke a tool outside its role's scopes -- this is enforced centrally,
not something each agent has to remember to respect.
"""
from __future__ import annotations

from dataclasses import dataclass


class PermissionDenied(Exception):
    pass


ROLE_SCOPES: dict[str, set[str]] = {
    "planner": {"plan:write"},
    "data_agent": {"data:read"},
    "research_agent": {"knowledge:read"},
    "analysis_agent": {"data:read", "analysis:write"},
    "verification_agent": {"analysis:read", "verification:write"},
    "report_agent": {"analysis:read", "knowledge:read", "report:write"},
}


@dataclass
class PermissionManager:
    role_scopes: dict[str, set[str]]

    @classmethod
    def default(cls) -> "PermissionManager":
        return cls(role_scopes={k: set(v) for k, v in ROLE_SCOPES.items()})

    def check(self, role: str, required_scope: str) -> None:
        granted = self.role_scopes.get(role, set())
        if required_scope not in granted:
            raise PermissionDenied(
                f"Role '{role}' does not have scope '{required_scope}' "
                f"(granted: {sorted(granted) or 'none'})"
            )

    def can(self, role: str, required_scope: str) -> bool:
        return required_scope in self.role_scopes.get(role, set())
