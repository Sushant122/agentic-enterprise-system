"""Tool registry and the executor every agent must call tools through.

Tools are plain Python functions tagged with `@tool(scope=...)`. The
`ToolExecutor` is the single choke point that (a) checks the calling
agent's role against the tool's declared scope via `PermissionManager`,
and (b) writes a `tool_call` trace event either way -- including denials.
Agents never call tool functions directly; they only go through
`execute`, so permission enforcement can't be accidentally bypassed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from permissions import PermissionDenied, PermissionManager
from tracing import Tracer

_REGISTRY: dict[str, "Tool"] = {}


@dataclass
class Tool:
    name: str
    scope: str
    func: Callable[..., Any]
    description: str = ""


def tool(scope: str, name: str | None = None, description: str = ""):
    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        tool_name = name or func.__name__
        _REGISTRY[tool_name] = Tool(name=tool_name, scope=scope, func=func, description=description or func.__doc__ or "")
        return func

    return decorator


def get_tool(name: str) -> Tool:
    if name not in _REGISTRY:
        raise KeyError(f"No tool registered as '{name}'")
    return _REGISTRY[name]


def all_tools() -> list[Tool]:
    return list(_REGISTRY.values())


@dataclass
class ToolExecutor:
    permissions: PermissionManager
    tracer: Tracer

    def execute(self, *, caller_role: str, tool_name: str, **kwargs) -> Any:
        t = get_tool(tool_name)
        try:
            self.permissions.check(caller_role, t.scope)
        except PermissionDenied as exc:
            self.tracer.log("permission_denied", caller_role, {"tool": tool_name, "reason": str(exc)})
            raise

        result = t.func(**kwargs)
        self.tracer.log(
            "tool_call",
            caller_role,
            {"tool": tool_name, "args": {k: _summarize(v) for k, v in kwargs.items()}, "result": _summarize(result)},
        )
        return result


def _summarize(value: Any, max_len: int = 120) -> Any:
    text = str(value)
    return text if len(text) <= max_len else text[:max_len] + "...[truncated]"
