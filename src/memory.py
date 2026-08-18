"""Two memory scopes, matching how the agents actually use state:

- `ShortTermMemory` is a per-run scratchpad/blackboard. Every agent reads
  what earlier agents wrote and adds its own output under its own key.
  It never persists past one run.
- `LongTermMemory` persists across runs (JSON file on disk here; the
  interface is narrow enough to swap for a real database without
  touching any agent code). Agents use it to compare this run's findings
  against history -- e.g. "was billing the #1 complaint category last
  month too?" -- which is what makes month-over-month trend commentary in
  the final report possible.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


@dataclass
class ShortTermMemory:
    """In-run blackboard shared by all agents in one pipeline execution."""

    _store: dict[str, Any] = field(default_factory=dict)

    def write(self, key: str, value: Any) -> None:
        self._store[key] = value

    def read(self, key: str, default: Any = None) -> Any:
        return self._store.get(key, default)

    def snapshot(self) -> dict[str, Any]:
        return dict(self._store)


class LongTermMemory:
    """Append-only, JSON-file-backed store of past run summaries."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("[]", encoding="utf-8")

    def _load(self) -> list[dict]:
        return json.loads(self.path.read_text(encoding="utf-8"))

    def _save(self, records: list[dict]) -> None:
        self.path.write_text(json.dumps(records, indent=2), encoding="utf-8")

    def record_run(self, summary: dict) -> None:
        records = self._load()
        summary = {**summary, "recorded_at": datetime.now(timezone.utc).isoformat()}
        records.append(summary)
        self._save(records)

    def recent_runs(self, limit: int = 5) -> list[dict]:
        return self._load()[-limit:]

    def top_category_history(self, category: str) -> list[dict]:
        """All past runs where `category` appeared among the top problems --
        used by the analysis/report agents to spot recurring issues."""
        return [
            r for r in self._load()
            if category.lower() in [c.lower() for c in r.get("top_categories", [])]
        ]
