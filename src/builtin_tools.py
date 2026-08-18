"""Concrete tool implementations, registered against the `tools.py`
registry. Importing this module is what populates the registry -- the
orchestrator imports it once at startup.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from retrieval import HybridIndex
from tools import tool

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
_KB_INDEX: HybridIndex | None = None


@tool(scope="data:read", description="Load customer complaint records, optionally filtered by month (YYYY-MM).")
def load_complaints(month: str | None = None) -> list[dict]:
    df = pd.read_csv(DATA_DIR / "complaints.csv", parse_dates=["date"])
    if month:
        df = df[df["date"].dt.strftime("%Y-%m") == month]
    return df.to_dict(orient="records")


@tool(scope="knowledge:read", description="Hybrid (BM25 + TF-IDF) search over the internal knowledge base.")
def search_knowledge_base(query: str, top_k: int = 3) -> list[dict]:
    global _KB_INDEX
    if _KB_INDEX is None:
        _KB_INDEX = HybridIndex.from_directory(DATA_DIR / "knowledge_base")
    results = _KB_INDEX.search(query, top_k=top_k)
    return [
        {"doc_id": r.document.doc_id, "title": r.document.title, "score": r.hybrid_score, "snippet": r.document.text[:220]}
        for r in results
    ]
