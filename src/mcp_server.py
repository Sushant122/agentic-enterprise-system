"""A standalone MCP server exposing the knowledge-base search as an
MCP tool, over stdio -- so it can be used by this project's own agents,
or by any other MCP-compatible client (Claude Desktop, another agent
framework, etc.) without depending on this codebase at all.

Run directly:

    python src/mcp_server.py

Or point any MCP client at it with the stdio transport:
`command="python", args=["src/mcp_server.py"]`.

`scripts/test_mcp_server.py` spins this up as a subprocess and calls the
tool through the real MCP client protocol, which is what actually proves
the integration works end to end rather than just importing cleanly.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from mcp.server.mcpserver import MCPServer  # noqa: E402

from retrieval import HybridIndex  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

server = MCPServer(
    name="enterprise-knowledge-base",
    description="Hybrid (BM25 + TF-IDF) search over the internal customer-issues knowledge base.",
)

_index: HybridIndex | None = None


def _get_index() -> HybridIndex:
    global _index
    if _index is None:
        _index = HybridIndex.from_directory(DATA_DIR / "knowledge_base")
    return _index


@server.tool()
def search_knowledge_base(query: str, top_k: int = 3) -> list[dict]:
    """Search the internal knowledge base for context relevant to a customer-issue query."""
    results = _get_index().search(query, top_k=top_k)
    return [
        {"doc_id": r.document.doc_id, "title": r.document.title, "score": r.hybrid_score, "snippet": r.document.text[:220]}
        for r in results
    ]


if __name__ == "__main__":
    server.run(transport="stdio")
