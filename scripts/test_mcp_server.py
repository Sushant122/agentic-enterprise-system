"""Spins up mcp_server.py as a real subprocess and talks to it over the
actual MCP stdio protocol -- this is what proves the MCP integration
works end to end, rather than just importing cleanly.

    python scripts/test_mcp_server.py
"""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

ROOT = Path(__file__).resolve().parent.parent
SERVER_SCRIPT = ROOT / "src" / "mcp_server.py"


async def main() -> None:
    params = StdioServerParameters(command=sys.executable, args=[str(SERVER_SCRIPT)])

    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            tools = await session.list_tools()
            print("Tools exposed by the MCP server:")
            for t in tools.tools:
                print(f"  - {t.name}: {t.description}")

            print("\nCalling search_knowledge_base(query='billing overcharge subscription')...")
            result = await session.call_tool(
                "search_knowledge_base", {"query": "billing overcharge subscription", "top_k": 2}
            )
            for block in result.content:
                print(f"  {block.text if hasattr(block, 'text') else block}")


if __name__ == "__main__":
    asyncio.run(main())
