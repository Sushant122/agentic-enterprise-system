"""Runs the multi-agent pipeline against the bundled sample data and
prints the report, verification result, and full trace timeline.

    python scripts/run_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import builtin_tools  # noqa: F401,E402  (populates the tool registry on import)
from orchestrator import Orchestrator  # noqa: E402

LONG_TERM_MEMORY_PATH = ROOT / "data" / "memory" / "long_term_memory.json"


def main() -> None:
    orchestrator = Orchestrator(long_term_memory_path=LONG_TERM_MEMORY_PATH)
    result = orchestrator.run("Analyze this month's customer complaints (2026-08) and prepare a report with the top 3 problems and recommended actions.")

    print("=" * 70)
    print(f"RUN {result.run_id} -- status: {result.status}")
    print("=" * 70)

    if result.status == "pending_approval":
        print("\nPending human approval. Reasons:")
        for r in result.pending_reasons:
            print(f"  - {r}")
        print(f"\nCheckpoint saved to: {result.checkpoint_path}")
        print(f"Resume with: orchestrator.resume('{result.run_id}', approved_by='<name>')")
    else:
        print("\n" + result.report["report_text"])
        print(f"\n(generated_with_llm={result.report['generated_with_llm']})")

    print("\n" + "=" * 70)
    print("TRACE TIMELINE")
    print("=" * 70)
    result.tracer.print_timeline()


if __name__ == "__main__":
    main()
