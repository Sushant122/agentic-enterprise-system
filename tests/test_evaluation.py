"""Agent evaluation harness.

Unlike a typical unit test suite that checks isolated functions, this
checks properties of full or partial *agent runs*: did the pipeline reach
the right verdict, cite the right evidence, correctly refuse a
permission-violating tool call, and correctly exercise both the
self-correction loop and the human-in-the-loop pause/resume path. That's
the actual test surface that matters for an agent system -- individual
functions being correct doesn't guarantee the orchestration around them
is.

Run with:  python -m pytest tests/ -v
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import pytest  # noqa: E402

import builtin_tools  # noqa: F401,E402
from agents.base import AgentContext  # noqa: E402
from memory import LongTermMemory, ShortTermMemory  # noqa: E402
from orchestrator import Orchestrator  # noqa: E402
from permissions import PermissionDenied, PermissionManager  # noqa: E402
from retrieval import HybridIndex  # noqa: E402
from tools import ToolExecutor  # noqa: E402
from tracing import Tracer  # noqa: E402

DATA_DIR = ROOT / "data"


@pytest.fixture
def orchestrator(tmp_path):
    return Orchestrator(long_term_memory_path=tmp_path / "long_term_memory.json")


def test_full_pipeline_happy_path(orchestrator):
    result = orchestrator.run("Analyze this month's customer complaints (2026-08) and prepare a report with the top 3 problems.")

    assert result.status == "completed"
    categories = [s["category"] for s in result.report["sections"]]
    # Known from the seeded synthetic data (scripts/generate_sample_data.py):
    # billing=14, shipping=9, product_defects=6, customer_support=5, account_access=2.
    assert categories == ["billing", "shipping", "product_defects"]

    for section in result.report["sections"]:
        assert section["citations"], f"{section['category']} has no supporting citations"
        assert section["citations"][0] == section["category"] or section["category"] in section["citations"][0], (
            f"top citation for '{section['category']}' should be its own knowledge-base article, "
            f"got {section['citations']}"
        )


def test_permission_denied_for_out_of_scope_tool_call():
    tracer = Tracer()
    executor = ToolExecutor(PermissionManager.default(), tracer)

    with pytest.raises(PermissionDenied):
        executor.execute(caller_role="report_agent", tool_name="load_complaints", month="2026-08")

    denials = [e for e in tracer.events if e.kind == "permission_denied"]
    assert len(denials) == 1
    assert denials[0].detail["tool"] == "load_complaints"


def test_self_correction_retries_and_recovers(orchestrator):
    """Every category has a count of 1, below the default min_support of 2,
    so the first analysis pass should exclude everything and trigger a
    retry; the retry lowers min_support to 1 and should then succeed.
    Five total complaints (one per category) keeps this above the
    separate low-confidence threshold, so it's exercising *only* the
    self-correction path and not also tripping human-in-the-loop."""
    tracer = Tracer()
    memory = ShortTermMemory()
    memory.write("plan", {"target_month": "2026-08", "top_n_problems": 3, "steps": []})
    memory.write("complaint_records", [
        {"complaint_id": f"C{i}", "category": cat, "severity": sev, "channel": "email", "text": "x"}
        for i, (cat, sev) in enumerate(
            [
                ("billing", "critical"),
                ("shipping", "high"),
                ("product_defects", "medium"),
                ("customer_support", "low"),
                ("account_access", "low"),
            ]
        )
    ])
    memory.write("research_context", {})
    memory.write("long_term_memory", orchestrator.long_term)
    memory.write("retry_count", 0)
    ctx = AgentContext(memory=memory, tools=ToolExecutor(orchestrator.permissions, tracer), tracer=tracer)

    result = orchestrator._run_verification_loop(ctx)

    assert result.status == "completed"
    retry_events = [e for e in tracer.events if e.kind == "retry"]
    assert len(retry_events) == 1
    assert len(result.report["sections"]) == 3  # top_n_problems, all 5 categories now eligible post-retry


def test_human_in_the_loop_pause_and_resume(orchestrator):
    """Fewer than MIN_TOTAL_COMPLAINTS_FOR_CONFIDENCE (5) complaints should
    pause the run for human approval rather than auto-publishing a
    low-confidence report."""
    tracer = Tracer()
    memory = ShortTermMemory()
    memory.write("plan", {"target_month": "2026-08", "top_n_problems": 3, "steps": []})
    memory.write("complaint_records", [
        {"complaint_id": "C1", "category": "billing", "severity": "high", "channel": "email", "text": "x"},
        {"complaint_id": "C2", "category": "billing", "severity": "high", "channel": "email", "text": "y"},
    ])
    memory.write("research_context", {})
    memory.write("long_term_memory", orchestrator.long_term)
    memory.write("retry_count", 0)
    ctx = AgentContext(memory=memory, tools=ToolExecutor(orchestrator.permissions, tracer), tracer=tracer)

    paused = orchestrator._run_verification_loop(ctx)
    assert paused.status == "pending_approval"
    assert Path(paused.checkpoint_path).exists()
    assert any(e.kind == "human_approval_requested" for e in paused.tracer.events)

    resumed = orchestrator.resume(paused.run_id, approved_by="ops_manager")
    assert resumed.status == "completed"
    assert resumed.report["sections"][0]["category"] == "billing"
    assert not Path(paused.checkpoint_path).exists(), "checkpoint should be cleaned up after resume"


@pytest.mark.parametrize(
    "category,expected_doc_id",
    [
        ("billing", "billing_issues"),
        ("shipping", "shipping_issues"),
        ("product_defects", "product_defects"),
        ("customer_support", "customer_support"),
        ("account_access", "account_access"),
    ],
)
def test_hybrid_retrieval_finds_the_matching_article(category, expected_doc_id):
    import pandas as pd

    index = HybridIndex.from_directory(DATA_DIR / "knowledge_base")
    df = pd.read_csv(DATA_DIR / "complaints.csv")
    sample_texts = df[df["category"] == category]["text"].head(2).tolist()
    query = category.replace("_", " ") + " " + " ".join(sample_texts)

    results = index.search(query, top_k=1)
    assert results, f"no results for category '{category}'"
    assert results[0].document.doc_id == expected_doc_id
