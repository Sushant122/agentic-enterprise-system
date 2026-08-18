# Agentic Enterprise System

A working multi-agent pipeline that takes a request like *"Analyze this month's customer complaints and prepare a report with the top problems and recommended actions"* and actually does it — six specialized agents, real tool calls, hybrid RAG, persistent memory, a bounded self-correction loop, and a human-in-the-loop approval gate, all with full execution tracing.

```
 "Analyze this month's complaints..."
              │
              ▼
        Planner Agent  ──── parses request → target month, top-N, execution plan
              │
              ▼
        Data Agent  ──────── tool call: load_complaints(month)        [data:read]
              │
              ▼
        Research Agent  ──── tool call: search_knowledge_base(query)  [knowledge:read]
              │                (hybrid BM25 + TF-IDF, per category)
              ▼
     ┌─▶ Analysis Agent  ──── rank categories → top N problems     [analysis:write]
     │        │
     │        ▼
     │  Verification Agent  ── quality gate                     [verification:write]
     │        │
     └── needs_retry (bounded, self-correction)
              │
              ├── needs_human_approval ──▶ checkpoint saved, run pauses
              │                                    │
              │                          resume(run_id, approved_by)
              │                                    │
              ▼◀───────────────────────────────────┘
        Report Agent  ──────  synthesizes findings + recommended actions + citations
                                                                      [report:write]
```

Every arrow above is a real function call in this repo, not a diagram of an idea — `scripts/run_demo.py` runs the whole thing.

## Advanced features, and where they actually live

| Feature | Implementation |
|---|---|
| Multi-agent orchestration | `src/orchestrator.py` — sequences 6 agents, owns retry/pause control flow |
| Tool calling | `src/tools.py` + `src/builtin_tools.py` — typed registry, single execution choke point |
| RAG + hybrid search | `src/retrieval.py` — BM25 + TF-IDF fused with Reciprocal Rank Fusion |
| MCP | `src/mcp_server.py` — standalone MCP server exposing the same search tool over stdio |
| Short/long-term memory | `src/memory.py` — per-run blackboard + JSON-file-backed run history |
| Human-in-the-loop | `Orchestrator._checkpoint_for_approval` / `.resume()` — pause-to-disk, resume-by-id |
| Self-correction | `Orchestrator._run_verification_loop` — bounded retry with adjusted parameters |
| Agent evaluation | `tests/test_evaluation.py` — 9 tests over full and partial pipeline runs |
| Observability/tracing | `src/tracing.py` — structured per-agent, per-tool-call trace, JSON-exportable |
| Permission system | `src/permissions.py` — role→scope map, enforced centrally in `ToolExecutor` |

## Design decisions

- **The Verification Agent judges; it never edits.** It returns `verified`, `needs_retry`, or `needs_human_approval` and never touches the analysis itself. That split is what makes the self-correction loop safe to bound (`Orchestrator.max_retries`) — each retry re-runs the Analysis Agent cleanly from the blackboard's current parameters rather than patching a previous result.
- **Report content is deterministic; prose is optional.** `report_agent.py` assembles the report's actual content (problems, recommended actions, citations) from the analysis and retrieved evidence. An LLM, if `ANTHROPIC_API_KEY` is set, only rewrites that content into prose — same pattern as this repo's companion project, [ClaimIQ](../claimiq-document-intelligence). Without a key, the templated report is what ships, and every test in `tests/` passes without one.
- **Permissions are enforced in one place.** Every tool call goes through `ToolExecutor.execute`, which checks the caller's role against the tool's declared scope before running it and logs a `permission_denied` trace event either way. An agent cannot bypass this by calling a tool function directly — `builtin_tools.py` functions are never imported by the agents, only invoked through the executor.
- **Hybrid search uses Reciprocal Rank Fusion, not score averaging — found by actually testing it.** The first version combined min-max-normalized BM25 and TF-IDF scores by weighted average. On this project's small knowledge base, TF-IDF cosine similarities sit in a narrow band (~0.03–0.16); min-max-stretching that narrow band to [0, 1] let noise in the weaker signal outvote a much stronger, correctly-discriminating BM25 score, and `search_knowledge_base("product_defects ...")` returned the *billing* article as the top hit. Switching to RRF (`score = Σ 1/(k + rank)`, the technique Elasticsearch/Weaviate use for the same fusion problem) fixed it because it only depends on rank position, not raw magnitude. `tests/test_evaluation.py::test_hybrid_retrieval_finds_the_matching_article` is a regression test for exactly this.
- **Research queries use real complaint text, not the category label.** A first version queried the knowledge base with `f"{category} customer complaints resolution"` — generic boilerplate that shares almost no vocabulary with the actual articles. Building the query from a couple of real complaint examples for that category (`agents/research_agent.py`) fixed retrieval accuracy for the same underlying reason: shared vocabulary is what both BM25 and TF-IDF actually key on.

## Quickstart

```bash
pip install -r requirements.txt

python scripts/generate_sample_data.py   # synthetic complaints.csv + knowledge_base/*.md
python scripts/run_demo.py               # runs the full pipeline, prints report + trace
python -m pytest tests/ -v               # 9 tests: happy path, permissions, retry, HITL, retrieval
python scripts/test_mcp_server.py        # spins up mcp_server.py as a real MCP client/server pair
```

## Sample output

```
CUSTOMER COMPLAINTS REPORT -- 2026-08
Total complaints analyzed: 36

1. Billing (14 complaints, priority 25.0)
   Recommended action: Audit the billing rule that most frequently triggers
   overcharges this period, and issue proactive refunds where confirmed.
   Supporting evidence: billing_issues, customer_support
   This category was also a top problem in 1 prior run(s).

2. Shipping (9 complaints, priority 17.0)
   Recommended action: Review carrier SLA performance for the affected
   routes and add a proactive delay notification to the order-tracking flow.
   Supporting evidence: shipping_issues, account_access

3. Product Defects (6 complaints, priority 13.0)
   Recommended action: Flag the affected SKU/batch for quality review and
   check whether other complaints share the same manufacturing lot.
   Supporting evidence: product_defects, billing_issues
```

### Human-in-the-loop, exercised directly

```python
result = orchestrator.run("...")
# result.status == "pending_approval"
# result.pending_reasons == ["Only 2 complaints this period (below the confidence
#                              threshold of 5) -- a human should confirm..."]

orchestrator.resume(result.run_id, approved_by="ops_manager")
# -> status == "completed"; picks up exactly where the run paused, no re-execution
#    of Planner/Data/Research/Analysis.
```

## Project layout

```
src/
  orchestrator.py          # pipeline sequencing, retry loop, checkpoint/resume
  tracing.py                 # structured trace events
  permissions.py             # role -> scope map, enforcement
  memory.py                  # ShortTermMemory (blackboard) + LongTermMemory (JSON)
  tools.py / builtin_tools.py  # tool registry + concrete tools
  retrieval.py                # BM25 + TF-IDF hybrid search (RRF)
  mcp_server.py               # standalone MCP server (stdio)
  agents/
    planner.py, data_agent.py, research_agent.py,
    analysis_agent.py, verification_agent.py, report_agent.py
scripts/
  generate_sample_data.py   # synthetic complaints + knowledge base
  run_demo.py
  test_mcp_server.py         # real MCP client <-> server test
tests/
  test_evaluation.py         # 9 tests, see table above
```

## Limitations / what's next

- The Planner Agent's request parsing is regex-based and scoped to this one request shape (analyze-and-report, optionally scoped to a month/top-N). A broader system would need either a wider pattern library or an LLM-based planner with a validated output schema.
- No persistent task queue — a paused (`pending_approval`) run's checkpoint lives as a single JSON file; a production deployment would want these in a real datastore with an actual approval UI instead of a direct `resume()` call.
- The permission system is a static role→scope map. It doesn't yet support per-tool-call context (e.g., "Analysis Agent can read data it was scoped to this run, not arbitrary historical data").
