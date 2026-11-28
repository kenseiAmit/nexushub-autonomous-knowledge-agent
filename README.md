<div align="center">
  <img src="assets/hero-banner.svg" alt="NexusHub Autonomous Knowledge & Support Agent Banner" width="100%" />

  <p align="center">
    <a href="https://github.com/kenseiAmit/nexushub-autonomous-knowledge-agent/actions/workflows/ci.yml"><img src="https://github.com/kenseiAmit/nexushub-autonomous-knowledge-agent/actions/workflows/ci.yml/badge.svg" alt="CI Suite" /></a>
    <img src="https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white" alt="Python 3.12" />
    <img src="https://img.shields.io/badge/Orchestration-LangGraph_StateGraph-1C3C3C" alt="LangGraph" />
    <img src="https://img.shields.io/badge/Protocol-FastMCP_Server-2563EB" alt="FastMCP" />
    <img src="https://img.shields.io/badge/RAG-0.55_Confidence_Gate-10B981" alt="Hybrid RAG" />
    <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License" /></a>
  </p>
</div>

**NexusHub (Autonomous Support & Knowledge Hub)** is an autonomous multi-agent customer support decision engine built from scratch with **LangGraph (`StateGraph`)**, **FastMCP (Model Context Protocol)**, **SQLAlchemy (Dual SQLite)**, and **Calibrated Hybrid RAG**. Designed as a pluggable operational brain for multi-channel ticketing platforms (`chat`, `mobile_app`, `web`, `email`) supporting **MetroPass** (a cultural experiences subscription marketplace), NexusHub triages tickets, chains transactional database operations with grounded policy retrieval, enforces security/refund escalation SLAs, and remembers returning customers across sessions.

---

## Enterprise Cloud Architecture Blueprint

![NexusHub Multi-Agent Enterprise Architecture Blueprint](docs/images/architecture_blueprint.png)

---

## Live Multi-Agent Execution Trace

<p align="center">
  <img src="assets/live-demo.svg" alt="NexusHub Multi-Agent Execution Trace" width="100%" />
</p>

---

## Key Engineering Highlights

- **Custom 8-Node Supervisor `StateGraph` ([agentic/workflow.py](agentic/workflow.py))**: Built from scratch over a typed `NexusHubState` schema—connecting `memory_load_node`, `classifier_agent`, `supervisor_agent`, `operations_agent`, `knowledge_resolver_agent`, `escalation_agent`, `response_synthesizer_agent`, and `memory_persist_node` with dynamic multi-agent chaining and deterministic loop prevention.
- **Model Context Protocol (`FastMCP`) & ACID Tooling ([agentic/tools/mcp_server.py](agentic/tools/mcp_server.py), [metropass_tools.py](agentic/tools/metropass_tools.py))**: Exposes 7 Pydantic-validated operational, RAG, and history tools over both a `FastMCP` protocol server (`nexushub-support-mcp`) and transactional SQLAlchemy sessions with automatic rollback safety.
- **Calibrated Hybrid RAG (`>= 0.55` Gate, [agentic/tools/knowledge_tools.py](agentic/tools/knowledge_tools.py))**: Blends `text-embedding-3-small` cosine similarity (`0.75` weight, SHA-256 content-cached) with stem-normalized lexical/tag scoring (`0.25` weight) across `16` curated KB articles—automatically escalating unsupported/out-of-scope queries (`confidence < 0.55`) with zero policy hallucination.
- **Dual-Layer Short & Long-Term Memory ([agentic/tools/memory_tools.py](agentic/tools/memory_tools.py))**: Pairs `LangGraph MemorySaver` (`thread_id` multi-turn context) with relational SQLite persistence (`nexushub.db` `tickets`, `ticket_metadata`, `ticket_messages`), automatically hydrating prior ticket history when returning customers open new threads.

---

## Multi-Agent StateGraph Topology

```mermaid
flowchart TD
    START((START)) --> MEM_IN["memory_load_node\n(Session State + Returning Customer Recall)"]
    MEM_IN --> CLASSIFIER["classifier_agent\n(Pydantic Triage: Issue, Urgency, Complexity)"]
    CLASSIFIER --> SUPERVISOR{"supervisor_agent\n(Dynamic Decision Router)"}

    SUPERVISOR -->|"DB Lookup / Account Mutation"| OPS["operations_agent\n(MetroPass Transactional Tools)"]
    SUPERVISOR -->|"Policy / Troubleshooting"| RAG["knowledge_resolver_agent\n(Hybrid RAG + 0.55 Gate)"]
    SUPERVISOR -->|"Conf < 0.55 / Blocked / Refund Lead"| ESC["escalation_agent\n(Tier-2 Brief + 1h/4h/24h SLA)"]
    SUPERVISOR -->|"Context Complete"| SYNTH["response_synthesizer_agent\n(Grounded Personalized Reply)"]

    OPS --> SUPERVISOR
    RAG --> SUPERVISOR
    OPS -.->|"FastMCP / SQLAlchemy"| CP[("metropass.db")]
    RAG -.->|"Embeddings + Lexical"| KB[("nexushub.db: knowledge")]

    SYNTH --> MEM_OUT["memory_persist_node\n(Persist Ticket, Metadata & Transcript)"]
    ESC --> MEM_OUT
    MEM_OUT -.-> CORE[("nexushub.db: tickets & messages")]
    MEM_OUT --> END((END))
```

---

## End-to-End Scenario Validation & Telemetry

| Scenario / Ticket ID | Multi-Agent Routing Path | Tools / Guardrails Verified | Outcome |
| :--- | :--- | :--- | :---: |
| **1. Technical QR Check-In** (`TKT-DEMO-001`) | `classifier -> supervisor -> resolver -> synthesizer` | `search_knowledge_base` (`conf = 1.00`) | **Resolved** |
| **2. Upgrade + Event Booking** (`TKT-DEMO-002`) | `classifier -> supervisor -> operations -> synthesizer` | `manage_subscription(upgrade)`, `manage_reservation(MASP)` | **Resolved** |
| **3. Returning User Multi-Hop** (`TKT-DEMO-003`) | `classifier -> supervisor -> operations -> resolver -> synthesizer` | Cross-session `nexushub.db` recall + `lookup_user` + `search_kb` (`0.96`) | **Resolved** |
| **4. Blocked Account + High Urgency** (`TKT-DEMO-004`) | `classifier -> supervisor -> operations -> escalation` | `lookup_metropass_user` (`is_blocked=True`) + `4h High Priority SLA` | **Escalated** |
| **5. Subscription Refund Dispute** (`TKT-DEMO-005`) | `classifier -> supervisor -> operations -> escalation` | `process_refund_request` (`requires_escalation=True`, Billing Lead `24h SLA`) | **Escalated** |
| **6. Out-of-Scope Query** (`TKT-DEMO-006`) | `classifier -> supervisor -> resolver -> escalation` | `search_knowledge_base` (`confidence < 0.55` gate) | **Escalated** |
| **7. Multi-Turn Intra-Session** (`TKT-MULTITURN-EVA`) | 2 turns on shared `thread_id` (`MemorySaver`) | Implicit identity retention -> `manage_subscription(reactivate)` | **Resolved** |

![7-Scenario Multi-Agent Routing & Escalation Scorecard](docs/images/01_scenario_routing_scorecard.png)

![Calibrated Hybrid RAG Confidence Gate & Dual-DB Telemetry](docs/images/02_hybrid_rag_and_memory_telemetry.png)

---

## Repository Structure

```text
nexushub-autonomous-knowledge-agent/
├── app.py                            # CLI runner (--demo showcase & --interactive chat)
├── utils.py                          # Transactional DB helpers, run_ticket() & /status CLI
├── agentic/
│   ├── __init__.py                   # OpenAI & injectable offline LLM/Embeddings factory
│   ├── state.py                      # Strongly typed NexusHubState (MessagesState)
│   ├── workflow.py                   # Custom 8-node LangGraph StateGraph & memory nodes
│   ├── agents/                       # classifier, supervisor, operations, resolver, escalation, synthesizer
│   ├── tools/                        # FastMCP server, MetroPass ORM tools, Hybrid RAG, Memory tools
│   └── design/                       # Detailed architecture & RAG/memory design specs
├── data/
│   ├── models/                       # SQLAlchemy ORM schemas (metropass.py & nexushub.py)
│   ├── core/nexushub.db                # Core KB (16 articles) & persistent ticket/message store
│   └── external/                     # MetroPass DB & deterministic JSONL seed fixtures
├── notebooks/                        # Step-by-step DB setup, KB ingestion & agent notebooks
├── docs/
│   ├── CASE_STUDY.md                 # Architectural deep-dive & guardrail rationale
│   ├── images/                       # Retina architecture blueprint & telemetry scorecards
│   └── metrics/                      # Post-run relational database telemetry snapshot JSON
└── tests/
    └── test_nexushub_e2e.py            # 14-test FastMCP, RAG, ORM & E2E LangGraph suite
```

---

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# Run all 14 automated database, FastMCP, RAG & E2E StateGraph tests (works offline in CI!)
pytest tests/ -v

# Run live OpenAI multi-agent demo or interactive CLI session
cp .env.example .env   # Set OPENAI_API_KEY
python app.py --demo
python app.py --interactive --ticket-id TKT-LIVE-001
```

---

## Author & License

**Amit Kumar** ([@kenseiAmit](https://github.com/kenseiAmit)) · [Portfolio](https://kenseiamit.github.io) · [LinkedIn](https://www.linkedin.com/in/kenseiamit/)

Released under the [MIT License](LICENSE).
