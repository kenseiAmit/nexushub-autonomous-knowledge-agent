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
