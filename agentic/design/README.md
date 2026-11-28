# NexusHub System Design Documentation

This directory contains the architectural and technical design specifications for **NexusHub (Autonomous Knowledge Agent)**:

1. [Multi-Agent Architecture Design](./architecture.md) — Pattern selection (Supervisor-Orchestrated `StateGraph`), Mermaid & ASCII workflow diagrams, specialized agent specifications, state schema, routing logic, and MCP/database abstraction design.
2. [RAG Retrieval, Confidence Scoring & Memory Design](./rag_and_memory.md) — Hybrid semantic + lexical RAG pipeline, calibrated confidence scoring & escalation thresholds, short-term session checkpointing (`thread_id`), and long-term SQLite customer interaction persistence (`nexushub.db`).
