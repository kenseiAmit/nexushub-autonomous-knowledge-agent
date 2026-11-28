# Architectural Case Study — NexusHub: Autonomous Multi-Agent Support Brain

## 1. Problem Statement & Operational Context

Customer support automation breaks down at two extremes:
1. **Static Retrieval Bots** can surface help-center snippets, yet fail whenever a ticket blends account mutations with policy inquiries (for example, *"Upgrade my plan to Premium, book Modern Art at MASP, and tell me whether unused monthly credits roll over"*).
2. **Unbounded Tool-Calling LLM Agents** risk hallucinating unwritten company policies or executing unauthorized state mutations—such as reactivating a security-flagged account (`is_blocked=True`) or auto-issuing discretionary monthly subscription refunds.

**NexusHub (Autonomous Support & Knowledge Hub)** addresses both failure modes as a pluggable multi-tenant customer-operations brain built from scratch on **LangGraph (`StateGraph`)**, **FastMCP**, **SQLAlchemy**, and **Calibrated Hybrid RAG**.

---

## 2. Key Architectural Decisions

### A. Custom 8-Node Supervisor `StateGraph` (`agentic/workflow.py`)
Rather than relying on opaque prebuilt wrappers, NexusHub wires 6 specialized LLM nodes (`classifier_agent`, `supervisor_agent`, `operations_agent`, `knowledge_resolver_agent`, `escalation_agent`, `response_synthesizer_agent`) flanked by 2 deterministic SQLite memory lifecycle nodes (`memory_load_node`, `memory_persist_node`).
- **Compound Multi-Agent Chaining**: When `TicketClassification` sets both `requires_operations_tool=True` and `requires_knowledge_lookup=True`, `supervisor_agent` dispatches `operations_agent` first, inspects the returned database mutation payload, dispatches `knowledge_resolver_agent` second, verifies RAG confidence, and routes to `response_synthesizer_agent`.
- **Bounded Termination**: Deterministic non-repeat routing rules and a hard 7-hop ceiling guarantee loop-free execution.

### B. Calibrated Hybrid RAG with Verbatim Out-of-Scope Protection (`agentic/tools/knowledge_tools.py`)
`search_knowledge_base_fn` fuses dense OpenAI `text-embedding-3-small` cosine similarity (`0.75` weight, SHA-256 content-addressed cache) with stem-normalized title/tag/body lexical overlap (`0.25` weight) across 16 curated MetroPass Knowledge Base articles, mapping scores into `[0.0, 1.0]`.
- Any retrieval scoring below `CONFIDENCE_THRESHOLD = 0.55` sets `sufficient_confidence = False` and triggers deterministic Tier-2 human escalation—preventing policy fabrication.
- Crucially, `knowledge_resolver_agent` also scores the **verbatim customer query** whenever `issue_type == "out_of_scope"`, preventing LLM query-rewriting from accidentally boosting irrelevant articles above `0.55`.

### C. FastMCP Protocol Abstraction & Policy Escalation Gates (`agentic/tools/mcp_server.py`)
All 7 operational, RAG, and customer-history tools are exposed simultaneously through an in-process/stdio **`FastMCP` server (`nexushub-support-mcp`)** and Pydantic-validated LangChain `@tool` wrappers:
- **Blocked Account Gate**: `manage_subscription` and `manage_reservation` refuse automated reactivation, upgrades, or bookings when `user.is_blocked == True`, setting `requires_escalation = True` (`4h High Priority SLA`).
- **Refund Policy Gate**: `process_refund_request` auto-approves verified venue-cancelled event reservations (`status = "refunded"` + slot restoration) while routing monthly subscription refund disputes to a human **Billing Support Lead** (`24h SLA`).

### D. Dual-Layer Conversational Memory
1. **Short-Term Intra-Session Memory**: `LangGraph MemorySaver` keyed by `thread_id` resolves follow-up pronouns and implicit customer identity across multi-turn chats without re-prompting for credentials.
2. **Long-Term Cross-Session Memory**: `memory_persist_node` writes `User`, `Ticket`, `TicketMetadata`, and `TicketMessage` rows into `nexushub.db` (automatically upgrading `"guest"` ownership if `operations_agent` identifies the user mid-turn), enabling `memory_load_node` to hydrate prior resolutions whenever that customer returns in a future session.
