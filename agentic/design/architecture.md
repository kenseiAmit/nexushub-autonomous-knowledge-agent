# NexusHub: Autonomous Knowledge Agent — Multi-Agent Architecture Design

## 1. Executive Summary & Architectural Pattern

**NexusHub (Autonomous Support & Knowledge Hub)** is an autonomous, multi-agent customer support decision engine built from scratch using **LangGraph (`StateGraph`)**. Designed to plug into enterprise CRM and ticketing platforms (Zendesk, Intercom, Freshdesk, internal portals), NexusHub ingests customer support tickets with channel/urgency metadata, recalls historical customer context, classifies intent and risk, executes database-backed support operations via MCP-compatible tools, retrieves grounded answers via semantic **Retrieval-Augmented Generation (RAG)** with confidence scoring, and autonomously resolves or escalates tickets while persisting long-term memory.

### Chosen Architectural Pattern: **Supervisor-Orchestrated Multi-Agent StateGraph**

NexusHub implements a **Hierarchical / Supervisor Pattern** combined with **Structured Triage Classification** and a **Dual-Layer Memory Pipeline**:
1. **Deterministic Intake & Memory Hydration (`memory_load_node` -> `classifier_agent`)**: Every incoming turn first hydrates customer profile & historical ticket context from persistent SQLite storage (`nexushub.db` and `metropass.db`), then runs structured multi-dimensional classification over ticket content and metadata.
2. **Dynamic Central Orchestration (`supervisor_agent`)**: Rather than hardcoding a rigid linear pipeline, the Supervisor inspects the ticket classification, metadata (`urgency`, `complexity`, `channel`, `created_at`), RAG confidence scores, and operational tool outcomes to dynamically route across specialized agents—including multi-hop agent collaboration on compound tickets (e.g., checking account/subscription state via `operations_agent` and then retrieving policy details via `knowledge_resolver_agent`, or escalating to `escalation_agent` when policy or low RAG confidence requires human intervention).
3. **Final Synthesis & Persistent Memory Commit (`response_synthesizer_agent` -> `memory_persist_node`)**: Ensures consistent, empathetic, customer-aware responses and commits every message, classification tag, and ticket status transition (`open`, `resolved`, `escalated`) to `nexushub.db`.

---

## 2. Visual Architecture Diagrams

### 2.1 Multi-Agent LangGraph Workflow (Mermaid Diagram)

```mermaid
flowchart TD
    START((START)) --> MEM_IN["memory_load_node<br/>(Hydrate Session & Returning Customer History)"]
    MEM_IN --> CLASSIFIER["classifier_agent<br/>(Triage: Issue Type, Urgency, Complexity & Metadata)"]
    CLASSIFIER --> SUPERVISOR{"supervisor_agent<br/>(Central Decision Router)"}

    SUPERVISOR -->|"Transactional Action / DB Lookup"| OPS["operations_agent<br/>(MetroPass Support Operations Specialist)"]
    SUPERVISOR -->|"FAQ / Policy / How-To Query"| RAG["knowledge_resolver_agent<br/>(RAG Knowledge Retrieval & Confidence Scorer)"]
    SUPERVISOR -->|"Critical Urgency / Low Confidence (<0.55) / Policy Gate"| ESC["escalation_agent<br/>(Tier-2 Human Handoff & Case Summarizer)"]
    SUPERVISOR -->|"Sufficient Context Gathered"| SYNTH["response_synthesizer_agent<br/>(Personalized Resolution Composer)"]

    OPS -->|"Tool Results + Escalation Flags"| SUPERVISOR
    RAG -->|"Grounded Answer + Confidence Score"| SUPERVISOR

    OPS -.->|"MCP / DB Abstraction"| CP_DB[("MetroPass External DB<br/>data/external/metropass.db")]
    RAG -.->|"Hybrid Semantic + Lexical Search"| KB_DB[("NexusHub Core DB: Knowledge<br/>data/core/nexushub.db")]

    SYNTH --> MEM_OUT["memory_persist_node<br/>(Persist Ticket, Metadata, Messages & Long-Term Memory)"]
    ESC --> MEM_OUT
    MEM_OUT -.->|"SQLAlchemy Persistence"| CORE_DB[("NexusHub Core DB: Tickets & Memory<br/>data/core/nexushub.db")]
    MEM_OUT --> END((END))
```

### 2.2 System Topology (ASCII Diagram)

```text
+-----------------------------------------------------------------------------------+
|                        INCOMING CUSTOMER SUPPORT TICKET                           |
|       (Natural Language Message + Metadata: thread_id, user, channel, urgency)    |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|  [1] memory_load_node                                                             |
|      - Restores short-term session state via LangGraph Checkpointer (thread_id)   |
|      - Queries nexushub.db for returning customer's past tickets & resolutions      |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|  [2] classifier_agent (Intake & Triage Specialist)                                |
|      - Analyzes ticket text + metadata (channel, urgency, timestamp, history)     |
|      - Outputs structured classification: issue_type, urgency, complexity,        |
|        requires_operations_tool, requires_knowledge_lookup, immediate_escalation  |
+-----------------------------------------+-----------------------------------------+
                                          |
                                          v
+-----------------------------------------------------------------------------------+
|  [3] supervisor_agent (Universal Decision Router)                                 |
|      - Inspects classification, metadata, confidence_score, & agents_invoked      |
|      - Dynamically routes to specialists (supports multi-agent chaining)          |
+----------+------------------------------+------------------------------+----------+
           |                              |                              |
           v                              v                              v
+---------------------+      +-------------------------+      +---------------------+
| [4] operations_agent|      | [5] knowledge_resolver  |      | [6] escalation_agent|
| (MetroPass DB Tools) |      |     _agent (RAG + Conf) |      | (Human Handoff)     |
+----------+----------+      +------------+------------+      +----------+----------+
           |                              |                              |
           | MCP / SQLAlchemy             | Embeddings + Cosine Sim      | Status =
           v                              v                              | 'escalated'
  [metropass.db]                  [nexushub.db: knowledge]                  |
  - lookup_metropass_user         - 16+ MetroPass KB articles              |
  - list_experiences             - Confidence score [0.0-1.0]            |
  - manage_reservation           - Escalates if score < 0.55             |
  - manage_subscription                   |                              |
  - process_refund_request                |                              |
           |                              |                              |
           +--------------+---------------+                              |
                          | (Returns to supervisor_agent)                |
                          v                                              |
           +------------------------------+                              |
           | response_synthesizer_agent   |                              |
           | (Grounded + Personalized Msg)|                              |
           +--------------+---------------+                              |
                          | Status = 'resolved'                          |
                          +----------------------+-----------------------+
                                                 |
                                                 v
+-----------------------------------------------------------------------------------+
|  [7] memory_persist_node                                                          |
|      - Persists User, Ticket, TicketMetadata, TicketMessage in nexushub.db          |
|      - Stores customer interaction summary for cross-session long-term recall     |
+-----------------------------------------------------------------------------------+
```

### 2.3 End-to-End Decision Sequence Diagram

```mermaid
sequenceDiagram
    actor User as Customer / CRM Channel
    participant MemIn as memory_load_node
    participant Cls as classifier_agent
    participant Sup as supervisor_agent
    participant Ops as operations_agent
    participant MCP as MetroPass MCP Tools (metropass.db)
    participant Rag as knowledge_resolver_agent (nexushub.db)
    participant Esc as escalation_agent
    participant MemOut as memory_persist_node

    User->>MemIn: Submit Ticket (text + metadata + thread_id)
    MemIn->>MemIn: Load prior tickets & preferences from nexushub.db
    MemIn->>Cls: Enriched State (messages + customer_context)
    Cls->>Sup: Structured Classification (issue_type, urgency, complexity)
    alt Needs Account/Subscription/Reservation Action
        Sup->>Ops: Delegate operational task
        Ops->>MCP: Execute validated DB tool(s)
        MCP-->>Ops: Structured JSON result
        Ops-->>Sup: operations_result (actions + policy flags)
    end
    alt Needs Policy / How-To Knowledge
        Sup->>Rag: Delegate knowledge lookup
        Rag->>Rag: Hybrid Embedding + Lexical Search & Confidence Scoring
        Rag-->>Sup: rag_result (matched articles + confidence_score)
    end
    alt Low Confidence (<0.55) OR Critical/Policy Escalation
        Sup->>Esc: Route to human escalation
        Esc->>MemOut: Escalation Brief + Empathetic Customer Response (status=escalated)
    else High Confidence & Policy Compliant
        Sup->>MemOut: Synthesize Personalized Grounded Response (status=resolved)
    end
    MemOut->>User: Final Response + Updated Persistent Ticket State
```

---

## 3. Agent Roles and Responsibilities

NexusHub comprises **5 specialized AI agents** plus **deterministic memory hydration/persistence graph nodes**, all connected inside a custom `StateGraph(NexusHubState)` in `agentic/workflow.py`:

| Component | Module | Type | Core Responsibilities & Tools |
| :--- | :--- | :--- | :--- |
| **`classifier_agent`** | `agentic/agents/classifier.py` | Specialized LLM Agent (Structured Output) | Analyzes ticket message, incoming `ticket_metadata` (`channel`, `urgency`, `created_at`, `tags`), and `customer_context`. Produces validated `TicketClassification` (`issue_type`, `urgency`, `complexity`, `sentiment`, `requires_operations_tool`, `requires_knowledge_lookup`, `requires_immediate_escalation`, `user_identifier`, `tags`, `summary`). |
| **`supervisor_agent`** | `agentic/agents/supervisor.py` | Specialized Orchestrator / Router Agent | Acts as the operational brain. Combines deterministic safety guardrails (loop prevention, low RAG confidence threshold `< 0.55`, mandatory policy escalations) with LLM decision routing (`SupervisorDecision`) to dispatch `operations_agent`, `knowledge_resolver_agent`, `escalation_agent`, or `response_synthesizer_agent`. |
| **`knowledge_resolver_agent`** | `agentic/agents/resolver.py` | Specialized ReAct / RAG Agent | Uses `search_knowledge_base` tool over `nexushub.db` (`Knowledge` table). Evaluates retrieval `confidence_score` (`0.0–1.0`), drafts answers strictly grounded in MetroPass KB articles with explicit article citations, and flags `sufficient_confidence=False` when no relevant article exists. |
| **`operations_agent`** | `agentic/agents/operations.py` | Specialized Tool-Calling Agent | Executes MetroPass support operations via database-abstracted MCP tools: `lookup_metropass_user`, `list_metropass_experiences`, `manage_reservation`, `manage_subscription`, and `process_refund_request`. Enforces MetroPass business rules (e.g., blocked-account restrictions, quota checks, refund approval gates). |
| **`escalation_agent`** | `agentic/agents/escalation.py` | Specialized Escalation Agent | Handles unresolved, out-of-scope, low-confidence, security-sensitive, or policy-restricted cases (e.g., unapproved subscription refunds, disputed account blocks). Generates a structured internal **Tier-2 Escalation Summary** (SLA tier, root cause, customer profile, attempted actions) and a reassuring customer handoff message. |
| **`response_synthesizer_agent`** | `agentic/agents/synthesizer.py` | Specialized Resolution Composer | Combines outputs from `operations_agent`, `knowledge_resolver_agent`, and `customer_context` (returning customer history) into a cohesive, personalized, grounded response when multiple specialists contributed or direct resolution is ready. |
| **`memory_load_node` & `memory_persist_node`** | `agentic/workflow.py` & `agentic/tools/memory_tools.py` | Persistent Memory Graph Nodes | Hydrates returning customer interaction history from `nexushub.db` before classification and persists `User`, `Ticket`, `TicketMetadata`, and `TicketMessage` records after resolution/escalation. |

---

## 4. State Schema & Information Flow

All agents communicate through a strongly typed `NexusHubState` (`TypedDict` extending `MessagesState`):

```python
class NexusHubState(MessagesState):
    ticket_id: str
    account_id: str
    ticket_metadata: Dict[str, Any]      # channel, urgency, created_at, user_id, user_email, tags
    customer_context: Dict[str, Any]     # metropass profile + prior tickets from nexushub.db
    classification: Dict[str, Any]       # issue_type, urgency, complexity, flags, summary
    rag_result: Dict[str, Any]           # articles, confidence_score, sufficient_confidence, draft_answer
    operations_result: Dict[str, Any]    # tool_calls, structured_outputs, requires_escalation, summary
    resolution: Dict[str, Any]           # status ('resolved'|'escalated'), handling_agent, escalation_brief
    next_agent: str                      # routing target selected by supervisor_agent
    agents_invoked: List[str]            # execution trace for observability and loop prevention
```

### Routing Decision Logic (Content + Metadata + Confidence)

1. **Metadata & Content Triage (`classifier_agent`)**:
   - Considers both natural language content and `ticket_metadata` (e.g., `urgency="critical"`, `channel="chat"` vs `"email"`, user account `is_blocked=True`, returning customer frustration).
2. **Supervisor Routing Rules (`supervisor_agent`)**:
   - **Immediate Escalation Path**: If `classification.requires_immediate_escalation` is `True` (e.g., fraud/unauthorized access, legal threat, explicit human agent request after failed troubleshooting) -> routes directly to `escalation_agent`.
   - **Transactional Operations Path**: If ticket involves account inspection, subscription status/pause/cancel/upgrade, experience reservation/cancellation, or refund eligibility (`requires_operations_tool=True`) and `operations_agent` has not yet run -> routes to `operations_agent`.
   - **Policy-Gated Escalation after Operations**: If `operations_agent` detects a blocked account requesting manual unblock or a non-automatic subscription refund requiring support lead approval (`operations_result.requires_escalation=True`) -> routes to `escalation_agent`.
   - **Knowledge Retrieval Path**: If ticket asks a policy, troubleshooting, pricing, or how-to question (`requires_knowledge_lookup=True`) and `knowledge_resolver_agent` has not yet run -> routes to `knowledge_resolver_agent`.
   - **Confidence-Gated Escalation after RAG**: If `knowledge_resolver_agent` returns `confidence_score < 0.55` or `sufficient_confidence == False` (no matching KB article found) -> routes to `escalation_agent`.
   - **Resolution Synthesis Path**: Once required tool operations and/or high-confidence KB answers are complete -> routes to `response_synthesizer_agent` -> `memory_persist_node` -> `END`.

---

## 5. Input Handling & Expected Outputs

### Supported Inputs
1. **Minimal Conversational Input** (compatible with `chat_interface(orchestrator, ticket_id)`):
   ```python
   {"messages": [HumanMessage(content="I can't log in to my MetroPass account.")]}
   ```
2. **Rich Multi-Channel Ticket Payload with Metadata**:
   ```python
   {
       "messages": [HumanMessage(content="Please cancel my Samba Night reservation and pause my plan.")],
       "ticket_id": "TKT-2026-0042",
       "account_id": "metropass",
       "ticket_metadata": {
           "channel": "mobile_app",
           "urgency": "high",
           "created_at": "2026-11-28T16:00:00Z",
           "external_user_id": "f556c0",
           "user_email": "bob.stone@granite.com",
           "user_name": "Bob Stone",
           "tags": "reservation, subscription"
       }
   }
   ```

### Expected Outputs
- **Customer-Facing Response (`result["messages"][-1].content`)**: Clear, accurate, grounded in MetroPass KB articles and live `metropass.db` tool results, personalized with returning-customer history when applicable.
- **Structured State & Audit Trail**:
  - `result["classification"]`: Full triage breakdown (`issue_type`, `urgency`, `complexity`).
  - `result["rag_result"]`: Retrieved KB article titles/IDs and numerical `confidence_score`.
  - `result["operations_result"]`: Structured DB mutations/queries executed via MetroPass tools.
  - `result["resolution"]`: Final `status` (`"resolved"` or `"escalated"`), `handling_agent`, and structured `escalation_brief` (when escalated).
- **Database Side Effects**:
  - `metropass.db`: Updated `Subscription` or `Reservation` records when transactional tools are executed.
  - `nexushub.db`: Persisted `User`, `Ticket`, `TicketMetadata` (`status`, `main_issue_type`, `tags`), and `TicketMessage` (`user` and `ai` turns).

---

## 6. MCP Server & Database Abstraction Layer

All database access is encapsulated under `agentic/tools/`:
- **Path Safety**: `agentic/tools/db_manager.py` resolves `data/external/metropass.db` and `data/core/nexushub.db` relative to `Path(__file__).resolve().parents[2]` (strictly inside `solution/`), guaranteeing location-independent execution from notebooks, CLI scripts, or test runners without ever referencing directories outside `solution/`.
- **FastMCP Server (`agentic/tools/mcp_server.py`)**: Exposes all MetroPass operational tools, NexusHub knowledge retrieval tools, and customer memory tools over the **Model Context Protocol (MCP)** using `FastMCP`, allowing both standard MCP client connections (`fastmcp.Client` / `langchain-mcp-adapters`) and synchronous LangGraph `@tool` invocation (`orchestrator.invoke()`).
