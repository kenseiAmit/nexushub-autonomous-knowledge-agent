# NexusHub: RAG Retrieval, Confidence Scoring & Dual-Layer Memory Design

## 1. Knowledge Retrieval System (RAG) Architecture

NexusHub answers customer inquiries strictly from the tenant's curated Knowledge Base stored in `data/core/nexushub.db` (`knowledge` table, containing **16 diverse MetroPass articles** across reservations, subscriptions, billing/refunds, login/account security, QR/app technical issues, accessibility, promos, and escalation SLAs).

### 1.1 Hybrid Semantic + Lexical Retrieval Pipeline

```mermaid
flowchart LR
    Q["Incoming Ticket Query"] --> EMB["OpenAI Embedding<br/>(text-embedding-3-small)"]
    KB[("nexushub.db<br/>Knowledge Articles (16+)")] --> CACHE["In-Memory Vector Cache<br/>(Keyed by article_id + content hash)"]
    EMB --> SIM["Cosine Similarity<br/>(Semantic Score)"]
    CACHE --> SIM
    Q --> LEX["Token & Tag Overlap<br/>(BM25-style Lexical Score)"]
    KB --> LEX
    SIM --> FUSE["Weighted Hybrid Score<br/>0.78 * Semantic + 0.22 * Lexical"]
    LEX --> FUSE
    FUSE --> GATE{"Confidence Gate<br/>max_score >= 0.55?"}
    GATE -->|"Yes (Sufficient)"| ANS["Grounded Answer Synthesis<br/>with Article Citations"]
    GATE -->|"No (Insufficient)"| ESC["Route to escalation_agent<br/>(No Relevant KB Found)"]
```

### 1.2 How Confidence Scoring Works

For each candidate `Knowledge` article $a_i$ in `nexushub.db` belonging to `account_id="metropass"`:
1. **Document Representation**: Combines title, tags, and content:
   $$\text{doc}_i = \text{Title}_i + \text{" | Tags: "} + \text{Tags}_i + \text{" | "} + \text{Content}_i$$
2. **Dense Semantic Similarity ($S_{\text{sem}}$)**:
   - Uses `OpenAIEmbeddings(model="text-embedding-3-small")` to embed both the query $q$ and each article $\text{doc}_i$.
   - Computes normalized cosine similarity:
     $$S_{\text{sem}}(q, a_i) = \max\left(0, \frac{\mathbf{e}_q \cdot \mathbf{e}_i}{\|\mathbf{e}_q\| \|\mathbf{e}_i\|}\right)$$
   - Embeddings are cached in memory (keyed by `article_id` and content SHA-256) so repeated queries execute in milliseconds without redundant API calls and without creating large `.db` vector index files on disk.
   - If the embedding endpoint is temporarily unreachable, the retriever degrades gracefully to calibrated TF-IDF / token-tag similarity so database retrieval remains resilient.
3. **Lexical & Tag Alignment Boost ($S_{\text{lex}}$)**:
   - Computes normalized stopword-filtered keyword overlap across `title`, `tags`, and `content`, giving extra weight to exact domain terms (e.g., `"qr"`, `"refund"`, `"pause"`, `"blocked"`, `"promo"`, `"rollover"`).
4. **Calibrated Confidence Score ($C_i \in [0.0, 1.0]$)**:
   $$C_i = \text{clip}\Big(0.78 \cdot S_{\text{sem}}(q, a_i) + 0.22 \cdot S_{\text{lex}}(q, a_i),\ 0.0,\ 1.0\Big)$$
   Wait—because OpenAI `text-embedding-3-small` cosine similarities for relevant short query-to-passage pairs typically fall in $[0.42, 0.80]$ while irrelevant out-of-domain queries fall in $[0.08, 0.28]$, we apply a smooth piece-wise linear calibration mapping raw hybrid similarity into an interpretable $[0.0, 1.0]$ confidence scale where:
   - **High Confidence ($\ge 0.70$)**: Direct article match — resolve autonomously using article guidance.
   - **Moderate Confidence ($0.55 - 0.69$)**: Partial/related article match — resolve using article content while noting any caveats.
   - **Low Confidence ($< 0.55$)**: Out-of-scope or undocumented topic (e.g., asking about airline flight bookings, crypto trading, or unauthored hardware products) — `sufficient_confidence = False`, triggering automatic escalation via `escalation_agent` without hallucinating unsupported answers!

---

## 2. Dual-Layer Memory & State Management

NexusHub implements both **Short-Term Session Memory** and **Long-Term Persistent Customer Memory**:

### 2.1 Short-Term Memory (Intra-Session Context)
- **Mechanism**: LangGraph Checkpointer (`MemorySaver` attached to the compiled `StateGraph`) keyed by `config={"configurable": {"thread_id": ticket_id}}`.
- **Purpose**: Preserves the complete multi-turn `messages` list, `customer_context`, `classification`, and prior tool invocations across multiple back-and-forth turns within the same support conversation (`thread_id`). For example, if a user says *"Hi, I'm Bob Stone (bob.stone@granite.com)"* in Turn 1 and *"Can you upgrade my plan to premium?"* in Turn 2 under the same `thread_id`, NexusHub remembers Bob's identity and context seamlessly.

### 2.2 Long-Term Persistent Memory (Cross-Session Customer History)
- **Mechanism**: SQLAlchemy persistence in `data/core/nexushub.db` (`users`, `tickets`, `ticket_metadata`, `ticket_messages` tables) + semantic similarity search over past resolved/escalated customer interactions.
- **Write Path (`memory_persist_node`)**:
  1. Upserts the `nexushub.User` record linked to `account_id="metropass"` and the customer's `external_user_id` (resolved from `metropass.db` by ID, email, or name).
  2. Upserts the `nexushub.Ticket` (`ticket_id`, `channel`, `user_id`) and `nexushub.TicketMetadata` (`status` = `resolved`/`escalated`/`open`, `main_issue_type`, `tags`).
  3. Appends `nexushub.TicketMessage` rows (`RoleEnum.user` and `RoleEnum.ai`) for all new messages in the turn.
- **Read Path (`memory_load_node` & `retrieve_customer_history` tool)**:
  1. Identifies the customer from `ticket_metadata` (`external_user_id`, `user_email`, `user_name`) or by scanning message text against registered MetroPass users/emails.
  2. Queries `nexushub.db` for all historical `Ticket`s belonging to that `user_id` (excluding the current `ticket_id`), retrieving past `main_issue_type`, `status`, `tags`, timestamps, and message summaries, ranked by recency and semantic relevance to the new inquiry.
  3. Injects `customer_context["prior_tickets"]` into `NexusHubState` so `classifier_agent`, `operations_agent`, `knowledge_resolver_agent`, and `response_synthesizer_agent` provide **personalized, context-aware support** for returning customers (e.g., acknowledging a previous login issue, recent subscription change, or prior reservation).
