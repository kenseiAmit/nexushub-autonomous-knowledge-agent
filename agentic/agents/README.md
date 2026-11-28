# NexusHub Specialized Agents

This package implements the specialized LangGraph agents orchestrated by `agentic/workflow.py`:

1. `classifier.py` (`classifier_agent`) — Multi-dimensional ticket triage (`issue_type`, `urgency`, `complexity`, `sentiment`, tool/KB/escalation routing flags) incorporating ticket content, metadata, and customer history.
2. `supervisor.py` (`supervisor_agent`) — Central decision router combining architectural policy guardrails with structured LLM routing across specialists.
3. `resolver.py` (`knowledge_resolver_agent`) — Hybrid RAG knowledge retrieval and `[0.0, 1.0]` confidence evaluation strictly grounded in `nexushub.db` Knowledge Base articles.
4. `operations.py` (`operations_agent`) — Transactional MetroPass specialist invoking database-abstracted tools (`lookup_metropass_user`, `list_metropass_experiences`, `manage_subscription`, `manage_reservation`, `process_refund_request`).
5. `escalation.py` (`escalation_agent`) — Tier-2 human escalation specialist generating internal escalation briefs, SLA targets, and empathetic customer handoffs.
6. `synthesizer.py` (`response_synthesizer_agent`) — Final resolution composer uniting grounded KB knowledge, live database tool outcomes, and returning-customer personalization.
