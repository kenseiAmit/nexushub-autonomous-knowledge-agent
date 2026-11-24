"""Shared state schema for the NexusHub custom LangGraph StateGraph."""

from __future__ import annotations

from typing import Any, Dict, List

from langgraph.graph.message import MessagesState


class NexusHubState(MessagesState):
    """Comprehensive multi-agent state passed across NexusHub graph nodes."""

    ticket_id: str
    account_id: str
    current_user_query: str
    ticket_metadata: Dict[str, Any]
    customer_context: Dict[str, Any]
    classification: Dict[str, Any]
    rag_result: Dict[str, Any]
    operations_result: Dict[str, Any]
    resolution: Dict[str, Any]
    next_agent: str
    agents_invoked: List[str]
