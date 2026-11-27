"""Custom LangGraph StateGraph orchestration for NexusHub (built from scratch)."""

from __future__ import annotations

from typing import Any, Dict, Optional

from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from agentic.agents import (
    classifier_agent,
    escalation_agent,
    knowledge_resolver_agent,
    operations_agent,
    response_synthesizer_agent,
    route_from_supervisor,
    supervisor_agent,
)
from agentic.state import NexusHubState
from agentic.tools.memory_tools import (
    extract_user_identifier_from_text,
    persist_ticket_interaction,
    retrieve_customer_history_fn,
)


def memory_load_node(state: NexusHubState, config: RunnableConfig) -> Dict[str, Any]:
    """Hydrate short-term turn inputs and returning-customer persistent history from nexushub.db."""
    configurable = (config or {}).get("configurable") or {}
    thread_id = str(
        state.get("ticket_id") or configurable.get("thread_id") or "default-ticket"
    )
    account_id = state.get("account_id") or "metropass"
    metadata = dict(state.get("ticket_metadata") or {})

    # Extract latest HumanMessage for the current turn
    messages = state.get("messages") or []
    latest_human = ""
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage) or getattr(msg, "type", "") == "human":
            latest_human = str(getattr(msg, "content", "") or "")
            break
    if not latest_human and messages:
        latest_human = str(getattr(messages[-1], "content", "") or "")

    # Identify customer from metadata, latest message, or earlier session context
    prev_ctx = state.get("customer_context") or {}
    user_ident = (
        metadata.get("external_user_id")
        or metadata.get("user_email")
        or metadata.get("user_name")
        or extract_user_identifier_from_text(latest_human)
        or (prev_ctx.get("external_user_id") if prev_ctx.get("identified") else None)
    )

    customer_context = retrieve_customer_history_fn(
        user_identifier=user_ident,
        exclude_ticket_id=thread_id,
        query_text=latest_human,
        account_id=account_id,
    )

    if customer_context.get("identified") and customer_context.get("external_user_id"):
        metadata.setdefault("external_user_id", customer_context["external_user_id"])
        metadata.setdefault("user_name", customer_context.get("user_name"))

    # Reset per-turn specialist outputs while keeping persistent session messages & metadata
    return {
        "ticket_id": thread_id,
        "account_id": account_id,
        "current_user_query": latest_human,
        "ticket_metadata": metadata,
        "customer_context": customer_context,
        "classification": {},
        "rag_result": {},
        "operations_result": {},
        "resolution": {},
        "next_agent": "",
        "agents_invoked": ["memory_load_node"],
    }


def memory_persist_node(state: NexusHubState) -> Dict[str, Any]:
    """Persist user turn, AI resolution/escalation, and ticket metadata into nexushub.db."""
    ticket_id = state.get("ticket_id", "default-ticket")
    account_id = state.get("account_id", "metropass")
    user_query = state.get("current_user_query", "")
    messages = state.get("messages") or []
    ai_reply = str(getattr(messages[-1], "content", "") or "") if messages else ""

    metadata = state.get("ticket_metadata") or {}
    cls_info = state.get("classification") or {}
    customer_ctx = state.get("customer_context") or {}
    ops_res = state.get("operations_result") or {}
    resolution = dict(state.get("resolution") or {})

    # Determine best known customer identity (including any user looked up mid-turn by operations_agent)
    ext_user_id: Optional[str] = (
        customer_ctx.get("external_user_id")
        or metadata.get("external_user_id")
        or cls_info.get("user_identifier")
    )
    user_name: Optional[str] = customer_ctx.get("user_name") or metadata.get("user_name")

