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

    for tc in ops_res.get("tool_calls") or []:
        out = tc.get("output")
        if isinstance(out, dict):
            u_dict = out.get("user") or {}
            if u_dict.get("user_id"):
                ext_user_id = u_dict["user_id"]
                user_name = u_dict.get("full_name") or user_name
                break
            if out.get("user_id"):
                ext_user_id = out["user_id"]
                user_name = out.get("full_name") or user_name
                break

    tags_list = cls_info.get("tags") or []
    tags_str = ", ".join(tags_list) if isinstance(tags_list, list) else str(tags_list)
    if metadata.get("tags"):
        tags_str = f"{metadata['tags']}, {tags_str}".strip(", ")

    db_record = persist_ticket_interaction(
        ticket_id=ticket_id,
        user_message=user_query,
        ai_message=ai_reply,
        account_id=account_id,
        external_user_id=ext_user_id,
        user_name=user_name,
        channel=str(metadata.get("channel") or "chat"),
        status=str(resolution.get("status") or "resolved"),
        main_issue_type=cls_info.get("issue_type"),
        tags=tags_str or None,
    )

    resolution["persisted_ticket"] = db_record
    invoked = list(state.get("agents_invoked") or [])
    invoked.append("memory_persist_node")

    return {
        "resolution": resolution,
        "agents_invoked": invoked,
    }


def create_nexushub_workflow(
    checkpointer: Optional[MemorySaver] = None,
) -> CompiledStateGraph:
    """Construct and compile the custom NexusHub multi-agent StateGraph from scratch."""
    workflow = StateGraph(NexusHubState)

    # Register specialized agent & memory nodes
    workflow.add_node("memory_load_node", memory_load_node)
    workflow.add_node("classifier_agent", classifier_agent)
    workflow.add_node("supervisor_agent", supervisor_agent)
    workflow.add_node("operations_agent", operations_agent)
    workflow.add_node("knowledge_resolver_agent", knowledge_resolver_agent)
    workflow.add_node("escalation_agent", escalation_agent)
    workflow.add_node("response_synthesizer_agent", response_synthesizer_agent)
    workflow.add_node("memory_persist_node", memory_persist_node)

    # Wire deterministic intake & classification edges
    workflow.add_edge(START, "memory_load_node")
    workflow.add_edge("memory_load_node", "classifier_agent")
    workflow.add_edge("classifier_agent", "supervisor_agent")

    # Wire dynamic Supervisor conditional routing edges
    workflow.add_conditional_edges(
        source="supervisor_agent",
        path=route_from_supervisor,
        path_map={
            "operations_agent": "operations_agent",
            "knowledge_resolver_agent": "knowledge_resolver_agent",
            "escalation_agent": "escalation_agent",
            "response_synthesizer_agent": "response_synthesizer_agent",
        },
    )

    # Specialists report back to the Supervisor for confidence & policy verification
    workflow.add_edge("operations_agent", "supervisor_agent")
    workflow.add_edge("knowledge_resolver_agent", "supervisor_agent")

    # Terminal synthesis / escalation nodes commit to persistent memory before END
    workflow.add_edge("response_synthesizer_agent", "memory_persist_node")
    workflow.add_edge("escalation_agent", "memory_persist_node")
    workflow.add_edge("memory_persist_node", END)

    active_checkpointer = checkpointer if checkpointer is not None else MemorySaver()
    return workflow.compile(checkpointer=active_checkpointer)


orchestrator: CompiledStateGraph = create_nexushub_workflow()
