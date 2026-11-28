"""Supervisor Agent: Central decision-making router for the NexusHub multi-agent graph."""

from __future__ import annotations

from typing import Any, Dict, Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agentic import get_llm
from agentic.state import NexusHubState

NextAgentType = Literal[
    "operations_agent",
    "knowledge_resolver_agent",
    "escalation_agent",
    "response_synthesizer_agent",
]


class SupervisorDecision(BaseModel):
    """Structured routing decision emitted by the NexusHub Supervisor Agent."""

    next_agent: NextAgentType = Field(
        ...,
        description="Next specialized agent node to execute in the StateGraph.",
    )
    reasoning: str = Field(
        ...,
        description="Concise architectural rationale explaining why this agent was selected.",
    )


SUPERVISOR_SYSTEM_PROMPT = """You are the Universal Decision Supervisor Agent of NexusHub.
Your job is to orchestrate specialized support agents based on ticket classification, metadata (urgency, complexity, channel, date), RAG confidence scores, and database tool results.

Available target agents:
- `operations_agent`: Executes MetroPass database operations (account/subscription lookup, listing experiences, booking/canceling reservations, pausing/canceling/upgrading subscriptions, evaluating refunds).
- `knowledge_resolver_agent`: Searches the MetroPass Knowledge Base via RAG and scores retrieval confidence.
- `escalation_agent`: Escalates unresolved, low-confidence (< 0.55), critical-security, blocked-account unblocking, or support-lead-gated refund cases to human specialists.
- `response_synthesizer_agent`: Composes the final customer response once sufficient operational results and/or high-confidence knowledge have been gathered.

Routing Rules:
1. Never select an agent that has ALREADY run in `agents_invoked`.
2. If `requires_immediate_escalation` is True (and no quick account lookup is pending), route to `escalation_agent`.
3. If `requires_operations_tool` is True and `operations_agent` has NOT run yet, route to `operations_agent` first.
4. If `requires_knowledge_lookup` is True and `knowledge_resolver_agent` has NOT run yet, route to `knowledge_resolver_agent`.
5. Once all needed specialists have run without triggering escalation, route to `response_synthesizer_agent`.
"""


def supervisor_agent(state: NexusHubState) -> Dict[str, Any]:
    """LangGraph node: evaluate current state & determine next specialist agent to invoke."""
    cls_info = state.get("classification") or {}
    metadata = state.get("ticket_metadata") or {}
    rag_res = state.get("rag_result") or {}
    ops_res = state.get("operations_result") or {}
    invoked = list(state.get("agents_invoked") or [])
    invoked_with_sup = invoked + ["supervisor_agent"]

    ops_done = "operations_agent" in invoked
    rag_done = "knowledge_resolver_agent" in invoked

    # 1. Hard safety cap to guarantee termination
    if len(invoked) >= 7:
        target: NextAgentType = (
            "escalation_agent"
            if ops_res.get("requires_escalation")
            else "response_synthesizer_agent"
        )
        return {"next_agent": target, "agents_invoked": invoked_with_sup}

    # 2. Policy-gated escalation raised by MetroPass operations tools (e.g. blocked user or refund lead approval)
    if ops_done and ops_res.get("requires_escalation"):
        return {
            "next_agent": "escalation_agent",
            "agents_invoked": invoked_with_sup,
        }

    # 3. Confidence-gated escalation when RAG found no relevant KB article (confidence < 0.55)
    if rag_done and not rag_res.get("sufficient_confidence", False):
        # Escalate unless operations_agent already succeeded on a concrete DB/history lookup
        if not (
            ops_done
            and ops_res.get("has_successful_action")
            and cls_info.get("issue_type") != "out_of_scope"
        ):
            # If the user asked about their own prior tickets and customer_context has them, let operations_agent or synthesizer handle it
            customer_ctx = state.get("customer_context") or {}
            if customer_ctx.get("is_returning_customer") and cls_info.get("requires_operations_tool") and not ops_done:
                return {
                    "next_agent": "operations_agent",
                    "agents_invoked": invoked_with_sup,
                }
            return {
                "next_agent": "escalation_agent",
                "agents_invoked": invoked_with_sup,
            }

    # 4. Immediate critical/frustrated escalation flagged during classification
    if cls_info.get("requires_immediate_escalation"):
        # If user is identified and asks about blocked account/refund, let operations_agent inspect DB once first if needed
        if cls_info.get("requires_operations_tool") and cls_info.get("user_identifier") and not ops_done:
            return {
                "next_agent": "operations_agent",
                "agents_invoked": invoked_with_sup,
            }
        return {
            "next_agent": "escalation_agent",
            "agents_invoked": invoked_with_sup,
        }

    # 5. Ask LLM Supervisor for dynamic routing decision, bounded by valid unvisited nodes
    llm = get_llm(temperature=0.0)
    router = llm.with_structured_output(SupervisorDecision)
    decision: SupervisorDecision = router.invoke(
        [
            SystemMessage(content=SUPERVISOR_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Customer Query: {state.get('current_user_query', '')}\n"
                    f"Ticket Metadata: {metadata}\n"
                    f"Classification: {cls_info}\n"
                    f"Agents Already Invoked: {invoked}\n"
                    f"Operations Result Summary: {ops_res.get('summary') if ops_done else 'Not run'}\n"
                    f"RAG Result Summary: "
                    f"confidence={rag_res.get('confidence_score')}, sufficient={rag_res.get('sufficient_confidence')} "
                    f"if_run={rag_done}"
                )
            ),
        ]
    )

    chosen = decision.next_agent

    # Enforce deterministic non-repeat & completeness guardrails
    if chosen == "operations_agent" and ops_done:
        chosen = (
            "knowledge_resolver_agent"
            if (cls_info.get("requires_knowledge_lookup") and not rag_done)
            else "response_synthesizer_agent"
        )
    elif chosen == "knowledge_resolver_agent" and rag_done:
        chosen = (
            "operations_agent"
            if (cls_info.get("requires_operations_tool") and not ops_done)
            else "response_synthesizer_agent"
        )
    elif chosen == "response_synthesizer_agent":
        if cls_info.get("requires_operations_tool") and not ops_done:
            chosen = "operations_agent"
        elif cls_info.get("requires_knowledge_lookup") and not rag_done:
            chosen = "knowledge_resolver_agent"

    return {
        "next_agent": chosen,
        "agents_invoked": invoked_with_sup,
    }


def route_from_supervisor(state: NexusHubState) -> NextAgentType:
    """Conditional edge router reading the Supervisor's `next_agent` decision."""
    target = state.get("next_agent", "response_synthesizer_agent")
    valid = {
        "operations_agent",
        "knowledge_resolver_agent",
        "escalation_agent",
        "response_synthesizer_agent",
    }
    if target not in valid:
        return "response_synthesizer_agent"
    return target  # type: ignore[return-value]
