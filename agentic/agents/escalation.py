"""Escalation Agent: Handles low-confidence, out-of-scope, critical, or policy-gated cases."""

from __future__ import annotations

import json
from typing import Any, Dict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agentic import get_llm
from agentic.state import NexusHubState

SLA_BY_URGENCY = {
    "critical": "1 hour (Critical Priority SLA)",
    "high": "4 hours (High Priority SLA)",
    "medium": "24 hours (Standard Priority SLA)",
    "low": "24 hours (Standard Priority SLA)",
}

ESCALATION_SYSTEM_PROMPT = """You are the Tier-2 Escalation & Human Handoff Specialist Agent for NexusHub (supporting MetroPass).

Your responsibilities:
1. Empathetically acknowledge the customer's situation (and personalize if they are a returning customer with prior ticket history).
2. Clearly and transparently explain WHY this ticket is being escalated to a human MetroPass specialist (for example: no relevant Knowledge Base article matched their inquiry, Billing Support Lead approval is required for subscription refunds/disputes, manual Account Security verification is required to unblock an account, or critical/persistent issue requires Tier-2 engineering).
3. Include any verified account or operational facts gathered during this turn, WITHOUT inventing or guessing unsupported policies.
4. Provide the Ticket ID and the target response SLA window so the customer knows exactly what to expect next.
5. Sign off professionally as "NexusHub Escalation Team (Supporting MetroPass)" — never use bracketed placeholders like `[Your Name]`.
"""


def escalation_agent(state: NexusHubState) -> Dict[str, Any]:
    """LangGraph node: generate structured escalation brief & customer handoff response."""
    ticket_id = state.get("ticket_id", "default-ticket")
    query = state.get("current_user_query", "")
    cls_info = state.get("classification") or {}
    rag_res = state.get("rag_result") or {}
    ops_res = state.get("operations_result") or {}
    customer_ctx = state.get("customer_context") or {}

    urgency = cls_info.get("urgency", "medium")
    sla = SLA_BY_URGENCY.get(urgency, "24 hours (Standard Priority SLA)")

    reasons = []
    if ops_res.get("escalation_reason"):
        reasons.append(ops_res["escalation_reason"])
    if rag_res and not rag_res.get("sufficient_confidence", True):
        reasons.append(
            f"Knowledge Base confidence score ({rag_res.get('confidence_score', 0.0)}) "
            f"is below threshold ({rag_res.get('threshold', 0.55)}); no relevant support article found."
        )
    if cls_info.get("requires_immediate_escalation"):
        reasons.append(
            f"Ticket flagged for immediate human escalation (urgency={urgency}, issue={cls_info.get('summary')})."
        )
    if not reasons:
        reasons.append("Complex or policy-restricted case requiring human specialist review.")

    combined_reason = " | ".join(reasons)

    escalation_brief = {
        "ticket_id": ticket_id,
        "urgency": urgency,
        "target_sla": sla,
        "issue_type": cls_info.get("issue_type", "general"),
        "escalation_reason": combined_reason,
        "customer_summary": customer_ctx.get("summary"),
        "rag_confidence_score": rag_res.get("confidence_score"),
        "operations_attempted": [
            {"tool": tc["tool"], "args": tc["args"]}
            for tc in (ops_res.get("tool_calls") or [])
        ],
    }

    llm = get_llm(temperature=0.0)
    response: AIMessage = llm.invoke(
        [
            SystemMessage(content=ESCALATION_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Ticket ID: {ticket_id}\n"
                    f"Target SLA: {sla}\n"
                    f"Escalation Reason: {combined_reason}\n"
                    f"Customer Context & Prior History: {customer_ctx.get('summary', 'None')}\n"
                    f"Operations Tool Findings: {json.dumps(ops_res.get('tool_calls', []))}\n"
                    f"Customer Message: {query}\n\n"
                    "Write a clear, helpful, empathetic escalation message to the customer."
                )
            ),
        ]
    )

    invoked = list(state.get("agents_invoked") or [])
    invoked.append("escalation_agent")

    return {
        "messages": [AIMessage(content=(response.content or "").strip(), name="escalation_agent")],
        "resolution": {
            "status": "escalated",
            "handling_agent": "escalation_agent",
            "confidence_score": rag_res.get("confidence_score"),
            "sla": sla,
            "escalation_reason": combined_reason,
            "escalation_brief": escalation_brief,
        },
        "agents_invoked": invoked,
    }
