"""Operations Agent: Executes database-abstracted MetroPass support operations."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agentic import get_llm
from agentic.state import NexusHubState
from agentic.tools.metropass_tools import METROPASS_TOOLS
from agentic.tools.memory_tools import retrieve_customer_history

OPERATIONS_TOOLS = METROPASS_TOOLS + [retrieve_customer_history]
TOOL_MAP = {t.name: t for t in OPERATIONS_TOOLS}

OPERATIONS_SYSTEM_PROMPT = """You are the MetroPass Support Operations Specialist Agent for NexusHub.
You execute database-backed customer support operations safely using your tools:
- `lookup_metropass_user`: Inspect user profile, `is_blocked` status, subscription tier/status/quota, and reservations.
- `list_metropass_experiences`: List available cultural experiences, dates, locations, and slots.
- `manage_subscription`: Check status, pause, cancel, reactivate, upgrade_to_premium, or downgrade_to_basic.
- `manage_reservation`: List, reserve, or cancel cultural experience bookings.
- `process_refund_request`: Check refund eligibility or log billing disputes per MetroPass policy.
- `retrieve_customer_history`: Inspect past NexusHub support tickets for returning customers.

Operational Guidelines:
1. If a customer identifier (user_id, email, or full name) is available in the message or Customer Context, use it directly with the appropriate tool(s).
2. If the customer asks why their account is restricted/cannot book or asks about their account, call `lookup_metropass_user` first; if `is_blocked` is True and they want their account unblocked, note that blocked accounts require escalation to human Account Security.
3. Never fabricate reservation IDs, subscription changes, or refunds—always execute the corresponding tool and report exact structured outcomes.
4. If the customer wants an action that requires a `user_identifier` (like pausing a plan or booking an event) and NO user identity is known anywhere in the conversation or metadata, politely state that you need their email address or MetroPass User ID to perform the action.
"""


def operations_agent(state: NexusHubState) -> Dict[str, Any]:
    """LangGraph node: invoke MetroPass support tools and record structured outcomes."""
    query = state.get("current_user_query", "")
    cls_info = state.get("classification") or {}
    metadata = state.get("ticket_metadata") or {}
    customer_ctx = state.get("customer_context") or {}
    recent_msgs = state.get("messages", [])[-6:]

    history_snippet = "\n".join(
        f"{getattr(m, 'type', 'msg')}: {getattr(m, 'content', '')}"
        for m in recent_msgs
        if getattr(m, "content", "")
    )

    known_user = (
        cls_info.get("user_identifier")
        or metadata.get("external_user_id")
        or metadata.get("user_email")
        or customer_ctx.get("external_user_id")
    )

    llm = get_llm(temperature=0.0)
    llm_with_tools = llm.bind_tools(OPERATIONS_TOOLS)

    local_msgs: List[Any] = [
        SystemMessage(content=OPERATIONS_SYSTEM_PROMPT),
        HumanMessage(
            content=(
                f"Known Customer Identifier: {known_user or 'Unknown'}\n"
                f"Customer Context Summary: {customer_ctx.get('summary', 'None')}\n"
                f"Classification: {cls_info}\n"
                f"Recent Conversation:\n{history_snippet}\n\n"
                f"Current Customer Request:\n{query}"
            )
        ),
    ]

    recorded_calls: List[Dict[str, Any]] = []
    requires_escalation = False
    escalation_reasons: List[str] = []
    has_successful_action = False

    # Up to 4 tool-execution rounds for multi-step operations (e.g., lookup -> cancel reservation -> pause plan)
    final_ai_text = ""
    for _ in range(4):
        ai_msg: AIMessage = llm_with_tools.invoke(local_msgs)
        local_msgs.append(ai_msg)

        if not ai_msg.tool_calls:
            final_ai_text = (ai_msg.content or "").strip()
            break

        for tc in ai_msg.tool_calls:
            t_name = tc["name"]
            t_args = tc.get("args") or {}
            tool_obj = TOOL_MAP.get(t_name)
            if tool_obj is None:
                t_out = {"success": False, "error": f"Unknown tool '{t_name}'."}
            else:
                t_out = tool_obj.invoke(t_args)

            recorded_calls.append(
                {
                    "tool": t_name,
                    "args": t_args,
                    "output": t_out,
                }
            )
            if isinstance(t_out, dict):
                if t_out.get("success") or t_out.get("identified"):
                    has_successful_action = True
                if t_out.get("requires_escalation"):
                    requires_escalation = True
                    if t_out.get("escalation_reason"):
                        escalation_reasons.append(str(t_out["escalation_reason"]))
                # Also escalate when a blocked user asks to unblock their account
                if (
                    t_name == "lookup_metropass_user"
                    and (t_out.get("user") or {}).get("is_blocked")
                    and any(
                        kw in query.lower()
                        for kw in ["unblock", "blocked", "restore access", "suspended", "locked"]
                    )
                ):
                    requires_escalation = True
                    u_info = t_out["user"]
                    escalation_reasons.append(
                        f"Account for {u_info.get('full_name')} ({u_info.get('email')}) has "
                        "is_blocked=True; unblocking requires manual Account Security verification."
                    )

            local_msgs.append(
                ToolMessage(content=json.dumps(t_out), tool_call_id=tc["id"])
            )
    else:
        summary_msg: AIMessage = llm.invoke(local_msgs)
        final_ai_text = (summary_msg.content or "").strip()

    invoked = list(state.get("agents_invoked") or [])
    invoked.append("operations_agent")

    return {
        "operations_result": {
            "tool_calls": recorded_calls,
            "has_successful_action": has_successful_action,
            "requires_escalation": requires_escalation,
            "escalation_reason": "; ".join(dict.fromkeys(escalation_reasons)) or None,
            "summary": final_ai_text,
        },
        "agents_invoked": invoked,
    }
