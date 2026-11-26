"""Classifier Agent: Triage incoming tickets using content, metadata, and customer history."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from agentic import get_llm
from agentic.state import NexusHubState
from agentic.tools.memory_tools import extract_user_identifier_from_text


class TicketClassification(BaseModel):
    """Structured multi-dimensional classification of an incoming customer ticket."""

    issue_type: Literal[
        "technical",
        "billing",
        "account",
        "reservation",
        "general",
        "out_of_scope",
    ] = Field(
        ...,
        description=(
            "Primary category of the ticket: "
            "'technical' (QR code, app crash/freeze, sync bug), "
            "'billing' (refunds, duplicate charges, payment methods, pricing, promo codes), "
            "'account' (login/password, blocked/suspended account, profile/email/2FA/LGPD, subscription pause/cancel/upgrade), "
            "'reservation' (booking/canceling cultural experiences, event availability, quotas/rollover, guest passes), "
            "'general' (general MetroPass membership benefits or multi-topic inquiries), "
            "'out_of_scope' (unrelated topics outside MetroPass cultural membership support)."
        ),
    )
    urgency: Literal["low", "medium", "high", "critical"] = Field(
        ...,
        description=(
            "Priority level based on content and metadata: "
            "'critical' (hacked account, unauthorized fraud, locked out at venue right now), "
            "'high' (blocked account, duplicate charge, persistent login failure, urgent cancellation), "
            "'medium' (standard operational action or troubleshooting), "
            "'low' (general informational / FAQ inquiry)."
        ),
    )
    complexity: Literal["simple", "moderate", "complex"] = Field(
        ...,
        description="Estimated resolution complexity: 'simple', 'moderate', or 'complex'.",
    )
    sentiment: Literal["positive", "neutral", "frustrated", "angry"] = Field(
        default="neutral",
        description="Detected customer emotional tone.",
    )
    requires_operations_tool: bool = Field(
        ...,
        description=(
            "True if resolving the request requires querying or modifying the MetroPass database "
            "(account/subscription lookup, listing experiences, booking/canceling reservations, "
            "pausing/canceling/reactivating/upgrading/downgrading subscription, or refund processing)."
        ),
    )
    requires_knowledge_lookup: bool = Field(
        ...,
        description=(
            "True if the customer asks a policy, how-to, troubleshooting, benefit, pricing, "
            "or FAQ question—or if the topic may be undocumented/out-of-scope and must be "
            "verified against the Knowledge Base."
        ),
    )
    requires_immediate_escalation: bool = Field(
        default=False,
        description=(
            "True ONLY when the user reports active account compromise/fraud, legal threats, "
            "or explicitly demands human escalation after stating standard troubleshooting failed."
        ),
    )
    user_identifier: Optional[str] = Field(
        default=None,
        description="Customer email, MetroPass user_id, or full name if present in message or context.",
    )
    tags: List[str] = Field(
        default_factory=list,
        description="2-5 concise topic tags describing the ticket.",
    )
    summary: str = Field(
        ...,
        description="Concise one-sentence summary of the customer's issue.",
    )


CLASSIFIER_SYSTEM_PROMPT = """You are the Ticket Intake & Triage Classifier Agent for NexusHub, supporting MetroPass (a cultural experiences subscription service in Brazil).

Analyze the incoming customer message, conversation context, returning-customer history, and ticket metadata (channel, timestamp/date, urgency hints, tags).

Guidelines:
1. Set `requires_operations_tool=True` whenever the user asks to check their specific account/subscription/reservations, asks about changes/history from their previous support tickets, wants to browse available experience dates/slots, reserve or cancel an experience, pause/cancel/reactivate/upgrade/downgrade their plan, or request a refund.
2. Set `requires_knowledge_lookup=True` ONLY when the user asks how MetroPass works, general policies, troubleshooting steps (login, QR code, app crash), subscription benefits/quotas/rollover, refund/cancellation policies, blocked-account policy, promo codes, accessibility, OR when the query is an unrelated out-of-scope topic (so RAG confidence scoring can formally evaluate it). Do NOT set `requires_knowledge_lookup=True` if the user is solely asking about their own account state or their own previous support ticket history.
3. Both `requires_operations_tool` and `requires_knowledge_lookup` CAN be True for compound tickets (e.g., checking an account/reservations AND asking a policy question like credit rollover).
4. Set `requires_immediate_escalation=True` ONLY for severe security/fraud emergencies, legal threats, or when a frustrated user explicitly states they already tried all troubleshooting steps and need a human specialist.
5. Respect high/critical urgency signals in both ticket text and `ticket_metadata`.
"""


def classifier_agent(state: NexusHubState) -> Dict[str, Any]:
    """LangGraph node: classify ticket content + metadata into structured triage output."""
    query = state.get("current_user_query", "")
    metadata = dict(state.get("ticket_metadata") or {})
    customer_ctx = state.get("customer_context") or {}
    recent_msgs = state.get("messages", [])[-6:]

    convo_snippet = "\n".join(
        f"{getattr(m, 'type', 'msg')}: {getattr(m, 'content', '')}"
        for m in recent_msgs
        if getattr(m, "content", "")
    )

    metadata_context = {
        "channel": metadata.get("channel", "chat"),
        "created_at": metadata.get("created_at") or datetime.now(timezone.utc).isoformat(),
        "explicit_urgency": metadata.get("urgency"),
        "tags": metadata.get("tags"),
    }

    llm = get_llm(temperature=0.0)
    structured_llm = llm.with_structured_output(TicketClassification)

    classification_obj: TicketClassification = structured_llm.invoke(
        [
            SystemMessage(content=CLASSIFIER_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Ticket Metadata: {metadata_context}\n"
                    f"Customer Context Summary: {customer_ctx.get('summary', 'None')}\n"
                    f"Recent Conversation:\n{convo_snippet}\n\n"
                    f"Latest Customer Message:\n{query}"
                )
            ),
        ]
    )

    cls_dict = classification_obj.model_dump()

    # Honor explicit high/critical urgency override passed via CRM ticket metadata
    urgency_rank = {"low": 0, "medium": 1, "high": 2, "critical": 3}
    meta_urg = str(metadata.get("urgency") or "").lower().strip()
    if meta_urg in urgency_rank and urgency_rank[meta_urg] > urgency_rank[cls_dict["urgency"]]:
        cls_dict["urgency"] = meta_urg

    # Ensure at least one resolution path is selected if not immediately escalated
    if (
        not cls_dict["requires_operations_tool"]
        and not cls_dict["requires_knowledge_lookup"]
        and not cls_dict["requires_immediate_escalation"]
    ):
        cls_dict["requires_knowledge_lookup"] = True

    # Backfill user identifier if detected in text or already known in customer_context
    detected_ident = (
        cls_dict.get("user_identifier")
        or extract_user_identifier_from_text(query)
        or metadata.get("external_user_id")
        or metadata.get("user_email")
        or customer_ctx.get("external_user_id")
    )
    cls_dict["user_identifier"] = detected_ident

    invoked = list(state.get("agents_invoked") or [])
    invoked.append("classifier_agent")

    return {
        "classification": cls_dict,
        "agents_invoked": invoked,
    }
