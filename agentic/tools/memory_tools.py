"""Persistent SQLite customer interaction history & long-term memory tools (nexushub.db)."""

from __future__ import annotations

import re
import uuid
from typing import Any, Dict, List, Optional

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from agentic.tools.metropass_tools import lookup_metropass_user_fn
from agentic.tools.db_manager import metropass_session, nexushub_session
from data.models import metropass, nexushub


def extract_user_identifier_from_text(text: str) -> Optional[str]:
    """Detect an email address, MetroPass 6-char hex ID, or known MetroPass customer name in text."""
    if not text:
        return None

    # 1. Explicit email match
    email_match = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text)
    if email_match:
        return email_match.group(0)

    # 2. Match against registered MetroPass users (by user_id or full_name)
    text_lower = text.lower()
    try:
        with metropass_session() as session:
            users = session.query(metropass.User).all()
            for u in users:
                if u.user_id.lower() in text_lower:
                    return u.user_id
                if u.full_name.lower() in text_lower:
                    return u.user_id
    except Exception:
        pass
    return None


def retrieve_customer_history_fn(
    user_identifier: Optional[str],
    exclude_ticket_id: Optional[str] = None,
    query_text: Optional[str] = None,
    account_id: str = "metropass",
) -> Dict[str, Any]:
    """Load a customer's MetroPass profile and persistent ticket interaction history from nexushub.db."""
    if not user_identifier or not user_identifier.strip():
        return {
            "identified": False,
            "is_returning_customer": False,
            "metropass_profile": None,
            "prior_tickets": [],
            "summary": "Anonymous / unidentified customer session.",
        }

    cp_lookup = lookup_metropass_user_fn(user_identifier)
    cp_user = cp_lookup.get("user") if cp_lookup.get("found") else None
    external_id = cp_user["user_id"] if cp_user else user_identifier.strip()
    display_name = cp_user["full_name"] if cp_user else user_identifier.strip()

    prior_tickets: List[Dict[str, Any]] = []
    with nexushub_session() as session:
        nexus_user = (
            session.query(nexushub.User)
            .filter_by(account_id=account_id, external_user_id=external_id)
            .first()
        )
        if not nexus_user and display_name:
            nexus_user = (
                session.query(nexushub.User)
                .filter(
                    nexushub.User.account_id == account_id,
                    nexushub.User.user_name.ilike(display_name),
                )
                .first()
            )

        if nexus_user:
            q_words = set(re.findall(r"[a-z0-9]{3,}", (query_text or "").lower()))
            tickets = (
                session.query(nexushub.Ticket)
                .filter_by(account_id=account_id, user_id=nexus_user.user_id)
                .order_by(nexushub.Ticket.created_at.desc())
                .all()
            )
            for t in tickets:
                if exclude_ticket_id and t.ticket_id == exclude_ticket_id:
                    continue
                meta = t.ticket_metadata
                msgs = sorted(
                    t.messages,
                    key=lambda m: (m.created_at is None, m.created_at),
                )
                transcript = [
                    {
                        "role": m.role.value if hasattr(m.role, "value") else str(m.role),
                        "content": m.content or "",
                    }
                    for m in msgs
                ]
                combined_text = " ".join(
                    [meta.tags or "" if meta else "", meta.main_issue_type or "" if meta else ""]
                    + [m["content"] for m in transcript]
                ).lower()
                t_words = set(re.findall(r"[a-z0-9]{3,}", combined_text))
                relevance = (
                    round(len(q_words & t_words) / max(1, len(q_words)), 3)
                    if q_words
                    else 0.0
                )

                prior_tickets.append(
                    {
                        "ticket_id": t.ticket_id,
                        "channel": t.channel,
                        "created_at": t.created_at.isoformat() if t.created_at else None,
                        "status": meta.status if meta else "unknown",
                        "main_issue_type": meta.main_issue_type if meta else None,
                        "tags": meta.tags if meta else None,
                        "relevance_score": relevance,
                        "messages": transcript[-4:],  # Keep concise recent turns per ticket
                    }
                )

    is_returning = len(prior_tickets) > 0
    summary_parts = []
    if cp_user:
        sub = cp_lookup.get("subscription") or {}
        summary_parts.append(
            f"Customer: {cp_user['full_name']} ({cp_user['email']}, ID={cp_user['user_id']}, "
            f"blocked={cp_user['is_blocked']}, plan={sub.get('tier')}/{sub.get('status')})."
        )
    if is_returning:
        recent_summaries = []
        for pt in prior_tickets[:3]:
            turns_preview = " | ".join(
                f"{m['role']}: {m['content'][:140]}" for m in (pt.get("messages") or [])
            )
            recent_summaries.append(
                f"[{pt['ticket_id']}] issue={pt['main_issue_type']} status={pt['status']} "
                f"turns=({turns_preview})"
            )
        summary_parts.append(
            f"Returning customer with {len(prior_tickets)} prior ticket(s): "
            + "; ".join(recent_summaries)
        )
    else:
        summary_parts.append("No previous tickets recorded in NexusHub.")

    return {
        "identified": True,
        "external_user_id": external_id,
        "user_name": display_name,
        "is_returning_customer": is_returning,
        "prior_ticket_count": len(prior_tickets),
        "metropass_profile": cp_lookup if cp_lookup.get("found") else None,
        "prior_tickets": prior_tickets,
        "summary": " ".join(summary_parts),
    }


def persist_ticket_interaction(
    ticket_id: str,
    user_message: str,
    ai_message: str,
    account_id: str = "metropass",
    external_user_id: Optional[str] = None,
    user_name: Optional[str] = None,
    channel: str = "chat",
    status: str = "resolved",
    main_issue_type: Optional[str] = None,
    tags: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist user, ticket, metadata, and turn messages into nexushub.db."""
    ext_id = (external_user_id or "guest").strip()
    u_name = (user_name or ("Guest User" if ext_id == "guest" else ext_id)).strip()

    with nexushub_session() as session:
        account = session.query(nexushub.Account).filter_by(account_id=account_id).first()
        if not account:
            account = nexushub.Account(account_id=account_id, account_name="MetroPass Card")
            session.add(account)
            session.flush()

        nexus_user = (
            session.query(nexushub.User)
            .filter_by(account_id=account_id, external_user_id=ext_id)
            .first()
        )
        if not nexus_user:
            nexus_user = nexushub.User(
                user_id=str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{account_id}:{ext_id}")),
                account_id=account_id,
                external_user_id=ext_id,
                user_name=u_name,
            )
            session.add(nexus_user)
            session.flush()
        elif u_name and nexus_user.user_name == ext_id and u_name != ext_id:
            nexus_user.user_name = u_name

        ticket = session.query(nexushub.Ticket).filter_by(ticket_id=ticket_id).first()
        if not ticket:
            ticket = nexushub.Ticket(
                ticket_id=ticket_id,
                account_id=account_id,
                user_id=nexus_user.user_id,
                channel=channel or "chat",
            )
            session.add(ticket)
            session.flush()
        elif ext_id != "guest" and ticket.user and ticket.user.external_user_id == "guest":
            # Upgrade ticket ownership if user identified mid-conversation
            ticket.user_id = nexus_user.user_id

        meta = session.query(nexushub.TicketMetadata).filter_by(ticket_id=ticket_id).first()
        if not meta:
            meta = nexushub.TicketMetadata(
                ticket_id=ticket_id,
                status=status,
                main_issue_type=main_issue_type,
                tags=tags,
            )
            session.add(meta)
        else:
            meta.status = status
            if main_issue_type:
                meta.main_issue_type = main_issue_type
            if tags:
                existing = {t.strip() for t in (meta.tags or "").split(",") if t.strip()}
                incoming = {t.strip() for t in tags.split(",") if t.strip()}
                meta.tags = ", ".join(sorted(existing | incoming))

        if user_message:
            session.add(
                nexushub.TicketMessage(
                    message_id=str(uuid.uuid4()),
                    ticket_id=ticket_id,
                    role=nexushub.RoleEnum.user,
                    content=user_message,
                )
            )
        if ai_message:
            session.add(
                nexushub.TicketMessage(
                    message_id=str(uuid.uuid4()),
                    ticket_id=ticket_id,
                    role=nexushub.RoleEnum.ai,
                    content=ai_message,
                )
            )
        session.flush()

        total_msgs = (
            session.query(nexushub.TicketMessage).filter_by(ticket_id=ticket_id).count()
        )
        return {
            "persisted": True,
            "ticket_id": ticket_id,
            "nexushub_user_id": nexus_user.user_id,
            "external_user_id": ext_id,
            "status": meta.status,
            "main_issue_type": meta.main_issue_type,
            "total_messages_in_ticket": total_msgs,
        }


class RetrieveHistoryInput(BaseModel):
    user_identifier: str = Field(
        ...,
        description="Customer email, MetroPass user_id, or full name to look up historical tickets.",
    )


@tool("retrieve_customer_history", args_schema=RetrieveHistoryInput)
def retrieve_customer_history(user_identifier: str) -> Dict[str, Any]:
    """Retrieve a customer's historical NexusHub support tickets, past resolutions, and MetroPass profile."""
    return retrieve_customer_history_fn(user_identifier=user_identifier)
