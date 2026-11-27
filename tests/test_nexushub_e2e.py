"""Comprehensive Automated Test Suite for NexusHub: Autonomous Knowledge Agent.

Covers:
1. Dual SQLite schemas (nexushub.db & metropass.db) and 16-article Knowledge Base seeding
2. Transactional MetroPass support tools, validation, blocked-account & refund policy gates
3. FastMCP server (`nexushub-support-mcp`) in-process client/server protocol roundtrips
4. Calibrated Hybrid RAG confidence scoring (`>= 0.55` threshold separation & lexical fallback)
5. User-identifier extraction, guest-to-identified ticket upgrades, and Supervisor loop guards
6. End-to-end 8-node LangGraph routing: RAG resolution, DB mutations, compound chaining,
   policy/confidence escalations, short-term thread memory, and cross-session DB recall.

Automatically uses a deterministic offline support LLM factory when OPENAI_API_KEY is unset
so the full 8-node StateGraph executes air-gapped in GitHub Actions CI.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
from pathlib import Path
from typing import Any, List

import pytest
from langchain_core.messages import AIMessage
from sqlalchemy import inspect

from agentic import set_llm_factory
from agentic.agents.classifier import TicketClassification
from agentic.agents.supervisor import SupervisorDecision, route_from_supervisor, supervisor_agent
from agentic.tools.metropass_tools import (
    list_metropass_experiences_fn,
    lookup_metropass_user_fn,
    manage_reservation_fn,
    manage_subscription_fn,
    process_refund_request_fn,
)
from agentic.tools.db_manager import (
    metropass_session,
    get_metropass_engine,
    get_nexushub_engine,
    seed_metropass_db,
    seed_nexushub_db,
    nexushub_session,
)
from agentic.tools.knowledge_tools import CONFIDENCE_THRESHOLD, search_knowledge_base_fn
from agentic.tools.mcp_server import call_mcp_tool_async, list_mcp_tool_names_async
from agentic.tools.memory_tools import (
    extract_user_identifier_from_text,
    persist_ticket_interaction,
    retrieve_customer_history_fn,
)
from agentic.workflow import create_nexushub_workflow
from data.models import metropass, nexushub
from utils import run_ticket


# ---------------------------------------------------------------------------
# Deterministic Air-Gapped LLM Adapter for Offline CI Execution
# ---------------------------------------------------------------------------

class _OfflineStructuredWrapper:
    def __init__(self, schema: Any):
        self.schema = schema

    def invoke(self, messages: List[Any]) -> Any:
        text = "\n".join(str(getattr(m, "content", "")) for m in messages)
        lower = text.lower()
        latest_part = text.split("Latest Customer Message:")[-1].strip() if "Latest Customer Message:" in text else text
        q_low = latest_part.lower()

        if self.schema is TicketClassification:
            email_m = re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", latest_part)
            ident = email_m.group(0) if email_m else None

            if any(k in q_low for k in ["cryptocurrency", "mars", "flights to tokyo", "nuclear submarine"]):
                return TicketClassification(
                    issue_type="out_of_scope",
                    urgency="low",
                    complexity="simple",
                    sentiment="neutral",
                    requires_operations_tool=False,
                    requires_knowledge_lookup=True,
                    requires_immediate_escalation=False,
                    user_identifier=ident,
                    tags=["out_of_scope", "unsupported"],
                    summary="Out-of-scope inquiry unrelated to MetroPass.",
                )
            if "blocked" in q_low or "unblock" in q_low:
                return TicketClassification(
                    issue_type="account",
                    urgency="high",
                    complexity="moderate",
                    sentiment="frustrated",
                    requires_operations_tool=True,
                    requires_knowledge_lookup=False,
                    requires_immediate_escalation=False,
                    user_identifier=ident,
                    tags=["account", "blocked"],
                    summary="Customer requesting unblock on restricted account.",
                )
            if any(k in q_low for k in ["crashing", "qr code", "not scanning", "freeze"]):
                return TicketClassification(
                    issue_type="technical",
                    urgency="medium",
                    complexity="simple",
                    sentiment="neutral",
                    requires_operations_tool=False,
                    requires_knowledge_lookup=True,
                    requires_immediate_escalation=False,
                    user_identifier=ident,
                    tags=["technical", "app", "troubleshooting"],
                    summary="Technical mobile app or QR check-in troubleshooting.",
                )
            has_ops = any(
                k in q_low
                for k in ["pause", "cancel", "reserve", "upgrade", "refund", "previous support ticket", "confirm all my active"]
            )
            has_kb = any(k in q_low for k in ["rollover", "policy", "how can i fix", "credits roll over"])
            return TicketClassification(
                issue_type="reservation" if "reserve" in q_low or "paddleboarding" in q_low else "account",
                urgency="medium",
                complexity="moderate" if (has_ops and has_kb) else "simple",
                sentiment="neutral",
                requires_operations_tool=has_ops or not has_kb,
                requires_knowledge_lookup=has_kb,
                requires_immediate_escalation=False,
                user_identifier=ident,
                tags=["account", "operations"],
                summary="Customer operational or account support request.",
            )

        if self.schema is SupervisorDecision:
            ops_done = "'operations_agent'" in text
            rag_done = "'knowledge_resolver_agent'" in text
            req_ops = "'requires_operations_tool': True" in text
            req_kb = "'requires_knowledge_lookup': True" in text
            if req_ops and not ops_done:
                return SupervisorDecision(next_agent="operations_agent", reasoning="Execute required MetroPass DB operation.")
            if req_kb and not rag_done:
                return SupervisorDecision(next_agent="knowledge_resolver_agent", reasoning="Retrieve grounded KB article.")
            return SupervisorDecision(next_agent="response_synthesizer_agent", reasoning="All required context gathered.")

        raise ValueError(f"Unsupported structured schema: {self.schema}")


class _OfflineToolBoundWrapper:
    def __init__(self, tools: List[Any]):
        self.tool_names = {t.name for t in tools}

    def invoke(self, messages: List[Any]) -> AIMessage:
        has_tool_msg = any(getattr(m, "type", "") == "tool" for m in messages)
        if has_tool_msg:
            return AIMessage(content="Completed requested tool operations.")

        prompt_txt = "\n".join(str(getattr(m, "content", "")) for m in messages)
        if "search_knowledge_base" in self.tool_names:
            q_line = prompt_txt.split("Customer Question:")[-1].splitlines()[0].strip() if "Customer Question:" in prompt_txt else prompt_txt
            return AIMessage(
                content="",
                tool_calls=[{"id": "tc_kb_1", "name": "search_knowledge_base", "args": {"query": q_line, "top_k": 3}}],
            )

        # Operations agent tool selection
        known_m = re.search(r"Known Customer Identifier:\s*([^\n]+)", prompt_txt)
        user_ident = known_m.group(1).strip() if known_m else ""
        req_part = prompt_txt.split("Current Customer Request:")[-1].strip() if "Current Customer Request:" in prompt_txt else prompt_txt
        r_low = req_part.lower()

        calls = []
        if "pause" in r_low:
            calls.append({"id": "tc_ops_1", "name": "manage_subscription", "args": {"user_identifier": user_ident, "action": "pause"}})
        elif "upgrade" in r_low:
            calls.append({"id": "tc_ops_1", "name": "manage_subscription", "args": {"user_identifier": user_ident, "action": "upgrade_to_premium"}})
        if "cancel" in r_low and "paddleboarding" in r_low:
            calls.append({"id": "tc_ops_2", "name": "manage_reservation", "args": {"user_identifier": user_ident, "action": "cancel", "experience_identifier": "Sunset Paddleboarding"}})
        elif "reserve" in r_low and "ibirapuera" in r_low:
            calls.append({"id": "tc_ops_2", "name": "manage_reservation", "args": {"user_identifier": user_ident, "action": "reserve", "experience_identifier": "Ibirapuera Park Bike Ride"}})
        elif "reserve" in r_low and "masp" in r_low:
            calls.append({"id": "tc_ops_2", "name": "manage_reservation", "args": {"user_identifier": user_ident, "action": "reserve", "experience_identifier": "Modern Art at MASP"}})
        elif "blocked" in r_low or "unblock" in r_low or "active reservations" in r_low:
            calls.append({"id": "tc_ops_1", "name": "lookup_metropass_user", "args": {"user_identifier": user_ident}})
        elif "previous support ticket" in r_low:
            calls.append({"id": "tc_ops_1", "name": "retrieve_customer_history", "args": {"user_identifier": user_ident}})

        return AIMessage(content="" if calls else "Inspected context.", tool_calls=calls)


class _OfflineSupportLLM:
    def with_structured_output(self, schema: Any) -> _OfflineStructuredWrapper:
        return _OfflineStructuredWrapper(schema)

    def bind_tools(self, tools: List[Any]) -> _OfflineToolBoundWrapper:
        return _OfflineToolBoundWrapper(tools)

    def invoke(self, messages: List[Any]) -> AIMessage:
        blob = "\n".join(str(getattr(m, "content", "")) for m in messages)
        if "Escalation Reason:" in blob:
            return AIMessage(
                content="We have escalated your ticket to our Tier-2 MetroPass Specialist Team within the target SLA. — NexusHub Escalation Team (Supporting MetroPass)"
            )
        # Synthesizer or Knowledge Resolver grounded response
        b_low = blob.lower()
        details = []
        if "crash" in b_low or "android" in b_low:
            details.append("Please clear your app cache and update the MetroPass mobile app to the latest version.")
        if "paddleboarding" in b_low:
            details.append("Confirmed your Sunset Paddleboarding cancellation from your previous ticket.")
        if "ibirapuera" in b_low:
            details.append("Reserved Ibirapuera Park Bike Ride on your active Premium plan.")
        if "paused" in b_low:
            details.append("Your MetroPass subscription is now paused.")
        if "rollover" in b_low or "quota" in b_low:
            details.append("Per our Monthly Quota & Rollover guide, unused monthly credits do not roll over to the next billing cycle.")
        if not details:
            details.append("Your MetroPass support request has been processed with verified account and Knowledge Base details.")
        return AIMessage(content=" ".join(details) + " — NexusHub Support Team")


@pytest.fixture(autouse=True)
def isolated_databases_and_ci_llm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Provide clean isolated SQLite databases per test + offline LLM when OPENAI_API_KEY is absent."""
    cp_db = tmp_path / "metropass_test.db"
    uh_db = tmp_path / "nexushub_test.db"
    monkeypatch.setenv("METROPASS_DB_PATH", str(cp_db))
    monkeypatch.setenv("NEXUSHUB_DB_PATH", str(uh_db))
    seed_metropass_db(force_reset=True)
    seed_nexushub_db(force_reset=True)

    use_offline = not bool(os.getenv("OPENAI_API_KEY"))
    if use_offline:
        set_llm_factory(lambda model, temperature: _OfflineSupportLLM())
    try:
        yield cp_db, uh_db
    finally:
        if use_offline:
            set_llm_factory(None)


# ---------------------------------------------------------------------------
# 1. Database Infrastructure & 16-Article Knowledge Base Tests
# ---------------------------------------------------------------------------

def test_database_schemas_and_knowledge_base_articles():
    uh_engine = get_nexushub_engine()
    try:
        uh_tables = set(inspect(uh_engine).get_table_names())
    finally:
        uh_engine.dispose()

    required_nexushub_tables = {
        "accounts",
        "users",
        "tickets",
        "ticket_metadata",
        "ticket_messages",
        "knowledge",
    }
    assert required_nexushub_tables.issubset(uh_tables)

    cp_engine = get_metropass_engine()
    try:
        cp_tables = set(inspect(cp_engine).get_table_names())
    finally:
        cp_engine.dispose()
    assert {"users", "subscriptions", "experiences", "reservations"}.issubset(cp_tables)

    with nexushub_session() as session:
        articles = session.query(nexushub.Knowledge).filter_by(account_id="metropass").all()
        assert len(articles) == 16
        all_tags = " ".join(a.tags or "" for a in articles).lower()
        for category in ["technical", "billing", "account", "reservation", "subscription", "escalation"]:
