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
            assert category in all_tags

    with metropass_session() as session:
        assert session.query(metropass.User).count() == 6
        assert session.query(metropass.Experience).count() == 7
        assert session.query(metropass.Subscription).count() == 6
        assert session.query(metropass.Reservation).count() >= 5


# ---------------------------------------------------------------------------
# 2. Support Operations Tools, Policy Guardrails & FastMCP Protocol Tests
# ---------------------------------------------------------------------------

def test_metropass_support_tools_and_validation():
    assert lookup_metropass_user_fn("")["success"] is False
    missing_res = lookup_metropass_user_fn("nonexistent@nowhere.org")
    assert missing_res["success"] is False and missing_res["found"] is False
    assert manage_subscription_fn("f556c0", "invalid_op")["success"] is False

    bob = lookup_metropass_user_fn("bob.stone@granite.com")
    assert bob["success"] is True and bob["user"]["user_id"] == "f556c0"
    assert bob["subscription"]["tier"] == "basic"

    upgraded = manage_subscription_fn("f556c0", "upgrade_to_premium")
    assert upgraded["success"] is True
    assert upgraded["updated_subscription"]["tier"] == "premium"
    assert upgraded["updated_subscription"]["monthly_quota"] == 8

    exps = list_metropass_experiences_fn(location_filter="Paulo")
    assert exps["success"] is True and exps["count"] >= 2

    booked = manage_reservation_fn("f556c0", "reserve", experience_identifier="Modern Art at MASP")
    assert booked["success"] is True
    res_id = booked["reservation"]["reservation_id"]

    cancelled = manage_reservation_fn("f556c0", "cancel", reservation_id=res_id)
    assert cancelled["success"] is True
    assert cancelled["cancelled_reservation"]["status"] == "cancelled"


def test_blocked_account_and_refund_policy_gates():
    # Blocked account enforcement (Alice Kingsley: a4ab87)
    blocked_book = manage_reservation_fn("a4ab87", "reserve", experience_identifier="Sunset Paddleboarding")
    assert blocked_book["success"] is False
    assert blocked_book["requires_escalation"] is True

    blocked_reactivate = manage_subscription_fn("a4ab87", "reactivate")
    assert blocked_reactivate["success"] is False
    assert blocked_reactivate["requires_escalation"] is True

    # Discretionary subscription refund -> requires Billing Support Lead approval
    sub_refund = process_refund_request_fn("88382b", "I want my monthly subscription fee refunded")
    assert sub_refund["eligible_for_auto_refund"] is False
    assert sub_refund["requires_escalation"] is True

    # Venue-cancelled event reservation -> eligible for automatic refund + slot restoration
    venue_refund = process_refund_request_fn(
        "88382b",
        "Event cancelled by venue due to storm",
        reservation_id="res004",
    )
    assert venue_refund["eligible_for_auto_refund"] is True
    assert venue_refund["requires_escalation"] is False


def test_fastmcp_server_protocol_roundtrip():
    tool_names = asyncio.run(list_mcp_tool_names_async())
    expected = {
        "lookup_metropass_user",
        "list_metropass_experiences",
        "manage_subscription",
        "manage_reservation",
        "process_refund_request",
        "search_knowledge_base",
        "retrieve_customer_history",
    }
    assert expected.issubset(set(tool_names))

    mcp_lookup = asyncio.run(
        call_mcp_tool_async("lookup_metropass_user", {"user_identifier": "cathy.bloom@florals.org"})
    )
    assert mcp_lookup["found"] is True
    assert mcp_lookup["user"]["user_id"] == "88382b"

    mcp_kb = asyncio.run(
        call_mcp_tool_async("search_knowledge_base", {"query": "QR code not scanning", "top_k": 2})
    )
    assert mcp_kb["sufficient_confidence"] is True


# ---------------------------------------------------------------------------
# 3. Hybrid RAG Confidence Scoring & Memory Helper Unit Tests
# ---------------------------------------------------------------------------

def test_rag_confidence_scoring_and_threshold_separation():
    empty = search_knowledge_base_fn("   ")
    assert empty["success"] is False and empty["sufficient_confidence"] is False

    qr_hit = search_knowledge_base_fn("My QR code is not scanning at the venue entrance")
    assert qr_hit["sufficient_confidence"] is True
    assert qr_hit["confidence_score"] >= CONFIDENCE_THRESHOLD
    assert "QR Code" in qr_hit["articles"][0]["title"]

    rollover_hit = search_knowledge_base_fn("Do unused monthly experience credits roll over?")
    assert rollover_hit["sufficient_confidence"] is True
    assert rollover_hit["confidence_score"] >= CONFIDENCE_THRESHOLD

    irrelevant = search_knowledge_base_fn(
        "How do I configure Kubernetes BGP peering for nuclear submarine telemetry?"
    )
    assert irrelevant["sufficient_confidence"] is False
    assert irrelevant["confidence_score"] < CONFIDENCE_THRESHOLD


def test_identifier_extraction_and_guest_ticket_upgrade():
    assert extract_user_identifier_from_text("Reach me at bob.stone@granite.com please") == "bob.stone@granite.com"
    assert extract_user_identifier_from_text("Hi, I am Cathy Bloom and need help") == "88382b"
    assert extract_user_identifier_from_text("Anonymous general question") is None

    # Persist first as guest, then upgrade ownership when customer identifies mid-conversation
    first = persist_ticket_interaction(
        ticket_id="TKT-UPGRADE-1",
        user_message="Hello, I have a billing question.",
        ai_message="Sure, please share your email.",
        external_user_id="guest",
    )
    assert first["external_user_id"] == "guest"

    second = persist_ticket_interaction(
        ticket_id="TKT-UPGRADE-1",
        user_message="My email is bob.stone@granite.com",
        ai_message="Found your account!",
        external_user_id="f556c0",
        user_name="Bob Stone",
    )
    assert second["external_user_id"] == "f556c0"
    assert second["total_messages_in_ticket"] == 4

    hist = retrieve_customer_history_fn("f556c0")
    assert hist["is_returning_customer"] is True
    assert any(t["ticket_id"] == "TKT-UPGRADE-1" for t in hist["prior_tickets"])


def test_supervisor_hard_loop_cap_and_router_validation():
    capped_state: Any = {
        "agents_invoked": ["a1", "a2", "a3", "a4", "a5", "a6", "a7"],
        "operations_result": {"requires_escalation": True},
    }
    out = supervisor_agent(capped_state)
    assert out["next_agent"] == "escalation_agent"
    assert route_from_supervisor({"next_agent": "invalid_target"}) == "response_synthesizer_agent"  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 4. End-to-End 8-Node LangGraph Multi-Agent Workflow Tests
# ---------------------------------------------------------------------------

def test_e2e_rag_knowledge_resolution():
    app = create_nexushub_workflow()
    res = run_ticket(
        app,
        "My MetroPass mobile app keeps crashing on Android whenever I open the catalog. How can I fix this?",
        ticket_id="TKT-TEST-RAG-1",
        ticket_metadata={"channel": "mobile_app", "urgency": "medium"},
    )
    assert res["classification"]["issue_type"] == "technical"
    assert "knowledge_resolver_agent" in res["agents_invoked"]
    assert res["rag_result"]["sufficient_confidence"] is True
    assert res["resolution"]["status"] == "resolved"
    reply = res["messages"][-1].content.lower()
    assert "cache" in reply or "update" in reply


def test_e2e_transactional_tool_execution_and_routing():
    app = create_nexushub_workflow()
    res = run_ticket(
        app,
        "Hi, I'm Bob Stone (bob.stone@granite.com). Please pause my MetroPass subscription for now.",
        ticket_id="TKT-TEST-OPS-1",
        ticket_metadata={"channel": "web", "user_email": "bob.stone@granite.com"},
    )
    assert "operations_agent" in res["agents_invoked"]
    assert res["resolution"]["status"] == "resolved"
    assert lookup_metropass_user_fn("f556c0")["subscription"]["status"] == "paused"


def test_e2e_compound_multi_agent_chaining():
    app = create_nexushub_workflow()
    res = run_ticket(
        app,
        "Hi, I'm Bob Stone (bob.stone@granite.com). Please upgrade my subscription to Premium, reserve Modern Art at MASP, and tell me if unused monthly credits roll over.",
        ticket_id="TKT-TEST-COMPOUND-1",
        ticket_metadata={"channel": "web", "user_email": "bob.stone@granite.com"},
    )
    assert "operations_agent" in res["agents_invoked"]
    assert "knowledge_resolver_agent" in res["agents_invoked"]
    assert res["resolution"]["status"] == "resolved"
    assert res["resolution"]["handling_agent"] == "operations_agent+knowledge_resolver_agent"
    assert lookup_metropass_user_fn("f556c0")["subscription"]["tier"] == "premium"


def test_e2e_low_confidence_and_policy_escalations():
    app = create_nexushub_workflow()

    oos_res = run_ticket(
        app,
        "Can I trade cryptocurrency derivatives and book flights to Mars inside MetroPass?",
        ticket_id="TKT-TEST-ESC-OOS",
        ticket_metadata={"channel": "chat", "urgency": "low"},
    )
    assert "escalation_agent" in oos_res["agents_invoked"]
    assert oos_res["resolution"]["status"] == "escalated"

    blocked_res = run_ticket(
        app,
        "I am Alice Kingsley (alice.kingsley@wonderland.com). My account is blocked—please unblock me immediately!",
        ticket_id="TKT-TEST-ESC-BLOCKED",
        ticket_metadata={"channel": "email", "urgency": "high", "user_email": "alice.kingsley@wonderland.com"},
    )
    assert blocked_res["classification"]["urgency"] in {"high", "critical"}
    assert "escalation_agent" in blocked_res["agents_invoked"]
    assert blocked_res["resolution"]["status"] == "escalated"


def test_e2e_metadata_critical_urgency_override():
    app = create_nexushub_workflow()
    res = run_ticket(
        app,
        "My MetroPass mobile app keeps crashing on Android whenever I open the catalog. How can I fix this?",
        ticket_id="TKT-TEST-URG-1",
        ticket_metadata={"channel": "mobile_app", "urgency": "critical"},
    )
    assert res["classification"]["urgency"] == "critical"


def test_e2e_short_term_and_persistent_returning_customer_memory():
    app = create_nexushub_workflow()

    session1 = run_ticket(
        app,
        "Hello, I'm Frank Ocean (frank.ocean@seawaves.io). Please cancel my Sunset Paddleboarding reservation.",
        ticket_id="TKT-MEM-SESSION-1",
        ticket_metadata={"channel": "chat", "user_email": "frank.ocean@seawaves.io"},
    )
    assert session1["resolution"]["status"] == "resolved"
    assert lookup_metropass_user_fn("e6376d")["reservations"][0]["status"] == "cancelled"

    session1_turn2 = run_ticket(
        app,
        "Thanks! Could you also reserve Ibirapuera Park Bike Ride for me?",
        ticket_id="TKT-MEM-SESSION-1",
    )
    assert session1_turn2["resolution"]["status"] == "resolved"
    assert len(session1_turn2["messages"]) == 4

    app_fresh_process = create_nexushub_workflow()
    session2 = run_ticket(
        app_fresh_process,
        "Hi, it's Frank Ocean (frank.ocean@seawaves.io) again. Can you remind me what changes we made in my previous support ticket?",
        ticket_id="TKT-MEM-SESSION-2",
        ticket_metadata={"channel": "email", "user_email": "frank.ocean@seawaves.io"},
    )
    assert session2["customer_context"]["is_returning_customer"] is True
    assert session2["customer_context"]["prior_ticket_count"] >= 1
    reply2 = session2["messages"][-1].content.lower()
    assert "paddleboarding" in reply2 or "ibirapuera" in reply2


def test_published_telemetry_snapshot_integrity():
    snap_path = Path(__file__).resolve().parents[1] / "docs" / "metrics" / "database_telemetry_snapshot.json"
    data = json.loads(snap_path.read_text(encoding="utf-8"))
    assert data["knowledge_base_articles_count"] == 16
    assert data["persisted_tickets_count"] >= 8
    assert len(data["metropass_post_run_accounts"]) == 6
