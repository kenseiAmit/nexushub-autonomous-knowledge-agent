"""CLI & Demo Runner for NexusHub: Autonomous Knowledge Agent.

Usage:
  # Run automated end-to-end showcase scenarios:
  python app.py --demo

  # Start interactive multi-turn support chat session:
  python app.py --interactive --ticket-id TKT-LIVE-001
"""

from __future__ import annotations

import argparse
from typing import Any, Dict, List

from dotenv import load_dotenv

from agentic.tools.db_manager import seed_metropass_db, seed_nexushub_db
from agentic.workflow import create_nexushub_workflow, orchestrator
from utils import chat_interface, run_ticket


def run_demo_scenarios() -> List[Dict[str, Any]]:
    """Reset databases to deterministic seed state and run end-to-end showcase scenarios."""
    load_dotenv()
    seed_metropass_db(force_reset=True)
    seed_nexushub_db(force_reset=True)
    app = create_nexushub_workflow()

    scenarios = [
        {
            "title": "Scenario 1: Knowledge Base RAG Resolution (Technical QR Check-In Issue)",
            "ticket_id": "TKT-DEMO-001",
            "query": (
                "Hi, my QR code pass isn't scanning at the museum entrance and the venue Wi-Fi is weak. "
                "What should I do?"
            ),
            "metadata": {"channel": "mobile_app", "urgency": "medium"},
        },
        {
            "title": "Scenario 2: MetroPass DB Support Operations (Subscription Upgrade + Event Booking)",
            "ticket_id": "TKT-DEMO-002",
            "query": (
                "Hello, I'm Bob Stone (bob.stone@granite.com). Please upgrade my subscription to Premium "
                "and reserve a spot for Modern Art at MASP."
            ),
            "metadata": {
                "channel": "web",
                "urgency": "medium",
                "user_email": "bob.stone@granite.com",
            },
        },
        {
            "title": "Scenario 3: Returning Customer Cross-Session Memory Personalization",
            "ticket_id": "TKT-DEMO-003",
            "query": (
                "Hi again, this is Bob Stone (bob.stone@granite.com)! Following up on my earlier request, "
                "can you confirm all my active reservations now and explain how Premium credit rollover works?"
            ),
            "metadata": {
                "channel": "chat",
                "urgency": "low",
                "user_email": "bob.stone@granite.com",
            },
        },
        {
            "title": "Scenario 4: Policy-Gated Escalation (Blocked Account Unblock Request + High Urgency)",
            "ticket_id": "TKT-DEMO-004",
            "query": (
                "My name is Alice Kingsley (alice.kingsley@wonderland.com). My account says it is blocked "
                "and I need you to unblock it right away so I can book an event!"
            ),
            "metadata": {
                "channel": "email",
                "urgency": "high",
                "user_email": "alice.kingsley@wonderland.com",
            },
        },
        {
            "title": "Scenario 5: Billing Dispute / Subscription Refund Escalation",
            "ticket_id": "TKT-DEMO-005",
            "query": (
                "I am Cathy Bloom (cathy.bloom@florals.org). I want a full refund on my monthly "
                "subscription fee that was billed yesterday because I changed my mind."
            ),
            "metadata": {
                "channel": "email",
                "urgency": "medium",
                "user_email": "cathy.bloom@florals.org",
            },
        },
        {
            "title": "Scenario 6: Low-Confidence / Out-of-Scope RAG Escalation",
            "ticket_id": "TKT-DEMO-006",
            "query": (
                "How do I book international commercial airline flights to Tokyo and trade "
                "cryptocurrency futures derivatives?"
            ),
            "metadata": {"channel": "chat", "urgency": "low"},
        },
    ]

    results: List[Dict[str, Any]] = []
    for sc in scenarios:
        print("=" * 88)
        print(sc["title"])
        print(f"Ticket ID: {sc['ticket_id']} | Metadata: {sc['metadata']}")
        print(f"Customer : {sc['query']}")
        print("-" * 88)

        res = run_ticket(
            agent=app,
            user_input=sc["query"],
            ticket_id=sc["ticket_id"],
            ticket_metadata=sc["metadata"],
        )
        cls_info = res.get("classification", {})
        rag_info = res.get("rag_result", {})
        ops_info = res.get("operations_result", {})
        resolution = res.get("resolution", {})
        ctx_info = res.get("customer_context", {})

        print(
            f"Classification : issue_type={cls_info.get('issue_type')} | "
            f"urgency={cls_info.get('urgency')} | complexity={cls_info.get('complexity')}"
        )
        print(f"Returning User : {ctx_info.get('is_returning_customer')} (prior tickets: {ctx_info.get('prior_ticket_count', 0)})")
        print(f"Agent Trace    : {' -> '.join(res.get('agents_invoked', []))}")
        if rag_info:
            print(
                f"RAG Confidence : {rag_info.get('confidence_score')} "
                f"(sufficient={rag_info.get('sufficient_confidence')})"
            )
        if ops_info and ops_info.get("tool_calls"):
            print(
                "Tools Executed : "
                + ", ".join(tc["tool"] for tc in ops_info["tool_calls"])
            )
        print(f"Final Status   : {resolution.get('status')}")
        print(f"\nNexusHub Reply  :\n{res['messages'][-1].content}\n")
        results.append(res)

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="NexusHub Autonomous Knowledge Agent")
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run automated end-to-end demonstration scenarios.",
    )
    parser.add_argument(
        "--interactive",
        action="store_true",
        help="Launch interactive CLI chat session.",
    )
    parser.add_argument(
        "--ticket-id",
        default="TKT-INTERACTIVE-001",
        help="Ticket / thread ID for interactive session.",
    )
    args = parser.parse_args()

    load_dotenv()
    if args.interactive:
        print(f"Starting NexusHub interactive session (Ticket ID: {args.ticket_id}). Type 'q' to quit.")
        chat_interface(orchestrator, args.ticket_id)
    else:
        run_demo_scenarios()


if __name__ == "__main__":
    main()
