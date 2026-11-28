"""Database & interactive CLI utilities for NexusHub."""

from __future__ import annotations

import os
from contextlib import contextmanager
from typing import Any, Dict, Optional

from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph
from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import declarative_base, sessionmaker


Base = declarative_base()


def reset_db(db_path: str, echo: bool = True) -> None:
    """Drops the existing SQLite database file and recreates a clean schema."""
    abs_path = os.path.abspath(db_path)
    os.makedirs(os.path.dirname(abs_path), exist_ok=True)

    if os.path.exists(db_path):
        os.remove(db_path)
        print(f"✅ Removed existing {db_path}")

    engine = create_engine(f"sqlite:///{db_path}", echo=echo)
    Base.metadata.create_all(engine)
    engine.dispose()
    print(f"✅ Recreated {db_path} with fresh schema")


@contextmanager
def get_session(engine: Engine):
    """Transactional SQLAlchemy session context manager."""
    Session = sessionmaker(bind=engine)
    session = Session()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def model_to_dict(instance: Any) -> Dict[str, Any]:
    """Convert a SQLAlchemy model instance to a dictionary."""
    return {
        column.name: getattr(instance, column.name)
        for column in instance.__table__.columns
    }


def run_ticket(
    agent: CompiledStateGraph,
    user_input: str,
    ticket_id: str = "default-ticket",
    ticket_metadata: Optional[Dict[str, Any]] = None,
    account_id: str = "metropass",
) -> Dict[str, Any]:
    """Invoke the NexusHub orchestrator for a single ticket turn and return full state."""
    payload: Dict[str, Any] = {
        "messages": [HumanMessage(content=user_input)],
        "ticket_id": ticket_id,
        "account_id": account_id,
    }
    if ticket_metadata:
        payload["ticket_metadata"] = ticket_metadata

    config = {
        "configurable": {
            "thread_id": ticket_id,
        }
    }
    return agent.invoke(input=payload, config=config)


def chat_interface(
    agent: CompiledStateGraph,
    ticket_id: str,
    ticket_metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Interactive CLI loop for conversing with the NexusHub multi-agent orchestrator.

    Commands:
      - Type '/status' to inspect the latest classification, routing trace, and confidence.
      - Type 'q', 'quit', or 'exit' to end the session.
    """
    last_result: Optional[Dict[str, Any]] = None
    while True:
        try:
            user_input = input("User: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nAssistant: Goodbye!")
            break

        if not user_input:
            continue

        print("User:", user_input)
        if user_input.lower() in ["quit", "exit", "q"]:
            print("Assistant: Goodbye!")
            break

        if user_input.lower() == "/status":
            if not last_result:
                print("System: No turns executed in this session yet.")
            else:
                cls_info = last_result.get("classification", {})
                rag_info = last_result.get("rag_result", {})
                res_info = last_result.get("resolution", {})
                trace = " -> ".join(last_result.get("agents_invoked", []))
                print(
                    f"System Status | Ticket: {ticket_id} | "
                    f"Issue: {cls_info.get('issue_type')} ({cls_info.get('urgency')}) | "
                    f"RAG Confidence: {rag_info.get('confidence_score', 'N/A')} | "
                    f"Outcome: {res_info.get('status')} | Trace: {trace}"
                )
            continue

        last_result = run_ticket(
            agent=agent,
            user_input=user_input,
            ticket_id=ticket_id,
            ticket_metadata=ticket_metadata,
        )
        print("Assistant:", last_result["messages"][-1].content)
