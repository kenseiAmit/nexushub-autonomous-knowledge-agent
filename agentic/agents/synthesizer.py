"""Response Synthesizer Agent: Composes grounded, personalized customer resolutions."""

from __future__ import annotations

import json
from typing import Any, Dict

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from agentic import get_llm
from agentic.state import NexusHubState

SYNTHESIZER_SYSTEM_PROMPT = """You are the Resolution Synthesizer Specialist for NexusHub (supporting MetroPass).

Compose the final customer-facing response by combining:
1. Grounded Knowledge Base guidance from `rag_result` (strictly adhere to retrieved MetroPass KB articles—never invent policies, prices, or rules not in the articles, and mention the relevant KB guide title naturally when policy/how-to info was used).
2. Verified database operation results from `operations_result` (include exact reservation IDs, experience titles, subscription tier/status/remaining quota, or lookup details).
3. Personalization from `customer_context`: if `is_returning_customer` is True (or if prior tickets are relevant), warmly acknowledge their history/context so they feel recognized and supported without having to repeat themselves.

Keep your tone warm, concise, accurate, and actionable. Sign off as "NexusHub Support Team" — never output bracketed placeholders like `[Your Name]`.
"""


def response_synthesizer_agent(state: NexusHubState) -> Dict[str, Any]:
    """LangGraph node: synthesize specialist outputs into a cohesive customer response."""
    query = state.get("current_user_query", "")
    cls_info = state.get("classification") or {}
    rag_res = state.get("rag_result") or {}
    ops_res = state.get("operations_result") or {}
    customer_ctx = state.get("customer_context") or {}
    recent_msgs = state.get("messages", [])[-6:]

    convo_snippet = "\n".join(
        f"{getattr(m, 'type', 'msg')}: {getattr(m, 'content', '')}"
        for m in recent_msgs
        if getattr(m, "content", "")
    )

    kb_articles_summary = [
        {
            "title": a["title"],
            "confidence_score": a["confidence_score"],
            "content": a["content"],
        }
        for a in (rag_res.get("articles") or [])
    ]

    llm = get_llm(temperature=0.0)
    final_msg: AIMessage = llm.invoke(
        [
            SystemMessage(content=SYNTHESIZER_SYSTEM_PROMPT),
            HumanMessage(
                content=(
                    f"Customer Context & Returning History:\n{json.dumps(customer_ctx, default=str)}\n\n"
                    f"Recent Session Conversation:\n{convo_snippet}\n\n"
                    f"Latest Customer Message:\n{query}\n\n"
                    f"Classification:\n{json.dumps(cls_info)}\n\n"
                    f"Operations Agent Tool Outputs:\n{json.dumps(ops_res, default=str)}\n\n"
                    f"Knowledge Base RAG Results (confidence={rag_res.get('confidence_score')}):\n"
                    f"{json.dumps(kb_articles_summary, default=str)}\n"
                    f"Resolver Draft:\n{rag_res.get('draft_answer', '')}"
                )
            ),
        ]
    )

    invoked = list(state.get("agents_invoked") or [])
    primary_handler = (
        "operations_agent+knowledge_resolver_agent"
        if ("operations_agent" in invoked and "knowledge_resolver_agent" in invoked)
        else (
            "operations_agent"
            if "operations_agent" in invoked
            else "knowledge_resolver_agent"
        )
    )
    invoked.append("response_synthesizer_agent")

    return {
        "messages": [
            AIMessage(
                content=(final_msg.content or "").strip(),
                name="response_synthesizer_agent",
            )
        ],
        "resolution": {
            "status": "resolved",
            "handling_agent": primary_handler,
            "confidence_score": rag_res.get("confidence_score"),
            "articles_cited": [a["title"] for a in kb_articles_summary[:2]],
            "tools_executed": [tc["tool"] for tc in (ops_res.get("tool_calls") or [])],
        },
        "agents_invoked": invoked,
    }
