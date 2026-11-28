"""Knowledge Resolver Agent: RAG retrieval, confidence evaluation, and grounded KB answers."""

from __future__ import annotations

import json
from typing import Any, Dict, List

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from agentic import get_llm
from agentic.state import NexusHubState
from agentic.tools.knowledge_tools import (
    CONFIDENCE_THRESHOLD,
    search_knowledge_base,
    search_knowledge_base_fn,
)

RESOLVER_SYSTEM_PROMPT = """You are the Knowledge Resolver Specialist Agent for NexusHub (supporting MetroPass).

Rules:
1. ALWAYS call `search_knowledge_base` first to retrieve official MetroPass Knowledge Base articles.
2. Answer ONLY using facts explicitly stated in the retrieved Knowledge Base articles. NEVER invent or assume policies, prices, or features outside the retrieved articles.
3. If `sufficient_confidence` is False (confidence_score < 0.55) or none of the returned articles actually answer the user's question, clearly state `INSUFFICIENT_KB_CONFIDENCE` so the Supervisor can escalate the ticket to a human specialist.
4. When answering with sufficient confidence, provide clear, actionable guidance and cite the relevant Knowledge Base article title(s) at the end (e.g., `Reference: How to Handle Login Issues?`).
"""


def knowledge_resolver_agent(state: NexusHubState) -> Dict[str, Any]:
    """LangGraph node: run RAG knowledge search, evaluate confidence, and draft grounded answer."""
    query = state.get("current_user_query", "")
    cls_info = state.get("classification") or {}
    customer_ctx = state.get("customer_context") or {}

    llm = get_llm(temperature=0.0)
    llm_with_tools = llm.bind_tools([search_knowledge_base])

    search_prompt = (
        f"Customer Question: {query}\n"
        f"Triage Summary: {cls_info.get('summary', '')}\n"
        f"Tags: {cls_info.get('tags', [])}\n"
        f"Customer History Context: {customer_ctx.get('summary', 'None')}"
    )

    local_messages: List[Any] = [
        SystemMessage(content=RESOLVER_SYSTEM_PROMPT),
        HumanMessage(content=search_prompt),
    ]

    first_resp: AIMessage = llm_with_tools.invoke(local_messages)
    local_messages.append(first_resp)

    rag_payload: Dict[str, Any] = {}
    # Always score the verbatim user query so rewritten keywords cannot mask out-of-scope topics
    verbatim_payload = search_knowledge_base_fn(
        query=query,
        account_id=state.get("account_id", "metropass"),
        top_k=3,
    )
    if first_resp.tool_calls:
        for tc in first_resp.tool_calls:
            tool_args = tc.get("args") or {}
            q_arg = tool_args.get("query") or query
            top_k = int(tool_args.get("top_k", 3))
            res = search_knowledge_base_fn(
                query=q_arg,
                account_id=state.get("account_id", "metropass"),
                top_k=top_k,
            )
            # Bound confidence by verbatim query score if classified out_of_scope
            if cls_info.get("issue_type") == "out_of_scope":
                res = verbatim_payload
            if not rag_payload or res.get("confidence_score", 0.0) >= rag_payload.get(
                "confidence_score", 0.0
            ):
                rag_payload = res
            local_messages.append(
                ToolMessage(content=json.dumps(res), tool_call_id=tc["id"])
            )
    else:
        rag_payload = verbatim_payload
        local_messages.append(
            HumanMessage(
                content=f"Retrieved Knowledge Base Payload:\n{json.dumps(rag_payload)}"
            )
        )

    confidence = float(rag_payload.get("confidence_score", 0.0))
    sufficient = bool(rag_payload.get("sufficient_confidence", False))
    articles = rag_payload.get("articles", [])

    draft_answer = ""
    if sufficient and articles:
        grounded_resp: AIMessage = llm.invoke(local_messages)
        draft_answer = (grounded_resp.content or "").strip()
        if "INSUFFICIENT_KB_CONFIDENCE" in draft_answer:
            sufficient = False
            confidence = min(confidence, CONFIDENCE_THRESHOLD - 0.05)
            draft_answer = ""

    invoked = list(state.get("agents_invoked") or [])
    invoked.append("knowledge_resolver_agent")

    return {
        "rag_result": {
            "query": rag_payload.get("query", query),
            "retrieval_mode": rag_payload.get("retrieval_mode", "hybrid_semantic_lexical"),
            "confidence_score": round(confidence, 3),
            "threshold": CONFIDENCE_THRESHOLD,
            "sufficient_confidence": sufficient,
            "articles": [
                {
                    "article_id": a["article_id"],
                    "title": a["title"],
                    "tags": a["tags"],
                    "confidence_score": a["confidence_score"],
                    "content": a["content"],
                }
                for a in articles
            ],
            "draft_answer": draft_answer,
        },
        "agents_invoked": invoked,
    }
