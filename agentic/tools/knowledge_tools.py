"""RAG Knowledge Base retrieval tool with hybrid semantic + lexical confidence scoring."""

from __future__ import annotations

import hashlib
import math
import re
from typing import Any, Dict, List, Tuple

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from agentic import get_embeddings
from agentic.tools.db_manager import get_nexushub_db_path, nexushub_session
from data.models import nexushub

CONFIDENCE_THRESHOLD: float = 0.55

_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "can", "do", "does",
    "for", "from", "get", "got", "had", "has", "have", "help", "how", "i", "if",
    "in", "into", "is", "it", "its", "keep", "keeps", "me", "my", "need", "not",
    "of", "on", "open", "or", "our", "please", "so", "some", "tell", "that", "the",
    "their", "them", "there", "these", "they", "this", "to", "us", "want", "was",
    "we", "what", "when", "whenever", "where", "which", "who", "why", "will",
    "with", "would", "you", "your", "metropass", "account", "app", "fix",
}

# In-memory embedding cache keyed by (db_path_str, article_id, content_hash)
_ARTICLE_EMBEDDING_CACHE: Dict[Tuple[str, str, str], List[float]] = {}


def _tokenize(text: str) -> List[str]:
    tokens = re.findall(r"[a-z0-9]{2,}", (text or "").lower())
    out: List[str] = []
    for tok in tokens:
        if tok in _STOPWORDS:
            continue
        # Light suffix normalization so 'cancelation'/'cancelled'/'canceling' align cleanly
        if tok.startswith("cancel"):
            tok = "cancel"
        elif tok.startswith("reserv"):
            tok = "reserve"
        elif tok.startswith("subscri"):
            tok = "subscription"
        elif tok.startswith("upgrad"):
            tok = "upgrade"
        elif tok.startswith("downgrad"):
            tok = "downgrade"
        elif tok.startswith("block") or tok.startswith("unblock"):
            tok = "blocked"
        elif tok.startswith("crash") or tok.startswith("freez"):
            tok = "crash"
        elif tok.startswith("refund"):
            tok = "refund"
        elif tok.startswith("charg") or tok.startswith("bill"):
            tok = "billing"
        elif tok.startswith("log") and tok in {"login", "logged", "logging"}:
            tok = "login"
        out.append(tok)
    return out


def _cosine_similarity(vec_a: List[float], vec_b: List[float]) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return max(0.0, dot / (norm_a * norm_b))


def _lexical_score(query: str, title: str, tags: str, content: str) -> float:
    q_tokens = set(_tokenize(query))
    if not q_tokens:
        return 0.0
    title_tokens = set(_tokenize(title))
    tag_tokens = set(_tokenize(tags))
    body_tokens = set(_tokenize(content))

    title_hits = len(q_tokens & title_tokens) / len(q_tokens)
    tag_hits = len(q_tokens & tag_tokens) / len(q_tokens)
    body_hits = len(q_tokens & body_tokens) / len(q_tokens)

    weighted = 0.40 * title_hits + 0.35 * tag_hits + 0.25 * body_hits
    return min(1.0, weighted * 1.35)


def search_knowledge_base_fn(
    query: str,
    account_id: str = "metropass",
    top_k: int = 3,
) -> Dict[str, Any]:
    """Retrieve top-k MetroPass Knowledge Base articles with calibrated confidence score."""
    if not query or not query.strip():
        return {
            "success": False,
            "query": query,
            "articles": [],
            "confidence_score": 0.0,
            "sufficient_confidence": False,
            "threshold": CONFIDENCE_THRESHOLD,
            "error": "Search query cannot be empty.",
        }

    db_key = str(get_nexushub_db_path())
    with nexushub_session() as session:
        rows = (
            session.query(nexushub.Knowledge)
            .filter_by(account_id=account_id)
            .all()
        )
        articles_data = [
            {
                "article_id": r.article_id,
                "title": r.title,
                "content": r.content,
                "tags": r.tags or "",
            }
            for r in rows
        ]

    if not articles_data:
        return {
            "success": True,
            "query": query,
            "articles": [],
            "confidence_score": 0.0,
            "sufficient_confidence": False,
            "threshold": CONFIDENCE_THRESHOLD,
            "retrieval_mode": "empty_kb",
        }

    # Compute dense embeddings (with automatic fallback to lexical if offline)
    retrieval_mode = "hybrid_semantic_lexical"
    query_vec: List[float] = []
    article_vecs: Dict[str, List[float]] = {}

    try:
        embedder = get_embeddings()
        missing_texts: List[str] = []
        missing_keys: List[Tuple[str, str, str]] = []

        for art in articles_data:
            doc_text = f"{art['title']} | Tags: {art['tags']} | {art['content']}"
            digest = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()[:16]
            cache_key = (db_key, art["article_id"], digest)
            if cache_key not in _ARTICLE_EMBEDDING_CACHE:
                missing_keys.append(cache_key)
                missing_texts.append(doc_text)

        if missing_texts:
            computed_vecs = embedder.embed_documents(missing_texts)
            for k, v in zip(missing_keys, computed_vecs):
                _ARTICLE_EMBEDDING_CACHE[k] = v

        for art in articles_data:
            doc_text = f"{art['title']} | Tags: {art['tags']} | {art['content']}"
            digest = hashlib.sha256(doc_text.encode("utf-8")).hexdigest()[:16]
            article_vecs[art["article_id"]] = _ARTICLE_EMBEDDING_CACHE[
                (db_key, art["article_id"], digest)
            ]

        query_vec = embedder.embed_query(query)
    except Exception:
        retrieval_mode = "lexical_fallback"

    scored_articles: List[Dict[str, Any]] = []
    for art in articles_data:
        lex_sim = _lexical_score(query, art["title"], art["tags"], art["content"])
        if retrieval_mode == "hybrid_semantic_lexical" and query_vec:
            sem_sim = _cosine_similarity(query_vec, article_vecs.get(art["article_id"], []))
            raw_hybrid = 0.75 * sem_sim + 0.25 * lex_sim
            calibrated = min(1.0, max(0.0, (raw_hybrid - 0.14) / 0.48))
        else:
            sem_sim = 0.0
            calibrated = min(1.0, max(0.0, lex_sim * 1.15))

        scored_articles.append(
            {
                "article_id": art["article_id"],
                "title": art["title"],
                "tags": art["tags"],
                "content": art["content"],
                "semantic_similarity": round(sem_sim, 3),
                "lexical_similarity": round(lex_sim, 3),
                "confidence_score": round(calibrated, 3),
            }
        )

    scored_articles.sort(key=lambda item: item["confidence_score"], reverse=True)
    top_matches = scored_articles[: max(1, top_k)]
    best_score = top_matches[0]["confidence_score"] if top_matches else 0.0

    return {
        "success": True,
        "query": query,
        "retrieval_mode": retrieval_mode,
        "confidence_score": best_score,
        "sufficient_confidence": best_score >= CONFIDENCE_THRESHOLD,
        "threshold": CONFIDENCE_THRESHOLD,
        "articles": top_matches,
    }


class SearchKnowledgeInput(BaseModel):
    query: str = Field(
        ...,
        description="Natural language question or issue summary to search in the MetroPass Knowledge Base.",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=6,
        description="Number of top matching articles to retrieve.",
    )


@tool("search_knowledge_base", args_schema=SearchKnowledgeInput)
def search_knowledge_base(query: str, top_k: int = 3) -> Dict[str, Any]:
    """Search the NexusHub MetroPass Knowledge Base using RAG and return matched articles with a confidence score."""
    return search_knowledge_base_fn(query=query, account_id="metropass", top_k=top_k)
