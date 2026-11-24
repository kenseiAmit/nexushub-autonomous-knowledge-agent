"""Centralized LLM, Embeddings, and Path configuration for NexusHub."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Optional

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

SOLUTION_DIR: Path = Path(__file__).resolve().parents[1]

load_dotenv(SOLUTION_DIR / ".env")
load_dotenv()

_LLM_FACTORY_OVERRIDE: Optional[Callable[[str, float], Any]] = None


def set_llm_factory(factory: Optional[Callable[[str, float], Any]]) -> None:
    """Register or clear a custom LLM factory (used for deterministic air-gapped CI testing)."""
    global _LLM_FACTORY_OVERRIDE
    _LLM_FACTORY_OVERRIDE = factory


def resolve_openai_credentials() -> tuple[Optional[str], Optional[str]]:
    """Resolve OpenAI API key and optional custom base_url from environment variables."""
    api_key = os.getenv("OPENAI_API_KEY")
    base_url = os.getenv("OPENAI_BASE_URL") or os.getenv("OPENAI_API_BASE") or None
    return api_key, base_url


def get_llm(model: str = "gpt-4o-mini", temperature: float = 0.0) -> Any:
    """Instantiate ChatOpenAI (or active injected factory) for agent reasoning."""
    if _LLM_FACTORY_OVERRIDE is not None:
        return _LLM_FACTORY_OVERRIDE(model, temperature)

    api_key, base_url = resolve_openai_credentials()
    if not api_key:
        raise RuntimeError(
            "OPENAI_API_KEY is not set. Configure OPENAI_API_KEY in .env or register set_llm_factory() for offline tests."
        )
    kwargs: dict = {
        "model": os.getenv("NEXUSHUB_LLM_MODEL", model),
        "temperature": temperature,
        "api_key": api_key,
    }
    if base_url:
        kwargs["base_url"] = base_url
    return ChatOpenAI(**kwargs)


def get_embeddings(model: str = "text-embedding-3-small") -> OpenAIEmbeddings:
    """Instantiate OpenAIEmbeddings for hybrid semantic Knowledge Base retrieval."""
    api_key, base_url = resolve_openai_credentials()
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set; using lexical retrieval fallback.")
    kwargs: dict = {
        "model": os.getenv("NEXUSHUB_EMBEDDING_MODEL", model),
        "api_key": api_key,
    }
    if base_url:
        kwargs["base_url"] = base_url
    return OpenAIEmbeddings(**kwargs)
