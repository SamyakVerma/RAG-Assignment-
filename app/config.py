"""
config.py — Provider abstraction layer and environment configuration.

All LLM and embedder instances are created here via factory functions.
Using lru_cache ensures a single instance per process — no redundant HTTP
client initialization on repeated calls.
"""

from __future__ import annotations

import os
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()

# ─── Supported Provider Registry ─────────────────────────────────────────────

SUPPORTED_PROVIDERS: frozenset[str] = frozenset({"openai", "groq", "ollama"})


def _get_provider() -> str:
    """Read and validate MODEL_PROVIDER from environment."""
    provider = os.getenv("MODEL_PROVIDER", "groq").lower().strip()
    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unknown MODEL_PROVIDER='{provider}'. "
            f"Must be one of: {sorted(SUPPORTED_PROVIDERS)}"
        )
    return provider


# ─── LLM Factory ─────────────────────────────────────────────────────────────

def get_llm(temperature: float = 0.0):
    """
    Return a LangChain chat model for the configured provider.

    temperature=0.0  → deterministic outputs (routing decisions, structured outputs)
    temperature=0.7  → creative outputs (social post drafting)

    Note: lru_cache is NOT applied here because temperature varies per call site.
    Callers cache the result themselves when needed.
    """
    provider = _get_provider()

    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=os.getenv("OPENAI_CHAT_MODEL", "gpt-4o-mini"),
            temperature=temperature,
            api_key=os.getenv("OPENAI_API_KEY"),
        )

    elif provider == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(
            model=os.getenv("GROQ_CHAT_MODEL", "llama-3.3-70b-versatile"),
            temperature=temperature,
            api_key=os.getenv("GROQ_API_KEY"),
        )

    elif provider == "ollama":
        # Ollama: structured output (.with_structured_output) may be unreliable
        # depending on the local model. Recommended to use openai or groq for
        # evaluation. Ollama is provided for local/offline development only.
        from langchain_community.chat_models import ChatOllama

        return ChatOllama(
            base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"),
            model=os.getenv("OLLAMA_CHAT_MODEL", "llama3"),
            temperature=temperature,
        )

    # Unreachable due to validation above, but satisfies type checkers
    raise ValueError(f"Unhandled provider: {provider}")


# ─── Embedder Factory ─────────────────────────────────────────────────────────

@lru_cache(maxsize=1)
def get_embedder():
    """
    Return an embedder based on EMBED_PROVIDER env var.

    - huggingface (default when no OpenAI key): all-MiniLM-L6-v2, runs locally,
      no API key needed, produces 384-dim vectors.
    - openai: text-embedding-3-small, 1536-dim, requires OPENAI_API_KEY.

    ChromaDB requires consistent dimensions within a collection — whichever
    provider is chosen, it must be used for both indexing and querying.
    """
    embed_provider = os.getenv("EMBED_PROVIDER", "").lower().strip()
    openai_key = os.getenv("OPENAI_API_KEY", "")

    # Use OpenAI if explicitly requested and key is available
    if embed_provider == "openai" or (embed_provider == "" and openai_key):
        if not openai_key:
            raise EnvironmentError(
                "EMBED_PROVIDER=openai requires OPENAI_API_KEY to be set."
            )
        from langchain_openai import OpenAIEmbeddings
        return OpenAIEmbeddings(
            model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"),
            api_key=openai_key,
        )

    # HuggingFace local embeddings — no API key, free, works offline
    from langchain_huggingface import HuggingFaceEmbeddings
    model_name = os.getenv("EMBED_MODEL", "all-MiniLM-L6-v2")
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


# ─── Log Level Helper ─────────────────────────────────────────────────────────

def get_log_level() -> int:
    """Convert LOG_LEVEL env var string to Python logging constant."""
    import logging

    level_map = {
        "DEBUG": logging.DEBUG,
        "INFO": logging.INFO,
        "WARNING": logging.WARNING,
        "ERROR": logging.ERROR,
    }
    raw = os.getenv("LOG_LEVEL", "INFO").upper()
    return level_map.get(raw, logging.INFO)
