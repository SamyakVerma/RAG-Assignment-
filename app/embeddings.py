"""
embeddings.py — Thin, cached wrappers around the configured embedder.

This module is intentionally minimal. Its only responsibility is to call the
embedder and return raw float vectors. All downstream logic (cosine math,
vector storage) lives in routing.py.

Caching strategy:
- embed_text uses lru_cache on the text string. Since persona descriptions
  are fixed constants, they are only embedded once per process, even across
  multiple routing calls.
- embed_texts bypasses the cache for batch operations (lists are not hashable).
"""

from __future__ import annotations

from functools import lru_cache

from app.config import get_embedder


@lru_cache(maxsize=128)
def embed_text(text: str) -> tuple[float, ...]:
    """
    Embed a single string and return as a tuple (hashable, cache-safe).

    Callers that need a list[float] should call: list(embed_text(text))
    """
    embedder = get_embedder()
    vector = embedder.embed_query(text)
    return tuple(vector)


def embed_texts(texts: list[str]) -> list[list[float]]:
    """
    Batch-embed a list of strings.

    Uses embed_documents for efficiency (single API call). Falls back to
    individual embed_text calls only if texts is a single item, leveraging
    the cache for repeated lookups.
    """
    if not texts:
        return []

    if len(texts) == 1:
        # Leverage the per-string cache for single items
        return [list(embed_text(texts[0]))]

    embedder = get_embedder()
    return embedder.embed_documents(texts)
