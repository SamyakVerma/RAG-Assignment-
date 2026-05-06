"""
routing.py — Phase 1: Vector-based persona routing via ChromaDB.

Architecture:
  1. On first call, persona descriptions are embedded and upserted into a
     ChromaDB in-memory collection configured for cosine distance.
  2. Incoming posts are embedded and queried against all persona vectors.
  3. ChromaDB cosine distances are converted to similarities, clamped to [0,1],
     and compared against the threshold to produce RoutingResult objects.

ChromaDB distance note:
  With hnsw:space="cosine", ChromaDB returns distances in [0.0, 1.0] where
  0.0 = identical vectors and 1.0 = maximally dissimilar.
  Conversion: similarity = 1.0 - distance
  A threshold of 0.85 means we only activate bots whose similarity >= 0.85.
"""

from __future__ import annotations

import logging

import chromadb

from app.embeddings import embed_text, embed_texts
from app.personas import all_personas
from app.schemas import BotID, RoutingResult

logger = logging.getLogger(__name__)

# ─── Module-level state (lazy-initialized) ───────────────────────────────────

_collection: chromadb.Collection | None = None
_client: chromadb.Client | None = None

COLLECTION_NAME = "persona_embeddings"


def _initialize_vector_store() -> None:
    """
    Embed all persona descriptions and load them into a ChromaDB in-memory
    collection. Called exactly once per process on the first routing request.
    """
    global _collection, _client

    logger.info("Initializing ChromaDB in-memory vector store...")
    _client = chromadb.Client()

    # cosine space: distances returned in [0,1] instead of L2 default
    _collection = _client.create_collection(
        name=COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )

    personas = all_personas()
    texts = [p.description for p in personas]
    ids = [p.bot_id.value for p in personas]
    metadatas = [{"name": p.name, "bot_id": p.bot_id.value} for p in personas]

    # Batch-embed all persona descriptions in a single API call
    embeddings = embed_texts(texts)

    _collection.upsert(
        ids=ids,
        embeddings=embeddings,
        metadatas=metadatas,
    )

    logger.info(
        "Vector store ready. Indexed %d personas: %s",
        len(personas),
        [p.name for p in personas],
    )


def _ensure_initialized() -> None:
    """Lazy initializer guard — idempotent."""
    if _collection is None:
        _initialize_vector_store()


# ─── Public API ──────────────────────────────────────────────────────────────

def route_post_to_bots(
    post_content: str,
    threshold: float = 0.85,
) -> list[RoutingResult]:
    """
    Embed `post_content` and find which bot personas it matches via cosine
    similarity. Returns all 3 results sorted by similarity (desc), with
    `activated=True` only for bots above `threshold`.

    Args:
        post_content: The incoming social post or text to route.
        threshold:    Cosine similarity cutoff [0,1]. Default 0.85 is
                      deliberately high — we want strong semantic alignment
                      before a bot activates.

    Returns:
        List of RoutingResult (length == number of personas), sorted desc.
    """
    _ensure_initialized()

    logger.info("Routing post: '%s...'", post_content[:60])

    query_embedding = list(embed_text(post_content))

    raw = _collection.query(  # type: ignore[union-attr]
        query_embeddings=[query_embedding],
        n_results=3,
        include=["distances", "metadatas"],
    )

    results: list[RoutingResult] = []
    ids: list[str] = raw["ids"][0]
    distances: list[float] = raw["distances"][0]

    for bot_id_str, distance in zip(ids, distances):
        # Clamp to [0,1] to guard against floating-point edge cases
        distance = max(0.0, min(1.0, float(distance)))
        similarity = max(0.0, min(1.0, 1.0 - distance))

        bot_id = BotID(bot_id_str)
        activated = similarity >= threshold

        logger.debug(
            "  %s | distance=%.4f | similarity=%.4f | %s",
            bot_id_str,
            distance,
            similarity,
            "ACTIVATED" if activated else "below threshold",
        )

        results.append(
            RoutingResult(
                bot_id=bot_id,
                similarity_score=round(similarity, 4),
                activated=activated,
                raw_distance=round(distance, 4),
            )
        )

    # Sort descending by similarity for display / log readability
    results.sort(key=lambda r: r.similarity_score, reverse=True)
    return results


def reset_vector_store() -> None:
    """
    Tear down the in-memory vector store. Used in tests to get a clean slate
    between test cases without restarting the process.
    """
    global _collection, _client
    if _client is not None:
        try:
            _client.delete_collection(COLLECTION_NAME)
        except Exception:
            pass
    _collection = None
    _client = None
    logger.debug("Vector store reset.")
