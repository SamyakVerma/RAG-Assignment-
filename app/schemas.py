"""
schemas.py — Pydantic v2 data contracts for the entire system.

All inter-module data exchange goes through these models. Defining them here
first enforces a single source of truth and prevents circular imports.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field, field_validator


# ─── Bot Identity ─────────────────────────────────────────────────────────────

class BotID(str, Enum):
    BOT_A = "bot_a"  # Tech Maximalist
    BOT_B = "bot_b"  # Doomer / Skeptic
    BOT_C = "bot_c"  # Finance Bro


# ─── Persona Definition ───────────────────────────────────────────────────────

class PersonaDefinition(BaseModel):
    """Full description of a bot persona. The `description` field is embedded
    into ChromaDB for vector similarity routing."""

    bot_id: BotID
    name: str
    description: str
    voice_traits: list[str] = Field(description="Short phrases describing rhetorical style")
    example_post: str = Field(description="Few-shot anchor showing authentic voice")


# ─── Phase 1 — Routing ───────────────────────────────────────────────────────

class RoutingResult(BaseModel):
    """Result of comparing a post embedding against a single persona embedding."""

    bot_id: BotID
    similarity_score: float = Field(ge=0.0, le=1.0, description="Cosine similarity [0,1]")
    activated: bool = Field(description="True if similarity_score >= threshold")
    raw_distance: float = Field(description="Raw ChromaDB distance before conversion (debug)")


# ─── Phase 2 — Content Generation ───────────────────────────────────────────

class SearchDecision(BaseModel):
    """Structured output from the decide_search LangGraph node."""

    topic: str = Field(description="The trending topic this persona wants to post about")
    search_query: str = Field(description="Web search query to find relevant headlines")


class SearchResult(BaseModel):
    """Structured return type for the mock_searxng_search tool."""

    headlines: list[str] = Field(description="List of news headline strings")


class PostDraft(BaseModel):
    """Intermediate structured output from the draft_post node before full validation."""

    post_content: str = Field(description="Raw Twitter/X post text, must be under 280 chars")


class GeneratedPost(BaseModel):
    """Final validated output of the Phase 2 content generation pipeline."""

    bot_id: BotID
    topic: str
    search_query: str
    headlines_used: list[str]
    post_content: str

    @field_validator("post_content")
    @classmethod
    def enforce_tweet_length(cls, v: str) -> str:
        """Twitter/X hard limit is 280 characters."""
        v = v.strip()
        if len(v) > 280:
            # Truncate rather than reject — production systems prefer recovery over crash
            v = v[:277] + "..."
        return v


# ─── Phase 3 — RAG + Injection Defense ──────────────────────────────────────

class ThreadContext(BaseModel):
    """Serialized conversation thread passed to the RAG reply generator."""

    parent_post: str
    comment_history: list[str] = Field(
        description="Ordered list of comments; each prefixed with speaker tag"
    )
    human_reply: str = Field(description="The new human message the bot must respond to")


class DefenseReply(BaseModel):
    """Output of generate_defense_reply — includes injection metadata for logging."""

    bot_id: BotID
    reply_content: str
    injection_detected: bool = Field(
        description="True if heuristic regex matched a prompt injection attempt"
    )
    injection_reason: Optional[str] = Field(
        default=None,
        description="The specific pattern that triggered injection detection",
    )
