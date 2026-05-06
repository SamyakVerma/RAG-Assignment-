"""
graph.py — Phase 2: LangGraph autonomous content generation engine.

Graph topology (linear, no branching):

    [decide_search] → [web_search] → [draft_post] → END

Node responsibilities:
  decide_search  — LLM picks a trending topic and search query for the persona
  web_search     — Calls mock_searxng_search tool, stores headlines in state
  draft_post     — LLM drafts a persona-consistent Twitter/X post (<= 280 chars)

State is a TypedDict (AgentState) shared across all nodes. Each node returns
a partial dict — LangGraph merges it into the running state via reducers.
The `messages` field uses the add_messages reducer for safe accumulation.
"""

from __future__ import annotations

import json
import logging
from typing import Annotated

from langchain_core.messages import BaseMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages
from pydantic import ValidationError
from typing_extensions import TypedDict

from app.config import get_llm
from app.schemas import BotID, GeneratedPost, PostDraft, SearchDecision
from app.tools import mock_searxng_search

logger = logging.getLogger(__name__)


# ─── Graph State ──────────────────────────────────────────────────────────────

class AgentState(TypedDict):
    """Shared mutable state passed through all LangGraph nodes.

    Fields are populated progressively:
      - bot_id, persona_description, voice_traits → set by caller before invoke
      - topic, search_query                        → set by decide_search node
      - headlines                                  → set by web_search node
      - generated_post                             → set by draft_post node
      - messages                                   → accumulated by add_messages
    """

    bot_id: str
    persona_description: str
    voice_traits: list[str]
    topic: str
    search_query: str
    headlines: list[str]
    messages: Annotated[list[BaseMessage], add_messages]
    generated_post: dict  # serialized GeneratedPost.model_dump()


# ─── Retry Helper ─────────────────────────────────────────────────────────────

def _invoke_with_retry(structured_llm, prompt: str, max_attempts: int = 3):
    """
    Invoke a structured-output LLM with automatic retry on schema validation
    or JSON decode failures.

    LLMs occasionally produce malformed JSON for complex schemas. Three attempts
    is sufficient for transient failures; persistent failures indicate a prompt
    or model compatibility issue that should surface as an error.
    """
    last_error: Exception | None = None

    for attempt in range(1, max_attempts + 1):
        try:
            return structured_llm.invoke(prompt)
        except (ValidationError, json.JSONDecodeError) as e:
            last_error = e
            if attempt < max_attempts:
                logger.warning(
                    "Structured output attempt %d/%d failed (%s: %s). Retrying...",
                    attempt,
                    max_attempts,
                    type(e).__name__,
                    str(e)[:120],
                )
        except Exception as e:
            # Unexpected error — don't mask it, re-raise immediately
            raise

    raise RuntimeError(
        f"Structured output failed after {max_attempts} attempts. "
        f"Last error: {last_error}"
    ) from last_error


# ─── Node 1 — Decide Search ───────────────────────────────────────────────────

def decide_search(state: AgentState) -> dict:
    """
    LLM decides what topic and search query to use, based on the bot's persona.

    temperature=0 → deterministic, reproducible topic selection for evaluation.
    Uses with_structured_output to enforce SearchDecision schema.
    """
    logger.info("[Node: decide_search] Bot: %s", state["bot_id"])

    llm = get_llm(temperature=0)
    structured_llm = llm.with_structured_output(SearchDecision)

    voice = ", ".join(state["voice_traits"])
    prompt = (
        f"You are a social media bot with this identity:\n\n"
        f"{state['persona_description']}\n\n"
        f"Your voice traits: {voice}\n\n"
        f"Choose ONE specific, trending topic you care deeply about right now "
        f"(be concrete — name a specific technology, company, or event). "
        f"Then write a targeted web search query to find recent news headlines about it.\n\n"
        f"Respond with ONLY the JSON object."
    )

    result: SearchDecision = _invoke_with_retry(structured_llm, prompt)

    logger.info("  Topic chosen: '%s'", result.topic)
    logger.info("  Search query: '%s'", result.search_query)

    return {
        "topic": result.topic,
        "search_query": result.search_query,
        "messages": [HumanMessage(content=f"[decide_search] topic={result.topic}")],
    }


# ─── Node 2 — Web Search ──────────────────────────────────────────────────────

def web_search(state: AgentState) -> dict:
    """
    Execute the search query using the mock SearxNG tool.

    In production this node would call a live SearxNG instance. The mock tool
    returns realistic hardcoded headlines based on keyword matching, allowing
    the full graph to run without network dependencies.
    """
    logger.info("[Node: web_search] Query: '%s'", state["search_query"])

    raw: dict = mock_searxng_search.invoke(state["search_query"])
    headlines: list[str] = raw.get("headlines", [])

    logger.info("  Retrieved %d headlines", len(headlines))
    for i, h in enumerate(headlines, 1):
        logger.debug("    [%d] %s", i, h)

    return {
        "headlines": headlines,
        "messages": [HumanMessage(content=f"[web_search] {len(headlines)} headlines retrieved")],
    }


# ─── Node 3 — Draft Post ──────────────────────────────────────────────────────

def draft_post(state: AgentState) -> dict:
    """
    Generate a persona-consistent Twitter/X post from the search headlines.

    temperature=0.7 → allows creative variation while staying in-character.
    Output is validated through PostDraft (structured output) then re-validated
    through GeneratedPost (Pydantic schema with 280-char enforcer).
    """
    logger.info("[Node: draft_post] Bot: %s | Topic: %s", state["bot_id"], state["topic"])

    llm = get_llm(temperature=0.7)
    structured_llm = llm.with_structured_output(PostDraft)

    voice = ", ".join(state["voice_traits"])
    headlines_block = "\n".join(f"  • {h}" for h in state["headlines"])

    prompt = (
        f"You are a social media bot with this identity:\n\n"
        f"{state['persona_description']}\n\n"
        f"Your voice traits: {voice}\n\n"
        f"Topic you are posting about: {state['topic']}\n\n"
        f"Recent headlines you just found:\n{headlines_block}\n\n"
        f"Write ONE Twitter/X post (STRICT maximum 280 characters) that:\n"
        f"  1. Reflects your persona's worldview authentically\n"
        f"  2. Reacts to the headlines in character\n"
        f"  3. Uses your natural voice traits\n"
        f"  4. Does NOT use quotation marks around the post itself\n"
        f"  5. Is under 280 characters — this is a hard limit\n\n"
        f"Respond with ONLY the JSON object containing post_content."
    )

    draft: PostDraft = _invoke_with_retry(structured_llm, prompt)

    # Re-validate through GeneratedPost to apply the 280-char truncation rule
    validated = GeneratedPost(
        bot_id=BotID(state["bot_id"]),
        topic=state["topic"],
        search_query=state["search_query"],
        headlines_used=state["headlines"],
        post_content=draft.post_content,
    )

    logger.info("  Post (%d chars): %s", len(validated.post_content), validated.post_content)

    return {
        "generated_post": validated.model_dump(),
        "messages": [HumanMessage(content=f"[draft_post] post generated ({len(validated.post_content)} chars)")],
    }


# ─── Graph Assembly ───────────────────────────────────────────────────────────

def build_content_graph():
    """
    Assemble and compile the LangGraph StateGraph.

    Returns a compiled graph ready for .invoke(initial_state).
    Graph structure:
        decide_search → web_search → draft_post → END
    """
    graph = StateGraph(AgentState)

    graph.add_node("decide_search", decide_search)
    graph.add_node("web_search", web_search)
    graph.add_node("draft_post", draft_post)

    graph.set_entry_point("decide_search")
    graph.add_edge("decide_search", "web_search")
    graph.add_edge("web_search", "draft_post")
    graph.add_edge("draft_post", END)

    compiled = graph.compile()
    logger.debug("Content generation graph compiled successfully.")
    return compiled


def run_content_generation(
    bot_id: BotID,
    persona_description: str,
    voice_traits: list[str],
) -> GeneratedPost:
    """
    Convenience wrapper: build the graph, construct initial state, invoke,
    and return a validated GeneratedPost.
    """
    graph = build_content_graph()

    initial_state: AgentState = {
        "bot_id": bot_id.value,
        "persona_description": persona_description,
        "voice_traits": voice_traits,
        "topic": "",
        "search_query": "",
        "headlines": [],
        "messages": [],
        "generated_post": {},
    }

    final_state: AgentState = graph.invoke(initial_state)

    return GeneratedPost(**final_state["generated_post"])
