"""
tools.py — LangChain tools available to the LangGraph agent.

mock_searxng_search simulates a real SearxNG web search engine by returning
hardcoded but realistic headlines keyed on topic keywords. This isolates the
graph from live network calls during evaluation, while still exercising the
full tool-calling flow.
"""

from __future__ import annotations

import logging

from langchain_core.tools import tool

from app.schemas import SearchResult

logger = logging.getLogger(__name__)

# ─── Mock Headline Database ───────────────────────────────────────────────────
# Keys are topic keyword groups; values are realistic 2024-era headlines.
# Order matters: first match wins. More specific topics listed first.

_MOCK_HEADLINE_DB: list[tuple[list[str], list[str]]] = [
    (
        ["openai", "gpt", "chatgpt", "claude", "gemini", "anthropic", "llm", "model release"],
        [
            "OpenAI Releases GPT-5 Turbo: Benchmarks Shatter Prior Records on Reasoning Tasks",
            "Anthropic's Claude 4 Enters Public Beta — Multimodal Reasoning and 200K Context",
            "Google DeepMind Responds With Gemini Ultra 2.0 Announcement at I/O 2024",
            "The AI Model Arms Race Is Accelerating — Three Major Releases in One Week",
        ],
    ),
    (
        ["developer", "coding", "programmer", "software engineer", "junior dev", "copilot"],
        [
            "GitHub Copilot Passes 1.5 Million Paid Developers — Enterprise Adoption Surges",
            "Stack Overflow Survey: 47% of Developers Use AI Daily for Code Generation",
            "Junior Developer Hiring Down 28% at FAANG Companies in Q2 2024",
            "Study: AI Coding Assistants Increase Developer Throughput by 55% on Average",
        ],
    ),
    (
        ["crypto", "bitcoin", "ethereum", "web3", "blockchain", "defi"],
        [
            "Bitcoin Surges Past $95,000 — Spot ETF Inflows Hit Record $2.4B in Single Day",
            "Ethereum Layer-2 Ecosystem Reaches $50B Total Value Locked",
            "SEC Approves 11 Spot Bitcoin ETFs in Historic Decision — Markets Rally",
            "Crypto Market Cap Surpasses $3 Trillion for First Time Since 2021 Peak",
        ],
    ),
    (
        ["nvidia", "nvda", "ai chip", "gpu", "semiconductor", "h100", "blackwell"],
        [
            "NVIDIA Hits $3.5T Market Cap — H200 Demand Exceeds Supply by 10x",
            "NVIDIA Blackwell GPUs Ship to Microsoft, Google, Amazon — AI Infra Buildout Accelerates",
            "AMD Challenges NVIDIA With MI350 — Analysts Say NVDA Moat Remains Intact",
            "NVDA Stock Up 220% YTD as AI Infrastructure Super-Cycle Enters Phase Two",
        ],
    ),
    (
        ["microsoft", "msft", "azure", "copilot", "bing"],
        [
            "Microsoft Azure OpenAI Revenue Grows 300% YoY — Satya Nadella 'AI Is the New OS'",
            "Microsoft 365 Copilot Reaches 50 Million Enterprise Users in 18 Months",
            "Microsoft Teams Up with OpenAI for $10B Additional Investment at $157B Valuation",
        ],
    ),
    (
        ["tesla", "elon", "musk", "spacex", "starship", "x.com", "twitter"],
        [
            "Tesla FSD v13 Achieves Zero Driver Interventions in 10,000-Mile Cross-Country Test",
            "SpaceX Starship Successfully Completes First Orbital Mission — Musk Calls It 'Step One'",
            "Elon Musk's xAI Raises $6B Series B — Grok 2 Launches to Challenge GPT-4",
            "Tesla Stock Surges 40% After Robotaxi Event — Analysts Divided on Valuation",
        ],
    ),
    (
        ["regulation", "eu ai act", "congress", "government", "policy", "law", "ban"],
        [
            "EU AI Act Full Enforcement Begins: Fines Up to €35M or 7% of Global Revenue",
            "US Senate Passes First Federal AI Oversight Bill — Industry Groups Push Back",
            "Geoffrey Hinton Testifies Before Congress: 'AI Existential Risk Is Real and Near'",
            "G7 Nations Agree on AI Frontier Safety Framework — China and Russia Absent",
        ],
    ),
    (
        ["recession", "economy", "fed", "interest rate", "inflation", "cpi", "gdp"],
        [
            "Fed Holds Rates at 5.25% — Powell Says 'Soft Landing Remains Base Case'",
            "US CPI Falls to 2.3% — Markets Price In Three Rate Cuts for 2025",
            "Goldman Sachs Lowers Recession Probability to 15% Citing Labor Market Resilience",
            "US GDP Growth Revised Up to 3.1% in Q3 2024 — Consumer Spending Drives Beat",
        ],
    ),
    (
        ["market", "stocks", "s&p", "nasdaq", "ipo", "earnings", "wall street", "invest"],
        [
            "S&P 500 Hits All-Time High of 5,850 — AI and Tech Stocks Lead the Rally",
            "Sequoia Capital Raises $10B AI-Focused Fund — Largest in Firm History",
            "Venture Capital Flows $75B into AI Startups in H1 2024 — Record Pace",
            "Microsoft, Alphabet, Meta Earnings Beat Estimates — AI Revenue Becoming Material",
        ],
    ),
    (
        ["job", "employment", "layoff", "worker", "labor", "automation", "unemployment"],
        [
            "Tech Sector Layoffs Hit 180,000 in 2024 — AI Cited in 62% of Restructurings",
            "WEF Report: AI and Automation to Displace 85 Million Jobs, Create 97 Million by 2025",
            "SAG-AFTRA Reaches Deal on AI Protections — Largest Labor AI Agreement to Date",
            "Universal Basic Income Pilots Expand Globally Amid Growing Automation Concerns",
        ],
    ),
    (
        ["privacy", "surveillance", "data", "tracking", "meta", "social media"],
        [
            "Meta Faces €1.3B GDPR Fine — EU Regulator Targets AI Training Data Scraping",
            "FTC Sues Data Broker for Selling Real-Time Location Data Without Consent",
            "Apple Expands App Tracking Transparency to Third-Party SDK Level",
            "TikTok Data Sharing Investigation: US User Data Accessed from Beijing 8x in 2024",
        ],
    ),
]

_FALLBACK_HEADLINES = [
    "AI Continues to Dominate Technology Headlines Globally in 2024",
    "Tech Industry Faces Simultaneous Regulatory Pressure Across Three Continents",
    "Venture Capital Flows Heavily into AI Infrastructure and Foundation Model Startups",
    "Generational Shift: Digital Natives Now Majority of Global Workforce",
]


# ─── Tool Definition ──────────────────────────────────────────────────────────

@tool
def mock_searxng_search(query: str) -> dict:
    """
    Search the web for recent news headlines relevant to the given query.

    This is a mock of the SearxNG open-source metasearch engine. In production,
    this would call a live SearxNG instance at a configured URL. For evaluation,
    it returns realistic hardcoded headlines based on keyword matching.

    Args:
        query: A natural-language or keyword search query.

    Returns:
        A dict with key 'headlines' containing a list of headline strings.
    """
    query_lower = query.lower()
    logger.info("Mock search query: '%s'", query)

    for keywords, headlines in _MOCK_HEADLINE_DB:
        if any(kw in query_lower for kw in keywords):
            logger.debug("  Matched keyword group: %s", keywords[:3])
            result = SearchResult(headlines=headlines)
            return result.model_dump()

    # No keyword match — return generic fallback
    logger.debug("  No keyword match — using fallback headlines")
    return SearchResult(headlines=_FALLBACK_HEADLINES).model_dump()
