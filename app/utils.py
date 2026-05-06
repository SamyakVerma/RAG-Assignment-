"""
utils.py — Logging infrastructure and shared utilities.

Provides:
  get_logger()       — Configured Python logger (console + level from env)
  log_phase_result() — Append structured phase results to logs/execution_logs.md
  format_separator() — Visual section dividers for console output
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any

from app.config import get_log_level

# Absolute path to the logs directory (relative to this file's location)
_LOGS_DIR = Path(__file__).parent.parent / "logs"
_LOG_FILE = _LOGS_DIR / "execution_logs.md"

# Track which loggers have been configured to avoid duplicate handlers
_configured_loggers: set[str] = set()


def get_logger(name: str) -> logging.Logger:
    """
    Return a named logger configured with:
      - StreamHandler to stdout
      - Log level from LOG_LEVEL env var (default INFO)
      - Consistent timestamp + name + level format

    Calling get_logger with the same name twice returns the same logger
    without adding duplicate handlers.
    """
    logger = logging.getLogger(name)

    if name not in _configured_loggers:
        level = get_log_level()
        logger.setLevel(level)

        handler = logging.StreamHandler()
        handler.setLevel(level)
        handler.setFormatter(
            logging.Formatter(
                fmt="%(asctime)s  [%(name)-20s]  %(levelname)-8s  %(message)s",
                datefmt="%H:%M:%S",
            )
        )
        logger.addHandler(handler)

        # Prevent log records from propagating to the root logger
        # (avoids duplicate output when root logger is also configured)
        logger.propagate = False

        _configured_loggers.add(name)

    return logger


def log_phase_result(phase_name: str, data: Any) -> None:
    """
    Append a structured result block to logs/execution_logs.md.

    Each call writes a level-2 heading with the phase name and timestamp,
    followed by a fenced JSON code block. This format renders cleanly in
    GitHub Markdown and is also machine-parseable.

    Args:
        phase_name: Human-readable phase label (e.g. "Phase 1 — Persona Routing")
        data:       Any JSON-serializable value (dict, list, Pydantic model, etc.)
    """
    _LOGS_DIR.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # Serialize to JSON — handle Pydantic models and enums gracefully
    try:
        json_str = json.dumps(data, indent=2, default=_json_fallback)
    except (TypeError, ValueError) as e:
        json_str = json.dumps({"error": f"Serialization failed: {e}", "raw": str(data)}, indent=2)

    entry = (
        f"\n## {phase_name}\n"
        f"*{timestamp}*\n\n"
        f"```json\n{json_str}\n```\n"
        f"\n---\n"
    )

    with open(_LOG_FILE, "a", encoding="utf-8") as f:
        f.write(entry)


def _json_fallback(obj: Any) -> Any:
    """Custom JSON serializer for types json.dumps can't handle natively."""
    # Pydantic v2 models
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    # Enums
    if hasattr(obj, "value"):
        return obj.value
    return str(obj)


def format_separator(title: str, width: int = 60) -> str:
    """Return a console-friendly section header string."""
    bar = "=" * width
    return f"\n{bar}\n  {title}\n{bar}"


def init_log_file() -> None:
    """
    Create or overwrite logs/execution_logs.md with a fresh header.
    Called once at startup by main.py so each run produces a clean log.
    """
    _LOGS_DIR.mkdir(parents=True, exist_ok=True)

    header = (
        "# AI Cognitive Loop — Execution Logs\n\n"
        f"Run started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n"
        "---\n"
    )

    with open(_LOG_FILE, "w", encoding="utf-8") as f:
        f.write(header)
