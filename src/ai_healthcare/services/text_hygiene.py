"""Small deterministic text clean-ups for model output shown to users."""

from __future__ import annotations

import re

_BRACKETED_IDS = re.compile(
    r"\s*[\(\[]\s*(?:evidence\s*)?E\d+(?:\s*[,;/]\s*(?:evidence\s*)?E\d+)*\s*[\)\]]",
    re.IGNORECASE,
)
_BARE_ID = re.compile(r"\b(?:evidence\s+)?E\d+\b", re.IGNORECASE)
_SPACES = re.compile(r"[ \t]{2,}")


def strip_evidence_markers(text: str) -> str:
    """Remove internal evidence ids such as "(E2, E4)" or "[E1]" from prose."""

    cleaned = _BRACKETED_IDS.sub("", text)
    cleaned = _BARE_ID.sub("", cleaned)
    cleaned = _SPACES.sub(" ", cleaned)
    return re.sub(r"\s+([?.!,;:])", r"\1", cleaned).strip()
