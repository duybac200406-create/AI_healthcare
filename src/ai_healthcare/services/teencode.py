"""Expand Vietnamese chat abbreviations for the deterministic layers only.

Contract (user decision 2026-12-10):
- The user's original text is what the LLM agents read and what quotes are
  checked against. The normalized text only feeds keyword layers (red-flag,
  self-harm screen), which then take the HIGHER result of original and
  normalized, so normalization can add a detection but never remove one.
- A token is rewritten only when it cannot be a Vietnamese syllable (or is in
  the reviewed SYLLABLE_SHAPED list), so real words never change.
"""

from __future__ import annotations

import re

from ai_healthcare.services.teencode_lexicon import ABBREVIATIONS, COLLAPSE_TARGETS, SYLLABLE_SHAPED
from ai_healthcare.services.vi_syllable import is_vietnamese_syllable

_TOKEN = re.compile(r"[^\W\d_]+", re.UNICODE)
_REPEAT = re.compile(r"([^\W\d_])\1{2,}", re.UNICODE)  # 3+ same letters: "đauuu", not "app"


def _expand(token: str) -> str | None:
    lower = token.casefold()
    if lower in SYLLABLE_SHAPED:
        return SYLLABLE_SHAPED[lower]
    if is_vietnamese_syllable(lower):
        return None
    if lower in ABBREVIATIONS:
        return ABBREVIATIONS[lower]
    # Stretched words: "đauuuu", "xỉuuu", "khummm", only into COLLAPSE_TARGETS
    # or SYLLABLE_SHAPED; never looked up as an abbreviation ("kkk" is
    # laughter, not "k" = "không").
    collapsed = _REPEAT.sub(r"\1", lower)
    if collapsed != lower:
        if collapsed in SYLLABLE_SHAPED:
            return SYLLABLE_SHAPED[collapsed]
        if collapsed in COLLAPSE_TARGETS:
            return collapsed
    return None


def normalize_teencode(text: str) -> str:
    """Return ``text`` with chat abbreviations expanded (other text unchanged)."""
    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    def replace(match: re.Match[str]) -> str:
        expanded = _expand(match.group(0))
        return match.group(0) if expanded is None else expanded

    return _TOKEN.sub(replace, text)
