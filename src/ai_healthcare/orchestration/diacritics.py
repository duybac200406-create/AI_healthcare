"""Detect Vietnamese typed without diacritics.

Contract: data/evaluation/medical_rag_unaccented_contract_v1.json (variant V2).
On dev, qwen3:8b mistranslated unaccented questions into other conditions, and
the wrong pages still passed the score threshold. The Medical RAG agent
therefore asks the user to rewrite such a message with diacritics instead of
searching with an unreliable translation.
"""

from __future__ import annotations

import re
import unicodedata

_WORD = re.compile(r"[^\W\d_]+", re.UNICODE)
_MIN_WORDS = 2
_MIN_SYLLABLE_SHARE = 0.80

# Shape of a Vietnamese syllable once diacritics are removed: optional onset,
# one to three vowels, optional final consonant. Most English words do not fit
# ("what", "symptoms", "asthma", "blood"); the chat abbreviation "ko" does.
_SYLLABLE = re.compile(
    r"^(ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdghklmnprstvx])?"
    r"[aeiouy]{1,3}"
    r"(ng|nh|ch|[cmnpt])?$"
)

# Vietnamese chat abbreviations that do not have a syllable shape.
_CHAT_ABBREVIATIONS = frozenset({"dc", "j", "k", "bt", "ns", "vs", "r", "z", "kq", "bs", "bv"})


def has_vietnamese_diacritics(text: str) -> bool:
    if "đ" in text or "Đ" in text:
        return True
    return any(unicodedata.combining(c) for c in unicodedata.normalize("NFD", text))


def is_unaccented_vietnamese(text: str) -> bool:
    """True for Vietnamese written without any diacritics."""
    if not isinstance(text, str) or has_vietnamese_diacritics(text):
        return False
    words = [w.casefold() for w in _WORD.findall(text)]
    if len(words) < _MIN_WORDS:
        return False
    share = sum(bool(_SYLLABLE.match(w)) or w in _CHAT_ABBREVIATIONS for w in words) / len(words)
    return share >= _MIN_SYLLABLE_SHARE

