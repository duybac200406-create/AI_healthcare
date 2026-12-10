"""Is a token a well-formed Vietnamese syllable (with or without diacritics)?

Used by the teen-code normalizer: a chat abbreviation is only expanded when it
cannot be a real Vietnamese syllable ("ko", "dc", "bs", "j"), so real words
such as "hông" (hip), "đâu" (where) or "ý" are never rewritten.

The check is deliberately permissive (it accepts some shapes that are not real
words): accepting too much only means fewer expansions, never a wrong one.
Rules: onset + 1-3 vowels + optional final consonant, with the standard
spelling constraints k/c, gh/g, ngh/ng and qu.
"""

from __future__ import annotations

import re
import unicodedata

_TONE_MARKS = {"̀", "́", "̃", "̉", "̣"}  # huyền sắc ngã hỏi nặng

_SHAPE = re.compile(
    r"^(?P<onset>ngh|ng|nh|ch|gh|gi|kh|ph|qu|th|tr|[bcdđghklmnprstvx])?"
    r"(?P<vowels>[aăâeêioôơuưy]{1,3})"
    r"(?P<coda>ng|nh|ch|[cmnpt])?$"
)
_FRONT = set("eêiy")


def _strip_tone(token: str) -> str:
    decomposed = unicodedata.normalize("NFD", token.casefold())
    kept = "".join(c for c in decomposed if c not in _TONE_MARKS)
    return unicodedata.normalize("NFC", kept)


def is_vietnamese_syllable(token: str) -> bool:
    """True when ``token`` has the shape of one Vietnamese syllable."""
    if not isinstance(token, str) or not token:
        return False
    base = _strip_tone(token)
    match = _SHAPE.match(base)
    if match is None:
        return False
    onset = match.group("onset") or ""
    vowels = match.group("vowels")
    first = vowels[0]
    if onset == "k" and first not in _FRONT:
        return False  # "ko", "ka": Vietnamese writes "co", "ca"
    if onset == "c" and first in _FRONT:
        return False  # "ce", "ci": Vietnamese writes "ke", "ki"
    if onset in {"gh", "ngh"} and first not in _FRONT:
        return False
    if onset in {"g", "ng"} and first in "eê":
        return False  # "ge", "nge": Vietnamese writes "ghe", "nghe"
    coda = match.group("coda") or ""
    if coda in {"ch", "nh"} and vowels[-1] not in "aêiy":
        return False  # -ach, -êch, -ich, -uych / -anh, -ênh, -inh, -uynh
    return True
