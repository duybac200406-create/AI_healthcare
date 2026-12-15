"""Deterministic body-site cue: does the user's text place a complaint in the eye?

Live probe 2026-12-11: "Mắt tôi bị đỏ, ngứa, chảy nước mắt" anchored the
bare word "ngứa" to the skin page "Itching", and the OTC block offered a skin
lotion (calamine) for an eye complaint. Words that contain "mắt" without
meaning the eye are excluded: "mắt cá" (ankle), "hoa mắt" (dizziness),
"trước mắt" (for now), "mắt xích" (link).

``eye_only`` is the cue the rewrites use: the eye is named and no other body
site is (snapshot 2026-12-11: "mắt vàng, người gãi ... ngứa" is itchy skin
with jaundice, not an itchy eye).
"""

from __future__ import annotations

import re
import unicodedata

_WORD = re.compile(r"\w+", re.UNICODE)
EYE_WORD = "mắt"
NOT_EYE_AFTER = frozenset({"cá", "xích"})
NOT_EYE_BEFORE = frozenset({"hoa", "trước"})
OTHER_SITE_WORDS = frozenset({
    "da", "người", "tay", "chân", "lưng", "bụng", "cổ", "mặt", "đầu", "ngực", "đùi", "mông",
    "bẹn", "nách", "vai", "họng", "mũi", "tai", "miệng", "lưỡi", "môi", "răng", "lợi", "nướu", "háng",
})


def mentions_eye(text: str | None) -> bool:
    words = _WORD.findall(unicodedata.normalize("NFC", text or "").casefold())
    for i, word in enumerate(words):
        if word != EYE_WORD:
            continue
        after = words[i + 1] if i + 1 < len(words) else ""
        before = words[i - 1] if i > 0 else ""
        if after in NOT_EYE_AFTER or before in NOT_EYE_BEFORE:
            continue
        return True
    return False


def eye_only(text: str | None) -> bool:
    """The eye is named and no other body site is."""
    if not mentions_eye(text):
        return False
    words = set(_WORD.findall(unicodedata.normalize("NFC", text or "").casefold()))
    return not (words & OTHER_SITE_WORDS)
