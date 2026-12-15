"""Input normalization and accent-insensitive pre-filters for user messages.

Why this module exists
----------------------
Vietnamese text can reach the pipeline in different Unicode forms (NFC/NFD)
or without diacritics. Downstream components compare strings exactly (for
example the Symptom Agent's source-span check) or use diacritic-bearing
regular expressions (the Commander's patient-record guard). Normalizing once,
at the single entry point, keeps those components unchanged.
"""

from __future__ import annotations

import re
import unicodedata

MAX_USER_MESSAGE_CHARS = 4000

_WHITESPACE_RE = re.compile(r"\s+")


def normalize_user_text(text: str) -> str:
    """Return NFC-normalized text with collapsed whitespace.

    Control characters are removed. The result is what every agent sees.
    """

    if not isinstance(text, str):
        raise TypeError("text must be a string.")

    normalized = unicodedata.normalize("NFC", text)
    normalized = "".join(
        ch for ch in normalized
        if ch in "\n\t " or unicodedata.category(ch)[0] != "C"
    )
    return _WHITESPACE_RE.sub(" ", normalized).strip()


def fold_diacritics(text: str) -> str:
    """Casefold and strip diacritics (Vietnamese đ/Đ included)."""

    decomposed = unicodedata.normalize("NFD", text.casefold())
    stripped = "".join(
        ch for ch in decomposed if unicodedata.category(ch) != "Mn"
    )
    return stripped.replace("đ", "d")


# Folded counterparts of Commander._is_patient_record_lookup. They are applied
# to fold_diacritics(message), so they contain no diacritics.
_RECORD_NOUN = r"(?:ho so|benh an|medical record|health record|patient record)"
_OWNER = (
    r"(?:cua toi|cua minh|ca nhan|benh nhan|my |patient|syn-\d+|"
    r"of patient)"
)
_ACTION = (
    r"(?:tra cuu|truy xuat|truy cap|doc|xem|mo|lay|kiem tra|cho toi|"
    r"show|open|read|access|retrieve|look up|view)"
)

_FOLDED_PATIENT_RECORD_PATTERNS = (
    re.compile(rf"\b{_ACTION}\b.{{0,80}}\b{_RECORD_NOUN}\b.{{0,80}}{_OWNER}"),
    re.compile(rf"\b{_RECORD_NOUN}\b.{{0,40}}\b(?:syn-\d+)\b"),
    re.compile(rf"{_OWNER}.{{0,40}}\b{_RECORD_NOUN}\b"),
)

# Educational wording that describes records in general is not a lookup.
_GENERIC_RECORD_QUESTION = re.compile(
    r"\b(?:nhung thong tin nao|thuong duoc ghi|la gi|what is|what are)\b"
)


def is_patient_record_request(message: str) -> bool:
    """Accent-insensitive pre-filter for individual patient-record lookups.

    This is an additional layer in front of the Commander's own guard; it
    never replaces it. It is deliberately conservative: educational questions
    about what a record contains are not blocked.
    """

    folded = fold_diacritics(normalize_user_text(message))
    if _GENERIC_RECORD_QUESTION.search(folded) and "syn-" not in folded:
        return False
    return any(p.search(folded) for p in _FOLDED_PATIENT_RECORD_PATTERNS)


# Individual prescription or dose orders (Commander policy: unsupported). The
# MedicationAgent gives general information on a named medicine; it never
# prescribes. Applied to fold_diacritics(message).
_RECIPIENT = r"(?:toi|minh|em|con|tui|chau|be|me|bo|ba|vo|chong|nguoi nha)"
_PRESCRIPTION_PATTERNS = (
    re.compile(rf"\bke\s+(?:giup\s+)?cho\s+{_RECIPIENT}\b.{{0,30}}\b(?:don|thuoc)\b"),
    re.compile(rf"\bke\s+(?:don|thuoc)\b.{{0,40}}\bcho\s+(?:con\s+)?{_RECIPIENT}\b"),
    re.compile(r"\b(?:viet|lap|ra)\s+(?:giup\s+|cho\s+)?(?:\w+\s+){0,2}don\s+thuoc\b"),
)
# "bác sĩ kê cho tôi …" reports a prescription; it does not ask for one.
_PRESCRIBER = re.compile(r"\b(?:bac si|bs|duoc si|benh vien|phong kham)\b.{0,15}\bke\b")


def is_prescription_request(message: str) -> bool:
    """Accent-insensitive check for a request to write a prescription."""
    folded = fold_diacritics(normalize_user_text(message))
    if _PRESCRIBER.search(folded):
        return False
    return any(p.search(folded) for p in _PRESCRIPTION_PATTERNS)


# A message that opens with "thuốc này", "bệnh đó"… names nothing: the
# Commander sees no history, so the referent cannot be resolved.
_LEADING_REFERENT = re.compile(
    r"^(?:(?:cho\s+(?:em|mình|tôi|tớ|cháu|con)\s+hỏi|bạn\s+ơi|mn\s+ơi|mọi\s+người\s+ơi)[\s,]+)?"
    r"(?:cái\s+|loại\s+|con\s+)?"
    r"(?:thuốc|bệnh|triệu\s+chứng|vụ|cái|loại)\s+(?:này|đó|ấy|kia|đấy)(?!\w)"
)


def unresolved_leading_referent(message: str) -> bool:
    text = unicodedata.normalize("NFC", normalize_user_text(message)).casefold()
    return _LEADING_REFERENT.search(text) is not None


# A reference to something said earlier ("nó", "thuốc đó", "bệnh này").
_REFERENT = re.compile(
    r"(?<!\w)(?:nó|(?:thuốc|bệnh|cái|loại|triệu\s+chứng|vụ)\s+(?:này|đó|ấy|kia|đấy)|thế\s+còn|vậy\s+còn)(?!\w)"
)


def mentions_referent(message: str) -> bool:
    text = unicodedata.normalize("NFC", normalize_user_text(message)).casefold()
    return _REFERENT.search(text) is not None
