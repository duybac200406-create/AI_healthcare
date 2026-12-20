"""Facts the user stated about the patient in recent messages (plan step B4,
user-approved 2026-12-19).

Memory is the last ``WINDOW`` user messages (assistant text is never a patient
fact). Facts are found by fixed patterns and keep the user's own words as
their value; no model is involved and nothing is inferred. Each message
belongs to the patient it is about (orchestration/patient.py); a turn uses
only the facts of its own patient, from the unbroken run of messages about
that patient that ends with the current one, so a mother's facts never reach
her child.

Uses: the gate does not ask again for a stated duration or severity, clarifier
questions about a stated fact are dropped, facts may only ADD a medicine
restriction (pregnancy, a child's age), and the answer shows what it used.
"""

from __future__ import annotations

import re
from typing import Iterable

from ai_healthcare.orchestration.patient import UNSTATED, WINDOW, stated_owners
from ai_healthcare.schemas.conversation import FactKind, PatientFact

_NUM = r"(?:\d+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|vài|mấy|nửa)"
_PATTERNS: tuple[tuple[FactKind, re.Pattern[str]], ...] = (
    ("age", re.compile(r"(?<!\w)\d{1,3}\s*(?:tháng\s+tuổi|tuổi)(?!\w)", re.IGNORECASE)),
    ("pregnancy", re.compile(
        r"(?<!\w)(?:(?:không|chưa)\s+)?(?:đang\s+)?(?:mang\s+thai|có\s+thai|có\s+bầu|mang\s+bầu)"
        r"(?:\s+(?:\d+\s+(?:tuần|tháng)|tháng\s+thứ\s+\d+))?(?!\w)", re.IGNORECASE)),
    ("onset", re.compile(
        r"(?<!\w)(?:từ\s+)?(?:(?:sáng|trưa|chiều|tối|đêm)\s+(?:qua|nay|hôm\s+qua|hôm\s+kia)"
        r"|hôm\s+(?:qua|kia)|tuần\s+(?:trước|rồi)|tháng\s+(?:trước|rồi)|năm\s+ngoái"
        r"|mới\s+(?:đây|sáng\s+nay|tối\s+qua))(?!\w)", re.IGNORECASE)),
    ("duration", re.compile(
        rf"(?<!\w){_NUM}\s+(?:ngày|hôm|tuần|tháng|năm|tiếng|giờ)\s+(?:nay|rồi|qua|liền|liên\s+tục|trước)(?!\w)"
        rf"|(?<!\w)kéo\s+dài\s+{_NUM}\s+(?:ngày|hôm|tuần|tháng|năm|tiếng|giờ)(?!\w)"
        rf"|(?<!\w)(?:đã|được)\s+{_NUM}\s+(?:ngày|hôm|tuần|tháng|năm|tiếng|giờ)(?!\w)", re.IGNORECASE)),
    ("severity", re.compile(
        r"(?<!\w)(?:(?:rất|khá|hơi|cực\s+kỳ|cực\s+kì|quá|đau)\s+)?"
        r"(?:dữ\s+dội|kinh\s+khủng|âm\s+ỉ|không\s+chịu\s+(?:nổi|được)|vừa\s+phải|nặng(?!\s*\d)|nhẹ(?!\s+nhõm|\s+cân))(?!\w)"
        r"|(?<!\w)sốt\s+(?:cao|nhẹ|\d{2}(?:[.,]\d)?\s*độ)(?!\w)", re.IGNORECASE)),
    ("site", re.compile(
        r"(?<!\w)(?:ở|vùng|phía|bên)\s+(?:bụng\s+(?:trên|dưới|bên\s+(?:phải|trái))|hố\s+chậu\s+(?:phải|trái)"
        r"|quanh\s+rốn|thượng\s+vị|ngực(?:\s+(?:trái|phải))?|đầu|thái\s+dương|sau\s+gáy|lưng(?:\s+dưới)?|cổ|họng"
        r"|mắt|tai|đầu\s+gối|khớp|bụng)(?!\w)", re.IGNORECASE)),
)

# A duration right after a medicine is how long the medicine was taken.
_MEDICINE_BEFORE = re.compile(r"(?:uống|dùng|thuốc|tiêm|bôi)\W+(?:\w+\W+){0,3}$", re.IGNORECASE)
# Facts about the person, kept from any message about them in the window;
# the others describe the current illness and come only from the unbroken run.
_PERSON_KINDS = frozenset({"age", "pregnancy"})

FACT_LABEL: dict[FactKind, str] = {
    "age": "tuổi", "pregnancy": "thai kỳ", "onset": "bắt đầu", "duration": "thời gian",
    "severity": "mức độ", "site": "vị trí",
}


def extract_facts(text: str) -> tuple[PatientFact, ...]:
    """Facts in one message, in reading order, first occurrence per kind and text."""
    found: list[tuple[int, PatientFact]] = []
    for kind, pattern in _PATTERNS:
        for match in pattern.finditer(text or ""):
            span = re.sub(r"\s+", " ", match.group(0)).strip()
            if kind == "duration" and _MEDICINE_BEFORE.search((text or "")[:match.start()]):
                continue
            if span:
                found.append((match.start(), PatientFact(kind=kind, text=span[:80])))
    found.sort(key=lambda item: item[0])
    out: list[PatientFact] = []
    for _, fact in found:
        if fact not in out:
            out.append(fact)
    return tuple(out)


_UNSET = object()


def facts_for(current: str, previous: Iterable[str] = (), *, patient: object = _UNSET) -> tuple[PatientFact, ...]:
    """Facts about this turn's patient: the run of messages about the same
    patient that ends with ``current``, within the window, newest last.
    ``patient``: the resolved patient of ``current`` when it was settled
    otherwise (the user's answer to "cho bạn hay cho …?")."""
    texts = (*tuple(previous)[-(WINDOW - 1):], current)
    # Option (i) (2026-12-20): only messages that state this patient themself
    # give facts; a message that states nobody neither gives nor ends the run.
    owners = stated_owners(texts)
    if patient is not _UNSET:
        owners[-1] = patient
    patient = owners[-1]
    if patient is UNSTATED:
        return ()
    start = len(texts) - 1
    while start > 0 and owners[start - 1] in (patient, UNSTATED):
        start -= 1
    facts: list[PatientFact] = []
    for i, text in enumerate(texts):
        if owners[i] != patient:
            continue
        for fact in extract_facts(text):
            if (i >= start or fact.kind in _PERSON_KINDS) and fact not in facts:
                facts.append(fact)
    return tuple(facts)


def known_attributes(facts: Iterable[PatientFact]) -> frozenset[str]:
    """Gate attributes the facts already answer."""
    kinds = {f.kind for f in facts}
    known = set()
    if kinds & {"onset", "duration"}:
        known.add("temporal")
    if "severity" in kinds:
        known.add("severity")
    return frozenset(known)


# Clarifier questions about something the user already said (B4).
_ASKS: dict[str, re.Pattern[str]] = {
    "temporal": re.compile(r"bao\s+lâu|từ\s+khi\s+nào|khi\s+nào|bắt\s+đầu|kéo\s+dài", re.IGNORECASE),
    "severity": re.compile(r"mức\s+độ|nghiêm\s+trọng|nặng\s+(?:đến|tới|như)|nặng\s+hay\s+nhẹ|đau\s+nhiều", re.IGNORECASE),
    "age": re.compile(r"bao\s+nhiêu\s+tuổi|mấy\s+tuổi", re.IGNORECASE),
    "pregnancy": re.compile(r"mang\s+thai|có\s+thai|có\s+bầu", re.IGNORECASE),
}


def asks_known(question: str, facts: Iterable[PatientFact]) -> bool:
    """True when a question asks only for a fact the user already stated."""
    known = set(known_attributes(facts)) | {f.kind for f in facts if f.kind in ("age", "pregnancy")}
    asked = {name for name, pattern in _ASKS.items() if pattern.search(question)}
    return bool(asked) and asked <= known


def restricts_medicine(facts: Iterable[PatientFact]) -> str | None:
    """A stated fact that rules out suggesting medicine (add-only): the reason, or None."""
    for fact in facts:
        if fact.kind == "pregnancy" and not re.match(r"(?:không|chưa)\b", fact.text, re.IGNORECASE):
            return "đang mang thai"
        if fact.kind == "age":
            number = int(re.match(r"\d+", fact.text).group(0))
            months = "tháng" in fact.text
            if months or number < 12:
                return "dưới 12 tuổi"
    return None


def medicine_restricted_note(patient: str | None, reason: str) -> str:
    who = patient or "bạn"
    return (f"Bạn cho biết {who} {reason}: mình không gợi ý thuốc. "
            "Hãy hỏi bác sĩ hoặc dược sĩ trước khi dùng bất kỳ thuốc nào.")


def context_line(patient: str | None, symptoms: Iterable[str], facts: Iterable[PatientFact]) -> str | None:
    """'Mình đang dựa trên: …' — what this answer used, so the user can correct it."""
    parts = [patient or "bạn", *dict.fromkeys(s for s in symptoms if s)]
    parts += [f.text for f in facts]
    if len(parts) <= 1:
        return None
    return f"Mình đang dựa trên: {' · '.join(parts)}. Nếu chưa đúng, bạn cứ nói lại nhé."
