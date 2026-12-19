"""Who a turn is about (plan step B3, user-approved 2026-12-19).

The user may ask for themself or for a relative ("mẹ tôi bị đau bụng"). The
patient is resolved deterministically for every turn and every fixed text
that speaks ABOUT the patient names them; texts that speak TO the user keep
"bạn". The user's medical profile applies only when the patient is the user.

Resolution (no model involved):
1. the current message names a relative with an owner word ("mẹ tôi", "con
   mình", "bé nhà tôi") -> that relative;
2. the current message speaks of the user ("tôi bị", "mình đang") -> the user;
3. otherwise the most recent of the previous ``WINDOW - 1`` user messages that
   did 1 or 2 decides; none -> the user.

A relation word counts only with an owner word after it, so "con bị đau
bụng" (a child speaking of themself) stays about the user.
"""

from __future__ import annotations

import re
from typing import Callable, Iterable

# Memory window in user messages, current one included (user decision 2026-12-19).
WINDOW = 15

_RELATIONS: tuple[tuple[str, str], ...] = (
    ("bố mẹ", "bố mẹ bạn"), ("ba mẹ", "ba mẹ bạn"), ("cha mẹ", "cha mẹ bạn"),
    ("ông bà", "ông bà của bạn"),
    ("ông nội", "ông nội của bạn"), ("ông ngoại", "ông ngoại của bạn"),
    ("bà nội", "bà nội của bạn"), ("bà ngoại", "bà ngoại của bạn"),
    ("con trai", "con trai bạn"), ("con gái", "con gái bạn"),
    ("anh trai", "anh trai bạn"), ("chị gái", "chị gái bạn"),
    ("em trai", "em trai bạn"), ("em gái", "em gái bạn"),
    ("bạn trai", "bạn trai của bạn"), ("bạn gái", "bạn gái của bạn"),
    ("người yêu", "người yêu của bạn"), ("bạn thân", "bạn thân của bạn"),
    ("mẹ", "mẹ bạn"), ("má", "má bạn"), ("bố", "bố bạn"), ("ba", "ba bạn"),
    ("cha", "cha bạn"), ("vợ", "vợ bạn"), ("chồng", "chồng bạn"),
    ("con", "con bạn"), ("bé", "bé nhà bạn"), ("cháu", "cháu của bạn"),
    ("ông", "ông của bạn"), ("bà", "bà của bạn"),
    ("anh", "anh của bạn"), ("chị", "chị của bạn"), ("em", "em của bạn"),
    ("bạn", "bạn của bạn"),
)
_OWNERS = r"(?:của\s+)?(?:tôi|mình|tớ)|nhà\s+(?:tôi|mình)"
# "mẹ em" is common, but "anh em", "chị em", "con em" are not about a relative.
_EM_OWNER_RELATIONS = frozenset({"bố mẹ", "ba mẹ", "cha mẹ", "mẹ", "má", "bố", "ba", "cha", "vợ", "chồng"})
_RELATION_RE = re.compile(
    r"(?<!\w)(" + "|".join(re.escape(r) for r, _ in _RELATIONS) + r")\s+(" + _OWNERS + r"|em)(?!\w)",
    re.IGNORECASE,
)
_RELATION_NAME = dict(_RELATIONS)
# The user speaking of themself. A particle may stand between the pronoun and
# the verb ("Còn tôi thì bị…", "tôi cũng đang…"): blind v1 2026-12-19 missed
# these and gave the user's own complaint to the relative named before.
_ME = r"(?:tôi|mình|tớ)"
_SELF_RE = re.compile(
    rf"(?<!\w){_ME}\s+(?:(?:thì|cũng|lại|thì\s+cũng|cũng\s+đang)\s+)?"
    r"(?:cũng|vẫn|hay|thường|mới|vừa|đang|bị|thấy|cảm thấy|có|đã|hơi|rất|nên|cần|muốn|định|"
    r"uống|dùng|mang thai|có thai|muốn hỏi về bản thân)(?!\w)"
    rf"|(?<!\w)(?:còn|riêng|bản\s+thân)\s+{_ME}(?!\w)"
    # A body part of the user: "mắt tôi bị…", "chân mình hay…".
    r"|(?<!\w)(?:mắt|chân|tay|đầu|bụng|lưng|họng|cổ|vai|gáy|gối|đầu gối|ngực|da|răng|tai|mũi|"
    r"miệng|lưỡi|dạ dày|người|tim|gót chân|cổ tay|cổ chân|bàn chân|bàn tay)\s+(?:của\s+)?"
    rf"{_ME}\s+(?:thì\s+)?(?:bị|đang|hay|vẫn|cứ|rất|hơi|đau|ngứa|sưng|mỏi|nhức)(?!\w)",
    re.IGNORECASE,
)

# Blind v2 2026-12-19 (classes, fixed on the dev set):
# - a negated self clause that turns to a complaint: "Tôi không ho, nhưng bị
#   nghẹt mũi", "Mình chưa sốt mà lại hay đau đầu";
# - a return to the user: "Trở lại vấn đề của tôi", "Về phần mình";
# - the user asking whether they may do something: "Tôi bôi kem được không?"
#   (only when no relative is named; speech verbs excluded: "Tôi hỏi thêm được không?").
_PARTICLES = r"(?:(?:thì|cũng|lại|thì\s+cũng|cũng\s+đang|đang)\s+)?"
_NEGATED_THEN = (
    rf"(?<!\w){_ME}\s+{_PARTICLES}(?:không|chưa|chẳng|đâu\s+có)\s+[^.?!;]{{0,60}}?"
    r"(?:,\s*|\s+)(?:nhưng|mà|nhưng\s+mà)\s+(?:(?:lại|thì|cũng|lại\s+hay)\s+)?"
    r"(?:bị|hay|đang|có|thấy|cảm\s+thấy|đau|nhức|mỏi)(?!\w)"
)
_RETURN_TO_ME = (
    r"(?<!\w)(?:(?:quay|trở)\s+(?:lại|về)|nói\s+(?:tiếp|lại|về)|về|tiếp)\s+"
    rf"(?:chuyện|vấn\s+đề|phần|trường\s+hợp|tình\s+trạng|bệnh)\s+(?:của\s+)?{_ME}(?!\w)"
)
_NEGATED_OR_RETURN_RE = re.compile(_NEGATED_THEN + "|" + _RETURN_TO_ME, re.IGNORECASE)
_MAY_I_RE = re.compile(
    rf"(?:^|[.?!,;:]\s*|(?<!\w)(?:à|ừ|vậy|thế|còn)\s+){_ME}\s+{_PARTICLES}(?:có\s+thể\s+|có\s+)?"
    r"(?!(?:hỏi|nói|kể|biết|hiểu|xin|nhờ|gửi|cảm\s+ơn|thấy|nghĩ|nghe)(?!\w))\w+"
    r"[^.?!]{0,60}?(?:được\s+không|có\s+được\s+không|được\s+chứ|được\s+không\s+ạ)",
    re.IGNORECASE,
)

# Only a plain self-complaint outranks a relative named later in the same
# message: "Tôi thấy mẹ tôi hay ho" and "Tôi muốn hỏi về mẹ tôi" stay about the mother.
_SELF_FIRST_RE = re.compile(
    rf"(?<!\w){_ME}\s+(?:(?:thì|cũng|lại|thì\s+cũng|cũng\s+đang|đang)\s+)?(?:bị|mang thai|có thai)(?!\w)"
    rf"|(?<!\w)(?:còn|riêng|bản\s+thân)\s+{_ME}(?!\w)",
    re.IGNORECASE,
)


def patient_subject(text: str) -> str | None:
    """The relative a message names, as replies should name them, or None.

    ``bé`` needs ``nhà tôi``/``nhà mình``; ``em`` as owner only after a parent or spouse.
    """

    for match in _RELATION_RE.finditer(text or ""):
        relation = match.group(1).lower()
        owner = re.sub(r"\s+", " ", match.group(2).lower())
        if owner == "em" and relation not in _EM_OWNER_RELATIONS:
            continue
        if relation == "bé" and not owner.startswith("nhà"):
            continue
        return _RELATION_NAME[relation]
    return None


SELF = object()


def explicit_patient(text: str) -> object | str | None:
    """A relative's name, SELF, or None when the message names nobody."""
    text = text or ""
    relative = patient_subject(text)
    self_match = _SELF_RE.search(text)
    if relative is not None:
        # Whoever the message names first ("Còn tôi thì bị đau lưng giống mẹ
        # tôi" is about the user). The owner word of a relative ("mẹ tôi bị")
        # also matches _SELF_RE, but after the relation word.
        first = _RELATION_RE.search(text)
        strong = _SELF_FIRST_RE.search(text) or _NEGATED_OR_RETURN_RE.search(text)
        if strong is not None and first is not None and strong.start() < first.start():
            return SELF
        return relative
    if self_match is not None or _NEGATED_OR_RETURN_RE.search(text) or _MAY_I_RE.search(text):
        return SELF
    return None


def resolve_patient(current: str, previous_user_texts: Iterable[str] = ()) -> str | None:
    """The patient of this turn: a relative's name, or None for the user."""
    found = explicit_patient(current)
    if found is None:
        for text in reversed(tuple(previous_user_texts)[-(WINDOW - 1):]):
            found = explicit_patient(text)
            if found is not None:
                break
    return found if isinstance(found, str) else None


def patients_of(texts: Iterable[str]) -> list[str | None]:
    """The patient of each message in order: its own, else the one before it."""
    out: list[str | None] = []
    current: str | None = None
    for text in texts:
        found = explicit_patient(text)
        if found is not None:
            current = found if isinstance(found, str) else None
        out.append(current)
    return out


def same_patient(previous: Iterable[str], current: str) -> tuple[str, ...]:
    """The previous messages about the same patient as ``current`` (B4): a
    follow-up never takes its subject from another person's message."""
    texts = (*previous, current)
    owners = patients_of(texts)
    return tuple(t for t, owner in zip(texts[:-1], owners[:-1]) if owner == owners[-1])


def cap(text: str) -> str:
    return text[:1].upper() + text[1:]


# --------------------------------------------------------------------------
# Fixed texts that speak about the patient: the self wording (as written in
# the agents) -> the wording for a relative. Applied only to fixed texts, never
# to translated document text (that is plan step B5, measured first).
PatientText = Callable[[str], str]
PATIENT_TEXTS: dict[str, PatientText] = {
    # agents/medical_rag.py FRAME_CLOSING
    "Thông tin trên là kiến thức y khoa phổ thông, không phải chẩn đoán cho trường hợp của bạn. "
    "Nếu triệu chứng kéo dài, nặng lên hoặc có dấu hiệu bất thường, bạn nên đi khám bác sĩ.":
        lambda s: ("Thông tin trên là kiến thức y khoa phổ thông, không phải chẩn đoán cho trường hợp "
                   f"của {s}. Nếu triệu chứng kéo dài, nặng lên hoặc có dấu hiệu bất thường, {s} nên "
                   "đi khám bác sĩ."),
    # agents/red_flag_screen.py URGENT_HEADER
    "cần được bác sĩ khám sớm: bạn nên đi khám trong hôm nay":
        lambda s: f"cần được bác sĩ khám sớm: {s} nên đi khám trong hôm nay",
    # agents/medication.py LABEL_CLOSING_NOTE
    "Sản phẩm bạn đang dùng có thể khác":
        lambda s: f"Sản phẩm {s} đang dùng có thể khác",
    "hoặc bác sĩ cho trường hợp của bạn.":
        lambda s: f"hoặc bác sĩ cho trường hợp của {s}.",
    # services/conversation_service.py coverage notice
    "không cho biết nguyên nhân của triệu chứng của bạn.":
        lambda s: f"không cho biết nguyên nhân của triệu chứng của {s}.",
    "Thông tin về triệu chứng của bạn còn hạn chế":
        lambda s: f"Thông tin về triệu chứng của {s} còn hạn chế",
    # services/otc_suggestions.py ELIGIBILITY_NOTE (OTC block intro)
    "Nếu không đúng với bạn, hãy hỏi dược sĩ hoặc bác sĩ trước.":
        lambda s: f"Nếu không đúng với {s}, hãy hỏi dược sĩ hoặc bác sĩ trước.",
    # web/presenter.py OTC_NONE
    "bạn nên hỏi bác sĩ hoặc dược sĩ để được chọn thuốc phù hợp.":
        lambda s: f"bạn nên hỏi bác sĩ hoặc dược sĩ để chọn thuốc phù hợp cho {s}.",
}


def for_patient(text: str | None, subject: str | None) -> str | None:
    """A fixed text with every registered self wording turned to ``subject``."""
    if not text or subject is None:
        return text
    for self_wording, relative in PATIENT_TEXTS.items():
        if self_wording in text:
            text = text.replace(self_wording, relative(subject))
    return text


# Relations that may be a child (or of unknown age): no medicine is suggested
# for them, as for a profile under 12 (services/otc_suggestions.py CHILD_NOTE).
_CHILD_OR_UNKNOWN_AGE = frozenset({
    "con bạn", "con trai bạn", "con gái bạn", "bé nhà bạn", "cháu của bạn",
    "em của bạn", "em trai bạn", "em gái bạn",
})


def may_be_child(subject: str | None) -> bool:
    return subject in _CHILD_OR_UNKNOWN_AGE


def child_medicine_note(subject: str) -> str:
    return (f"Mình không gợi ý thuốc cụ thể cho {subject} vì chưa biết tuổi và cân nặng. "
            "Hãy hỏi dược sĩ hoặc bác sĩ để có loại thuốc và liều phù hợp.")


def profile_not_applied_note(subject: str) -> str:
    """Shown instead of the user's profile checks when asking for a relative."""
    return (f"Hồ sơ y tế của bạn không được dùng cho {subject}. Nếu {subject} đang mang thai, "
            "có bệnh nền, dị ứng hoặc đang dùng thuốc khác, hãy cho mình biết hoặc hỏi bác sĩ, dược sĩ.")
