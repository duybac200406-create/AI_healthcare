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
from dataclasses import dataclass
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
_EM_OWNER_RELATIONS = frozenset({"bố mẹ", "ba mẹ", "cha mẹ", "mẹ", "má", "bố", "ba", "cha", "vợ", "chồng",
                                 "con trai", "con gái", "em trai", "em gái", "anh trai", "chị gái",
                                 "ông nội", "ông ngoại", "bà nội", "bà ngoại", "con", "bé", "cháu"})
# "chị em"/"anh em" are also "sisters"/"brothers": a relative only before a complaint.
_EM_OWNER_BEFORE_COMPLAINT = frozenset({"chị", "anh", "ông", "bà"})
_COMPLAINT_AFTER = re.compile(
    r"\s+(?:(?:thì|cũng|lại|mới|vừa|dạo\s+này|mấy\s+hôm\s+nay|năm\s+nay|hay|đang|vẫn)\s+)*"
    r"(?:bị|đang|hay|mắc|có|năm\s+nay|\d+\s+tuổi|mang\s+thai|có\s+thai|đau|sốt|ho)(?!\w)",
    re.IGNORECASE)
_RELATION_RE = re.compile(
    r"(?<!\w)(" + "|".join(re.escape(r) for r, _ in _RELATIONS) + r")\s+(" + _OWNERS + r"|em)(?!\w)",
    re.IGNORECASE,
)
_RELATION_NAME = dict(_RELATIONS)
# The user speaking of themself. A particle may stand between the pronoun and
# the verb ("Còn tôi thì bị…", "tôi cũng đang…"): blind v1 2026-12-19 missed
# these and gave the user's own complaint to the relative named before.
_ME = r"(?:tôi|mình|tớ|em)"
_SELF_RE = re.compile(
    rf"(?<!\w){_ME}\s+(?:(?:thì|cũng|lại|thì\s+cũng|cũng\s+đang)\s+)?"
    r"(?:cũng|vẫn|hay|thường|mới|vừa|đang|bị|thấy|cảm thấy|có|đã|hơi|rất|nên|cần|muốn|định|"
    r"uống|dùng|mang thai|có thai|muốn hỏi về bản thân)(?!\w)"
    rf"|(?<!\w)(?:còn|riêng|bản\s+thân)\s+{_ME}(?!\w)(?!\s+(?:gái|trai|họ|ruột|út)(?!\w))"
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
_RETURN_TO_ME_SHORT = rf"(?<!\w)(?:quay|trở)\s+(?:lại|về)\s+(?:(?:với|bên)\s+)?{_ME}(?!\w)(?!\s+(?:gái|trai|họ|ruột|út)(?!\w))"
_NEGATED_OR_RETURN_RE = re.compile(_NEGATED_THEN + "|" + _RETURN_TO_ME + "|" + _RETURN_TO_ME_SHORT, re.IGNORECASE)
_MAY_I_RE = re.compile(
    rf"(?:^|[.?!,;:]\s*|(?<!\w)(?:à|ừ|vậy|thế|còn)\s+){_ME}\s+{_PARTICLES}(?:có\s+thể\s+|có\s+)?"
    r"(?!(?:hỏi|nói|kể|biết|hiểu|xin|nhờ|gửi|cảm\s+ơn|thấy|nghĩ|nghe)(?!\w))\w+"
    r"[^.?!]{0,60}?(?:được\s+không|có\s+được\s+không|được\s+chứ|được\s+không\s+ạ)",
    re.IGNORECASE,
)

# 2026-12-20 redesign (user decision, after blind v3): the user is recognised
# structurally, not by a verb list. A first-person pronoun that opens a clause
# and is not an owner word speaks of the user. Strong when contrastive or a
# complaint ("tôi thì…", "em bị…", "còn mình…"): the user, even after a
# relative. Weak otherwise ("tôi nên làm gì?"): after a relative the turn is
# ambiguous and the assistant asks whose question it is.
_SPEAKER_AFTER = re.compile(
    rf"\s+(?:(?:thì|cũng|có|lại|hay|cứ|vẫn)\s+)?(?:bảo|nói|khuyên|dặn|kêu|bắt|nhắc|giục|đòi)\s+{_ME}(?!\w)",
    re.IGNORECASE)
_CLAUSE_START = r"(?:^|[.?!,;:…\n]\s*|(?<!\w)(?:còn|riêng|thế\s+còn|vậy\s+còn|à|ừ|ờ|vậy|thế|nhưng|mà|và|với\s+lại|thật\s+ra|tại|vì|do|nên)\s+)"
_NOT_A_SUBJECT_AFTER = r"(?!\s+(?:gái|trai|họ|ruột|út|bé|ấy|nó)(?!\w))"
_SPEECH = (r"hỏi|muốn\s+hỏi|định\s+hỏi|xin|nhờ|cảm\s+ơn|cám\s+ơn|nghe|đọc|biết|hiểu|nghĩ|tưởng|"
           r"thấy\s+(?:mẹ|má|bố|ba|cha|vợ|chồng|con|bé|cháu|ông|bà|anh|chị|em|bạn)|chào|gửi|kể")
_FIRST_PERSON_RE = re.compile(
    rf"{_CLAUSE_START}{_ME}{_NOT_A_SUBJECT_AFTER}(?!\s+(?:{_SPEECH})(?!\w))(?=\s|[,.?!]|$)",
    re.IGNORECASE)
_STRONG_SELF_RE = re.compile(
    rf"{_CLAUSE_START}{_ME}{_NOT_A_SUBJECT_AFTER}\s+(?:thì|(?:(?:cũng|lại|vẫn|mới|vừa|dạo\s+này|hay|đang|cứ)\s+)*"
    r"(?:có\s+bị|(?:năm\s+nay\s+)?\d+\s+tuổi|bị|mắc|mang\s+thai|có\s+thai|đau|nhức|mỏi|ngứa|sốt|ho|sổ\s+mũi|nghẹt|chóng\s+mặt|mất\s+ngủ|"
    r"buồn\s+nôn|tiêu\s+chảy|táo\s+bón|nổi|chảy|ù|rụng|nứt|khó\s+thở|khó\s+ngủ|mệt))(?!\w)"
    # body part of the user, any predicate: "Vai gáy tôi cứng đơ"
    r"|(?<!\w)(?:mắt|chân|tay|đầu|bụng|lưng|họng|cổ|vai|gáy|vai\s+gáy|gối|đầu\s+gối|ngực|da|răng|tai|mũi|"
    r"miệng|lưỡi|dạ\s+dày|tim|gót\s+chân|cổ\s+tay|cổ\s+chân|bàn\s+chân|bàn\s+tay|tóc|môi|móng|"
    rf"ngón\s+tay|ngón\s+chân|lưng\s+dưới|hông|bắp\s+chân|cổ\s+họng)\s+(?:của\s+)?{_ME}(?!\w)"
    # a reply or correction: "cho tôi", "tôi hỏi cho tôi", "không, là mình mà"
    rf"|(?<!\w)hỏi\s+cho\s+(?:chính\s+)?(?:bản\s+thân\s+)?{_ME}(?!\w)"
    rf"|^\s*(?:(?:không|ko|à|ừ|dạ|vâng)[,\s]+)?(?:(?:cho|là|của)\s+)?(?:chính\s+)?(?:bản\s+thân\s+)?{_ME}"
    r"(?:\s+(?:ạ|nhé|nha|đó|đấy|thôi|mà|chứ|luôn|bạn\s+ơi))*\s*[.!]*\s*$",
    re.IGNORECASE)

# Only a plain self-complaint outranks a relative named later in the same
# message: "Tôi thấy mẹ tôi hay ho" and "Tôi muốn hỏi về mẹ tôi" stay about the mother.
_SELF_FIRST_RE = re.compile(
    rf"(?<!\w){_ME}\s+(?:(?:thì|cũng|lại|thì\s+cũng|cũng\s+đang|đang)\s+)?(?:bị|mang thai|có thai)(?!\w)"
    rf"|(?<!\w)(?:còn|riêng|bản\s+thân)\s+{_ME}(?!\w)(?!\s+(?:gái|trai|họ|ruột|út)(?!\w))",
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
            if not (relation in _EM_OWNER_BEFORE_COMPLAINT and (
                    _COMPLAINT_AFTER.match(text, match.end())
                    or re.search(r"(?:còn|riêng|thế\s+còn|vậy\s+còn|về)\s+$", text[:match.start()], re.IGNORECASE))):
                continue
        if _SPEAKER_AFTER.match(text, match.end()):
            continue  # "Mẹ tôi bảo tôi uống…": the relative speaks, the user is the patient
        if relation == "bé" and not owner.startswith("nhà"):
            continue
        return _RELATION_NAME[relation]
    return None


# "Mẹ em thì bảo em ăn gừng": the relative advises the user, who is the patient.
_SPEAKS_TO_ME_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(r) for r, _ in _RELATIONS) + r")\s+(?:" + _OWNERS + r"|em)"
    + _SPEAKER_AFTER.pattern, re.IGNORECASE)
_BARE_HEADS = ("mẹ", "má", "bố", "ba", "cha", "vợ", "chồng", "ông", "bà", "cháu")
# A relation word with no owner, opening a clause ("bà ăn xong thì đau hơn",
# "ông còn hay bị táo bón"): the relative already named with that word, else
# (parents, spouse) that relative. Pronoun-like words (con, em, anh, chị, bé,
# bạn) only with "ấy"/"nó": "con bị đau bụng" may be a child speaking.
_BARE_RE = re.compile(
    rf"{_CLAUSE_START}(?:(?P<head>{'|'.join(_BARE_HEADS)})(?!\s+(?:{_OWNERS}|em|ơi)(?!\w))"
    r"|(?P<pron>con|em|anh|chị|bé|bạn)\s+(?:ấy|nó|bé)(?!\w))(?=\s|[,.?!]|$)",
    re.IGNORECASE)
_PRONOUN_HEAD = {"con": ("con",), "em": ("em",), "anh": ("anh",), "chị": ("chị",), "bé": ("bé", "con"),
                 "bạn": ("bạn", "người yêu")}


def _head(label: str) -> str:
    return label.split()[0].lower()


def _bare_relative(text: str, known: Iterable[str]) -> tuple[int, str] | None:
    """(position, label) of a relation word without owner that names a known relative."""
    known = list(dict.fromkeys(known))
    for match in _BARE_RE.finditer(text or ""):
        if match.group("head"):
            head = match.group("head").lower()
            for label in reversed(known):
                if _head(label) == head:
                    return match.start("head"), label
            if head in ("mẹ", "má", "bố", "ba", "cha", "vợ", "chồng"):
                return match.start("head"), _RELATION_NAME[head]
        else:
            heads = _PRONOUN_HEAD[match.group("pron").lower()]
            for label in reversed(known):
                if _head(label) in heads:
                    return match.start("pron"), label
    return None


SELF = object()
WEAK = object()  # a first-person clause with no complaint: "tôi nên làm gì?"


def classify(text: str, known: Iterable[str] = ()) -> object | str | None:
    """A relative's label, SELF, WEAK or None (the message names nobody).

    ``known``: relatives named earlier in the conversation, for bare relation words.
    """
    text = text or ""
    known = tuple(known)
    relative = patient_subject(text)
    first = None
    if relative is not None:
        first = next(m for m in _RELATION_RE.finditer(text)
                     if _RELATION_NAME[m.group(1).lower()] == relative).start()
    else:
        bare = _bare_relative(text, known)
        if bare is not None:
            first, relative = bare
    strong = [m.start() for m in (_STRONG_SELF_RE.search(text), _NEGATED_OR_RETURN_RE.search(text),
                                  _SELF_FIRST_RE.search(text), _SPEAKS_TO_ME_RE.search(text)) if m is not None]
    if relative is not None:
        # Whoever the message names first ("Còn tôi thì bị đau lưng giống mẹ tôi"
        # is about the user; "Mẹ tôi bị ho, tôi cũng bị" about the mother).
        if strong and min(strong) < first:
            return SELF
        return relative
    if strong or _old_self(text):
        return SELF
    if _MAY_I_RE.search(text) or _FIRST_PERSON_RE.search(text) or _old_self(text, weak=True):
        # "Tôi bôi kem được không?", "tôi nên làm gì?": a carer asks this too.
        return WEAK
    return None


_WEAK_VERB = re.compile(r"\s+(?:(?:thì|cũng|lại|thì\s+cũng|cũng\s+đang)\s+)?(?:có|nên|cần|muốn|định)(?!\w)", re.IGNORECASE)


def _old_self(text: str, *, weak: bool = False) -> bool:
    """The B3–B6 verb list, kept so nothing it recognised is lost; an owner
    word after a relation ("chị em bị") is not the user. "có/nên/cần/muốn/
    định" (``weak``) are what a carer says too: "tôi nên làm gì?"."""
    for match in _SELF_RE.finditer(text):
        pronoun = re.match(rf"{_ME}", match.group(0), re.IGNORECASE)
        is_weak = bool(pronoun) and _WEAK_VERB.match(text, match.start() + pronoun.end()) is not None
        if is_weak != weak:
            continue
        before = text[:match.start()]
        if re.search(r"(?:" + "|".join(re.escape(r) for r, _ in _RELATIONS) + r")\s+$", before, re.IGNORECASE):
            continue
        return True
    return False


def explicit_patient(text: str) -> object | str | None:
    """A relative's name, SELF, or None when the message names nobody clearly."""
    found = classify(text)
    return None if found is WEAK else found


# Option (i) (user decision 2026-12-20, after blind v4): a person's facts, the
# OTC block, the profile checks and the context line need the patient stated in
# the message itself. Any other person in the same message makes it unstated.
_I_WORD_RE = re.compile(r"(?<!\w)(?:tôi|mình|tớ|tui|em)(?!\w)", re.IGNORECASE)
_OTHER_WORD_RE = re.compile(
    r"(?<!\w)(?:" + "|".join(re.escape(r) for r, _ in _RELATIONS if r not in ("em", "bạn", "anh", "chị", "ba"))
    + r"|ba(?!\s+(?:ngày|tuần|tháng|năm|lần|giờ|tiếng|viên|hôm|buổi|bữa|cữ|liều|\d))"
    + r"|(?:anh|chị|em|bạn|cô|chú|cậu|thằng|con)\s+(?:ấy|nó|bé)|nó|họ|ổng|bả|người\s+nhà)(?!\w)",
    re.IGNORECASE)


_REPORTS_AFTER = re.compile(
    r"\s+(?:(?:thì|cũng|có|lại|hay|cứ|vẫn)\s+)?(?:bảo|nói|khuyên|dặn|nhắc|giục|đòi|cho\s+rằng|nghĩ)(?!\w)",
    re.IGNORECASE)


def _stated_label(found: object | str | None) -> object | str | None:
    return None if found is WEAK else found


def stated(text: str) -> object | str | None:
    """The patient a message states itself: a relative's label, SELF, or None
    when it names nobody, only a pronoun, or more than one person
    ("Tôi nên làm gì để mẹ đỡ đau?", "Mình chăm bà nên bị đau lưng")."""
    text = text or ""
    found = _stated_label(classify(text))
    if found is None:
        return None
    owned = [m.span() for m in _RELATION_RE.finditer(text)]

    def outside(match: re.Match) -> bool:
        return not any(a <= match.start() < b for a, b in owned)

    others = [m for m in _OTHER_WORD_RE.finditer(text) if outside(m)]
    if any(_REPORTS_AFTER.match(text, b) for _, b in owned):
        return None  # "Mẹ em bảo bầu thì không được ăn dứa": whose question is unclear
    if found is SELF:
        return None if owned or others else SELF
    if any(outside(m) for m in _I_WORD_RE.finditer(text)):
        return None
    labels = {_RELATION_NAME[m.group(1).lower()] for m in _RELATION_RE.finditer(text)}
    if labels - {found}:
        return None
    head = _head(found)
    if any(m.group(0).lower().split()[0] != head for m in others):
        return None
    return found


UNSTATED = object()
# The answer's wording when the message does not state its patient (user
# decision 2026-12-21): nobody is named, neither "bạn" nor a relative.
NEUTRAL = "người bệnh"


def _owner(found: object | str | None) -> object | str | None:
    """SELF -> None (the user); a label stays; None (unstated) -> UNSTATED."""
    return None if found is SELF else UNSTATED if found is None else found


def stated_owner(text: str) -> object | str | None:
    """None for the user, a relative's label, or UNSTATED."""
    return _owner(stated(text))


def _names_someone(text: str) -> bool:
    return bool(_RELATION_RE.search(text or "") or _OTHER_WORD_RE.search(text or ""))


def stated_owners(texts: Iterable[str]) -> list[object | str | None]:
    """``stated_owner`` of each message; in a conversation that names no other
    person at all, every message is the user's own (nobody else to mix up)."""
    texts = tuple(texts)
    if not any(_names_someone(t) for t in texts):
        return [None] * len(texts)
    return [stated_owner(t) for t in texts]


@dataclass(frozen=True)
class Resolution:
    """Who this turn is about. ``sure`` False: ambiguous (``ask_about`` is the
    relative to offer in "cho bạn hay cho …?") or unresolved; nothing about
    any person is carried into such a turn."""
    patient: str | None
    sure: bool = True
    ask_about: str | None = None


def _walk(texts: Iterable[str]) -> list[tuple[str | None, bool]]:
    """(patient, sure) of each message in order."""
    out: list[tuple[str | None, bool]] = []
    current: str | None = None
    sure = True
    known: list[str] = []
    for text in texts:
        found = classify(text, known)
        if isinstance(found, str):
            current, sure = found, True
            known.append(found)
        elif found is SELF:
            current, sure = None, True
        elif found is WEAK:
            # "tôi nên làm gì?" after a relative: unknown; after the user: the user.
            sure = current is None
        out.append((current, sure))
    return out


def resolve(current: str, previous_user_texts: Iterable[str] = (), *, forced: object | str | None = None) -> Resolution:
    """The patient of this turn. ``forced``: SELF or a relative chosen by the user's reply."""
    previous = tuple(previous_user_texts)[-(WINDOW - 1):]
    if forced is SELF:
        return Resolution(None)
    if isinstance(forced, str):
        return Resolution(forced)
    walked = _walk(previous)
    inherited = walked[-1][0] if walked else None
    known = [p for p, _ in walked if p is not None]
    found = classify(current, known)
    said = _owner(stated(current))
    if isinstance(found, str):
        return Resolution(found, sure=said == found)
    if found is SELF:
        return Resolution(None, sure=said is None)
    if found is WEAK and inherited is not None:
        if re.search(rf"(?<!\w)(?<!với\s)(?<!với\s\w{{2}}\s)(?<!với\s\w{{3}}\s){re.escape(_head(inherited))}(?!\w)",
                     current, re.IGNORECASE):
            # "tôi nên cho mẹ ăn gì?": the carer of the same relative, named
            # for the answer but not stated alone (option (i)).
            return Resolution(inherited, sure=False)
        return Resolution(inherited, sure=False, ask_about=inherited)
    if not any(_names_someone(t) for t in (*previous, current)):
        return Resolution(None)  # nobody else in the conversation: the user
    # Nothing stated in this message: the relative before is named, nothing
    # about them is carried (option (i), 2026-12-20).
    return Resolution(inherited, sure=False)


def resolve_patient(current: str, previous_user_texts: Iterable[str] = ()) -> str | None:
    """The patient of this turn: a relative's name, or None for the user."""
    return resolve(current, previous_user_texts).patient


def patients_of(texts: Iterable[str]) -> list[str | None]:
    """The patient of each message in order: its own, else the one before it."""
    return [p for p, _ in _walk(texts)]


_ANY = object()


def same_patient(previous: Iterable[str], current: str, *, patient: object = _ANY) -> tuple[str, ...]:
    """The previous messages that state the same patient as ``current`` (B4,
    option (i)): a follow-up never takes its subject from another person's
    message, nor from a message that does not state its patient."""
    previous = tuple(previous)
    owners = stated_owners((*previous, current))
    owner = owners[-1] if patient is _ANY else patient
    if owner is UNSTATED:
        # A message that states nobody, in a conversation that names someone
        # else, takes no subject from earlier messages: a run of messages
        # naming nobody may still be the previous person's (blind v1 PC-02).
        return ()
    return tuple(t for t, found in zip(previous, owners[:-1]) if found == owner)


def patient_question(relative: str) -> str:
    """The one question asked when a turn may be about the user or a relative."""
    return f"Bạn đang hỏi cho chính bạn hay cho {relative}?"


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
