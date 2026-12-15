"""Honest notice when the asked method is not in the evidence.

Contract: data/evaluation/unaddressed_intervention_contract_v1.json. "Châm cứu
có chữa khỏi bệnh trĩ không?" was answered with general hemorrhoid treatment
and never said that the documents do not mention acupuncture (demo rerun
2026-12-15). Deterministic: the method is read from the user's question
(Vietnamese, for display) and from the English retrieval query (for the
check); when no content word of the English method occurs in any retrieved
evidence item, the answer opens with a fixed notice. Either pattern failing
means no notice.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

_VI_VERBS = (
    "chữa khỏi|chữa được|chữa|trị khỏi|trị được|trị|điều trị|giúp chữa|giúp trị|giúp giảm|giúp|"
    "làm giảm|giảm|hạ|hỗ trợ điều trị|hỗ trợ|tác dụng với|tác dụng(?!\\s+phụ)|hiệu quả với|hiệu quả|tốt cho|"
    "chống|phòng|ngừa|ngăn ngừa|làm khỏi|làm lành|làm hết"
)
_VI_QUESTION = re.compile(
    rf"^\s*(?P<method>.+?)\s+có\s+(?:thể\s+|thật\s+sự\s+|thực\s+sự\s+|thật\s+)?(?:{_VI_VERBS})"
    rf"(?P<rest>(?:\s+\S+)*?)\s+(?:được\s+)?(?:không|ko|khong|hông)\b",
    re.IGNORECASE,
)
# Action verbs before the method itself ("uống nghệ" -> "nghệ").
_VI_LEAD = re.compile(r"^(?:việc\s+)?(?:uống|ăn|dùng|sử dụng|đắp|bôi|thoa|xoa|chườm|nhai)\s+", re.I)
# A disease or the person as subject is not a method ("Bệnh trĩ có chữa được không").
_VI_NOT_METHOD = re.compile(r"^(?:bệnh|chứng|bị|tôi|em|con|cháu|mẹ|bố|ba|ông|bà|anh|chị|người)\b", re.I)
_CLAUSE = re.compile(r"\s(?:thì|mà|nên|vậy)\s", re.I)
# A comma ends a context clause only when that clause describes the situation
# ("Khi bị cảm, ..."), not inside a list ("lá bưởi, lá chanh").
_CONTEXT = re.compile(r"\b(?:bị|khi|nếu|lúc|đang)\b", re.I)
_REST_FILLER = {"được", "khỏi", "hẳn", "dứt", "điểm", "dứt điểm", "hoàn toàn", "triệt", "để"}

_EN_QUESTION = re.compile(
    r"^\s*(?:can|does|do|will|would|could|is|are|may)\s+"
    r"(?:taking|eating|drinking|using|applying|doing|having|getting)?\s*"
    r"(?P<method>.+?)\s+(?:really\s+|actually\s+|completely\s+|help\s+(?:to\s+)?)?"
    r"(?:cure|cures|treat|treats|heal|heals|help|helps|relieve|relieves|reduce|reduces|lower|lowers|"
    r"work|works|improve|improves|good|effective|prevent|prevents|fight|fights|get\s+rid)\b",
    re.IGNORECASE,
)
_EN_STOP = {"the", "a", "an", "of", "for", "with", "and", "or", "to", "in", "on", "my", "your", "some",
            "taking", "eating", "drinking", "using", "applying", "doing", "having", "regular", "daily",
            "plenty", "lots", "lot", "much", "more", "enough", "extra", "large", "amounts", "amount", "every", "day", "when", "while", "after", "before"}
# Other names the documents use for the same medicine.
_EN_SYNONYMS = {"paracetamol": ("acetaminophen", "tylenol"), "acetaminophen": ("paracetamol",),
                "panadol": ("acetaminophen", "paracetamol"), "efferalgan": ("acetaminophen", "paracetamol"),
                "aspirin": ("acetylsalicylic",), "fibre": ("fiber",), "fiber": ("fibre",),
                "water": ("fluid", "liquid", "hydrat"), "fluids": ("water", "liquid"), "exercise": ("physical activity", "active")}
# Generic words that say nothing about which method ("betel leaves", "lemon
# water"): dropped when another word remains.
_EN_GENERIC = {"water", "leaves", "leaf", "juice", "tea", "oil", "powder", "extract", "supplement",
               "supplements", "food", "foods", "drink", "drinks", "medicine", "medicines", "medication", "medications", "drug", "drugs", "pills", "pill",
               "remedy", "remedies", "home", "natural", "herbal", "fresh", "hot", "cold", "warm", "raw"}
_PREFIX = 5

NOTICE = (
    "Tài liệu tham khảo không đề cập đến {method}, nên mình không thể nói {method} có tác dụng hay không. "
    "Dưới đây là những gì tài liệu nêu về chủ đề này; hãy hỏi bác sĩ trước khi dùng {method}."
)


def asked_method_vi(question: str) -> str | None:
    """The method the user asks about, in their words, or None."""
    match = _VI_QUESTION.match(" ".join(question.split()).rstrip("?.! "))
    if not match:
        return None
    rest = [w for w in match.group("rest").split() if w.casefold() not in _REST_FILLER]
    if not rest:  # "X có chữa được không": X is the condition, not a method
        return None
    # The method is the last clause before "có ...": "Bị ợ nóng thì uống thuốc
    # kháng axit", "Khi bị cảm cúm, nghỉ ngơi ..." (notice blind v1 misses).
    method = _CLAUSE.split(match.group("method"))[-1]
    head, comma, tail = method.rpartition(",")
    if comma and _CONTEXT.search(head):
        method = tail
    method = method.strip(" ,")
    if _VI_NOT_METHOD.match(method):
        return None
    method = _VI_LEAD.sub("", method).strip()
    return method if 0 < len(method.split()) <= 8 else None


def asked_method_en(english_query: str | None) -> tuple[str, ...]:
    """Content words of the method in the English query, or ()."""
    if not english_query:
        return ()
    match = _EN_QUESTION.match(english_query.strip())
    if not match:
        return ()
    words = re.findall(r"[a-z][a-z'-]+", match.group("method").casefold())
    words = [w for w in words if w not in _EN_STOP and len(w) > 2]
    specific = [w for w in words if w not in _EN_GENERIC]
    return tuple(specific or words)


def mentioned(words: Iterable[str], texts: Iterable[str]) -> bool:
    """True when any method word occurs in the texts (a word family by prefix)."""
    words = [v for w in words for v in (w, *_EN_SYNONYMS.get(w, ()))]
    keys = [w[:_PREFIX] for w in words]
    if not keys:
        return True
    corpus = " ".join(t.casefold() for t in texts if t)
    tokens = set(re.findall(r"[a-z][a-z'-]+", corpus))
    return any(any(token.startswith(key) for token in tokens) for key in keys)


def notice(question: str, english_query: str | None, evidence: Iterable[Any]) -> str | None:
    method_vi = asked_method_vi(question)
    words = asked_method_en(english_query)
    if not method_vi or not words:
        return None
    texts = [t for item in evidence for t in (getattr(item, "title", ""), getattr(item, "excerpt", ""))]
    if mentioned(words, texts):
        return None
    return NOTICE.format(method=method_vi[0].lower() + method_vi[1:])
