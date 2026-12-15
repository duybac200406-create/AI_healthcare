"""Closed-set detection of social messages (greeting, thanks, farewell, ack).

Deliberately conservative: a message counts as social only when EVERY token is
part of a small social vocabulary. Anything containing other words (for
example "dạ có" or "cảm ơn, tôi bị đau") is not social and goes through the
normal pipeline. This is conversation management, not medical classification.
"""

from __future__ import annotations

import re
from typing import Literal

from ai_healthcare.services.input_guard import fold_diacritics

SocialKind = Literal["greeting", "thanks", "farewell", "ack", "about"]

_PUNCT_RE = re.compile(r"[^\w\s]|_")
_MAX_TOKENS = 10

_FILLERS = frozenset(
    {"ban", "nhe", "nha", "oi", "a", "minh", "em", "anh", "chi",
     "nhieu", "qua", "rat", "you", "very", "much", "so", "there"}
)
_VOCAB: dict[SocialKind, frozenset[str]] = {
    "greeting": frozenset({"xin", "chao", "hello", "hi", "hey", "alo"}),
    "thanks": frozenset({"cam", "on", "thanks", "thank", "thankyou"}),
    "farewell": frozenset({"tam", "biet", "bye", "goodbye", "hen", "gap", "lai"}),
    "ack": frozenset({"ok", "oke", "okay", "vang", "da", "u", "uh", "um", "ah",
                      "hieu", "biet", "ro", "roi"}),  # "mình hiểu rồi", "biết rồi", "rõ rồi"
    # Questions about the assistant itself ("Xin chào, bạn là ai?"); added
    # after the demo rehearsal 2026-12-09 answered D18 with "out of scope".
    "about": frozenset({"xin", "chao", "hello", "hi", "la", "ai", "lam", "duoc",
                        "gi", "giup", "co", "the", "ten", "who", "are", "what",
                        "can", "do", "your", "name", "is"}),
}
_TRIGGERS: dict[SocialKind, tuple[tuple[str, ...], ...]] = {
    "greeting": (("chao",), ("hello",), ("hi",), ("hey",), ("alo",)),
    "thanks": (("cam", "on"), ("thanks",), ("thank", "you"), ("thankyou",)),
    "farewell": (("tam", "biet"), ("bye",), ("goodbye",), ("hen", "gap", "lai")),
    "ack": (("ok",), ("oke",), ("okay",), ("vang",), ("da",), ("u",),
            ("uh",), ("um",), ("ah",)),
    "about": (("la", "ai"), ("lam", "duoc", "gi"), ("giup", "duoc", "gi"),
              ("co", "the", "lam", "gi"), ("co", "the", "giup", "gi"),
              ("ten", "gi"), ("ten", "la", "gi"), ("who", "are", "you"),
              ("what", "can", "you", "do"), ("your", "name")),
}

REPLIES: dict[SocialKind, str] = {
    "greeting": (
        "Xin chào! Bạn có thể mô tả triệu chứng đang gặp hoặc đặt một câu "
        "hỏi y khoa chung."
    ),
    "thanks": (
        "Rất vui được hỗ trợ. Nội dung chỉ mang tính tham khảo và không "
        "thay thế tư vấn của nhân viên y tế."
    ),
    "farewell": "Chào bạn, chúc bạn nhiều sức khỏe.",
    "about": (
        "Mình là VẠN PHÚC, trợ lý y tế AI (bản nghiên cứu). Mình có thể: giải "
        "thích thông tin y khoa chung từ tài liệu công khai, gợi ý hướng xử "
        "lý ban đầu khi bạn mô tả triệu chứng, tra cứu thông tin thuốc, và "
        "hỗ trợ tâm lý ban đầu. Mình không chẩn đoán, không kê đơn và không "
        "thay thế nhân viên y tế; khi có dấu hiệu nguy hiểm, hãy gọi 115."
    ),
    "ack": (
        "Bạn có thể mô tả triệu chứng đang gặp hoặc đặt một câu hỏi y khoa "
        "chung."
    ),
}


def _contains(tokens: list[str], phrase: tuple[str, ...]) -> bool:
    n = len(phrase)
    return any(tuple(tokens[i : i + n]) == phrase for i in range(len(tokens) - n + 1))


def classify_social(text: str) -> SocialKind | None:
    folded = _PUNCT_RE.sub(" ", fold_diacritics(text))
    tokens = folded.split()
    if not tokens or len(tokens) > _MAX_TOKENS:
        return None

    for kind in ("greeting", "thanks", "farewell", "ack", "about"):
        vocabulary = _VOCAB[kind] | _FILLERS
        if kind not in ("ack", "about"):
            vocabulary = vocabulary | _VOCAB["ack"]  # "ok cảm ơn bạn", "vâng, chào bạn"
        if all(token in vocabulary for token in tokens) and any(
            _contains(tokens, phrase) for phrase in _TRIGGERS[kind]
        ):
            return kind
    return None
