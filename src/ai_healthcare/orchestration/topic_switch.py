"""A message that leaves an open clarification episode (2026-12-19).

Found during plan step B4: with a symptom episode open, "bệnh gút là gì" was
read as the reply to the clarifying question. A reply describes the symptom;
a question that names its own topic and asks what it is, how it spreads, how
to prevent it or whether it is inherited asks about something else. A question
without its own topic ("nguyên nhân là gì?", "nó có lây không?") stays in the
episode: it is about the symptom being clarified.

Deterministic, narrow on purpose: when unsure, the episode continues.
"""

from __future__ import annotations

import re

from ai_healthcare.orchestration.patient import explicit_patient

# Words that point at the episode's own symptom instead of naming a topic.
_NO_OWN_TOPIC = (
    r"(?:nguyên nhân|lý do|nó|đó|này|vậy|thế|cái (?:này|đó|đấy)|bệnh (?:này|đó|đấy)|"
    r"triệu chứng (?:này|đó|đấy)|tình trạng (?:này|đó|đấy)|chuyện (?:này|đó)|điều (?:này|đó))"
)
_TOPIC = r"(?P<topic>[^\W\d_][\w\s\-]{1,60}?)"
_ASKS_ABOUT_TOPIC = (
    re.compile(rf"^\s*{_TOPIC}\s+(?:là (?:gì|bệnh gì)|nghĩa là gì|có nghĩa là gì)\s*[?.!]*\s*$", re.I),
    re.compile(rf"^\s*(?:thế nào là|như thế nào là|định nghĩa)\s+{_TOPIC}\s*[?.!]*\s*$", re.I),
    re.compile(rf"^\s*{_TOPIC}\s+(?:có lây (?:không|ko)|lây (?:qua|bằng) (?:đường|cách) (?:nào|gì)|"
               rf"có di truyền (?:không|ko))\s*[?.!]*\s*$", re.I),
    re.compile(rf"^\s*(?:cách |làm sao để |làm thế nào để )?(?:phòng|phòng ngừa|phòng tránh|ngừa)\s+"
               rf"{_TOPIC}(?:\s+(?:thế nào|như thế nào|ra sao))?\s*[?.!]*\s*$", re.I),
)
# A person or an illness of someone: the message describes, it does not ask.
_DESCRIBES = re.compile(r"\b(?:tôi|mình|tớ|em|bị|đang|vẫn|còn)\b", re.I)


def asks_other_topic(text: str) -> bool:
    """True when ``text`` is a general question about a topic it names itself."""
    if explicit_patient(text) is not None or _DESCRIBES.search(text):
        return False
    for pattern in _ASKS_ABOUT_TOPIC:
        match = pattern.match(text)
        if match and not re.fullmatch(_NO_OWN_TOPIC, match["topic"].strip(), re.I):
            return True
    return False
