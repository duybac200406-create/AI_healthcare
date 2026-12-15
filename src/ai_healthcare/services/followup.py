"""Follow-up questions that leave their topic out (post-demo step 2).

Contract: data/evaluation/followup_retrieval_contract_v1.json.

"Có nguy hiểm không?" after "Sỏi mật là gì?" names no topic, so the agents
(retrieval and answer alike) would work on an empty question. The resolver
asks the model only to copy the subject each message names; code checks each
is written in its own message and decides: the current message names one ->
no carry-over; else the most recent earlier message naming one. The carry-over
itself is the existing deterministic one: earlier user messages are put before
the current message, never assistant text and never model-written text.
"""

from __future__ import annotations

import json
import logging
import re
import time
import unicodedata
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_healthcare.providers.base import GenerationConfig
from ai_healthcare.services.input_guard import mentions_referent

logger = logging.getLogger(__name__)

# v4 (2026-12-13, after blind v1 FAIL and dev v2): the model only copies the
# subject each message names; code decides. v1/v2 asked for a message number
# (v2 picked the follow-up just before, which names nothing); v3 asked for the
# subject of the conversation and kept the first one in A -> B -> follow-up.
PROMPT_PATH = Path(__file__).resolve().parents[3] / "prompts" / "followup_resolver_system_v4.md"
CONFIG = GenerationConfig(temperature=0, num_predict=160)
MAX_CARRIED = 3  # earlier messages carried at most


class MessageSubjects(BaseModel):
    """One subject per message, the current message last."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    subjects: list[str] = Field(max_length=21)


def _fold(text: str) -> str:
    return " ".join(unicodedata.normalize("NFC", text).casefold().split())


def _contains(text: str, subject: str) -> bool:
    return re.search(rf"(?<!\w){re.escape(subject)}(?!\w)", _fold(text)) is not None


# Words that say what is asked about a subject, never the subject itself (dev v2:
# the model returned "phòng ngừa", "biến chứng", "nguyên nhân do đâu?").
ASPECT_WORDS = frozenset("""
phòng ngừa tránh điều trị chữa khỏi được biến chứng chẩn đoán nguyên nhân do đâu triệu dấu hiệu
biểu hiện nguy hiểm lây di truyền thuốc cách gì là như thế nào có không bao lâu ai dễ mắc phải tái
phát kiêng ăn khám bác sĩ xét nghiệm sao vậy làm để
""".split())


def _named(message: str, subject: str) -> bool:
    folded = _fold(subject).strip(" .,;:!?\"'")
    if not folded or set(re.findall(r"\w+", folded)) <= ASPECT_WORDS:
        return False
    return _contains(message, folded)


def topic_index(prior: tuple[str, ...], text: str, subjects: MessageSubjects) -> int:
    """Deterministic decision. A subject counts only when it is written in its
    own message. 0 when the current message names one, or when no earlier
    message does; otherwise the most recent earlier message naming one (1-based)."""
    found = subjects.subjects
    if len(found) != len(prior) + 1 or _named(text, found[-1]):
        return 0
    for index in range(len(prior), 0, -1):
        if _named(prior[index - 1], found[index - 1]):
            return index
    return 0


class FollowUpResolver:
    def __init__(self, *, provider, prompt_path: Path = PROMPT_PATH) -> None:
        self._provider = provider
        self._schema = MessageSubjects.model_json_schema()
        self._system = (f"{prompt_path.read_text(encoding='utf-8').rstrip()}\n\n## Required JSON Schema\n\n"
                        f"{json.dumps(self._schema, separators=(',', ':'))}\n")
        self.failures = 0
        self.last_latency_ms: int | None = None

    def topic_message(self, prior: tuple[str, ...], text: str) -> int:
        """1-based index into ``prior`` of the message naming the topic; 0 = none or failure."""
        if not prior:
            return 0
        payload = {"messages": [*prior, text]}
        started = time.perf_counter()
        try:
            raw = self._provider.generate_json(self._system, json.dumps(payload, ensure_ascii=False),
                                               self._schema, config=CONFIG)
            subjects = MessageSubjects.model_validate_json(raw)
        except (ValidationError, ValueError, TypeError) as exc:
            self.failures += 1
            logger.warning("follow-up decision rejected: %s", type(exc).__name__)
            return 0
        except Exception as exc:  # provider/network failures: no carry-over
            self.failures += 1
            logger.warning("follow-up resolver failed: %s", type(exc).__name__)
            return 0
        finally:
            self.last_latency_ms = int((time.perf_counter() - started) * 1000)
        return topic_index(prior, text, subjects)


def carry_over(prior: tuple[str, ...], text: str, *, names_medicine: Callable[[str], bool],
               resolver: FollowUpResolver | None = None, resolver_for_referents: bool = False) -> str:
    """The message the agents work on: ``text`` alone or preceded by earlier user messages.

    Referent rule (user decision 2026-12-02): "nó", "thuốc đó"… carry the
    previous user message, unless the message names its own medicine. With a
    resolver, a message without such a referent (or every message, when
    ``resolver_for_referents``) carries the earlier messages from the one that
    names the topic: that message and at most MAX_CARRIED - 1 later ones.
    """
    if not prior:
        return text
    referent = mentions_referent(text) and not names_medicine(text)
    if resolver is None or (referent and not resolver_for_referents):
        return f"{prior[-1]}\n{text}" if referent else text
    index = resolver.topic_message(prior, text)
    if index == 0:
        return text
    # The topic message always stays; then the latest messages after it.
    carried = (prior[index - 1], *prior[index:][-(MAX_CARRIED - 1):])
    return "\n".join((*carried, text))
