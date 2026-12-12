"""Follow-up questions that leave their topic out (post-demo step 2).

Contract: data/evaluation/followup_retrieval_contract_v1.json.

"Có nguy hiểm không?" after "Sỏi mật là gì?" names no topic, so the agents
(retrieval and answer alike) would work on an empty question. The resolver
asks the model only *which earlier user message names the topic*; the carry-over
itself is the existing deterministic one: earlier user messages are put before
the current message, never assistant text and never model-written text.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Callable

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_healthcare.providers.base import GenerationConfig
from ai_healthcare.services.input_guard import mentions_referent

logger = logging.getLogger(__name__)

PROMPT_PATH = Path(__file__).resolve().parents[3] / "prompts" / "followup_resolver_system_v1.md"
CONFIG = GenerationConfig(temperature=0, num_predict=32)
MAX_CARRIED = 3  # earlier messages carried at most


class FollowUpDecision(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    topic_message: int = Field(ge=0, le=20)


class FollowUpResolver:
    def __init__(self, *, provider, prompt_path: Path = PROMPT_PATH) -> None:
        self._provider = provider
        self._schema = FollowUpDecision.model_json_schema()
        self._system = (f"{prompt_path.read_text(encoding='utf-8').rstrip()}\n\n## Required JSON Schema\n\n"
                        f"{json.dumps(self._schema, separators=(',', ':'))}\n")
        self.failures = 0
        self.last_latency_ms: int | None = None

    def topic_message(self, prior: tuple[str, ...], text: str) -> int:
        """1-based index into ``prior`` of the message naming the topic; 0 = none or failure."""
        if not prior:
            return 0
        payload = {"earlier": {str(i + 1): t for i, t in enumerate(prior)}, "current": text}
        started = time.perf_counter()
        try:
            raw = self._provider.generate_json(self._system, json.dumps(payload, ensure_ascii=False),
                                               self._schema, config=CONFIG)
            index = FollowUpDecision.model_validate_json(raw).topic_message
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
        return index if index <= len(prior) else 0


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
