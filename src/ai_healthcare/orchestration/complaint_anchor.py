"""Deterministic complaint anchor for the symptom agent.

qwen3:8b does not always extract self-care complaints that are conditions
rather than sensations ("say xe" = motion sickness): the turn then asks the
user to describe a symptom they already named (demo probe 2026-12-10). When
the model extracted no present symptom and the user's own words contain a
complaint phrase of the OTC table (whole words, not negated in its clause),
that phrase is added as a present symptom. The phrase is an exact excerpt of
the user message (contract of ``SymptomMention.reported_text``); attributes
stay empty, so the sufficiency gate still decides whether to ask.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from ai_healthcare.agents.base import BaseAgent
from ai_healthcare.schemas.symptom import SymptomExtractionOutput, SymptomMention
from ai_healthcare.services.otc_suggestions import _mentions_phrase, load_table


def find_complaint(text: str, table: dict | None = None) -> tuple[str, str] | None:
    """(English name, exact excerpt) of the first complaint phrase in ``text``."""
    table = table or load_table()
    text = unicodedata.normalize("NFC", text or "")
    for group in table["groups"]:
        for phrase in sorted(group["match"]["vi"], key=len, reverse=True):
            if not _mentions_phrase(text, phrase):
                continue
            match = re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text, re.IGNORECASE)
            if match:
                return group["match"]["en"][0], match.group(0)
    return None


class ComplaintAnchoredSymptomAgent(BaseAgent):
    """Wraps the symptom agent; only adds, and only when nothing was found."""

    def __init__(self, inner: BaseAgent) -> None:
        self._inner = inner

    @property
    def name(self):
        return self._inner.name

    def execute(self, task: Any, context: dict[str, Any]) -> Any:
        output = self._inner.execute(task, context)
        if not isinstance(output, SymptomExtractionOutput):
            return output
        if any(m.polarity == "present" for m in output.symptoms):
            return output
        found = find_complaint(context.get("user_message", ""))
        if found is None:
            return output
        name, excerpt = found
        mention = SymptomMention(
            name=name, name_vi=excerpt, reported_text=excerpt, polarity="present",
            onset_text=None, duration_text=None, severity_text=None, body_site_text=None,
        )
        return output.model_copy(update={
            "status": "extracted",
            "symptoms": (*output.symptoms, mention),
            "follow_up_questions": (),
        })
