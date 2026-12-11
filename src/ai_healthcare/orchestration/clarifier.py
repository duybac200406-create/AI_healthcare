"""Evidence-grounded clarification (LLM proposes, deterministic code disposes).

The model may propose follow-up questions, but only after seeing the evidence
that would answer the user, and every proposal passes hard checks:

* output must validate against ``ClarifierOutput``;
* every cited evidence id must have been supplied;
* questions equal or near-equal to ones already asked are dropped;
* at most ``max_questions`` survive;
* for a Vietnamese conversation, non-Vietnamese questions are rejected and
  a question containing CJK characters is dropped;
* a question whose content words all come from the user's own text only
  echoes the complaint ("Bạn có bị ngứa mắt không?" after "mắt ... ngứa")
  and is dropped (live probe 2026-12-11);
* any failure returns ``None`` and the caller falls back to the deterministic
  gate. The clarifier can never block an answer by itself: round limits are
  enforced by the caller.
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Sequence
from typing import Any

from pydantic import ValidationError

from ai_healthcare.schemas.clarifier import ClarifierOutput
from ai_healthcare.schemas.conversation import GateDecision
from ai_healthcare.schemas.evidence import EvidenceReference
from ai_healthcare.schemas.vector import VectorSearchResult
from ai_healthcare.services.input_guard import fold_diacritics
from ai_healthcare.services.language import detect_language
from ai_healthcare.services.text_hygiene import strip_evidence_markers

logger = logging.getLogger(__name__)

_TOKEN = re.compile(r"[a-z0-9]+")
SIMILARITY_LIMIT = 0.6
MAX_QUERY_CHARS = 4000
_CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")
# Folded Vietnamese function and question words: never content.
FUNCTION_WORDS = frozenset("""
ban co bi khong la gi nao the va hay hoac kem theo cua minh toi em anh chi nhu thay cam giac
o tai khi luc da dang van con it rat qua mot cac nhung nay do duoc se chua roi voi cho ve tu den lai
nua phai khoang bao nhieu lau hien gio thuong xuyen trieu chung tinh trang hon cung tren duoi
""".split())


def _tokens(text: str) -> frozenset[str]:
    return frozenset(_TOKEN.findall(fold_diacritics(text)))


def is_repeat(candidate: str, previous: Sequence[str]) -> bool:
    """True when ``candidate`` repeats or closely rephrases a previous question."""

    cand = _tokens(candidate)
    if not cand:
        return True
    for old in previous:
        tokens = _tokens(old)
        if not tokens:
            continue
        if cand == tokens:
            return True
        if len(cand & tokens) / len(cand | tokens) >= SIMILARITY_LIMIT:
            return True
    return False


def echoes_user(question: str, user_text: str) -> bool:
    """True when every content word of ``question`` is already in ``user_text``."""
    content = _tokens(question) - FUNCTION_WORDS
    return bool(user_text) and bool(content) and content <= _tokens(user_text)


def filter_questions(
    output: ClarifierOutput,
    *,
    allowed_ids: frozenset[str],
    asked: Sequence[str],
    max_questions: int,
    user_text: str = "",
) -> tuple[str, ...]:
    kept: list[str] = []
    for question in output.questions:
        if not set(question.evidence_ids) <= allowed_ids:
            continue
        text = strip_evidence_markers(question.text)
        if len(text) < 8 or is_repeat(text, [*asked, *kept]):
            continue
        if _CJK.search(text) or echoes_user(text, user_text):
            continue
        kept.append(text)
        if len(kept) == max_questions:
            break
    return tuple(kept)


class EvidenceGroundedClarifier:
    def __init__(
        self,
        *,
        provider: Any,
        retriever: Any,
        system_prompt: str,
        top_k: int = 6,
        max_questions: int = 3,
        excerpt_chars: int = 700,
        generation_config: Any = None,
    ) -> None:
        if not callable(getattr(provider, "generate_json", None)):
            raise TypeError("provider must implement generate_json().")
        if not callable(getattr(retriever, "retrieve", None)):
            raise TypeError("retriever must implement retrieve().")
        if not 1 <= max_questions <= 3:
            raise ValueError("max_questions must be between 1 and 3.")
        self._provider = provider
        self._retriever = retriever
        self._system_prompt = system_prompt
        self._top_k = top_k
        self._max_questions = max_questions
        self._excerpt_chars = excerpt_chars
        self._config = generation_config
        self._schema = ClarifierOutput.model_json_schema()

    def decide(
        self,
        *,
        message: str,
        symptom_names: Sequence[str],
        asked: Sequence[str],
        dialogue: str | None = None,
        missing: Sequence[str] = (),
    ) -> GateDecision | None:
        """Return a decision, or ``None`` to fall back to the deterministic gate.

        ``message`` is the user's own text (used for retrieval and language
        detection); ``dialogue`` is what the model reads and may also contain
        the questions already asked. ``missing`` lists the attributes the
        deterministic gate found absent ("temporal", "severity").
        """

        try:
            return self._decide(message, symptom_names, asked, dialogue or message, tuple(missing))
        except Exception as exc:  # network, schema, retrieval: never block
            logger.warning("clarifier unavailable: %s", type(exc).__name__)
            return None

    def _decide(
        self,
        message: str,
        symptom_names: Sequence[str],
        asked: Sequence[str],
        dialogue: str,
        missing: tuple[str, ...] = (),
    ) -> GateDecision | None:
        query = message
        names = list(dict.fromkeys(symptom_names))
        if names:
            query = f"{message}\nExtracted present symptoms: {', '.join(names)}"
        query = query[:MAX_QUERY_CHARS]

        results = self._retriever.retrieve(
            query, top_k=self._top_k, filters=None, score_threshold=None
        )
        evidence = [
            EvidenceReference.from_search_result(f"E{i}", r)
            for i, r in enumerate(
                (r for r in results if isinstance(r, VectorSearchResult)), start=1
            )
            if r.source_type != "synthetic_fixture"
        ]
        if not evidence:
            return None

        payload = {
            "conversation": dialogue,
            "already_asked": list(asked),
            "missing_information": list(missing),
            "evidence": [
                {
                    "evidence_id": e.evidence_id,
                    "title": e.title,
                    "excerpt": e.excerpt[: self._excerpt_chars],
                }
                for e in evidence
            ],
        }
        raw = self._provider.generate_json(
            self._system_prompt,
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            self._schema,
            config=self._config,
        )
        try:
            output = ClarifierOutput.model_validate_json(raw)
        except (ValidationError, ValueError, TypeError):
            return None

        if output.decision == "answer":
            return GateDecision(allow=True, reason_code="clarifier_enough")

        questions = filter_questions(
            output,
            allowed_ids=frozenset(e.evidence_id for e in evidence),
            asked=asked,
            max_questions=self._max_questions,
            user_text=message,
        )
        if not questions:
            # Everything proposed was invalid or a repeat: nothing worth asking.
            return GateDecision(allow=True, reason_code="clarifier_enough")

        if detect_language(message) == "vi" and detect_language(
            " ".join(questions)
        ) == "other":
            return None  # wrong language: let the deterministic gate ask instead

        return GateDecision(
            allow=False, reason_code="clarifier_asked", questions=questions
        )
