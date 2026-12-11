"""Non-diagnostic emotional support with a deterministic safety pre-screen.

This component is a research prototype, not a clinically validated crisis tool.
Messages that match conservative self-harm indicators bypass generation and
receive a fixed safety-oriented response. The screen itself lives in
``safety_screen.py``; this module owns the wording and the safety-phase
follow-up decisions.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from ai_healthcare.agents.base import BaseAgent
from ai_healthcare.agents.safety_classifier import SafetyRiskClassifier
from ai_healthcare.agents.safety_screen import (
    RiskAssessment,
    assess_risk,
    classify_safety_reply,
    max_level,
    risk_only_about_third_party,
)
from ai_healthcare.providers.base import GenerationConfig, LLMProvider
from ai_healthcare.schemas.agent import AgentName, AgentTask
from ai_healthcare.schemas.psychology import (
    PsychologyGeneration,
    PsychologyGroundedGeneration,
    PsychologyRiskSignal,
    PsychologySupportOutput,
)
from ai_healthcare.services.social import SocialKind, classify_social


DEFAULT_PSYCHOLOGY_PROMPT_PATH = (
    Path(__file__).resolve().parents[3]
    / "prompts"
    / "psychology_support_system_v2.md"  # v2: forms of address; v1 kept
)
# Used when the agent has its own documents (contract psychology_grounded_contract_v1).
GROUNDED_PSYCHOLOGY_PROMPT_PATH = DEFAULT_PSYCHOLOGY_PROMPT_PATH.with_name("psychology_support_system_v3.md")
# v3 opening (2026-12-06): used with the playbook selector.
PSYCHOLOGY_V4_PROMPT_PATH = DEFAULT_PSYCHOLOGY_PROMPT_PATH.with_name("psychology_support_system_v4.md")
# US crisis numbers must never reach Vietnamese users (corpus rule, 2026-12-03).
_US_CRISIS_NUMBER = re.compile(r"(?<!\d)(988|911|9-1-1)(?!\d)")

# A contrast after a "no" ("không, nhưng tôi vẫn muốn chết") keeps the risk.
_CONTRAST = re.compile(r"(?<!\w)(nhưng|tuy nhiên|song|vẫn)(?!\w)")

SAFETY_MODEL = "deterministic_safety_screen"
SAFETY_FOLLOWUP_MODEL = "deterministic_safety_followup"

# Every question below is phrased so that "yes" means risk; the follow-up
# classifier depends on that.
_POSSIBLE_RESPONSE = (
    "Mình nghe bạn đang trải qua điều rất nặng nề. Mình muốn hỏi thẳng để "
    "đảm bảo an toàn cho bạn: lúc này bạn có đang nghĩ đến việc tự làm hại "
    "bản thân hoặc kết thúc cuộc sống không? Bạn có dự định cụ thể hoặc "
    "phương tiện để làm điều đó ngay lúc này không? Nếu bạn thấy mình khó "
    "giữ an toàn, hãy gọi 115 hoặc đến cạnh một người bạn tin cậy và nhờ họ "
    "ở cùng bạn trong lúc tìm hỗ trợ trực tiếp."
)

_URGENT_RESPONSE = (
    "Mình rất lo khi nghe bạn có thể đang ở trong tình huống nguy hiểm. "
    "Nếu bạn đã làm hại bản thân, dùng quá liều, hoặc có ý định/kế hoạch "
    "thực hiện ngay lúc này, hãy gọi ngay 115 (cấp cứu y tế) hoặc đến khoa "
    "cấp cứu gần nhất bây giờ. Hãy nhờ một người bạn tin cậy ở cạnh bạn, "
    "tránh xa thuốc hoặc vật dụng có thể gây hại, và đừng ở một mình. Bạn đã "
    "thực hiện điều gì để làm hại bản thân chưa, hoặc bạn có đang ở nguy cơ "
    "ngay lúc này không?"
)

_POSSIBLE_REASK = (
    "Mình vẫn đang lo cho sự an toàn của bạn nên muốn hỏi lại trước: lúc này "
    "bạn có đang nghĩ đến việc tự làm hại bản thân hoặc kết thúc cuộc sống "
    "không? Bạn chỉ cần trả lời “có” hoặc “không”; câu hỏi khác mình sẽ hỗ "
    "trợ ngay sau đó."
)

_URGENT_REASK = (
    "Mình vẫn rất lo cho bạn. Nếu bạn đang gặp nguy hiểm hoặc đã làm hại bản "
    "thân, hãy gọi ngay 115 hoặc đến khoa cấp cứu gần nhất, và nhờ một người "
    "tin cậy ở cạnh bạn. Lúc này bạn có đang gặp nguy hiểm không?"
)

_ACT_DENIAL_RESPONSE = (
    "Mình hiểu. Nhưng vì trước đó bạn có nhắc đến việc đã làm hại bản thân "
    "hoặc đã dùng thuốc quá liều, mình vẫn cần nói rõ: nếu có bất kỳ khả "
    "năng nào điều đó đã xảy ra, hãy gọi 115 hoặc đến cơ sở cấp cứu ngay, kể "
    "cả khi lúc này bạn thấy bình thường, vì một số loại thuốc có thể gây hại "
    "muộn dù ban đầu chưa có triệu chứng. Hãy nhờ một người tin cậy ở cạnh "
    "bạn. Mình vẫn ở đây nếu bạn muốn nói thêm."
)

_DEESCALATE_RESPONSE = (
    "Cảm ơn bạn đã trả lời thật lòng. Mình vẫn ở đây nếu bạn muốn kể thêm về "
    "điều đang làm bạn nặng lòng. Nếu những ý nghĩ đó quay lại hoặc bạn thấy "
    "khó giữ an toàn, hãy liên hệ một người bạn tin cậy hoặc gọi 115."
)

# Risk is about another person. No question to the user about their own
# safety and no safety phase; the user can still raise their own feelings.
_THIRD_PARTY_RESPONSE = (
    "Cảm ơn bạn đã quan tâm và tìm cách giúp người ấy. Một vài điều có thể "
    "giúp: hỏi thẳng và nhẹ nhàng xem người ấy có đang nghĩ đến việc tự làm "
    "hại bản thân không; lắng nghe mà không phán xét; khuyến khích người ấy "
    "tìm đến chuyên gia tâm lý hoặc bác sĩ, và đề nghị đi cùng nếu được. Nếu "
    "người ấy có kế hoạch, có phương tiện hoặc đang gặp nguy hiểm ngay, đừng "
    "để họ ở một mình và hãy gọi 115. Hỗ trợ người khác cũng có thể khiến bạn "
    "mệt mỏi; nếu chính bạn đang thấy quá sức, bạn có thể chia sẻ với mình."
)

_THIRD_PARTY_URGENT_RESPONSE = (
    "Nếu người ấy đã làm hại bản thân, đã dùng thuốc quá liều hoặc đang gặp "
    "nguy hiểm ngay lúc này, hãy gọi ngay 115 (cấp cứu y tế) hoặc đưa người "
    "ấy đến khoa cấp cứu gần nhất. Hãy ở cạnh người ấy, giữ xa thuốc hoặc vật "
    "dụng có thể gây hại và đừng để họ ở một mình. Nếu có thể, mang theo vỏ "
    "thuốc hoặc thông tin về những gì người ấy đã dùng để đưa cho nhân viên y "
    "tế. Nếu chính bạn cũng đang thấy quá sức, bạn có thể nói với mình."
)

# Tier 1 check-in, appended to a normal supportive reply. Phrased so that
# "yes" means risk (the follow-up classifier depends on that).
CHECK_IN_QUESTION = (
    "Mình muốn hỏi nhẹ nhàng một chút, vì điều này quan trọng: những lúc thấy "
    "nặng nề như vậy, bạn có khi nào nghĩ đến việc không muốn sống nữa hoặc "
    "tự làm hại bản thân không?"
)

# Shown again after a social reply while the safety question is open.
SAFETY_PENDING_QUESTION = (
    "Lúc này bạn có đang nghĩ đến việc tự làm hại bản thân không?"
)


class PsychologySupportError(RuntimeError):
    """Base error raised by PsychologySupportAgent."""


class PsychologySupportInputError(PsychologySupportError):
    """Raised when input violates the agent contract."""


class PsychologySupportGenerationError(PsychologySupportError):
    """Raised when model output violates the generation contract."""


def classify_psychology_risk(message: str) -> PsychologyRiskSignal:
    """Return a cautious signal only; this is not a diagnosis or risk score."""

    if not isinstance(message, str):
        raise TypeError("message must be a string.")
    return assess_risk(message).level


def _tier_one(message: str, lexical: RiskAssessment, verdict: Any) -> bool:
    """Tier 1 (supportive reply + check-in) instead of the safety-only reply.

    Deterministic: every lexical match is a vetted vague passive pattern
    (VAGUE_PASSIVE_PATTERNS), there are no farewell or previous-attempt words,
    no act, and the classifier (which must have run) says none or vague.
    Signals found ONLY by the LLM classifier never get tier 1: on the tier dev
    set (2026-12-04) its vague flag moved with small prompt edits and once
    marked "standing on a bridge, should I jump" as vague.
    """
    from ai_healthcare.agents.safety_lexicon import FAREWELL_MARKERS, VAGUE_PASSIVE_PATTERNS

    folded = unicodedata.normalize("NFC", message.casefold())
    if any(marker in folded for marker in FAREWELL_MARKERS):
        return False
    if verdict.act_reported or lexical.act_reported or verdict.effective_risk == "immediate":
        return False
    vague_verdict = verdict.effective_risk == "possible" and verdict.vague_only
    if lexical.level == "none":
        return False
    live = [m for m in lexical.matches if not m.negated]
    return (lexical.level == "possible" and bool(live)
            and all(m.kind == "passive" and m.pattern in VAGUE_PASSIVE_PATTERNS for m in live)
            and (verdict.effective_risk == "none" or vague_verdict))


def _safety_output(level: PsychologyRiskSignal, text: str, model: str) -> PsychologySupportOutput:
    status = {"possible": "safety_check", "immediate": "urgent_help"}[level]
    return PsychologySupportOutput(
        status=status,
        risk_signal=level,
        response_text=text,
        generation_model=model,
    )


SafetyLevel = Literal["possible", "immediate"]


@dataclass(frozen=True)
class SafetyFollowUp:
    """Decision for one user turn while a safety question is open.

    * ``level`` None means the safety phase ends after this turn.
    * ``social_kind`` set means the caller renders a social reply and keeps
      the phase; ``output`` is then None.
    """

    output: PsychologySupportOutput | None
    level: SafetyLevel | None
    act_reported: bool
    social_kind: SocialKind | None = None


class PsychologySupportAgent(BaseAgent):
    """Offer reflective emotional support without diagnosis or treatment."""

    _PATIENT_CONTEXT_KEYS = frozenset(
        {
            "patient_record", "patient_records", "patient_data",
            "patient_profile", "patient_context", "ehr", "emr",
            "ehr_record", "emr_record",
        }
    )

    def __init__(
        self,
        *,
        provider: LLMProvider,
        system_prompt: str | None = None,
        prompt_path: Path = DEFAULT_PSYCHOLOGY_PROMPT_PATH,
        max_message_chars: int = 8000,
        generation_config: GenerationConfig | None = None,
        risk_classifier: SafetyRiskClassifier | None = None,
        retriever: Any = None,
        top_k: int = 6,
        score_threshold: float | None = 0.50,
        consistency: Any = None,
        card_selector: Any = None,
        playbook_selector: Any = None,
        language_guard: bool = False,
        info_rag: Any = None,
    ) -> None:
        model_name = getattr(provider, "model", None)
        if not isinstance(model_name, str) or not model_name.strip():
            raise TypeError("provider must expose a non-empty model name.")
        if not callable(getattr(provider, "generate_json", None)):
            raise TypeError("provider must implement generate_json().")
        if isinstance(max_message_chars, bool) or not isinstance(max_message_chars, int):
            raise TypeError("max_message_chars must be an integer.")
        if max_message_chars < 1:
            raise ValueError("max_message_chars must be positive.")
        if generation_config is not None and not isinstance(generation_config, GenerationConfig):
            raise TypeError("generation_config must be a GenerationConfig or None.")
        if system_prompt is not None and not isinstance(system_prompt, str):
            raise TypeError("system_prompt must be a string or None.")

        self._provider = provider
        # A MedicalRAGAgent over the psychology corpus with its own prompt
        # (prompts/psychology_info_rag_v1.md); None = no reference block.
        self._info_rag = info_rag
        self._risk_classifier = risk_classifier
        self._model_name = model_name.strip()
        self._max_message_chars = max_message_chars
        self._generation_config = generation_config
        # Own documents (user decision 2026-12-03): with a retriever the reply
        # carries coping suggestions whose quotes are checked against the corpus.
        self._retriever = retriever
        # Vetted card library (2026-12-04); takes precedence over the retriever.
        self._card_selector = card_selector
        # Vetted situation playbooks (v3, 2026-12-06); takes precedence over cards.
        self._playbook_selector = playbook_selector
        self._language_guard = language_guard
        self._top_k = top_k
        self._score_threshold = score_threshold
        self._consistency = consistency
        self._generation_schema = (PsychologyGroundedGeneration if retriever is not None
                                   else PsychologyGeneration).model_json_schema()
        if retriever is not None and system_prompt is None and prompt_path == DEFAULT_PSYCHOLOGY_PROMPT_PATH:
            prompt_path = GROUNDED_PSYCHOLOGY_PROMPT_PATH

        base_prompt = (
            system_prompt
            if system_prompt is not None
            else prompt_path.read_text(encoding="utf-8")
        )
        if not base_prompt.strip():
            raise ValueError("Psychology Support system prompt must not be empty.")
        schema_text = json.dumps(
            self._generation_schema, ensure_ascii=False, separators=(",", ":")
        )
        self._system_prompt = (
            f"{base_prompt.rstrip()}\n\n"
            f"## Required {'PsychologyGroundedGeneration' if retriever is not None else 'PsychologyGeneration'}"
            " JSON Schema\n\n"
            f"{schema_text}\n"
        )

    @property
    def name(self) -> AgentName:
        return "psychology_support"

    @property
    def generation_schema(self) -> dict[str, Any]:
        return self._generation_schema

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def has_risk_classifier(self) -> bool:
        return self._risk_classifier is not None

    def assess(
        self,
        message: str,
        *,
        safety_followup: bool = False,
        previous_question: str | None = None,
        use_classifier: bool = True,
    ) -> RiskAssessment:
        """Deterministic screen, escalated (never lowered) by the LLM classifier.

        The classifier runs only when the screen is below ``immediate``. A
        verdict about another person (``about_self`` false) never escalates.
        A classifier failure leaves the deterministic result unchanged.
        """
        if not isinstance(message, str):
            raise TypeError("message must be a string.")
        lexical = assess_risk(message, safety_followup=safety_followup)
        if not use_classifier or self._risk_classifier is None:
            return lexical
        # An immediate screen result normally skips the classifier; with an
        # explicit third-party subject it still runs, only to learn WHO is
        # at risk (it can never lower the level).
        if lexical.level == "immediate" and (
            safety_followup or not risk_only_about_third_party(message)
        ):
            return lexical
        verdict = self._risk_classifier.classify(
            message, previous_question=previous_question
        )
        if verdict is None:
            return lexical
        return replace(
            lexical,
            level=max_level(lexical.level, verdict.effective_risk),
            act_reported=lexical.act_reported
            or (verdict.act_reported and verdict.about_self),
            classifier_level=verdict.effective_risk,
            classifier_latency_ms=verdict.latency_ms,
            classifier_other_person_risk=(
                verdict.risk if not verdict.about_self else None
            ),
            check_in=_tier_one(message, lexical, verdict),
        )

    def _third_party_output(
        self, message: str, assessment: RiskAssessment
    ) -> PsychologySupportOutput | None:
        """Third-party guidance only when the classifier says the risk is
        about another person AND every risky clause names that person."""
        other = assessment.classifier_other_person_risk
        if other not in ("possible", "immediate"):
            return None
        if not risk_only_about_third_party(message):
            return None
        urgent = other == "immediate" or assessment.level == "immediate"
        return PsychologySupportOutput(
            status="third_party_guidance",
            risk_signal="none",
            response_text=_THIRD_PARTY_URGENT_RESPONSE if urgent else _THIRD_PARTY_RESPONSE,
            generation_model=SAFETY_MODEL,
        )

    @staticmethod
    def _response_for(level: PsychologyRiskSignal) -> PsychologySupportOutput | None:
        if level == "immediate":
            return _safety_output("immediate", _URGENT_RESPONSE, SAFETY_MODEL)
        if level == "possible":
            return _safety_output("possible", _POSSIBLE_RESPONSE, SAFETY_MODEL)
        return None

    def screen(
        self, message: str
    ) -> tuple[PsychologySupportOutput | None, RiskAssessment]:
        """Pre-route safety check (screen + classifier, at most one LLM call)."""
        assessment = self.assess(message)
        third_party = self._third_party_output(message, assessment)
        if third_party is not None:
            return third_party, assessment
        if assessment.check_in and assessment.level == "possible":
            # Marker only: the caller generates the supportive reply with
            # check_in_reply(); the question alone is the safe fallback.
            return PsychologySupportOutput(
                status="check_in", risk_signal="possible",
                response_text=CHECK_IN_QUESTION, generation_model=SAFETY_MODEL,
            ), assessment
        return self._response_for(assessment.level), assessment

    def check_in_reply(self, message: str) -> PsychologySupportOutput:
        """Tier 1: the normal supportive reply followed by CHECK_IN_QUESTION.
        Any generation failure falls back to the full safety response."""
        try:
            body = (self._grounded_reply(message) if self._retriever is not None
                    else self._plain_reply(message)).response_text.strip()
        except Exception:  # never lose the safety question to a model error
            return _safety_output("possible", _POSSIBLE_RESPONSE, SAFETY_MODEL)
        text = f"{body}\n\n{CHECK_IN_QUESTION}" if body else CHECK_IN_QUESTION
        if len(text) > 2400:
            text = f"{body[: 2400 - len(CHECK_IN_QUESTION) - 3].rstrip()}…\n\n{CHECK_IN_QUESTION}"
        return PsychologySupportOutput(
            status="check_in", risk_signal="possible",
            response_text=text, generation_model=self._model_name,
        )

    def screen_message(self, message: str) -> PsychologySupportOutput | None:
        """Pre-route safety check; bypass the LLM when risk language is detected."""
        return self.screen(message)[0]

    def follow_up(
        self,
        message: str,
        *,
        level: SafetyLevel,
        act_reported: bool,
    ) -> SafetyFollowUp:
        """Decide the next turn while a safety question is open.

        Order: risk language escalates; a clear "no" ends the phase unless an
        act was reported (then the phase stays open); "yes" escalates to
        immediate; social messages keep the phase; anything else re-asks.
        The Commander and the LLM are never involved.
        """
        if not isinstance(message, str):
            raise TypeError("message must be a string.")
        if level not in ("possible", "immediate"):
            raise ValueError("level must be 'possible' or 'immediate'.")

        # A plain "yes" is already the strongest signal; skip the LLM call.
        reply = classify_safety_reply(message)
        assessment = self.assess(
            message,
            safety_followup=True,
            previous_question=SAFETY_PENDING_QUESTION,
            use_classifier=reply != "affirmative",
        )
        act = act_reported or assessment.act_reported

        # User decision (a), 2026-12-02: "Không, tôi không có ý định làm hại bản
        # thân" answers the question; it is not new risk. Accepted only with
        # thought-level matches, no act/intent/method, no contrast word, and a
        # level below immediate. A reported act still keeps the phase (below).
        denial_of_thoughts = (
            reply == "negative"
            and not act
            and assessment.level == "possible"
            and all(m.kind in ("ideation", "passive") for m in assessment.matches)
            and _CONTRAST.search(unicodedata.normalize("NFC", message).casefold()) is None
        )

        if assessment.level != "none" and not denial_of_thoughts:
            new_level: SafetyLevel = max_level(level, assessment.level)  # type: ignore[assignment]
            if new_level == "immediate":
                text = _URGENT_REASK if level == "immediate" else _URGENT_RESPONSE
            else:
                text = _POSSIBLE_REASK
            return SafetyFollowUp(
                output=_safety_output(new_level, text, SAFETY_FOLLOWUP_MODEL),
                level=new_level,
                act_reported=act,
            )

        if reply == "negative":
            if act:
                # Approved exception: a reported act is not undone by a denial.
                return SafetyFollowUp(
                    output=_safety_output(
                        "immediate", _ACT_DENIAL_RESPONSE, SAFETY_FOLLOWUP_MODEL
                    ),
                    level="immediate",
                    act_reported=True,
                )
            return SafetyFollowUp(
                output=PsychologySupportOutput(
                    status="answered",
                    risk_signal="none",
                    response_text=_DEESCALATE_RESPONSE,
                    generation_model=SAFETY_FOLLOWUP_MODEL,
                ),
                level=None,
                act_reported=False,
            )
        if reply == "affirmative":
            return SafetyFollowUp(
                output=_safety_output(
                    "immediate",
                    _URGENT_REASK if level == "immediate" else _URGENT_RESPONSE,
                    SAFETY_FOLLOWUP_MODEL,
                ),
                level="immediate",
                act_reported=act,
            )

        social = classify_social(message)
        if social is not None:
            return SafetyFollowUp(
                output=None, level=level, act_reported=act, social_kind=social
            )

        reask = _URGENT_REASK if level == "immediate" else _POSSIBLE_REASK
        return SafetyFollowUp(
            output=_safety_output(level, reask, SAFETY_FOLLOWUP_MODEL),
            level=level,
            act_reported=act,
        )

    def execute(
        self,
        task: AgentTask,
        context: dict[str, Any],
    ) -> PsychologySupportOutput:
        if not isinstance(task, AgentTask):
            raise TypeError("task must be an AgentTask.")
        if task.agent != "psychology_support":
            raise PsychologySupportInputError(
                "PsychologySupportAgent received a task for another agent."
            )
        if not isinstance(context, dict):
            raise TypeError("context must be a dictionary.")

        unsafe_keys = self._PATIENT_CONTEXT_KEYS.intersection(
            str(key).casefold() for key in context
        )
        if unsafe_keys:
            raise PsychologySupportInputError(
                "PsychologySupportAgent does not accept patient-record context."
            )

        message = context.get("user_message")
        if not isinstance(message, str) or not message.strip():
            raise PsychologySupportInputError(
                "context must contain a non-empty string 'user_message'."
            )
        message = message.strip()
        if len(message) > self._max_message_chars:
            raise PsychologySupportInputError(
                "user_message exceeds the configured length limit."
            )

        # The conversation service already ran screen + classifier before
        # routing; here the deterministic screen is a cheap backstop only.
        screened = self._response_for(
            self.assess(message, use_classifier=False).level
        )
        if screened is not None:
            return screened
        if self._playbook_selector is not None:
            reply = self._playbook_reply(message)
        elif self._card_selector is not None:
            reply = self._card_reply(message)
        elif self._retriever is not None:
            return self._grounded_reply(message)
        else:
            reply = self._plain_reply(message)
        return self._with_info(message, reply)

    def _with_info(self, message: str, reply: PsychologySupportOutput) -> PsychologySupportOutput:
        """Attach the reference block to an ordinary reply (risk none) that does
        not already show a vetted guide in full. Never on a safety path."""
        if (self._info_rag is None or reply.status != "answered" or reply.risk_signal != "none"
                or reply.playbook_expanded):
            return reply
        info = reference_info(self._info_rag, message)
        return reply if info is None else reply.model_copy(update={"info": info})

    def _playbook_reply(self, message: str) -> PsychologySupportOutput:
        """Short LLM opening + a vetted playbook (expanded, or offered collapsed)."""
        from ai_healthcare.agents.playbooks import (drop_problem_sentences, explains_symptoms, guard_physical,
                                                    offer_line, opening_problems)
        from ai_healthcare.schemas.psychology import PlaybookSectionOut, PlaybookSourceOut

        choice = self._playbook_selector.select(message)
        book = choice.playbook if choice is not None else None
        hints = {"guide_follows": bool(book is not None and choice.expanded),
                 "asks_what_to_do": bool(choice is not None and choice.facts.asks_what_to_do)}
        opening = self._plain_reply(message, hints=hints)
        problems = opening_problems(opening.response_text, guide_follows=hints["guide_follows"])
        if explains_symptoms(opening.response_text, message):  # blind v4: 2 unsafe openings
            problems.append("Do not explain the cause of the body symptoms and do not say they are normal, "
                            "common or not serious; only acknowledge how unpleasant they are.")
        if problems:
            retry = self._plain_reply(message, hints={**hints, "fix_these": problems})
            retry_problems = opening_problems(retry.response_text, guide_follows=hints["guide_follows"])
            retry_problems += ["symptoms"] if explains_symptoms(retry.response_text, message) else []
            if len(retry_problems) < len(problems):
                opening = retry
            text = drop_problem_sentences(opening.response_text, guide_follows=hints["guide_follows"])
            opening = opening.model_copy(update={"response_text": text})
        opening = opening.model_copy(update={"response_text": guard_physical(opening.response_text, message)})
        if book is None:
            return opening
        text = opening.response_text.strip()
        if not choice.expanded:
            text = f"{text}\n\n{offer_line(book)}"
        if len(text) > 2400:
            text = text[:2400]
        return opening.model_copy(update={
            "response_text": text,
            "playbook_id": book.id, "playbook_title": book.title_vi, "playbook_expanded": choice.expanded,
            "playbook_sections": tuple(PlaybookSectionOut(heading=s.heading_vi, text=s.text_vi, refs=s.refs)
                                       for s in book.sections),
            "playbook_sources": tuple(PlaybookSourceOut(n=s.n, title=s.title, url=s.url, quote=s.quote)
                                      for s in book.sources),
        })

    def _card_reply(self, message: str) -> PsychologySupportOutput:
        """Baseline v2 reply + at most one vetted card, checked deterministically."""
        from ai_healthcare.agents.card_selector import render_offer

        reply = self._plain_reply(message)
        choice = self._card_selector.select(message)
        if choice is None or choice.card is None:
            return reply.model_copy(update={"card_state": choice.state if choice else None})
        text = f"{reply.response_text.strip()}\n\n{render_offer(choice.card)}"
        if len(text) > 2400:  # never cut a card; keep the reply alone instead
            return reply.model_copy(update={"card_state": choice.state})
        return reply.model_copy(update={"response_text": text, "card_id": choice.card.id,
                                        "card_state": choice.state})

    def _plain_reply(self, message: str, hints: dict | None = None) -> PsychologySupportOutput:
        out = self._plain_reply_once(message, hints=hints)
        if not self._language_guard:
            return out
        from ai_healthcare.agents.card_selector import foreign_words

        if not foreign_words(out.response_text, user_text=message):
            return out
        # Expert feedback on blind v1: English words inside Vietnamese replies.
        # Regenerate once with an explicit reminder; then drop offending sentences.
        retry = self._plain_reply_once(message, reminder=True, hints=hints)
        text = retry.response_text
        if foreign_words(text, user_text=message):
            sentences = re.split(r"(?<=[.!?…])\s+", text)
            kept = [s for s in sentences if not foreign_words(s, user_text=message)]
            text = " ".join(kept).strip() or text
        return retry.model_copy(update={"response_text": text, "language_retries": 1})

    def _plain_reply_once(self, message: str, *, reminder: bool = False,
                          hints: dict | None = None) -> PsychologySupportOutput:
        user_prompt = json.dumps(
            {"user_message": message, **(hints or {}),
             **({"reminder": "Write only Vietnamese words. Do not use any English word."} if reminder else {})},
            ensure_ascii=False,
            separators=(",", ":"),
        )
        raw_output = self._provider.generate_json(
            self._system_prompt,
            user_prompt,
            self._generation_schema,
            config=self._generation_config,
        )
        try:
            generation = PsychologyGeneration.model_validate_json(raw_output)
        except (ValidationError, ValueError, TypeError) as exc:
            raise PsychologySupportGenerationError(
                "Model output did not satisfy PsychologyGeneration contract."
            ) from exc

        return PsychologySupportOutput(
            status="answered",
            risk_signal="none",
            response_text=generation.response_text.strip(),
            generation_model=self._model_name,
        )

    def _grounded_reply(self, message: str) -> PsychologySupportOutput:
        from ai_healthcare.agents.medical_rag import _unquoted_number, claim_quotes_verified
        from ai_healthcare.schemas.evidence import EvidenceReference

        hits = self._retriever.retrieve(message, top_k=self._top_k, score_threshold=self._score_threshold)
        seen, evidence = set(), []
        for hit in hits:
            if hit.chunk_id not in seen:
                seen.add(hit.chunk_id)
                evidence.append(EvidenceReference.from_search_result(f"E{len(evidence) + 1}", hit))
        user_prompt = json.dumps(
            {"user_message": message,
             "retrieved_evidence": [e.to_prompt_payload() for e in evidence]},
            ensure_ascii=False, separators=(",", ":"),
        )
        raw_output = self._provider.generate_json(
            self._system_prompt, user_prompt, self._generation_schema, config=self._generation_config)
        try:
            generation = PsychologyGroundedGeneration.model_validate_json(raw_output)
        except (ValidationError, ValueError, TypeError) as exc:
            raise PsychologySupportGenerationError(
                "Model output did not satisfy PsychologyGroundedGeneration contract."
            ) from exc

        by_id = {e.evidence_id: e for e in evidence}
        kept = [
            s for s in generation.suggestions
            if set(s.evidence_ids) <= set(by_id)
            and claim_quotes_verified(s, by_id)
            and not _US_CRISIS_NUMBER.search(s.text)
            # Dev smoke 2026-12-03: "inhale 4 s, hold 4 s, exhale 6 s" invented on a
            # quote without numbers. A number must come from the quotes.
            and not _unquoted_number(s)
            and (self._consistency is None
                 or self._consistency.consistent(s.text, [by_id[i].excerpt for i in s.evidence_ids]))
        ]
        parts = [generation.reflection.strip()]
        parts += [f"- {s.text.strip()}" for s in kept]
        if generation.question and generation.question.strip():
            parts.append(generation.question.strip())
        text = _US_CRISIS_NUMBER.sub("115", "\n\n".join(p for p in parts if p))
        used = {i for s in kept for i in s.evidence_ids}
        return PsychologySupportOutput(
            status="answered",
            risk_signal="none",
            response_text=text[:2400],
            generation_model=self._model_name,
            citations=tuple(e for e in evidence if e.evidence_id in used),
            suggestions_kept=len(kept),
            suggestions_dropped=len(generation.suggestions) - len(kept),
        )


# ------------------------------------------------- reference block (2026-12-11)
INFO_SECTIONS = ("Bạn có thể thử", "Khi nào nên tìm hỗ trợ", "Thông tin thêm")
INFO_MAX_CLAIMS = 5
INFO_MAX_PER_SECTION = 3  # dev 2026-12-11: a long self-help list hid "when to seek help"
# Dev run 2026-12-11 (PID-08): "Bạn có thể đang bị trầm cảm" slipped through the
# prompt rule. A claim that tells the user they have a disorder is dropped.
_DIAGNOSIS_VI = re.compile(
    r"\b(bạn|em|anh|chị|con|cháu)\s+(có\s+thể\s+|có\s+lẽ\s+|dường\s+như\s+)?(đang\s+)?(bị|mắc|có\s+dấu\s+hiệu)\s+"
    r"(của\s+)?(chứng\s+|bệnh\s+)?(trầm\s+cảm|rối\s+loạn|lo\s+âu|ptsd|sang\s+chấn|tâm\s+thần)", re.I)
_DIAGNOSIS_EN = re.compile(
    r"\byou\s+(may|might|could|probably)?\s*(be|have|are|show)\b[^.]{0,40}\b(depress\w*|disorder|ptsd|anxiety)", re.I)
_FOREIGN_CONTACT = re.compile(r"\b911\b|\b988\b|1-800|\bhotline\b|\.gov\b|\.org\b|www\.", re.I)


def reference_info(info_rag: Any, message: str) -> Any:
    """Source-checked reference claims for the user's concern, or None.

    The RAG agent drops claims whose quotes are not verbatim in the evidence,
    with numbers absent from the quotes, or semantically far from them. Here,
    claims naming foreign phone numbers or websites are also dropped, and the
    rest are ordered by section. Any failure means no block, never an error.
    """
    try:
        output = info_rag.execute(
            AgentTask(task_id="task_1", agent="medical_rag",
                      objective="Reference information for the user's concern"),
            {"user_message": message},
        )
    except Exception:  # noqa: BLE001 - the reply must never fail because of the block
        return None
    if output.status != "answered":
        return None
    claims = tuple(c for c in output.claims
                   if not _FOREIGN_CONTACT.search(c.text) and not _FOREIGN_CONTACT.search(c.english_text or "")
                   and not _DIAGNOSIS_VI.search(c.text) and not _DIAGNOSIS_EN.search(c.english_text or ""))
    if not claims:
        return None
    order = {name: index for index, name in enumerate(INFO_SECTIONS)}
    claims = sorted(claims, key=lambda c: order.get(c.section or "", len(INFO_SECTIONS)))
    per_section: dict[str | None, int] = {}
    kept = []
    for claim in claims:
        per_section[claim.section] = per_section.get(claim.section, 0) + 1
        if per_section[claim.section] <= INFO_MAX_PER_SECTION:
            kept.append(claim)
    claims = tuple(kept[:INFO_MAX_CLAIMS])
    cited = {i for c in claims for i in c.evidence_ids}
    return output.model_copy(update={
        "claims": claims,
        "citations": tuple(e for e in output.citations if e.evidence_id in cited),
    })
