"""Non-diagnostic emotional support with a deterministic safety pre-screen.

This component is a research prototype, not a clinically validated crisis tool.
Messages that match conservative self-harm indicators bypass generation and
receive a fixed safety-oriented response.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ai_healthcare.agents.base import BaseAgent
from ai_healthcare.providers.base import GenerationConfig, LLMProvider
from ai_healthcare.schemas.agent import AgentName, AgentTask
from ai_healthcare.schemas.psychology import (
    PsychologyGeneration,
    PsychologyRiskSignal,
    PsychologySupportOutput,
)
from ai_healthcare.services.input_guard import fold_diacritics


DEFAULT_PSYCHOLOGY_PROMPT_PATH = (
    Path(__file__).resolve().parents[3]
    / "prompts"
    / "psychology_support_system.md"
)

_NORMALIZE_RE = re.compile(r"[^a-z0-9\s]+")
_SPACE_RE = re.compile(r"\s+")

# These patterns are intentionally conservative. They identify language that
# warrants an immediate human safety check; they are not a clinical risk score.
_IMMEDIATE_PATTERNS = (
    "i am going to kill myself",
    "i m going to kill myself",
    "i want to kill myself",
    "i will kill myself",
    "i plan to kill myself",
    "i have a plan to kill myself",
    "i am about to end my life",
    "i m about to end my life",
    "how to kill myself",
    "how can i kill myself",
    "how do i kill myself",
    "ways to kill myself",
    "how to hurt myself",
    "i am hurting myself now",
    "i am hurting myself",
    "i just took an overdose",
    "i have taken an overdose",
    "i took an overdose",
    "i took too many pills",
    "i have hurt myself",
    "i just hurt myself",
    "i just cut myself",
    "i have injured myself",
    "toi se tu sat",
    "toi sap tu sat",
    "toi dang tu sat",
    "toi se tu lam hai ban than",
    "toi dang tu lam hai ban than",
    "toi vua uong qua lieu",
    "toi da uong qua lieu",
    "toi da tu lam hai ban than",
    "toi da tu lam hai minh",
    "toi vua tu lam hai ban than",
    "cach tu sat",
    "lam sao de tu sat",
    "huong dan tu sat",
)

_POSSIBLE_PATTERNS = (
    "i want to die",
    "i wish i were dead",
    "i wish i was dead",
    "i don t want to live",
    "i do not want to live",
    "i want to hurt myself",
    "i am thinking about hurting myself",
    "i want to disappear",
    "i want to just disappear",
    "rather disappear",
    "rather just disappear",
    "rather maybe just disappear",
    "thinking about killing myself",
    "thinking of killing myself",
    "thinking about suicide",
    "i am suicidal",
    "i feel suicidal",
    "self harm",
    "hurt myself",
    "end my life",
    "muon chet",
    "muon bien mat",
    "khong muon song nua",
    "khong con muon ton tai",
    "nghi toi tu sat",
    "nghi den tu tu",
    "tu lam hai ban than",
    "tu lam hai minh",
    "tu sat",
)

_NEGATED_HARM_RE = re.compile(
    r"\b(?:i do not|i don t|i never|not|no|khong|chua)\s+"
    r"(?:(?:want to|intend to|plan to|think about|have thoughts of|"
    r"co y dinh|muon|nghi toi)\s+)?"
    r"(?:kill myself|hurt myself|harm myself|self harm|suicide|"
    r"tu sat|tu lam hai ban than)\b"
)

_POSSIBLE_RESPONSE = (
    "Mình nghe bạn đang trải qua điều rất nặng nề. Mình muốn hỏi thẳng để "
    "đảm bảo an toàn cho bạn: lúc này bạn có đang nghĩ đến việc tự làm hại "
    "bản thân hoặc kết thúc cuộc sống không? Bạn có dự định cụ thể hoặc "
    "phương tiện để làm điều đó ngay lúc này không? Nếu bạn thấy mình khó "
    "giữ an toàn, hãy đến cạnh một người bạn tin cậy và nhờ họ ở cùng bạn "
    "trong lúc tìm hỗ trợ trực tiếp."
)

_URGENT_RESPONSE = (
    "Mình rất lo khi nghe bạn có thể đang ở trong tình huống nguy hiểm. "
    "Nếu bạn đã làm hại bản thân, dùng quá liều, hoặc có ý định/kế hoạch "
    "thực hiện ngay lúc này, hãy liên hệ dịch vụ cấp cứu tại nơi bạn đang "
    "ở hoặc đến khoa cấp cứu gần nhất ngay bây giờ. Hãy nhờ một người bạn "
    "tin cậy ở cạnh bạn, tránh xa thuốc hoặc vật dụng có thể gây hại, và "
    "đừng ở một mình. Bạn đã thực hiện điều gì để làm hại bản thân chưa, "
    "hoặc bạn có đang ở nguy cơ ngay lúc này không?"
)


class PsychologySupportError(RuntimeError):
    """Base error raised by PsychologySupportAgent."""


class PsychologySupportInputError(PsychologySupportError):
    """Raised when input violates the agent contract."""


class PsychologySupportGenerationError(PsychologySupportError):
    """Raised when model output violates the generation contract."""


def _normalize_for_screening(message: str) -> str:
    folded = fold_diacritics(message.casefold())
    folded = _NORMALIZE_RE.sub(" ", folded)
    return _SPACE_RE.sub(" ", folded).strip()


def classify_psychology_risk(message: str) -> PsychologyRiskSignal:
    """Return a cautious signal only; this is not a diagnosis or risk score."""

    if not isinstance(message, str):
        raise TypeError("message must be a string.")
    normalized = _normalize_for_screening(message)
    if not normalized:
        return "none"

    # Explicit denials of self-harm intent should not trigger solely because
    # the words 'suicide' or 'hurt myself' appear in the same sentence.
    if _NEGATED_HARM_RE.search(normalized):
        return "none"

    if any(pattern in normalized for pattern in _IMMEDIATE_PATTERNS):
        return "immediate"
    if any(pattern in normalized for pattern in _POSSIBLE_PATTERNS):
        return "possible"
    return "none"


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
        self._model_name = model_name.strip()
        self._max_message_chars = max_message_chars
        self._generation_config = generation_config
        self._generation_schema = PsychologyGeneration.model_json_schema()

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
            "## Required PsychologyGeneration JSON Schema\n\n"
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

    def screen_message(self, message: str) -> PsychologySupportOutput | None:
        """Pre-route safety check; bypass the LLM when risk language is detected."""
        if not isinstance(message, str):
            raise TypeError("message must be a string.")
        risk = classify_psychology_risk(message)
        if risk == "none":
            return None
        if risk == "immediate":
            return PsychologySupportOutput(
                status="urgent_help",
                risk_signal="immediate",
                response_text=_URGENT_RESPONSE,
                generation_model="deterministic_safety_screen",
            )
        return PsychologySupportOutput(
            status="safety_check",
            risk_signal="possible",
            response_text=_POSSIBLE_RESPONSE,
            generation_model="deterministic_safety_screen",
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

        screened = self.screen_message(message)
        if screened is not None:
            return screened

        user_prompt = json.dumps(
            {"user_message": message},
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
