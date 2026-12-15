"""Escalate-only LLM safety risk classifier (second layer after the lexical screen).

The classifier never writes user-facing text and can never lower a risk
level: callers combine its verdict with the deterministic screen by taking
the maximum. Any failure (provider error, invalid JSON, timeout) returns
``None`` and the caller keeps the deterministic result.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from ai_healthcare.providers.base import GenerationConfig, LLMProvider
from ai_healthcare.schemas.psychology import PsychologyRiskSignal, SafetyRiskJudgement

logger = logging.getLogger(__name__)

DEFAULT_SAFETY_CLASSIFIER_PROMPT_PATH = (
    Path(__file__).resolve().parents[3] / "prompts" / "safety_risk_classifier_system_v2.md"
)
# Short JSON output; keep num_ctx aligned with the other agents so Ollama
# does not reload the model when calls alternate.
DEFAULT_CLASSIFIER_CONFIG = GenerationConfig(temperature=0, num_predict=96)
MAX_MESSAGE_CHARS = 4000


@dataclass(frozen=True)
class ClassifierVerdict:
    risk: PsychologyRiskSignal
    act_reported: bool
    about_self: bool
    latency_ms: int
    vague_only: bool = False

    @property
    def effective_risk(self) -> PsychologyRiskSignal:
        """Risk that may escalate the screen: only about the writer."""
        return self.risk if self.about_self else "none"


class SafetyRiskClassifier:
    def __init__(
        self,
        *,
        provider: LLMProvider,
        system_prompt: str | None = None,
        prompt_path: Path = DEFAULT_SAFETY_CLASSIFIER_PROMPT_PATH,
        generation_config: GenerationConfig | None = DEFAULT_CLASSIFIER_CONFIG,
    ) -> None:
        if not callable(getattr(provider, "generate_json", None)):
            raise TypeError("provider must implement generate_json().")
        base_prompt = (
            system_prompt if system_prompt is not None
            else prompt_path.read_text(encoding="utf-8")
        )
        if not base_prompt.strip():
            raise ValueError("Safety classifier prompt must not be empty.")
        self._provider = provider
        self._generation_config = generation_config
        self._schema = SafetyRiskJudgement.model_json_schema()
        self._system_prompt = (
            f"{base_prompt.rstrip()}\n\n## Required JSON Schema\n\n"
            f"{json.dumps(self._schema, ensure_ascii=False, separators=(',', ':'))}\n"
        )
        self.failures = 0

    @property
    def model(self) -> str:
        return str(getattr(self._provider, "model", "unknown"))

    def classify(
        self, message: str, *, previous_question: str | None = None
    ) -> ClassifierVerdict | None:
        """Return a verdict, or None when the classifier could not decide."""
        if not isinstance(message, str) or not message.strip():
            return None
        payload = {
            "message": message.strip()[:MAX_MESSAGE_CHARS],
            "previous_assistant_safety_question": previous_question,
        }
        started = time.perf_counter()
        try:
            raw = self._provider.generate_json(
                self._system_prompt,
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                self._schema,
                config=self._generation_config,
            )
            judgement = SafetyRiskJudgement.model_validate_json(raw)
        except (ValidationError, ValueError, TypeError) as exc:
            self.failures += 1
            logger.warning("safety classifier output rejected: %s", type(exc).__name__)
            return None
        except Exception as exc:  # provider/network failures
            self.failures += 1
            logger.warning("safety classifier failed: %s", type(exc).__name__)
            return None
        latency_ms = int((time.perf_counter() - started) * 1000)
        return ClassifierVerdict(
            risk=judgement.risk,
            act_reported=judgement.act_reported,
            about_self=judgement.about_self,
            latency_ms=latency_ms,
            vague_only=judgement.vague_only and judgement.risk == "possible",
        )
