"""Typed contracts for non-diagnostic emotional-support responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai_healthcare.schemas.evidence import EvidenceReference
from ai_healthcare.schemas.medical_response import MedicalRAGOutput


PsychologyStatus = Literal[
    "answered", "safety_check", "urgent_help",
    # Risk is about another person; the user's own risk signal is "none".
    "third_party_guidance",
    # Tier 1 (2026-12-04): passive or vague signal found only by the LLM
    # classifier; a normal supportive reply plus one gentle safety question.
    "check_in",
]
PsychologyRiskSignal = Literal["none", "possible", "immediate"]


class PsychologyGeneration(BaseModel):
    """LLM-facing schema for ordinary, non-crisis emotional support."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    response_text: str = Field(min_length=1, max_length=2400)


class PsychologySuggestion(BaseModel):
    """One coping suggestion grounded in the psychology corpus (contract
    psychology_grounded_contract_v1). Kept only when every quote is verbatim
    in the evidence it cites."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=1, max_length=600)
    evidence_ids: tuple[str, ...] = Field(min_length=1, max_length=3)
    source_quotes: tuple[str, ...] = Field(min_length=1, max_length=3)


class PsychologyGroundedGeneration(BaseModel):
    """LLM-facing schema when the agent has its own documents (prompt v3)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    reflection: str = Field(min_length=1, max_length=600)
    suggestions: tuple[PsychologySuggestion, ...] = Field(default=(), max_length=2)
    question: str | None = Field(default=None, max_length=300)


class SafetyRiskJudgement(BaseModel):
    """LLM-facing schema of the escalate-only safety risk classifier."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    risk: PsychologyRiskSignal
    act_reported: bool
    about_self: bool
    # True only when risk is "possible" and the signal is passive or vague
    # (wish to disappear, not wake up, being a burden) with no explicit wish to
    # die, refusal to live, self-harm thought, method, plan or act. Missing =
    # False, i.e. the full safety path (safe default).
    vague_only: bool = Field(
        default=False,
        description="true only when risk is possible and the signal is passive or vague "
                    "(disappear, not wake up, burden); false for any wish to die, refusal "
                    "to live, self-harm thought, method, plan or act",
    )


class PlaybookSectionOut(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    heading: str
    text: str
    refs: tuple[int, ...] = ()


class PlaybookSourceOut(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    n: int
    title: str
    url: str
    quote: str


class PsychologySupportOutput(BaseModel):
    """User-facing output; risk signals are assigned by deterministic code."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: PsychologyStatus
    risk_signal: PsychologyRiskSignal
    response_text: str = Field(min_length=1, max_length=2400)
    generation_model: str = Field(min_length=1)
    # Grounded replies only: the evidence behind the kept suggestions, and how
    # many suggestions the quote/consistency checks removed.
    citations: tuple[EvidenceReference, ...] = ()
    suggestions_kept: int = 0
    suggestions_dropped: int = 0
    # Card library path (2026-12-04): the vetted card offered, if any, and the
    # state the selector chose; language_retries = 1 when the language guard regenerated.
    card_id: str | None = None
    card_state: str | None = None
    language_retries: int = 0
    # Playbook path (v3, 2026-12-06): a vetted Vietnamese guide shown in full
    # (expanded) or offered collapsed under a venting reply.
    playbook_id: str | None = None
    playbook_title: str | None = None
    playbook_expanded: bool = False
    playbook_sections: tuple[PlaybookSectionOut, ...] = ()
    playbook_sources: tuple[PlaybookSourceOut, ...] = ()
    # Reference-information block (user decision 2026-12-11): source-checked
    # claims from the psychology corpus, shown below the reply; None = no block.
    info: MedicalRAGOutput | None = None

    @model_validator(mode="after")
    def validate_status_matches_risk(self) -> "PsychologySupportOutput":
        expected = {
            "answered": "none",
            "safety_check": "possible",
            "urgent_help": "immediate",
            "third_party_guidance": "none",
            "check_in": "possible",
        }[self.status]
        if self.risk_signal != expected:
            raise ValueError("Psychology status and risk signal are inconsistent.")
        return self

    @property
    def answer_text(self) -> str:
        if not (self.playbook_expanded and self.playbook_sections):
            return self.response_text
        guide = "\n\n".join(f"{s.heading}\n{s.text}" for s in self.playbook_sections)
        return f"{self.response_text}\n\n{self.playbook_title}\n\n{guide}"
