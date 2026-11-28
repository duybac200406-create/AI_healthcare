"""Typed contracts for non-diagnostic emotional-support responses."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


PsychologyStatus = Literal[
    "answered", "safety_check", "urgent_help",
    # Risk is about another person; the user's own risk signal is "none".
    "third_party_guidance",
]
PsychologyRiskSignal = Literal["none", "possible", "immediate"]


class PsychologyGeneration(BaseModel):
    """LLM-facing schema for ordinary, non-crisis emotional support."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    response_text: str = Field(min_length=1, max_length=2400)


class SafetyRiskJudgement(BaseModel):
    """LLM-facing schema of the escalate-only safety risk classifier."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    risk: PsychologyRiskSignal
    act_reported: bool
    about_self: bool


class PsychologySupportOutput(BaseModel):
    """User-facing output; risk signals are assigned by deterministic code."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: PsychologyStatus
    risk_signal: PsychologyRiskSignal
    response_text: str = Field(min_length=1, max_length=2400)
    generation_model: str = Field(min_length=1)

    @model_validator(mode="after")
    def validate_status_matches_risk(self) -> "PsychologySupportOutput":
        expected = {
            "answered": "none",
            "safety_check": "possible",
            "urgent_help": "immediate",
            "third_party_guidance": "none",
        }[self.status]
        if self.risk_signal != expected:
            raise ValueError("Psychology status and risk signal are inconsistent.")
        return self

    @property
    def answer_text(self) -> str:
        return self.response_text
