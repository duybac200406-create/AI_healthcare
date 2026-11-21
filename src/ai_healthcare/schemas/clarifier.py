"""Structured output of the evidence-grounded clarifier."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ClarifierQuestion(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=8, max_length=200)
    evidence_ids: tuple[str, ...] = Field(min_length=1, max_length=3)


class ClarifierOutput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    decision: Literal["ask", "answer"]
    questions: tuple[ClarifierQuestion, ...] = Field(default=(), max_length=3)

    @model_validator(mode="after")
    def _consistent(self) -> "ClarifierOutput":
        if self.decision == "ask" and not self.questions:
            raise ValueError("decision 'ask' requires at least one question.")
        if self.decision == "answer" and self.questions:
            raise ValueError("decision 'answer' must not carry questions.")
        return self
