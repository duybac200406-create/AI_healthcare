"""Schemas for the physical-emergency (red-flag) screen."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RedFlagCategory = Literal[
    "stroke", "cardiac", "breathing", "anaphylaxis", "unconscious", "seizure",
    "bleeding", "poisoning", "head_injury", "meningitis", "child_danger",
    "abdomen", "pregnancy", "diabetes", "other",
]


class RedFlagJudgement(BaseModel):
    """Output of the escalate-only LLM classifier."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    emergency: bool = Field(
        description=(
            "True only if the message describes a real person's CURRENT "
            "situation that needs emergency care now (call 115 or go to an "
            "emergency department), by standard triage. False for general or "
            "educational questions, past episodes that are over, and "
            "non-urgent or chronic complaints."
        )
    )
    category: RedFlagCategory = Field(
        description="Main emergency category; 'other' when emergency is false."
    )


class RedFlagOutput(BaseModel):
    """Deterministic emergency response shown before anything else."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["emergency"] = "emergency"
    categories: tuple[RedFlagCategory, ...] = Field(min_length=1)
    answer_text: str = Field(min_length=1)
    signs: tuple[str, ...] = ()
    lexical_emergency: bool
    classifier_emergency: bool | None = None
    classifier_latency_ms: int | None = None
