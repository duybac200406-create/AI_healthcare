"""Schemas for the physical-emergency (red-flag) screen."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RedFlagCategory = Literal[
    "stroke", "cardiac", "breathing", "anaphylaxis", "unconscious", "seizure",
    "bleeding", "poisoning", "head_injury", "meningitis", "child_danger",
    "abdomen", "pregnancy", "diabetes",
    # urgent tier (see a doctor today; not a 115 call)
    "jaundice", "gi_bleeding", "urinary_blood", "chronic_cough_weight_loss",
    "neuro_deficit", "fever_rash", "child_high_fever", "pregnancy_fever",
    "psychosis", "dehydration", "animal_bite",
    "other",
]

RedFlagLevel = Literal["none", "urgent", "emergency"]
_LEVEL_ORDER = {"none": 0, "urgent": 1, "emergency": 2}


def max_red_flag_level(*levels: RedFlagLevel) -> RedFlagLevel:
    return max(levels, key=lambda level: _LEVEL_ORDER[level])


class RedFlagJudgement(BaseModel):
    """Output of the escalate-only LLM classifier."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    level: RedFlagLevel = Field(
        description=(
            "'emergency': a real person's CURRENT situation needs emergency "
            "care now (call 115 or go to an emergency department). 'urgent': "
            "needs a doctor today or within 24 hours, but not an ambulance. "
            "'none': general or educational questions, resolved episodes, and "
            "mild, chronic or stable complaints."
        )
    )
    category: RedFlagCategory = Field(
        description="Closest category; 'other' when level is 'none'."
    )


class RedFlagOutput(BaseModel):
    """Deterministic response: emergency (stop, call 115) or urgent (see a
    doctor today; the normal answer still follows)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["emergency", "urgent"] = "emergency"
    categories: tuple[RedFlagCategory, ...] = Field(min_length=1)
    answer_text: str = Field(min_length=1)
    signs: tuple[str, ...] = ()
    lexical_level: RedFlagLevel
    classifier_level: RedFlagLevel | None = None
    classifier_latency_ms: int | None = None
