"""Contracts for multi-turn conversation handling (Phase 4A).

These models carry no medical knowledge. They describe where a conversation
stands and what the sufficiency gate decided.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ai_healthcare.orchestration.response_assembler import AssembledResponse
from ai_healthcare.schemas.agent import CommanderPlan
from ai_healthcare.schemas.medical_response import MedicalRAGOutput
from ai_healthcare.schemas.medication import MedicationAgentOutput
from ai_healthcare.schemas.red_flag import RedFlagOutput
from ai_healthcare.schemas.psychology import PsychologySupportOutput
from ai_healthcare.schemas.symptom import SymptomExtractionOutput

GateReason = Literal[
    "sufficient",
    "insufficient_attributes",
    "no_symptom_extracted",
    "needs_clarification_from_agent",
    "max_rounds_reached",
    "already_asked",
    "no_symptom_identified",
    "clarifier_asked",
    "clarifier_enough",
]

# "symptom": the "which symptom?" question (step B2, 2026-12-19): asked once per
# episode and not counted as a clarification round.
FactKind = Literal["age", "pregnancy", "onset", "duration", "severity", "site"]


class PatientFact(BaseModel):
    """A fact the user stated about the patient (plan step B4): its kind and
    the user's own words. Found by fixed patterns, never inferred."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: FactKind
    text: str = Field(min_length=1, max_length=80)


AskedAttribute = Literal["temporal", "severity", "symptom"]

ConversationPhase = Literal[
    "idle",
    "awaiting_symptom_details",
    "awaiting_routing_clarification",
    "awaiting_medication_clarification",
    # A deterministic self-harm safety question is open. Replies are handled
    # by the psychology safety follow-up, never by the Commander.
    "awaiting_safety_response",
]

SafetyLevel = Literal["none", "possible", "immediate"]

TurnKind = Literal["answer", "clarification", "social", "unsupported", "error"]


class GateDecision(BaseModel):
    """Deterministic decision of the sufficiency gate."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    allow: bool
    reason_code: GateReason
    questions: tuple[str, ...] = Field(default=(), max_length=3)
    limited_information: bool = False
    # Attributes this decision asked about (never re-asked later).
    asked: tuple[AskedAttribute, ...] = ()

    @model_validator(mode="after")
    def _consistent(self) -> "GateDecision":
        if self.allow and self.questions:
            raise ValueError("An allowing decision cannot carry questions.")
        if self.limited_information and not self.allow:
            raise ValueError("limited_information requires allow=True.")
        if len(self.questions) != len(set(self.questions)):
            raise ValueError("Questions must not repeat.")
        if self.allow and self.asked:
            raise ValueError("An allowing decision cannot ask attributes.")
        return self


class ClarificationNeeded(BaseModel):
    """Output returned in place of a Medical RAG answer when the gate blocks."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    decision: GateDecision


class Turn(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    role: Literal["user", "assistant"]
    text: str = Field(min_length=1, max_length=8000)


class ConversationState(BaseModel):
    """Serializable state passed into and out of ``handle_turn``."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    conversation_id: str = Field(min_length=1)
    phase: ConversationPhase = "idle"
    turns: tuple[Turn, ...] = ()
    # User messages of the episode currently being clarified.
    episode_user_texts: tuple[str, ...] = ()
    pending_questions: tuple[str, ...] = ()
    clarification_rounds: int = Field(default=0, ge=0)
    # Symptom attributes already asked in this episode; never asked twice.
    asked_attributes: tuple[AskedAttribute, ...] = ()
    # Every clarification question already shown in this episode.
    asked_questions: tuple[str, ...] = ()
    # User messages and the clarification questions shown between them, in
    # order, so a short reply ("no", "upper abdomen") keeps its meaning.
    episode_dialogue: tuple[Turn, ...] = ()
    # Highest safety level reached in the open safety episode.
    safety_level: SafetyLevel = "none"
    # True once the user reported a self-harm act or overdose in this
    # safety episode; a later denial then does not close the episode.
    safety_act_reported: bool = False
    # User messages of the last symptom episode that got an answer. A later
    # follow-up with no symptom of its own ("tôi phải làm thế nào") is read
    # together with them (user decision 2026-12-10). Kept while idle.
    last_symptom_episode: tuple[str, ...] = Field(default=(), max_length=3)
    # Who this turn is about (orchestration/patient.py, plan step B3): a
    # relative as replies name them ("mẹ bạn"), or None for the user.
    patient: str | None = Field(default=None, max_length=40)
    # Facts about that patient from the last 15 user messages (B4).
    patient_facts: tuple[PatientFact, ...] = Field(default=(), max_length=30)
    # False when the turn may be about the user or a relative and it was not
    # settled: nothing about any person is carried into it (2026-12-20 redesign).
    patient_sure: bool = True
    # "Cho bạn hay cho mẹ bạn?" is open: the message it is about and the relative offered.
    patient_question: str | None = Field(default=None, max_length=8000)
    patient_offer: str | None = Field(default=None, max_length=40)
    # Number of user messages before the last such question (ask budget).
    patient_asked_at: int = -1

    @classmethod
    def new(cls, conversation_id: str) -> "ConversationState":
        return cls(conversation_id=conversation_id)

    @model_validator(mode="after")
    def _consistent(self) -> "ConversationState":
        if self.phase == "idle" and (
            self.episode_user_texts
            or self.pending_questions
            or self.asked_attributes
            or self.asked_questions
            or self.episode_dialogue
        ):
            raise ValueError("An idle state cannot hold an open episode.")
        if self.phase != "idle" and not self.episode_user_texts:
            raise ValueError("An open episode requires at least one text.")
        if self.phase == "awaiting_safety_response":
            if self.safety_level == "none":
                raise ValueError("A safety episode requires a safety level.")
        elif self.safety_level != "none" or self.safety_act_reported:
            raise ValueError("Safety fields require an open safety episode.")
        return self


class TurnResult(BaseModel):
    """Everything the UI needs to render one turn."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: TurnKind
    state: ConversationState
    message: str | None = None
    questions: tuple[str, ...] = ()
    proposed_plan: CommanderPlan | None = None
    executed_plan: CommanderPlan | None = None
    assembled: AssembledResponse | None = None
    gate: GateDecision | None = None
    symptom_output: SymptomExtractionOutput | None = None
    medical_output: MedicalRAGOutput | None = None
    medication_output: MedicationAgentOutput | None = None
    psychology_output: PsychologySupportOutput | None = None
    red_flag_output: RedFlagOutput | None = None
    coverage_notice: str | None = None
    language_notice: str | None = None
    language_outcome: str | None = None
    # Medication tab, no medicine named: the Medication agent answered by
    # looking up the OTC table; the web layer renders it with the profile.
    otc_requested: bool = False
    # The patient of this turn (None = the user); the UI applies the user's
    # profile only when it is None.
    patient: str | None = None
    patient_facts: tuple[PatientFact, ...] = ()
    patient_sure: bool = True
    latency_ms: int = Field(default=0, ge=0)
