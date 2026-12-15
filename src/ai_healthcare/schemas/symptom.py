from __future__ import annotations

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


SymptomPolarity = Literal["present", "absent", "uncertain"]

SymptomExtractionStatus = Literal[
    "extracted",
    "no_symptoms",
    "needs_clarification",
]

# Why SymptomAgent dropped a mention (set by code, not by the model).
RejectionReason = Literal[
    "no_source_match",
    "partial_token_match",
    "ambiguous_source_casing",
    "medical_history_context",
]

# Fields the agent sets after validation; excluded from the LLM schema.
AGENT_ONLY_FIELDS = ("rejected_mention_count", "rejected_reasons")


class SymptomMention(BaseModel):
    """One patient-reported health manifestation.

    A mention may describe a symptom, an observable sign, or a
    functional change explicitly reported by the user.

    Include manifestations reported after medication use, but
    do not classify them as adverse drug reactions or infer causes.

    Text fields ending in '_text' must be exact excerpts from
    user_message. The name field is a concise normalized label.
    """
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(
        min_length=1,
        max_length=120,
        description=(
            "Concise English clinical label identifying one explicitly "
            "reported health manifestation. This may be a symptom, "
            "observable sign, or functional change. Normalize "
            "conservatively while preserving clinically meaningful "
            "subtypes and modifiers. Do not convert the manifestation "
            "into a disease diagnosis or infer its cause. Do not label "
            "it as an adverse drug reaction."
            " The value does not need to be an exact substring "
            "of user_message."
        )
    )
    # Optional here so stored outputs without it still load; SymptomAgent's
    # generation schema makes it required, so every new mention has it.
    name_vi: str | None = Field(
        default=None,
        min_length=1,
        max_length=120,
        description=(
            "Concise Vietnamese label for the same manifestation, written in "
            "natural Vietnamese with full diacritics (also when the message "
            "has no diacritics), staying close to the user's own wording. "
            "Do not translate it from the English name; same "
            "no-diagnosis rules as name."
        ),
    )
    reported_text: str = Field(
        min_length=1,
        max_length=500,
        description=(
            "Exact, uninterrupted substring copied from user_message. "
            "It must match a complete source phrase, not only part "
            "of a token. "
            "Each mention must describe one distinct health manifestation. "
            "Select the shortest span that preserves its meaning and "
            "polarity. For present manifestations, preserve defining "
            "modifiers while excluding unnecessary grammatical carriers "
            "and unrelated information. For absent manifestations, "
            "preserve the negation evidence. For uncertain manifestations, "
            "preserve the uncertainty evidence. Do not combine separate "
            "manifestations into one span. Never paraphrase, translate, "
            "normalize, or reconstruct this field."
        )
    )
    polarity: SymptomPolarity

    onset_text: str | None = Field(
        ...,
        max_length=200,
        description=(
            "Exact, uninterrupted substring stating when the symptom "
            "began (a start time or triggering event), e.g. "
            "'Từ sáng nay', 'hôm qua', 'sau khi ăn'. "
            "Use null when not explicitly mentioned."
        ),
    )

    duration_text: str | None = Field(
        ...,
        max_length=200,
        description=(
            "Exact, uninterrupted substring stating how long the symptom "
            "has lasted or continued, e.g. 'ba ngày nay', "
            "'khoảng hai tuần', 'liên tục 5 giờ'. "
            "Use null when not explicitly mentioned."
        ),
    )

    severity_text: str | None = Field(
        ...,
        max_length=200,
        description=(
            "Exact, uninterrupted substring describing the explicitly "
            "reported symptom severity, e.g. 'nhẹ', 'dữ dội'. "
            "Use null when not explicitly mentioned."
        ),
    )

    body_site_text: str | None = Field(
        ...,
        max_length=200,
        description=(
            "Exact, uninterrupted substring identifying the reported "
            "body location, e.g. 'ở tay', 'vùng bụng dưới'. "
            "Use null when not explicitly mentioned."
        ),
    )

    @field_validator("name", "reported_text")
    @classmethod
    def validate_required_text(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("Text fields must not be blank.")
        return value

    @field_validator("name_vi")
    @classmethod
    def validate_name_vi(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("name_vi must not be blank.")
        return value

    @property
    def display_name(self) -> str:
        """Label shown to the (Vietnamese-speaking) user."""
        return self.name_vi or self.name

    @model_validator(mode="after")
    def validate_optional_text(self) -> "SymptomMention":
        optional_fields = (
            self.onset_text,
            self.duration_text,
            self.severity_text,
            self.body_site_text,
        )

        if any(
            value is not None and not value.strip()
            for value in optional_fields
        ):
            raise ValueError("Optional text fields must not be blank.")

        return self


class SymptomExtractionOutput(BaseModel):
    """Validated application output produced by SymptomAgent."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: SymptomExtractionStatus

    symptoms: tuple[SymptomMention, ...] = Field(
        default=(),
        max_length=30,
    )

    follow_up_questions: tuple[str, ...] = Field(
        default=(),
        max_length=5,
    )

    # Set by SymptomAgent, never by the model (removed from the generation
    # schema). A mention whose reported_text has no valid exact source span is
    # dropped and counted here instead of failing the whole extraction.
    rejected_mention_count: int = Field(default=0, ge=0)
    rejected_reasons: tuple[RejectionReason, ...] = ()

    @field_validator("follow_up_questions")
    @classmethod
    def validate_follow_up_questions(
        cls,
        questions: tuple[str, ...],
    ) -> tuple[str, ...]:
        if any(not question.strip() for question in questions):
            raise ValueError("Follow-up questions cannot be blank.")

        if any(len(question) > 300 for question in questions):
            raise ValueError(
                "Each follow-up question must not exceed 300 characters."
            )

        return questions

    @model_validator(mode="after")
    def validate_extraction(self) -> "SymptomExtractionOutput":
        if self.status == "extracted" and not self.symptoms:
            raise ValueError(
                "An extracted result requires at least one symptom."
            )

        if self.status == "no_symptoms":
            if self.symptoms:
                raise ValueError(
                    "A no_symptoms result must not contain symptoms."
                )

            if self.follow_up_questions:
                raise ValueError(
                    "A no_symptoms result must not contain follow-up questions."
                )

        if (
            self.status == "needs_clarification"
            and not self.follow_up_questions
        ):
            raise ValueError(
                "A needs_clarification result requires follow-up questions."
            )
        if len(self.rejected_reasons) != self.rejected_mention_count:
            raise ValueError("rejected_reasons must match rejected_mention_count.")
        return self
