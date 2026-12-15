"""Typed, source-traceable contracts for the Medication Agent."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


MedicationStatus = Literal[
    "answered",
    "needs_clarification",
    "no_medication_identified",
    "insufficient_evidence",
    "generation_rejected",
]


class MedicationMention(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    rxcui: str = Field(min_length=1)
    term: str = Field(min_length=1)
    term_type: str = Field(min_length=1)


class MedicationEvidence(BaseModel):
    """Evidence metadata and a compact excerpt from one original data source."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    evidence_id: str = Field(pattern=r"^M[1-9][0-9]*$")
    source_name: str = Field(min_length=1)
    source_record_id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    source_url: str | None = None
    effective_time: str | None = None
    content: dict[str, Any]

    def to_prompt_payload(self) -> dict[str, Any]:
        return {
            "evidence_id": self.evidence_id,
            "source_name": self.source_name,
            "source_record_id": self.source_record_id,
            "title": self.title,
            "effective_time": self.effective_time,
            "content": self.content,
        }


class MedicationGeneratedClaim(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    # Each claim can be a short Markdown block (paragraph + optional heading/list)
    # so the assistant can speak naturally instead of emitting database bullets.
    text: str = Field(min_length=1, max_length=2400)
    evidence_ids: tuple[str, ...] = Field(min_length=1, max_length=10)
    # Verbatim English text copied from the cited evidence; required in the
    # generation schema when the agent runs with require_quotes (2026-12-01:
    # dev faithfulness 0.33, the model filled gaps from its own knowledge).
    source_quotes: tuple[str, ...] = Field(default=(), max_length=6)

    @model_validator(mode="after")
    def unique_ids(self) -> "MedicationGeneratedClaim":
        if len(self.evidence_ids) != len(set(self.evidence_ids)):
            raise ValueError("A claim cannot cite an evidence ID more than once.")
        return self


class MedicationGeneration(BaseModel):
    """LLM-facing output schema. The model can only cite supplied M-identifiers."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: Literal["answered", "insufficient_evidence"]
    claims: tuple[MedicationGeneratedClaim, ...] = Field(default=(), max_length=8)
    reason: str | None = Field(default=None, max_length=600)

    @model_validator(mode="after")
    def validate_generation(self) -> "MedicationGeneration":
        if self.status == "answered":
            if not self.claims:
                raise ValueError("An answered generation requires claims.")
            if self.reason is not None:
                raise ValueError("An answered generation cannot have a reason.")
        else:
            if self.claims:
                raise ValueError("An abstention cannot contain claims.")
            if not self.reason or not self.reason.strip():
                raise ValueError("An abstention requires a concise reason.")
        return self


class MedicationClaim(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=1, max_length=2400)
    evidence_ids: tuple[str, ...] = Field(min_length=1, max_length=10)
    # Heading of the label section the claim's quotes come from (set by code,
    # never by the model; 2026-12-07 structured answers).
    section: str | None = Field(default=None, max_length=80)


class MedicationAgentOutput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    status: MedicationStatus
    medication_mentions: tuple[MedicationMention, ...] = ()
    claims: tuple[MedicationClaim, ...] = Field(default=(), max_length=8)
    citations: tuple[MedicationEvidence, ...] = ()
    retrieved_evidence: tuple[MedicationEvidence, ...] = ()
    generation_model: str = Field(min_length=1)
    abstention_reason: str | None = Field(default=None, max_length=600)
    clarification_question: str | None = Field(default=None, max_length=500)
    # Deterministic text around the claims (2026-12-07); never model-written.
    opening: str | None = Field(default=None, max_length=400)
    closing_note: str | None = Field(default=None, max_length=400)
    # True when abstention_reason is a fixed Vietnamese message written for the
    # user (food/herb, non-US drug, no DDInter record ...), not a model reason.
    abstention_for_user: bool = False

    @model_validator(mode="after")
    def validate_output(self) -> "MedicationAgentOutput":
        retrieved = {item.evidence_id for item in self.retrieved_evidence}
        cited = {item.evidence_id for item in self.citations}
        if len(retrieved) != len(self.retrieved_evidence):
            raise ValueError("Retrieved medication evidence IDs must be unique.")
        if len(cited) != len(self.citations):
            raise ValueError("Medication citations must be unique.")
        if not cited.issubset(retrieved):
            raise ValueError("Medication citations must come from retrieved evidence.")

        if self.status == "answered":
            if not self.claims or not self.citations:
                raise ValueError("An answered medication output needs claims and citations.")
            used = {item for claim in self.claims for item in claim.evidence_ids}
            if not used.issubset(cited):
                raise ValueError("Every claim citation must exist in citations.")
            if self.abstention_reason is not None or self.clarification_question is not None:
                raise ValueError("Answered output cannot contain abstention or clarification fields.")
        elif self.status == "needs_clarification":
            if self.claims or self.citations or self.retrieved_evidence:
                raise ValueError("A clarification must not contain generated claims or evidence citations.")
            if not self.clarification_question or not self.clarification_question.strip():
                raise ValueError("A clarification requires one concise question.")
            if self.abstention_reason is not None:
                raise ValueError("A clarification cannot contain an abstention reason.")
        else:
            if self.claims or self.citations:
                raise ValueError("An abstention cannot contain claims or citations.")
            if not self.abstention_reason:
                raise ValueError("An abstention requires a reason.")
            if self.clarification_question is not None:
                raise ValueError("An abstention cannot contain a clarification question.")
        if self.status == "no_medication_identified" and self.medication_mentions:
            raise ValueError("no_medication_identified cannot include medication matches.")
        return self

    @property
    def answer_text(self) -> str:
        if self.status == "answered":
            parts = [self.opening] if self.opening else []
            current = None
            for claim in self.claims:
                if claim.section and claim.section != current:
                    parts.append(f"**{claim.section}**")
                    current = claim.section
                parts.append(claim.text)
            if self.closing_note:
                parts.append(self.closing_note)
            return "\n\n".join(parts)
        if self.abstention_for_user and self.abstention_reason:
            return self.abstention_reason
        if self.status == "needs_clarification":
            return self.clarification_question or "Bạn cho mình biết rõ tên thuốc nhé."
        if self.status == "no_medication_identified":
            return (
                "Mình chưa nhận diện được tên thuốc trong dữ liệu RxNorm. "
                "Bạn kiểm tra lại cách viết hoặc gửi tên hoạt chất ghi trên bao bì nhé."
            )
        if self.status == "generation_rejected":
            return (
                "Mình chưa thể sử dụng câu trả lời vừa tạo vì phần dẫn nguồn không hợp lệ. "
                "Mình không muốn đoán thông tin thuốc; bạn có thể thử diễn đạt lại câu hỏi nhé."
            )
        return (
            "Mình đã nhận diện được thuốc, nhưng các nguồn hiện có chưa cung cấp đủ "
            "thông tin để trả lời chắc chắn. Việc không tìm thấy bản ghi không chứng minh "
            "rằng thuốc không có tác dụng phụ hoặc không có tương tác."
        )
