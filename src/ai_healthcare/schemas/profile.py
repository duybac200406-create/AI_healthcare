"""Simulated personal medical profile (contract: docs/architecture/profile_and_auth_contract_v1.md).

Synthetic data only. An empty field means "not recorded", never "none". The
profile is never passed to an LLM agent; deterministic checks read it.
"""

from __future__ import annotations

from datetime import date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Sex = Literal["nam", "nữ", "khác"]
MAX_ITEMS = 20


class ProfileItem(BaseModel):
    """One allergy or current medicine: the user's text, plus the RxNorm match
    the user confirmed (both term and rxcui, or neither)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    text: str = Field(min_length=1, max_length=80)
    term: str | None = Field(default=None, max_length=120)
    rxcui: str | None = Field(default=None, max_length=20)

    @field_validator("text")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = " ".join(value.split())
        if not value:
            raise ValueError("text must not be blank")
        return value

    @model_validator(mode="after")
    def _resolved_together(self) -> "ProfileItem":
        if (self.term is None) != (self.rxcui is None):
            raise ValueError("term and rxcui are set together")
        return self

    @property
    def resolved(self) -> bool:
        return self.rxcui is not None


class MedicalProfile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    date_of_birth: date | None = None
    sex: Sex | None = None
    pregnant: bool = False
    breastfeeding: bool = False
    allergies: tuple[ProfileItem, ...] = Field(default=(), max_length=MAX_ITEMS)
    current_medications: tuple[ProfileItem, ...] = Field(default=(), max_length=MAX_ITEMS)
    chronic_conditions: tuple[str, ...] = Field(default=(), max_length=MAX_ITEMS)

    @field_validator("chronic_conditions")
    @classmethod
    def _conditions(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        cleaned = tuple(" ".join(v.split()) for v in value)
        if any(not v or len(v) > 80 for v in cleaned):
            raise ValueError("each condition must be 1-80 characters")
        return cleaned

    @field_validator("date_of_birth")
    @classmethod
    def _plausible(cls, value: date | None) -> date | None:
        if value is not None:
            today = date.today()
            if value > today:
                raise ValueError("date_of_birth is in the future")
            if today.year - value.year > 130:
                raise ValueError("date_of_birth is implausible")
        return value

    @model_validator(mode="after")
    def _pregnancy_needs_female(self) -> "MedicalProfile":
        if (self.pregnant or self.breastfeeding) and self.sex != "nữ":
            raise ValueError("pregnant/breastfeeding require sex 'nữ'")
        return self

    def age_months(self, today: date | None = None) -> int | None:
        if self.date_of_birth is None:
            return None
        today = today or date.today()
        months = (today.year - self.date_of_birth.year) * 12 + (today.month - self.date_of_birth.month)
        if today.day < self.date_of_birth.day:
            months -= 1
        return max(months, 0)

    def age_years(self, today: date | None = None) -> int | None:
        months = self.age_months(today)
        return None if months is None else months // 12

    @property
    def is_empty(self) -> bool:
        return self == MedicalProfile()
