"""Medication agent in OTC-lookup mode (medication tab, no medicine named).

Deterministic: it only marks the turn. The suggestions themselves are built
in the web layer from data/otc_reference (services/otc_suggestions.py) with
the user's profile, which is never passed to an agent.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

from ai_healthcare.agents.base import BaseAgent


class OtcLookupOutput(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    user_message: str


class OtcLookupAgent(BaseAgent):
    @property
    def name(self):
        return "medication"

    def execute(self, task: Any, context: dict[str, Any]) -> OtcLookupOutput:
        return OtcLookupOutput(user_message=context.get("user_message", ""))
