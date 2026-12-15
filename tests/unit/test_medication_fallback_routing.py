"""The medication fallback must not override an unsupported Commander answer
for questions without any medicine signal (demo rehearsal 2026-12-09, D14)."""

import uuid

from ai_healthcare.agents.base import BaseAgent
from ai_healthcare.agents.medication import MedicationAgent
from ai_healthcare.schemas.agent import CommanderPlan
from ai_healthcare.schemas.conversation import ConversationState
from ai_healthcare.services.conversation_service import ConversationService


class UnsupportedCommander:
    def plan(self, message):
        return CommanderPlan(intent="unsupported", status="unsupported")


class Unused(BaseAgent):
    def __init__(self, name):
        self._name = name

    @property
    def name(self):
        return self._name

    def execute(self, task, context):
        raise AssertionError(f"{self._name} must not run")


class NoDrugStore:
    def find_mentions(self, message, *, max_mentions=6):
        return ()

    def suggest_mentions(self, message, *, max_suggestions=3):
        return ()


class NoProvider:
    model = "test-model"

    def generate_json(self, *args, **kwargs):
        raise AssertionError("no model call expected")


def test_gold_price_question_stays_unsupported():
    medication = MedicationAgent(provider=NoProvider(), data_store=NoDrugStore(), system_prompt="test")
    service = ConversationService(
        commander=UnsupportedCommander(),
        symptom_agent=Unused("symptom"),
        medical_rag_agent=Unused("medical_rag"),
        medication_agent=medication,
    )
    state = ConversationState(conversation_id=str(uuid.uuid4()))
    result = service.handle_turn(state, "Giá vàng hôm nay bao nhiêu một chỉ?")
    assert result.kind == "unsupported"
