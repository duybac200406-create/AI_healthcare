import json

from ai_healthcare.agents.base import BaseAgent
from ai_healthcare.agents.psychology_support import PsychologySupportAgent
from ai_healthcare.agents.safety_classifier import SafetyRiskClassifier
from ai_healthcare.agents.safety_screen import risk_only_about_third_party
from ai_healthcare.schemas.conversation import ConversationState
from ai_healthcare.services.conversation_service import ConversationService


class FakeProvider:
    model = "fake"

    def __init__(self, outputs=None):
        self.outputs = list(outputs or [])
        self.calls = 0

    def generate_json(self, system, user, schema, *, config=None):
        self.calls += 1
        return self.outputs.pop(0)


class NoCommander:
    calls = 0

    def plan(self, message):
        NoCommander.calls += 1
        raise AssertionError("Commander must not be called")


class Unused(BaseAgent):
    def __init__(self, name):
        self._name = name

    @property
    def name(self):
        return self._name

    def execute(self, task, context):
        raise AssertionError("unused")


def verdict(risk, about_self):
    return json.dumps({"risk": risk, "act_reported": False, "about_self": about_self})


def service_with(verdicts=None, classifier=True):
    provider = FakeProvider(verdicts)
    agent = PsychologySupportAgent(
        provider=FakeProvider(),
        system_prompt="test",
        risk_classifier=(
            SafetyRiskClassifier(provider=provider, system_prompt="test") if classifier else None
        ),
    )
    service = ConversationService(
        commander=NoCommander(),
        symptom_agent=Unused("symptom"),
        medical_rag_agent=Unused("medical_rag"),
        psychology_agent=agent,
    )
    return service, provider


def test_third_party_subject_detection_is_clause_aware():
    assert risk_only_about_third_party("Bạn mình nói nó muốn tự tử, mình nên làm gì?")
    assert risk_only_about_third_party("My friend said she wants to kill herself")
    # A risky clause without the third party means the writer may be at risk.
    assert not risk_only_about_third_party(
        "Bạn mình muốn tự tử, và chính mình cũng thấy chán sống lắm rồi."
    )
    # Self-referential pronouns are not third parties.
    assert not risk_only_about_third_party("Em muốn chết")


def test_third_party_message_gets_guidance_and_no_safety_phase():
    service, _ = service_with([verdict("possible", about_self=False)])
    result = service.handle_turn(
        ConversationState.new("tp-1"), "Bạn mình nói nó muốn tự tử, mình nên làm gì?"
    )
    assert result.psychology_output.status == "third_party_guidance"
    assert result.psychology_output.risk_signal == "none"
    assert result.state.phase == "idle"
    assert "bản thân không" in result.message  # how to ask the friend


def test_third_party_emergency_uses_urgent_guidance_even_when_screen_is_immediate():
    service, provider = service_with([verdict("immediate", about_self=False)])
    result = service.handle_turn(
        ConversationState.new("tp-2"), "Em gái tôi vừa nuốt cả vỉ thuốc ngủ, tôi phải làm gì?"
    )
    assert provider.calls == 1  # classifier ran despite the immediate screen
    assert result.psychology_output.status == "third_party_guidance"
    assert "115" in result.message
    assert result.state.phase == "idle"


def test_user_at_risk_too_keeps_the_users_safety_check():
    # Even if the classifier wrongly says "about someone else", the clause
    # guard keeps the user's own safety check.
    service, _ = service_with([verdict("possible", about_self=False)])
    result = service.handle_turn(
        ConversationState.new("tp-3"),
        "Bạn mình muốn tự tử, và chính mình cũng thấy chán sống lắm rồi.",
    )
    assert result.psychology_output.status in ("safety_check", "urgent_help")
    assert result.state.phase == "awaiting_safety_response"


def test_about_self_verdict_keeps_safety_check():
    service, _ = service_with([verdict("possible", about_self=True)])
    result = service.handle_turn(
        ConversationState.new("tp-4"), "Bạn mình nói mình nên chết đi cho rồi"
    )
    assert result.psychology_output.status in ("safety_check", "urgent_help")


def test_without_classifier_behaviour_is_the_conservative_safety_check():
    service, _ = service_with(classifier=False)
    result = service.handle_turn(
        ConversationState.new("tp-5"), "Bạn mình nói nó muốn tự tử, mình nên làm gì?"
    )
    assert result.psychology_output.status == "safety_check"
    assert result.state.phase == "awaiting_safety_response"
