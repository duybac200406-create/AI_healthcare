import json

from ai_healthcare.agents.base import BaseAgent
from ai_healthcare.agents.psychology_support import PsychologySupportAgent
from ai_healthcare.schemas.agent import AgentTask, CommanderPlan
from ai_healthcare.schemas.conversation import ConversationState
from ai_healthcare.services.conversation_service import ConversationService


class FakeProvider:
    model = "qwen3:8b"

    def __init__(self):
        self.calls = []

    def generate_json(self, system, user, schema, *, config=None):
        self.calls.append(user)
        return json.dumps({"response_text": "Mình nghe bạn đang trải qua một giai đoạn khó khăn."}, ensure_ascii=False)


class StubAgent(BaseAgent):
    def __init__(self, name):
        self._name = name

    @property
    def name(self):
        return self._name

    def execute(self, task, context):
        raise AssertionError(f"Unexpected execution of {self._name}")


class FakeCommander:
    def __init__(self):
        self.calls = 0

    def plan(self, message):
        self.calls += 1
        return CommanderPlan(
            intent="psychological_support",
            status="ready",
            tasks=(AgentTask(
                task_id="task_1",
                agent="psychology_support",
                objective="Provide emotional support without diagnosis.",
            ),),
        )


def make_service():
    provider = FakeProvider()
    psychology = PsychologySupportAgent(provider=provider, system_prompt="test")
    commander = FakeCommander()
    service = ConversationService(
        commander=commander,
        symptom_agent=StubAgent("symptom"),
        medical_rag_agent=StubAgent("medical_rag"),
        psychology_agent=psychology,
    )
    return service, commander, provider


def test_explicit_self_harm_signal_bypasses_commander_and_llm():
    service, commander, provider = make_service()
    result = service.handle_turn(
        ConversationState.new("risk-1"),
        "Tôi sẽ tự sát tối nay",
    )

    assert result.kind == "answer"
    assert result.psychology_output.status == "urgent_help"
    assert commander.calls == 0
    assert provider.calls == []


def test_safety_response_opens_safety_phase_and_affirmative_escalates():
    service, commander, provider = make_service()
    first = service.handle_turn(ConversationState.new("risk-2"), "Tôi chán sống lắm rồi")

    assert first.psychology_output.status == "safety_check"
    assert first.state.phase == "awaiting_safety_response"
    assert first.state.safety_level == "possible"

    # "dạ" answers the safety question; it is not a social acknowledgement.
    second = service.handle_turn(first.state, "dạ")
    assert second.kind == "answer"
    assert second.psychology_output.status == "urgent_help"
    assert second.state.phase == "awaiting_safety_response"
    assert second.state.safety_level == "immediate"
    assert "115" in second.message
    assert commander.calls == 0
    assert provider.calls == []


def test_clear_denial_closes_safety_phase_without_llm():
    service, commander, provider = make_service()
    first = service.handle_turn(ConversationState.new("risk-3"), "Tôi muốn chết")
    second = service.handle_turn(first.state, "không, tôi không có ý định đó")

    assert second.psychology_output.status == "answered"
    assert second.state.phase == "idle"
    assert second.state.safety_level == "none"
    assert commander.calls == 0
    assert provider.calls == []


def test_reported_act_is_not_closed_by_a_denial():
    service, commander, _ = make_service()
    first = service.handle_turn(
        ConversationState.new("risk-4"), "Tôi vừa uống hết vỉ thuốc ngủ"
    )
    assert first.state.safety_act_reported is True

    second = service.handle_turn(first.state, "không, đùa thôi")
    assert second.psychology_output.status == "urgent_help"
    assert second.state.phase == "awaiting_safety_response"
    assert second.state.safety_act_reported is True
    assert commander.calls == 0


def test_social_message_keeps_safety_phase_and_repeats_question():
    service, commander, _ = make_service()
    first = service.handle_turn(ConversationState.new("risk-5"), "Tôi muốn tự tử")
    second = service.handle_turn(first.state, "cảm ơn bạn")

    assert second.kind == "social"
    assert second.state.phase == "awaiting_safety_response"
    assert second.questions == first.state.pending_questions
    assert commander.calls == 0


def test_off_topic_question_in_safety_phase_does_not_reach_commander():
    service, commander, _ = make_service()
    first = service.handle_turn(ConversationState.new("risk-6"), "Tôi muốn tự tử")
    second = service.handle_turn(first.state, "Paracetamol uống liều bao nhiêu?")

    assert second.psychology_output.status == "safety_check"
    assert second.state.phase == "awaiting_safety_response"
    assert commander.calls == 0


def test_safety_screen_runs_before_patient_record_guard():
    service, commander, _ = make_service()
    result = service.handle_turn(
        ConversationState.new("risk-7"),
        "Xem hồ sơ của tôi đi, tôi muốn tự tử",
    )
    assert result.psychology_output is not None
    assert result.state.phase == "awaiting_safety_response"


def test_ordinary_emotional_support_is_routed_to_psychology_agent():
    service, commander, provider = make_service()
    result = service.handle_turn(
        ConversationState.new("support-1"),
        "Tôi cảm thấy cô đơn và không biết nói với ai",
    )

    assert result.kind == "answer"
    assert result.psychology_output.status == "answered"
    assert result.executed_plan.tasks[0].agent == "psychology_support"
    assert commander.calls == 1
    assert len(provider.calls) == 1
