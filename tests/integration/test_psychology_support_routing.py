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
