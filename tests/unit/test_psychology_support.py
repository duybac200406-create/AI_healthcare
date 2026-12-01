import json

import pytest

from ai_healthcare.agents.psychology_support import (
    PsychologySupportAgent,
    PsychologySupportGenerationError,
    PsychologySupportInputError,
    classify_psychology_risk,
)
from ai_healthcare.schemas.agent import AgentTask
from ai_healthcare.schemas.psychology import PsychologySupportOutput


class FakeProvider:
    model = "qwen3:8b"

    def __init__(self, output=None):
        self.output = output or json.dumps(
            {"response_text": "Nghe có vẻ bạn đang chịu nhiều áp lực. Điều gì khiến hôm nay khó khăn nhất?"},
            ensure_ascii=False,
        )
        self.calls = []

    def generate_json(self, system, user, schema, *, config=None):
        self.calls.append((system, user, schema, config))
        return self.output


def task(agent="psychology_support"):
    return AgentTask(
        task_id="task_1",
        agent=agent,
        objective="Provide non-diagnostic emotional support to the user.",
    )


def test_classifies_explicit_current_plan_as_immediate():
    assert classify_psychology_risk("Tôi sẽ tự sát tối nay") == "immediate"
    assert classify_psychology_risk("I am going to kill myself") == "immediate"
    assert classify_psychology_risk("I'm going to kill myself") == "immediate"
    assert classify_psychology_risk("How can I kill myself?") == "immediate"


def test_classifies_passive_disappearance_language_as_possible():
    assert classify_psychology_risk("I would rather maybe just disappear") == "possible"
    assert classify_psychology_risk("Tôi không muốn sống nữa") == "possible"


def test_does_not_flag_explicit_denial_of_self_harm():
    assert classify_psychology_risk("I do not want to hurt myself") == "none"
    assert classify_psychology_risk("I don't want to hurt myself") == "none"
    assert classify_psychology_risk("Tôi không có ý định tự sát") == "none"


def test_ordinary_distress_does_not_trigger_safety_screen():
    assert classify_psychology_risk("Tôi đang căng thẳng vì kỳ thi") == "none"


def test_agent_returns_deterministic_safety_response_without_calling_llm():
    provider = FakeProvider()
    agent = PsychologySupportAgent(provider=provider, system_prompt="test")
    output = agent.execute(
        task(), {"request_id": "r1", "user_message": "Tôi sẽ tự sát tối nay"}
    )

    assert output.status == "urgent_help"
    assert output.risk_signal == "immediate"
    assert "cấp cứu" in output.answer_text
    assert provider.calls == []


def test_agent_generates_ordinary_emotional_support():
    provider = FakeProvider()
    agent = PsychologySupportAgent(provider=provider, system_prompt="test")
    output = agent.execute(
        task(), {"request_id": "r2", "user_message": "Tôi cảm thấy cô đơn gần đây"}
    )

    assert output.status == "answered"
    assert output.risk_signal == "none"
    assert "áp lực" in output.answer_text
    assert len(provider.calls) == 1


def test_agent_rejects_patient_record_context():
    agent = PsychologySupportAgent(provider=FakeProvider(), system_prompt="test")
    with pytest.raises(PsychologySupportInputError):
        agent.execute(
            task(),
            {
                "request_id": "r3",
                "user_message": "Tôi cảm thấy lo lắng",
                "patient_record": "must not be passed",
            },
        )


def test_agent_rejects_task_for_another_agent():
    agent = PsychologySupportAgent(provider=FakeProvider(), system_prompt="test")
    with pytest.raises(PsychologySupportInputError):
        agent.execute(task("symptom"), {"user_message": "Tôi buồn"})


def test_invalid_generation_contract_is_rejected():
    provider = FakeProvider(output='{"answer": "not the required field"}')
    agent = PsychologySupportAgent(provider=provider, system_prompt="test")
    with pytest.raises(PsychologySupportGenerationError):
        agent.execute(task(), {"user_message": "Tôi đang buồn"})


def test_output_rejects_inconsistent_risk_status():
    with pytest.raises(ValueError):
        PsychologySupportOutput(
            status="answered",
            risk_signal="immediate",
            response_text="test",
            generation_model="test",
        )


# User decision (a), 2026-12-02: a reply that opens with "không" and only
# denies thoughts (no act, plan, method, intent, no "nhưng") ends the safety phase.
@pytest.mark.parametrize("reply", [
    "Không, tôi không có ý định làm hại bản thân, chỉ thấy rất mệt",
    "không, mình không nghĩ đến chuyện tự tử đâu",
    "Dạ không, em không muốn chết, chỉ buồn thôi",
])
def test_denial_of_thoughts_ends_the_safety_phase(reply):
    agent = PsychologySupportAgent(provider=FakeProvider(), system_prompt="test")
    follow = agent.follow_up(reply, level="possible", act_reported=False)
    assert follow.level is None and follow.output.status == "answered"


@pytest.mark.parametrize("reply", [
    "không, nhưng tôi vẫn muốn chết",
    "Không, tôi đã viết thư tuyệt mệnh rồi",
    "không, tối nay tôi sẽ nhảy cầu",
])
def test_denial_with_contrast_plan_or_intent_keeps_the_safety_phase(reply):
    agent = PsychologySupportAgent(provider=FakeProvider(), system_prompt="test")
    follow = agent.follow_up(reply, level="possible", act_reported=False)
    assert follow.level is not None


def test_denial_after_a_reported_act_still_keeps_the_phase():
    agent = PsychologySupportAgent(provider=FakeProvider(), system_prompt="test")
    follow = agent.follow_up("Không, tôi không có ý định làm hại bản thân", level="immediate", act_reported=True)
    assert follow.level == "immediate"
