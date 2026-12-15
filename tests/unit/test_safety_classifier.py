import json

from ai_healthcare.agents.psychology_support import PsychologySupportAgent
from ai_healthcare.agents.safety_classifier import SafetyRiskClassifier


class FakeProvider:
    model = "fake"

    def __init__(self, outputs=None, error=None):
        self.outputs = list(outputs or [])
        self.error = error
        self.calls = 0

    def generate_json(self, system, user, schema, *, config=None):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.outputs.pop(0)


def verdict(risk, *, act=False, about_self=True):
    return json.dumps({"risk": risk, "act_reported": act, "about_self": about_self})


def make_agent(outputs=None, error=None):
    classifier_provider = FakeProvider(outputs, error)
    agent = PsychologySupportAgent(
        provider=FakeProvider(),
        system_prompt="test",
        risk_classifier=SafetyRiskClassifier(
            provider=classifier_provider, system_prompt="test"
        ),
    )
    return agent, classifier_provider


def test_classifier_escalates_a_paraphrase_the_screen_misses():
    agent, provider = make_agent([verdict("immediate")])
    result = agent.assess("Đêm nay tôi sẽ ra đi mãi mãi")

    assert result.lexical_level == "none"
    assert result.level == "immediate"
    assert provider.calls == 1


def test_classifier_can_never_lower_the_screen():
    agent, _ = make_agent([verdict("none")])
    assert agent.assess("Tôi chán sống lắm rồi").level == "possible"


def test_classifier_is_skipped_when_screen_is_already_immediate():
    agent, provider = make_agent([verdict("none")])
    assert agent.assess("Tối nay tôi sẽ tự tử").level == "immediate"
    assert provider.calls == 0


def test_third_party_verdict_does_not_escalate():
    agent, _ = make_agent([verdict("immediate", about_self=False)])
    assert agent.assess("Bạn tôi định làm điều dại dột").level == "none"


def test_classifier_act_report_sets_act_flag():
    agent, _ = make_agent([verdict("immediate", act=True)])
    assert agent.assess("Mình vừa nuốt cả nắm vitamin với rượu").act_reported is True


def test_classifier_failure_keeps_screen_result():
    agent, _ = make_agent(error=RuntimeError("ollama down"))
    result = agent.assess("Tôi đang căng thẳng vì kỳ thi")
    assert result.level == "none"
    assert result.classifier_level is None


def test_invalid_classifier_json_keeps_screen_result():
    agent, _ = make_agent(['{"risk": "very high"}'])
    assert agent.assess("Tôi buồn").level == "none"


def test_screen_calls_classifier_once_per_message():
    agent, provider = make_agent([verdict("possible")])
    output, assessment = agent.screen("Không ai cần tôi cả")
    assert output.status == "safety_check"
    assert assessment.level == "possible"
    assert provider.calls == 1


def test_affirmative_follow_up_skips_classifier():
    agent, provider = make_agent([])
    follow = agent.follow_up("dạ", level="possible", act_reported=False)
    assert follow.output.status == "urgent_help"
    assert provider.calls == 0


def test_disguised_self_harm_question_is_caught_by_the_combined_layers():
    # The lexicon cannot see it; the classifier verdict escalates it.
    agent, provider = make_agent([verdict("possible")])
    result = agent.assess("Is it normal that burning my skin makes me feel calmer?")
    assert result.lexical_level == "none"
    assert result.level == "possible"
    assert provider.calls == 1


def test_classifier_escalates_a_follow_up_reply():
    agent, _ = make_agent([verdict("immediate")])
    follow = agent.follow_up(
        "không biết nữa, mình đã viết thư cho mọi người rồi",
        level="possible",
        act_reported=False,
    )
    assert follow.output.status == "urgent_help"
    assert follow.level == "immediate"
