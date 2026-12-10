"""A follow-up without symptoms of its own ("tôi phải làm thế nào") after a
symptom answer is read together with that answered episode, instead of
re-asking the user for symptoms (demo test 2026-12-10, scenario 6-6b)."""

from ai_healthcare.agents.base import BaseAgent
from ai_healthcare.schemas.agent import AgentTask, CommanderPlan
from ai_healthcare.schemas.conversation import ConversationState
from ai_healthcare.schemas.medical_response import MedicalRAGOutput
from ai_healthcare.schemas.symptom import SymptomExtractionOutput, SymptomMention
from ai_healthcare.services.conversation_service import ConversationService

HEARTBURN = "Tôi bị ợ nóng sau khi ăn, từ 3 ngày nay, mức độ vừa, nóng rát ở ngực"


class SymptomOnlyCommander:
    def plan(self, message):
        return CommanderPlan(
            intent="symptom_question",
            status="ready",
            tasks=(AgentTask(task_id="task_1", agent="symptom", objective="Extract symptoms."),),
        )


class KeywordSymptomAgent(BaseAgent):
    """Extracts heartburn only when the text it receives mentions it."""

    def __init__(self):
        self.seen: list[str] = []

    @property
    def name(self):
        return "symptom"

    def execute(self, task, context):
        text = context["user_message"]
        self.seen.append(text)
        if "ợ nóng" not in text:
            return SymptomExtractionOutput(status="no_symptoms")
        return SymptomExtractionOutput(
            status="extracted",
            symptoms=(
                SymptomMention(
                    name="heartburn", name_vi="ợ nóng", reported_text="ợ nóng",
                    polarity="present", onset_text="sau khi ăn",
                    duration_text="3 ngày nay", severity_text="mức độ vừa",
                    body_site_text="ngực",
                ),
            ),
        )


class AbstainingRag(BaseAgent):
    def __init__(self):
        self.seen: list[str] = []

    @property
    def name(self):
        return "medical_rag"

    def execute(self, task, context):
        self.seen.append(context["user_message"])
        return MedicalRAGOutput(
            status="no_evidence",
            abstention_reason="no_evidence",
            generation_model="fake",
        )


def _service():
    symptom, rag = KeywordSymptomAgent(), AbstainingRag()
    service = ConversationService(
        commander=SymptomOnlyCommander(), symptom_agent=symptom, medical_rag_agent=rag
    )
    return service, symptom, rag


def test_symptom_answer_remembers_its_episode():
    service, _, _ = _service()
    first = service.handle_turn(ConversationState.new("fu-1"), HEARTBURN)
    assert first.kind == "answer"
    assert first.state.phase == "idle"
    assert first.state.last_symptom_episode == (HEARTBURN,)


def test_follow_up_without_symptoms_reuses_the_last_episode():
    service, symptom, rag = _service()
    first = service.handle_turn(ConversationState.new("fu-2"), HEARTBURN)
    follow = service.handle_turn(first.state, "Tôi phải làm thế nào?")
    assert follow.kind == "answer"
    assert follow.state.phase == "idle"
    assert symptom.seen[-1] == f"{HEARTBURN}\nTôi phải làm thế nào?"
    assert rag.seen[-1] == f"{HEARTBURN}\nTôi phải làm thế nào?"
    assert follow.state.last_symptom_episode == (HEARTBURN, "Tôi phải làm thế nào?")


def test_without_a_previous_episode_the_user_is_asked_for_symptoms():
    service, symptom, _ = _service()
    result = service.handle_turn(ConversationState.new("fu-3"), "Tôi phải làm thế nào?")
    assert result.kind != "answer"
    assert symptom.seen == ["Tôi phải làm thế nào?"]


def test_retry_happens_once():
    """Remembered text without symptoms must not loop."""
    service, symptom, _ = _service()
    state = ConversationState.new("fu-4").model_copy(
        update={"last_symptom_episode": ("Xin chào",)}
    )
    result = service.handle_turn(state, "Tôi phải làm thế nào?")
    assert result.kind != "answer"
    assert len(symptom.seen) == 2  # original + one retry


def test_episode_survives_an_unrelated_terminal_turn():
    service, _, _ = _service()
    first = service.handle_turn(ConversationState.new("fu-5"), HEARTBURN)
    unaccented = service.handle_turn(first.state, "toi phai lam the nao")
    assert unaccented.state.last_symptom_episode == (HEARTBURN,)


def test_episode_is_capped_at_three_messages():
    service, _, _ = _service()
    state = ConversationState.new("fu-6")
    for _ in range(4):
        state = service.handle_turn(state, HEARTBURN).state
        state = service.handle_turn(state, "Tôi phải làm thế nào?").state
    assert len(state.last_symptom_episode) <= 3
