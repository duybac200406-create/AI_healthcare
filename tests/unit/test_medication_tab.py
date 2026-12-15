"""Medication tab: the Medication agent always takes part, first
(user decision 2026-12-11, after 'đau răng uống thuốc gì' got the symptom agent)."""

from ai_healthcare.agents.base import BaseAgent
from ai_healthcare.schemas.agent import AgentTask, CommanderPlan
from ai_healthcare.schemas.conversation import ConversationState
from ai_healthcare.schemas.medical_response import MedicalRAGOutput
from ai_healthcare.schemas.symptom import SymptomExtractionOutput
from ai_healthcare.services.conversation_service import (
    ConversationService,
    symptom_workflow_plan,
    with_medication_first,
)
from ai_healthcare.web.presenter import agents_ran, otc_block

TOOTHACHE = "tôi bị đau răng thì nên uống thuốc gì"


class NoCommander:
    def plan(self, message):
        raise AssertionError("no Commander call for an OTC lookup")


class Medication(BaseAgent):
    def __init__(self, exact=()):
        self.exact, self.calls = exact, 0

    @property
    def name(self):
        return "medication"

    def preview_mentions(self, message):
        return self.exact, ()

    def execute(self, task, context):
        self.calls += 1
        raise AssertionError("the RxNorm medication agent must not run for an OTC lookup")


class NoSymptom(BaseAgent):
    """The model misses 'đau răng'; the complaint anchor adds it."""

    def __init__(self):
        self.seen = []

    @property
    def name(self):
        return "symptom"

    def execute(self, task, context):
        self.seen.append(context["user_message"])
        return SymptomExtractionOutput(status="no_symptoms")


class Rag(BaseAgent):
    @property
    def name(self):
        return "medical_rag"

    def execute(self, task, context):
        return MedicalRAGOutput(status="no_evidence", abstention_reason="no_evidence", generation_model="fake")


def _service(medication=None):
    return ConversationService(
        commander=NoCommander(), symptom_agent=NoSymptom(), medical_rag_agent=Rag(),
        medication_agent=medication or Medication(),
    )


def test_complaint_question_in_the_medication_tab_is_an_otc_lookup():
    medication = Medication()
    result = _service(medication).handle_turn(
        ConversationState.new("tab-1"), TOOTHACHE, required_agent="medication"
    )
    assert result.kind == "answer" and result.otc_requested
    assert medication.calls == 0
    assert [t.agent for t in result.executed_plan.tasks][0] == "medication"
    assert agents_ran(result)[0] == "medication"
    block = otc_block(result, None, TOOTHACHE)
    assert block["primary"] and block["status"] == "suggest"
    assert any("paracetamol" in item for g in block["groups"] for item in g["items"])


def test_chronic_disease_gets_a_no_otc_medication_answer():
    result = _service().handle_turn(
        ConversationState.new("tab-2"), "Tôi bị tăng huyết áp, nên uống thuốc gì?",
        required_agent="medication",
    )
    block = otc_block(result, None, "Tôi bị tăng huyết áp, nên uống thuốc gì?")
    assert block["status"] == "none" and not block["groups"]
    assert "bác sĩ" in block["intro"] and "dược sĩ" in block["notice"]


def test_other_tabs_keep_commander_routing():
    class Counting:
        calls = 0

        def plan(self, message):
            Counting.calls += 1
            return CommanderPlan(intent="unsupported", status="unsupported")

    service = ConversationService(
        commander=Counting(), symptom_agent=NoSymptom(), medical_rag_agent=Rag(),
        medication_agent=Medication(),
    )
    result = service.handle_turn(ConversationState.new("tab-3"), "Giá vàng hôm nay bao nhiêu?")
    assert Counting.calls == 1 and not result.otc_requested


def test_named_medicine_is_not_an_otc_lookup():
    service = _service(Medication(exact=("ibuprofen",)))
    assert service._asks_otc_lookup("Đau răng uống ibuprofen được không?") is False


def test_with_medication_first_keeps_the_commanders_agents():
    plan = with_medication_first(symptom_workflow_plan())
    assert [t.agent for t in plan.tasks] == ["medication", "symptom", "medical_rag"]
    assert plan.intent == "mixed" and len({t.task_id for t in plan.tasks}) == 3
    single = CommanderPlan(intent="medical_information", status="ready",
                           tasks=(AgentTask(task_id="task_1", agent="medical_rag", objective="Answer the question."),))
    assert [t.agent for t in with_medication_first(single).tasks] == ["medication", "medical_rag"]


def test_common_cold_in_the_medication_tab_lists_cold_symptom_groups():
    # Live probe 2026-12-12: "bị cảm nên uống thuốc gì" got "no ingredient".
    text = "bị cảm nên uống thuốc gì"
    result = _service().handle_turn(ConversationState.new("tab-cold"), text, required_agent="medication")
    block = otc_block(result, None, text)
    assert block["primary"] and block["status"] == "suggest"
    assert block["lead"].startswith("Cảm lạnh") and block["lead_points"]
    titles = " ".join(g["title"] for g in block["groups"])
    assert "nghẹt mũi" in titles and "ho" in titles
    assert "medlineplus.gov/commoncold" in block["source"]
