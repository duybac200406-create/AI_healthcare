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


class VagueHeartburnAgent(KeywordSymptomAgent):
    """Heartburn without any attribute: the slot gate alone would ask."""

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
                    polarity="present", onset_text=None, duration_text=None,
                    severity_text=None, body_site_text=None,
                ),
            ),
        )


class AlwaysAskingClarifier:
    def __init__(self):
        self.calls = 0

    def decide(self, *args, **kwargs):
        self.calls += 1
        raise AssertionError("an answered episode must not be questioned again")


def test_follow_up_does_not_re_ask_an_answered_episode():
    """Demo re-run 2026-12-10: the retry re-asked questions already answered."""
    symptom, rag, clarifier = VagueHeartburnAgent(), AbstainingRag(), AlwaysAskingClarifier()
    service = ConversationService(
        commander=SymptomOnlyCommander(), symptom_agent=symptom,
        medical_rag_agent=rag, clarifier=clarifier,
    )
    state = ConversationState.new("fu-7").model_copy(
        update={"last_symptom_episode": ("Tôi hay bị ợ nóng", "Khoảng hai tuần nay")}
    )
    result = service.handle_turn(state, "Tôi phải làm thế nào?")
    assert result.kind == "answer"
    assert clarifier.calls == 0
    assert rag.seen[-1] == "Tôi hay bị ợ nóng\nKhoảng hai tuần nay\nTôi phải làm thế nào?"


class MedicationOnlyCommander:
    def plan(self, message):
        return CommanderPlan(
            intent="medication_question",
            status="ready",
            tasks=(AgentTask(task_id="task_1", agent="medication", objective="Answer about medicines."),),
        )


class NoNameMedication(BaseAgent):
    """Finds no medicine name; must not run for a complaint-only question."""

    def __init__(self, exact=(), suggestions=()):
        self.exact, self.suggestions, self.calls = exact, suggestions, 0

    @property
    def name(self):
        return "medication"

    def preview_mentions(self, message):
        return self.exact, self.suggestions

    def execute(self, task, context):
        self.calls += 1
        raise AssertionError("medication agent must not run")


class MotionSicknessAgent(KeywordSymptomAgent):
    def execute(self, task, context):
        self.seen.append(context["user_message"])
        return SymptomExtractionOutput(
            status="extracted",
            symptoms=(
                SymptomMention(
                    name="motion sickness", name_vi="say xe", reported_text="say xe",
                    polarity="present", onset_text="khi đi xe", duration_text="mỗi lần đi xe",
                    severity_text="nôn nhiều", body_site_text=None,
                ),
            ),
        )


def test_medicine_for_a_complaint_without_a_name_goes_to_the_symptom_flow():
    medication, symptom = NoNameMedication(), MotionSicknessAgent()
    service = ConversationService(
        commander=MedicationOnlyCommander(), symptom_agent=symptom,
        medical_rag_agent=AbstainingRag(), medication_agent=medication,
    )
    result = service.handle_turn(ConversationState.new("fu-8"), "Tôi hay bị say xe, nên uống thuốc gì?")
    assert medication.calls == 0
    assert symptom.seen == ["Tôi hay bị say xe, nên uống thuốc gì?"]
    assert result.symptom_output is not None


def test_a_named_medicine_stays_with_the_medication_agent():
    service = ConversationService(
        commander=MedicationOnlyCommander(), symptom_agent=MotionSicknessAgent(),
        medical_rag_agent=AbstainingRag(), medication_agent=NoNameMedication(exact=("x",)),
    )
    assert service._asks_medicine_for_complaint("Say xe uống dimenhydrinat được không?") is False
    fuzzy_only = ConversationService(
        commander=MedicationOnlyCommander(), symptom_agent=MotionSicknessAgent(),
        medical_rag_agent=AbstainingRag(), medication_agent=NoNameMedication(suggestions=("x",)),
    )
    assert fuzzy_only._asks_medicine_for_complaint("Khô mắt có loại thuốc nhỏ nào không?") is True
    plain = ConversationService(
        commander=MedicationOnlyCommander(), symptom_agent=MotionSicknessAgent(),
        medical_rag_agent=AbstainingRag(), medication_agent=NoNameMedication(),
    )
    assert plain._asks_medicine_for_complaint("Giá thuốc hôm nay bao nhiêu?") is False


class MixedCommander:
    def plan(self, message):
        return CommanderPlan(
            intent="mixed",
            status="ready",
            tasks=(
                AgentTask(task_id="task_1", agent="symptom", objective="Extract symptoms."),
                AgentTask(task_id="task_2", agent="medication", objective="Answer about medicines."),
            ),
        )


def test_mixed_symptom_medication_plan_without_a_name_goes_to_the_symptom_flow():
    medication = NoNameMedication()
    service = ConversationService(
        commander=MixedCommander(), symptom_agent=MotionSicknessAgent(),
        medical_rag_agent=AbstainingRag(), medication_agent=medication,
    )
    result = service.handle_turn(ConversationState.new("fu-9"), "say xe suốt, uống thuốc j đc")
    assert medication.calls == 0 and result.symptom_output is not None


def test_lexicon_complaint_without_a_medicine_name_goes_to_the_symptom_flow():
    service = ConversationService(
        commander=MedicationOnlyCommander(), symptom_agent=MotionSicknessAgent(),
        medical_rag_agent=AbstainingRag(), medication_agent=NoNameMedication(),
    )
    assert service._asks_medicine_for_complaint("Tôi bị tăng huyết áp, nên uống thuốc gì?") is True
    assert service._asks_medicine_for_complaint("Thuốc này uống trước hay sau ăn?") is False


class EvidenceOnlyRag(AbstainingRag):
    """Abstains with retrieved evidence, so a coverage notice is built."""

    def execute(self, task, context):
        from ai_healthcare.schemas.evidence import EvidenceReference

        self.seen.append(context["user_message"])
        return MedicalRAGOutput(
            status="insufficient_evidence",
            abstention_reason="insufficient_evidence",
            generation_model="fake",
            retrieved_evidence=(EvidenceReference(
                evidence_id="E1", point_id="p1", document_id="d1", chunk_id="c1",
                chunk_index=0, title="Heartburn", source_type="clinical_guideline",
                source_name="MedlinePlus", language="en", excerpt="Heartburn is a painful burning feeling.",
                similarity_score=0.8, pipeline_fingerprint="fp", embedding_model="bge-m3",
                embedding_dimensions=1024,
            ),),
        )


def test_follow_up_answer_does_not_claim_limited_information():
    """Demo re-run 2026-12-10: the retry answer said the information was limited."""
    service = ConversationService(
        commander=SymptomOnlyCommander(), symptom_agent=VagueHeartburnAgent(),
        medical_rag_agent=EvidenceOnlyRag(),
    )
    state = ConversationState.new("fu-10").model_copy(
        update={"last_symptom_episode": ("Tôi hay bị ợ nóng", "Khoảng hai tuần nay")}
    )
    result = service.handle_turn(state, "Tôi phải làm thế nào?")
    assert result.kind == "answer"
    assert result.gate.limited_information  # the gate ran out of rounds...
    assert "Nguồn sử dụng: Heartburn" in result.coverage_notice
    assert "hạn chế" not in result.coverage_notice  # ...but the notice does not say so


def test_first_turn_out_of_rounds_still_says_limited_information():
    from ai_healthcare.orchestration.sufficiency_gate import GatePolicy

    service = ConversationService(
        commander=SymptomOnlyCommander(), symptom_agent=VagueHeartburnAgent(),
        medical_rag_agent=EvidenceOnlyRag(), policy=GatePolicy(max_clarification_rounds=0),
    )
    result = service.handle_turn(ConversationState.new("fu-11"), "Tôi hay bị ợ nóng")
    assert result.kind == "answer"
    assert "hạn chế" in (result.coverage_notice or "")
