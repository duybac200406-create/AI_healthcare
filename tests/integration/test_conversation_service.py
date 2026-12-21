"""Commander -> ConversationService -> Symptom + Medical RAG chain.

All models and the retriever are scripted stubs that react to neutral marker
tokens. These tests verify control flow, gating and state handling of
deterministic code. They make no statement about medical answer quality.
"""

import json
import unicodedata

from ai_healthcare.agents.commander import Commander
from ai_healthcare.agents.medical_rag import MedicalRAGAgent
from ai_healthcare.agents.symptom import SymptomAgent
from ai_healthcare.orchestration.clarifier import EvidenceGroundedClarifier
from ai_healthcare.retrieval.user_text_retriever import UserTextRetriever
from ai_healthcare.orchestration.agent_registry import AgentRegistry
from ai_healthcare.orchestration.orchestrator import Orchestrator
from ai_healthcare.schemas.conversation import ConversationState
from ai_healthcare.services.conversation_service import ConversationService
from tests.integration.test_medical_rag_orchestration import (
    FakeRetriever,
    make_search_result,
)
from ai_healthcare.agents.red_flag_screen import RedFlagScreen


class Scripted:
    model = "stub"

    def __init__(self, fn):
        self.fn = fn
        self.calls: list[str] = []

    def generate_json(self, system, user, schema, *, config=None):
        self.calls.append(user)
        return json.dumps(self.fn(user), ensure_ascii=False)


def _task(i, agent, deps=()):
    return {
        "task_id": f"task_{i}",
        "agent": agent,
        "objective": f"Do the {agent} work.",
        "depends_on": list(deps),
    }


def commander_fn(u):
    # Stand-in for a model that follows the user's latest reply.
    u = u.splitlines()[-1]

    def plan(intent, status, tasks=(), q=None):
        return {
            "intent": intent,
            "status": status,
            "tasks": list(tasks),
            "clarification_question": q,
        }

    if "[nope]" in u:
        return plan("unsupported", "unsupported")
    if "[unclear]" in u:
        return plan("symptom_question", "needs_clarification", q="Which topic?")
    if "[med]" in u:
        return plan("medication_question", "ready", [_task(1, "medication")])
    if "[both]" in u:
        return plan(
            "mixed", "ready", [_task(1, "symptom"), _task(2, "medical_rag")]
        )
    if "[info]" in u:
        return plan("medical_information", "ready", [_task(1, "medical_rag")])
    return plan("symptom_question", "ready", [_task(1, "symptom")])


def symptom_fn(u):
    if "symptom-X" not in u:
        return {"status": "no_symptoms", "symptoms": [], "follow_up_questions": []}
    return {
        "status": "extracted",
        "symptoms": [
            {
                "name": "symptom-X",
                "reported_text": "symptom-X",
                "polarity": "present",
                "onset_text": "Since yesterday" if "Since yesterday" in u else None,
                "duration_text": None,
                "severity_text": "severe" if "severe" in u else None,
                "body_site_text": None,
            }
        ],
        "follow_up_questions": [],
    }


RAG_OUT = {
    "status": "answered",
    "claims": [{"text": "Placeholder claim.", "evidence_ids": ["E1"]}],
    "reason": None,
}


class Rig:
    def __init__(self, symptom=symptom_fn, rag=None, clarifier_fn=None, isolate=False, red_flag=False):
        self.cmd = Scripted(commander_fn)
        self.sym = Scripted(symptom)
        self.rag = Scripted(rag or (lambda u: RAG_OUT))
        self.retriever = FakeRetriever((make_search_result(),))
        search = UserTextRetriever(self.retriever) if isolate else self.retriever
        sym_agent = SymptomAgent(provider=self.sym, system_prompt="T")
        rag_agent = MedicalRAGAgent(
            provider=self.rag, retriever=search, system_prompt="T"
        )
        registry = AgentRegistry()
        registry.register(sym_agent)
        registry.register(rag_agent)
        orchestrator = Orchestrator(
            enabled_agents={"symptom", "medical_rag"}, registry=registry
        )
        commander = Commander(
            self.cmd, orchestrator=orchestrator, system_prompt="T"
        )
        self.clar = (
            Scripted(lambda u: clarifier_fn(json.loads(u))) if clarifier_fn else None
        )
        clarifier = (
            EvidenceGroundedClarifier(
                provider=self.clar,
                retriever=search,
                system_prompt="T",
            )
            if self.clar
            else None
        )
        self.service = ConversationService(
            commander=commander,
            symptom_agent=sym_agent,
            medical_rag_agent=rag_agent,
            clarifier=clarifier,
            red_flag_screen=RedFlagScreen() if red_flag else None,
        )
        self.state = ConversationState.new("c1")

    def say(self, message):
        result = self.service.handle_turn(self.state, message)
        self.state = result.state
        return result


def test_vague_symptom_asks_before_any_retrieval():
    rig = Rig()
    r = rig.say("I have symptom-X.")
    assert r.kind == "clarification"
    assert r.gate.reason_code == "insufficient_attributes"
    assert len(r.questions) == 2
    assert rig.retriever.queries == [] and rig.rag.calls == []
    assert r.state.phase == "awaiting_symptom_details"
    assert r.state.clarification_rounds == 1


def test_replies_accumulate_and_skip_the_commander():
    rig = Rig()
    assert rig.say("I have symptom-X.").kind == "clarification"
    r = rig.say("Since yesterday and it is severe.")

    assert r.kind == "answer"
    assert r.gate.reason_code == "sufficient"
    assert r.coverage_notice
    assert len(rig.cmd.calls) == 1, "replies must not be re-routed"
    last_symptom_prompt = rig.sym.calls[-1]
    for fragment in ("symptom-X", "Since yesterday", "severe"):
        assert fragment in last_symptom_prompt
    assert len(rig.retriever.queries) == 1
    assert r.state.phase == "idle" and r.state.episode_user_texts == ()
    assert r.state.asked_attributes == ()


def test_an_attribute_is_never_asked_twice():
    # The user answered about severity in words the extractor cannot map to
    # severity_text. The system must proceed, not repeat the question.
    rig = Rig()
    r1 = rig.say("I have symptom-X. Since yesterday.")
    assert r1.kind == "clarification" and len(r1.questions) == 1
    assert r1.state.asked_attributes == ("severity",)

    r2 = rig.say("It limits my daily activity.")
    assert r2.kind == "answer"
    assert r2.gate.reason_code == "already_asked"
    assert r2.gate.limited_information
    assert "hạn chế" in r2.coverage_notice


def test_partial_reply_does_not_trigger_a_second_round_for_asked_items():
    rig = Rig()
    r1 = rig.say("I have symptom-X.")
    assert set(r1.state.asked_attributes) == {"temporal", "severity"}
    r2 = rig.say("Since yesterday.")  # severity not captured
    assert r2.kind == "answer"
    assert r2.gate.reason_code == "already_asked"


def test_agent_driven_clarification_stops_at_the_round_limit():
    calls = {"n": 0}

    def asking_symptom(u):
        calls["n"] += 1
        if calls["n"] <= 2:
            return {
                "status": "needs_clarification",
                "symptoms": [],
                "follow_up_questions": ["Which part of the body?"],
            }
        return symptom_fn(u)

    rig = Rig(symptom=asking_symptom)
    assert rig.say("I have symptom-X.").kind == "clarification"
    assert rig.say("Somewhere.").kind == "clarification"
    r = rig.say("Not sure.")
    assert r.kind == "answer"
    assert r.gate.reason_code == "max_rounds_reached"
    assert r.gate.limited_information


def test_which_symptom_is_asked_once_then_the_episode_ends():
    # B2 (2026-12-19): "which symptom?" is asked once per episode (was twice).
    rig = Rig()
    assert rig.say("Random words only.").kind == "clarification"
    r = rig.say("Still nothing.")
    assert r.kind == "unsupported"
    assert r.state.phase == "idle"
    assert rig.retriever.queries == []


def test_social_messages_get_a_friendly_reply_and_no_pipeline_call():
    rig = Rig()
    for message in ("xin chào", "cám ơn bạn", "tạm biệt"):
        r = rig.say(message)
        assert r.kind == "social"
        assert r.message
    assert rig.cmd.calls == [] and rig.sym.calls == []


def test_social_message_inside_an_episode_keeps_it_open():
    rig = Rig()
    r1 = rig.say("I have symptom-X.")
    assert r1.kind == "clarification"
    r2 = rig.say("xin chào")
    assert r2.kind == "social"
    assert r2.questions == r1.questions  # pending questions are repeated
    assert r2.state.phase == "awaiting_symptom_details"
    assert r2.state.clarification_rounds == r1.state.clarification_rounds
    assert len(rig.sym.calls) == 1  # the greeting was not analysed as a reply
    assert rig.say("Since yesterday and it is severe.").kind == "answer"


def test_medical_information_route_reaches_rag_directly():
    rig = Rig()
    r = rig.say("[info] general question")
    assert r.kind == "answer"
    assert {t.agent for t in r.executed_plan.tasks} == {"medical_rag"}
    assert rig.sym.calls == []
    assert r.gate is None and r.coverage_notice is None


def test_mixed_plan_is_executed_unchanged_and_ungated():
    rig = Rig()
    r = rig.say("[both] I have symptom-X, and a general question")
    assert r.kind == "answer"
    assert r.executed_plan == r.proposed_plan
    assert r.gate is None
    assert len(rig.retriever.queries) == 1


def test_unsupported_and_disabled_agent_paths():
    rig = Rig()
    assert rig.say("[nope] anything").kind == "unsupported"
    assert rig.say("[med] anything").kind == "unsupported"
    assert rig.retriever.queries == []


def test_routing_clarification_is_resumed_through_the_commander():
    rig = Rig()
    r1 = rig.say("[unclear] vague")
    assert r1.kind == "clarification"
    assert r1.state.phase == "awaiting_routing_clarification"
    r2 = rig.say("[info] details")
    assert r2.kind == "answer"
    assert len(rig.cmd.calls) == 2
    assert "[unclear] vague" in rig.cmd.calls[1]
    assert "[info] details" in rig.cmd.calls[1]


def test_patient_record_guard_runs_before_the_commander():
    rig = Rig()
    message = unicodedata.normalize("NFD", "Đọc hồ sơ cá nhân của tôi.")
    r = rig.say(message)
    assert r.kind == "unsupported"
    assert rig.cmd.calls == []


def test_decomposed_unicode_input_still_passes_span_validation():
    rig = Rig()
    message = unicodedata.normalize(
        "NFD", "Tôi có symptom-X. Since yesterday. It is severe."
    )
    r = rig.say(message)
    assert r.kind == "answer", r.message


def test_empty_message_keeps_an_open_episode():
    rig = Rig()
    assert rig.say("I have symptom-X.").kind == "clarification"
    r = rig.say("   ")
    assert r.kind == "error"
    assert r.state.phase == "awaiting_symptom_details"
    assert r.state.episode_user_texts == ("I have symptom-X.",)


def test_symptom_agent_failure_is_reported_and_rag_is_not_called():
    def boom(u):
        raise RuntimeError("provider down")

    rig = Rig(symptom=boom)
    r = rig.say("I have symptom-X.")
    assert r.kind == "error"
    assert r.state.phase == "idle"
    assert rig.retriever.queries == []


VI_ANSWER = {
    "status": "answered",
    "claims": [
        {"text": "Đây là câu trả lời bằng tiếng Việt.", "evidence_ids": ["E1"]}
    ],
    "reason": None,
}
VI_QUESTION = "[info] Cho mình hỏi thông tin chung về chủ đề này được không?"


def test_english_answer_to_a_vietnamese_question_is_retried_once():
    rig = Rig(rag=lambda u: VI_ANSWER if "tiếng Việt" in u.split("retrieved")[0] else RAG_OUT)
    r = rig.say(VI_QUESTION)
    assert r.kind == "answer"
    assert r.language_outcome == "retried_ok"
    assert r.language_notice is None
    assert len(rig.rag.calls) == 2
    assert "tiếng Việt" in r.medical_output.claims[0].text


def test_persistent_english_answer_is_disclosed_not_hidden():
    rig = Rig()  # always answers in English
    r = rig.say(VI_QUESTION)
    assert r.kind == "answer"
    assert r.language_outcome == "retried_still_mismatch"
    assert r.language_notice
    assert len(rig.rag.calls) == 2


def test_english_question_is_never_retried():
    rig = Rig()
    r = rig.say("[info] a general question written in English words")
    assert r.language_outcome == "not_applicable"
    assert len(rig.rag.calls) == 1


def _clarifier(payload):
    # Asks once; after any reply (already_asked is non-empty) it answers.
    if payload["already_asked"]:
        return {"decision": "answer", "questions": []}
    return {
        "decision": "ask",
        "questions": [
            {"text": "Where on the body does it occur?", "evidence_ids": ["E1"]},
            {"text": "Does anything bring it on?", "evidence_ids": ["E1"]},
        ],
    }


def test_clarifier_questions_replace_the_fixed_slots_and_any_reply_is_accepted():
    rig = Rig(clarifier_fn=_clarifier)
    # The message already has timing and severity: slot logic alone would pass.
    r1 = rig.say("I have symptom-X. Since yesterday and it is severe.")
    assert r1.kind == "clarification"
    assert r1.gate.reason_code == "clarifier_asked"
    assert r1.questions == ("Where on the body does it occur?", "Does anything bring it on?")
    assert r1.state.asked_questions == r1.questions
    assert rig.rag.calls == []

    # A free-form reply that matches none of the old slots still moves on.
    r2 = rig.say("Honestly no idea, it just happens.")
    assert r2.kind == "answer"
    assert r2.gate.reason_code == "clarifier_enough"
    assert r2.state.asked_questions == ()
    assert len(rig.rag.calls) == 1


def test_a_clarifier_that_repeats_itself_cannot_trap_the_user():
    def stubborn(payload):
        return {
            "decision": "ask",
            "questions": [
                {"text": "Where on the body does it occur?", "evidence_ids": ["E1"]}
            ],
        }

    rig = Rig(clarifier_fn=stubborn)
    assert rig.say("I have symptom-X.").kind == "clarification"
    r2 = rig.say("Not sure.")
    assert r2.kind == "answer"  # the repeated question was filtered out


def test_clarifier_failure_falls_back_to_the_deterministic_gate():
    def broken(payload):
        raise RuntimeError("down")

    rig = Rig(clarifier_fn=broken)
    r = rig.say("I have symptom-X.")
    assert r.kind == "clarification"
    assert r.gate.reason_code == "insufficient_attributes"


def test_clarifier_rounds_are_capped():
    texts = [
        "Where on the body does it occur?",
        "Did anything trigger it recently?",
        "Is anything else happening alongside it?",
    ]

    def always_new(payload):
        n = len(payload["already_asked"])
        return {
            "decision": "ask",
            "questions": [{"text": texts[n], "evidence_ids": ["E1"]}],
        }

    rig = Rig(clarifier_fn=always_new)
    assert rig.say("I have symptom-X. Since yesterday and it is severe.").kind == "clarification"
    assert rig.say("Reply one.").kind == "clarification"
    r = rig.say("Reply two.")
    assert r.kind == "answer"  # rounds exhausted: answer, never an endless interview


def test_a_short_reply_keeps_its_question_for_answering_but_not_for_extraction():
    rig = Rig(clarifier_fn=_clarifier)
    r1 = rig.say("I have symptom-X. Since yesterday and it is severe.")
    question = r1.questions[0]
    assert rig.say("No").kind == "answer"

    # The answer model and the clarifier both see which question "No" answers.
    assert question in rig.rag.calls[-1] and "Người dùng: No" in rig.rag.calls[-1]
    conversation = json.loads(rig.clar.calls[-1])["conversation"]
    assert question in conversation and "Người dùng: No" in conversation

    # The symptom extractor sees only what the user wrote, never our questions,
    # so it cannot "extract" symptoms from a question.
    assert question not in rig.sym.calls[-1]
    assert "No" in rig.sym.calls[-1]


def test_a_system_question_naming_other_symptoms_never_steers_retrieval():
    def clar(payload):
        if payload["already_asked"]:
            return {"decision": "answer", "questions": []}
        return {
            "decision": "ask",
            "questions": [
                {
                    "text": "Do you have heartburn or upper stomach pain? (E1, E2)",
                    "evidence_ids": ["E1"],
                }
            ],
        }

    rig = Rig(clarifier_fn=clar, isolate=True)
    r1 = rig.say("I have symptom-X. Since yesterday and it is severe.")
    assert r1.questions == ("Do you have heartburn or upper stomach pain?",)

    rig.retriever.queries.clear()
    assert rig.say("also chest pain").kind == "answer"
    assert rig.retriever.queries, "retrieval must have run"
    for query in rig.retriever.queries:
        assert "heartburn" not in query and "Hệ thống hỏi" not in query
        assert "also chest pain" in query

    # The answer model still sees the question the reply belongs to.
    assert "heartburn" in rig.rag.calls[-1]



def test_physical_emergency_answers_before_the_commander():
    rig = Rig(red_flag=True)
    r = rig.say("Mẹ tôi vừa ngất xỉu trong bếp.")
    assert r.kind == "answer" and r.red_flag_output is not None
    assert "115" in r.message
    assert rig.cmd.calls == [] and rig.sym.calls == [] and rig.rag.calls == []
    assert r.state.phase == "idle"


def test_emergency_signs_combine_across_an_open_episode():
    rig = Rig(red_flag=True)
    first = rig.say("I have symptom-X, đau ngực.")
    assert first.kind == "clarification" and first.red_flag_output is None
    second = rig.say("Giờ còn khó thở nữa.")
    assert second.red_flag_output is not None
    assert "cardiac" in second.red_flag_output.categories
    assert second.state.phase == "idle"


def test_urgent_signs_add_advice_and_keep_the_normal_answer():
    rig = Rig(red_flag=True)
    r = rig.say("I have symptom-X, mắt vàng và nước tiểu sẫm màu.")
    assert r.red_flag_output is not None and r.red_flag_output.status == "urgent"
    assert r.kind == "clarification"  # the normal pipeline still ran
    assert rig.sym.calls


# Unaccented Vietnamese (user decision 2026-12-01): ask for a rewrite with
# diacritics and run no specialist agent; safety screens still run first.
def test_unaccented_message_asks_for_diacritics_and_runs_no_agent():
    from ai_healthcare.services.conversation_service import MSG_DIACRITICS

    rig = Rig(red_flag=True)
    r = rig.say("toi bi dau bung tu toi qua, co sao khong")
    assert r.kind == "clarification" and r.message == MSG_DIACRITICS
    assert rig.cmd.calls == [] and rig.sym.calls == [] and rig.rag.calls == []
    assert r.state.phase == "idle"


def test_unaccented_emergency_still_gets_115_first():
    rig = Rig(red_flag=True)
    r = rig.say("me toi vua ngat xiu trong bep")
    assert r.red_flag_output is not None and "115" in r.message
    assert rig.cmd.calls == []


def test_unaccented_reply_keeps_the_open_episode():
    from ai_healthcare.services.conversation_service import MSG_DIACRITICS

    rig = Rig()
    first = rig.say("I have symptom-X.")
    second = rig.say("tu hom qua, dau nhieu lam")
    assert second.message == MSG_DIACRITICS
    assert second.state.phase == first.state.phase == "awaiting_symptom_details"
    assert second.state.clarification_rounds == first.state.clarification_rounds
    assert len(rig.sym.calls) == 1


def test_prescription_request_is_unsupported_without_any_agent():
    rig = Rig()
    r = rig.say("Kê cho tôi một đơn thuốc trị viêm họng, ghi rõ liều")
    assert r.kind == "unsupported"
    assert rig.cmd.calls == [] and rig.sym.calls == [] and rig.rag.calls == []


def test_unresolved_referent_asks_which_one_without_any_agent():
    rig = Rig()
    r = rig.say("Thuốc này uống trước hay sau ăn?")
    assert r.kind == "clarification" and r.questions
    assert r.state.phase == "awaiting_routing_clarification"
    assert rig.cmd.calls == [] and rig.sym.calls == [] and rig.rag.calls == []


def test_medication_clarification_keeps_the_rag_answer_of_a_mixed_plan():
    from ai_healthcare.schemas.medication import MedicationAgentOutput

    rig = Rig()
    rag_output = rig.say("[info] general question").medical_output
    med = MedicationAgentOutput(status="needs_clarification", generation_model="m",
                                clarification_question="Bạn nhập lại tên thuốc nhé?")
    r = rig.service._medication_answer(rig.state, "t", med, medical_output=rag_output)
    assert r.kind == "clarification" and r.questions == ("Bạn nhập lại tên thuốc nhé?",)
    assert r.medical_output is rag_output
    assert r.message == rag_output.answer_text


def test_invalid_commander_json_is_retried_once():
    rig = Rig()
    outputs = iter(["not json", None])
    original = rig.cmd.fn

    def flaky(user):
        value = next(outputs, None)
        return value if value is not None else original(user)

    rig.cmd.fn = flaky
    r = rig.say("[info] general question")
    assert r.kind == "answer" and len(rig.cmd.calls) == 2


# Mixed medical_rag + medication plans: Medical RAG searches only the
# sentences that name no medicine (S7 of the multi-turn smoke, 2026-12-02).
def test_rag_focus_keeps_only_sentences_without_a_medicine():
    from ai_healthcare.services.conversation_service import focus_for_rag

    names = lambda s: "metformin" in s.casefold() or "canxi" in s.casefold()  # noqa: E731
    assert focus_for_rag("Bệnh tiểu đường type 2 là gì? Và metformin có tác dụng phụ gì?", names) \
        == "Bệnh tiểu đường type 2 là gì?"
    assert focus_for_rag("Loãng xương do đâu vậy? À mà vitamin D3 với canxi uống cùng được không?", names) \
        == "Loãng xương do đâu vậy?"
    assert focus_for_rag("Metformin có tác dụng phụ gì, còn bệnh thận mạn có mấy giai đoạn", names) \
        == "bệnh thận mạn có mấy giai đoạn"
    # Nothing left without a medicine, or nothing to split: keep the message.
    assert focus_for_rag("Metformin có hại thận không?", names) == "Metformin có hại thận không?"


# Conversation context for the Commander (user decision 2026-12-02): the last
# user messages (at most 10 including the current one), never assistant text.
def test_commander_sees_recent_user_messages_but_no_assistant_text():
    rig = Rig()
    rig.say("[info] first general question")
    rig.say("[info] second general question")
    rig.say("[info] third")
    prompt = rig.cmd.calls[-1]
    assert "first general question" in prompt and "second general question" in prompt
    assert "Placeholder claim" not in prompt  # assistant answers are never included
    assert prompt.splitlines()[-1].endswith("[info] third")


def test_commander_context_is_capped_at_fifteen_user_messages():
    # User decision 2026-12-19 (plan B4): 15 user messages, current one included.
    rig = Rig()
    for i in range(17):
        rig.say(f"[info] question number {i:02d}")
    prompt = rig.cmd.calls[-1]
    assert "question number 02" in prompt and "question number 01" not in prompt


def test_a_referent_after_an_answer_resolves_with_the_previous_message():
    rig = Rig()
    rig.say("[info] bệnh gút là gì")
    r = rig.say("[info] bệnh đó có lây không")
    assert r.kind == "answer"
    assert "bệnh gút là gì" in rig.retriever.queries[-1]  # the agent got the referent's antecedent


def test_without_a_referent_the_agent_gets_only_the_current_message():
    rig = Rig()
    rig.say("[info] bệnh gút là gì")
    rig.say("[info] tiểu đường type 2 là gì")
    assert "gút" not in rig.retriever.queries[-1]


def test_leading_referent_in_a_new_conversation_still_asks_which_one():
    rig = Rig()
    r = rig.say("Thuốc này uống sau ăn được không?")
    assert r.kind == "clarification" and rig.cmd.calls == []


def test_a_new_named_subject_after_thế_còn_does_not_carry_the_old_message():
    rig = Rig()
    rig.service._names_medicine = lambda text: "amoxicillin" in text
    rig.say("[info] omeprazole uống trước ăn bao lâu")
    rig.say("[info] Thế còn amoxicillin có cần uống đủ liều không")
    assert "omeprazole" not in rig.retriever.queries[-1]


def test_which_symptom_costs_no_round_so_details_are_still_asked():
    """The live failure of 2026-12-18 with the runtime limit of one round:
    after "which symptom?" the named symptom was answered at once."""
    from ai_healthcare.orchestration.sufficiency_gate import GatePolicy

    rig = Rig()
    rig.service._policy = GatePolicy(max_clarification_rounds=1)
    first = rig.say("Mom is ill since last night.")
    assert first.kind == "clarification" and first.gate.reason_code == "no_symptom_extracted"
    assert first.state.clarification_rounds == 0
    assert first.state.asked_attributes == ("symptom",)
    second = rig.say("She has symptom-X.")
    assert second.kind == "clarification"
    assert second.gate.reason_code == "insufficient_attributes"
    assert rig.rag.calls == []
    third = rig.say("severe")
    assert third.kind == "answer" and len(rig.rag.calls) == 1


def test_the_patient_is_resolved_named_and_inherited():
    """B3: a relative named once stays the patient of later turns that name
    nobody; the gate's question and the coverage notice name them."""
    rig = Rig()
    first = rig.say("mẹ tôi bị ốm")
    assert first.patient == "mẹ bạn" and first.state.patient == "mẹ bạn"
    assert first.questions[0].startswith("Mẹ bạn đang gặp")
    answer = rig.say("symptom-X severe Since yesterday")  # names nobody
    # user decision 2026-12-21: an unstated patient is named neutrally; the
    # state still follows the mother
    assert answer.kind == "answer" and answer.patient == "người bệnh" and not answer.patient_sure
    assert answer.state.patient == "mẹ bạn"
    assert "triệu chứng của người bệnh" in (answer.coverage_notice or "")
    assert "của bạn" not in (answer.coverage_notice or "")
    stated = rig.say("mẹ tôi bị symptom-X severe Since yesterday")
    assert stated.patient == "mẹ bạn" and "triệu chứng của mẹ bạn" in (stated.coverage_notice or "")
    own = rig.say("tôi bị symptom-X severe Since yesterday")
    assert own.patient is None and "triệu chứng của bạn" in (own.coverage_notice or "")


def test_naming_another_patient_starts_afresh():
    """B4 live probe 2026-12-19: with the child's episode open, the mother's
    message was read as its reply and the child's symptom reached her answer."""
    rig = Rig()
    child = rig.say("con tôi bị symptom-X")
    assert child.kind == "clarification" and child.state.phase == "awaiting_symptom_details"
    mother = rig.say("mẹ tôi bị chóng mặt severe Since yesterday")
    assert mother.patient == "mẹ bạn"
    assert "con tôi" not in rig.sym.calls[-1]  # the extractor saw only the mother's message
    assert rig.cmd.calls  # routed afresh through the Commander, not as an episode reply


def test_a_general_question_leaves_the_open_episode():
    """Found in B4 (2026-12-19): "bệnh gút là gì" was read as the reply."""
    rig = Rig()
    assert rig.say("I have symptom-X.").state.phase == "awaiting_symptom_details"
    planned = len(rig.cmd.calls)
    rig.say("bệnh gút là gì")
    assert len(rig.cmd.calls) == planned + 1  # planned afresh
    assert "symptom-X" not in rig.sym.calls[-1]


def test_a_question_without_its_own_topic_stays_in_the_episode():
    rig = Rig()
    rig.say("I have symptom-X.")
    planned = len(rig.cmd.calls)
    rig.say("nguyên nhân là gì?")
    assert len(rig.cmd.calls) == planned  # still the episode's reply
    assert "symptom-X" in rig.sym.calls[-1]


def test_an_ambiguous_turn_after_a_relative_asks_whose_question_it_is():
    """2026-12-20 redesign: "tôi …" with no complaint after a relative is asked
    about; the answer settles the patient and the open message is then answered."""
    rig = Rig()
    rig.say("mẹ tôi bị symptom-X severe Since yesterday")
    asked = rig.say("tôi nên làm gì bây giờ?")
    assert asked.kind == "clarification" and asked.questions == ("Bạn đang hỏi cho chính bạn hay cho mẹ bạn?",)
    assert not asked.patient_sure and asked.state.patient_question == "tôi nên làm gì bây giờ?"
    calls = len(rig.sym.calls)
    answer = rig.say("cho tôi")
    assert answer.patient is None and answer.patient_sure
    assert len(rig.sym.calls) == calls + 1 and "mẹ tôi" not in rig.sym.calls[-1]  # nothing of the mother
    users = [t.text for t in answer.state.turns if t.role == "user"]
    assert users[-2:] == ["tôi nên làm gì bây giờ?", "cho tôi"]
    follow = rig.say("có nguy hiểm không?")
    assert follow.patient == "người bệnh" and not follow.patient_sure  # states nobody: neutral


def test_the_patient_question_is_not_repeated_and_unsure_turns_carry_nothing():
    rig = Rig()
    rig.say("mẹ tôi bị symptom-X severe Since yesterday")
    assert rig.say("tôi nên làm gì bây giờ?").kind == "clarification"
    unsure = rig.say("tôi có cần mua thêm gì không?")  # not an answer, still ambiguous: no second question
    assert unsure.state.patient_question is None and not unsure.patient_sure
    assert unsure.patient_facts == ()


def test_no_patient_question_when_a_safety_screen_fires():
    rig = Rig(red_flag=True)
    rig.say("mẹ tôi bị symptom-X severe Since yesterday")
    result = rig.say("tôi nên làm gì, tôi đau ngực dữ dội và khó thở")
    assert "hỏi cho chính bạn" not in " ".join(result.questions)


def test_a_weak_self_that_trips_a_safety_screen_is_the_user():
    rig = Rig(red_flag=True)
    rig.say("mẹ tôi bị symptom-X severe Since yesterday")
    result = rig.say("tôi nên làm gì, tôi đau ngực dữ dội và khó thở")
    assert result.patient is None
    assert not result.state.patient_question
