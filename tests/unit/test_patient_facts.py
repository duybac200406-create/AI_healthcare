"""Plan step B4: facts the user stated about the patient, by fixed patterns."""

from __future__ import annotations

import pytest

from ai_healthcare.orchestration.patient_facts import (
    asks_known,
    context_line,
    extract_facts,
    facts_for,
    known_attributes,
    restricts_medicine,
)
from ai_healthcare.orchestration.sufficiency_gate import GatedAgent, evaluate_sufficiency
from ai_healthcare.schemas.conversation import GateDecision, PatientFact
from ai_healthcare.schemas.symptom import SymptomExtractionOutput, SymptomMention


def _pairs(text):
    return [(f.kind, f.text) for f in extract_facts(text)]


@pytest.mark.parametrize("text, expected", [
    ("mẹ tôi bị bệnh từ tối qua", [("onset", "từ tối qua")]),
    ("đau quặn từng cơn ở bụng dưới, khá nặng", [("site", "ở bụng dưới"), ("severity", "khá nặng")]),
    ("vợ tôi đang mang thai 20 tuần", [("pregnancy", "đang mang thai 20 tuần")]),
    ("con tôi 5 tuổi sốt 39 độ 2 ngày nay", [("age", "5 tuổi"), ("severity", "sốt 39 độ"), ("duration", "2 ngày nay")]),
    ("tôi không mang thai", [("pregnancy", "không mang thai")]),
    ("tôi nặng 60kg", []),                 # weight, not severity
    ("tôi vừa mới ăn xong", []),           # "vừa" = just
    ("uống thuốc được 3 ngày", []),        # how long a medicine was taken
    ("dùng paracetamol 2 ngày nay", []),
])
def test_extract_facts(text, expected):
    assert _pairs(text) == expected


def test_facts_stay_with_their_patient():
    previous = ("mẹ tôi 70 tuổi bị bệnh từ tối qua", "con tôi bị sốt 39 độ", "mẹ tôi bị đau bụng")
    mother = facts_for("mẹ tôi đau khá nặng", previous)
    # age is about the person (kept across the child's message); the illness
    # facts come only from the unbroken run about the mother
    assert [(f.kind, f.text) for f in mother] == [("age", "70 tuổi"), ("severity", "khá nặng")]
    child = facts_for("con tôi có sao không", previous)
    assert child == ()  # never the mother's facts


def test_facts_need_the_patient_stated_in_the_message():
    # Option (i), user decision 2026-12-20: a message that states nobody gets no facts.
    previous = ("mẹ tôi 70 tuổi bị bệnh từ tối qua", "mẹ tôi bị đau bụng")
    assert facts_for("đau khá nặng", previous) == ()
    assert facts_for("Tôi nên làm gì để mẹ đỡ đau?", previous) == ()  # two people in one message
    assert facts_for("Mẹ tôi bảo bầu thì không được ăn dứa, đúng không?", previous) == ()  # reported speech
    # a message that states nobody does not end the mother's run
    mother = facts_for("mẹ tôi có sao không", (*previous, "uống nước ấm được không"))
    assert ("onset", "từ tối qua") in [(f.kind, f.text) for f in mother]
    # with nobody else in the conversation, every message is the user's own
    assert facts_for("đau khá nặng", ("bị đau bụng từ tối qua",))


def test_window_is_fifteen_user_messages():
    stated = ("mẹ tôi bị ho từ tối qua",)
    assert facts_for("mẹ tôi có sao không", stated + ("mẹ tôi vẫn ho",) * 13)  # 15 in all
    assert not facts_for("mẹ tôi có sao không", stated + ("mẹ tôi vẫn ho",) * 14)  # 16: out


def test_known_attributes_and_questions_about_them():
    facts = (PatientFact(kind="onset", text="từ tối qua"), PatientFact(kind="age", text="70 tuổi"))
    assert known_attributes(facts) == frozenset({"temporal"})
    assert asks_known("Triệu chứng này kéo dài bao lâu rồi?", facts)
    assert asks_known("Mẹ bạn bao nhiêu tuổi?", facts)
    assert not asks_known("Có kèm theo nôn hoặc sốt không?", facts)
    assert not asks_known("Đau kéo dài bao lâu và nặng đến mức nào?", facts)  # severity unknown


@pytest.mark.parametrize("facts, reason", [
    ((PatientFact(kind="pregnancy", text="đang mang thai"),), "đang mang thai"),
    ((PatientFact(kind="pregnancy", text="không mang thai"),), None),
    ((PatientFact(kind="age", text="5 tuổi"),), "dưới 12 tuổi"),
    ((PatientFact(kind="age", text="8 tháng tuổi"),), "dưới 12 tuổi"),
    ((PatientFact(kind="age", text="70 tuổi"),), None),
])
def test_facts_only_add_medicine_restrictions(facts, reason):
    assert restricts_medicine(facts) == reason


def test_context_line():
    facts = (PatientFact(kind="onset", text="từ tối qua"),)
    assert context_line("mẹ bạn", ["đau bụng"], facts) == (
        "Mình đang dựa trên: mẹ bạn · đau bụng · từ tối qua. Nếu chưa đúng, bạn cứ nói lại nhé.")
    assert context_line(None, [], ()) is None


def _pain(**attrs):
    values = dict(onset_text=None, duration_text=None, severity_text=None, body_site_text=None)
    values.update(attrs)
    return SymptomExtractionOutput(status="extracted", symptoms=(SymptomMention(
        name="abdominal pain", name_vi="đau bụng", reported_text="đau bụng", polarity="present", **values),))


def test_gate_does_not_ask_for_a_stated_fact():
    asked = evaluate_sufficiency(_pain(), rounds=0)
    assert set(asked.asked) == {"temporal", "severity"}
    partly = evaluate_sufficiency(_pain(), rounds=0, known=frozenset({"temporal"}))
    assert partly.asked == ("severity",)
    enough = evaluate_sufficiency(_pain(), rounds=0, known=frozenset({"temporal", "severity"}))
    assert enough.allow


class _Clarifier:
    def __init__(self, questions):
        self.questions = questions

    def decide(self, **kwargs):
        return GateDecision(allow=False, reason_code="clarifier_asked", questions=self.questions)


def test_clarifier_questions_about_stated_facts_are_dropped():
    from tests.unit.test_sufficiency_gate import _CountingAgent, _context, _task

    facts = (PatientFact(kind="onset", text="từ tối qua"), PatientFact(kind="severity", text="khá nặng"))
    agent = GatedAgent(_CountingAgent(), rounds=0, facts=facts,
                       clarifier=_Clarifier(("Triệu chứng này kéo dài bao lâu rồi?", "Có kèm nôn hoặc sốt không?")))
    out = agent.execute(_task(), {**_context(_pain(body_site_text="bụng")), "user_message": "mẹ tôi đau bụng"})
    assert out.decision.questions == ("Có kèm nôn hoặc sốt không?",)

    only_known = GatedAgent(_CountingAgent(), rounds=0, facts=facts,
                            clarifier=_Clarifier(("Triệu chứng này kéo dài bao lâu rồi?",)))
    assert only_known.execute(_task(), {**_context(_pain()), "user_message": "m"}) == "inner-output"  # nothing left to ask


def test_hours_ago_and_lasting_are_durations():
    from ai_healthcare.orchestration.patient_facts import extract_facts
    assert any(f.kind == "duration" for f in extract_facts("tôi bị đau bụng dữ dội từ 2 tiếng trước"))
    assert any(f.kind == "duration" for f in extract_facts("bố tôi bị khàn tiếng kéo dài 3 tuần"))
