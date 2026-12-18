import pytest
from hypothesis import given, settings, strategies as st

from ai_healthcare.agents.base import BaseAgent
from ai_healthcare.orchestration.sufficiency_gate import (
    GatePolicy,
    GatedAgent,
    evaluate_sufficiency,
    patient_subject,
)
from ai_healthcare.schemas.agent import AgentTask
from ai_healthcare.schemas.conversation import ClarificationNeeded
from ai_healthcare.schemas.execution import AgentExecutionResult
from ai_healthcare.schemas.symptom import (
    SymptomExtractionOutput,
    SymptomMention,
)

POLICY = GatePolicy()
_word = st.text(
    alphabet=st.characters(whitelist_categories=("L", "N")),
    min_size=1,
    max_size=12,
)
_optional = st.one_of(st.none(), _word)


@st.composite
def mentions(draw):
    return SymptomMention(
        name=draw(_word),
        reported_text=draw(_word),
        polarity=draw(st.sampled_from(["present", "absent", "uncertain"])),
        onset_text=draw(_optional),
        duration_text=draw(_optional),
        severity_text=draw(_optional),
        body_site_text=draw(_optional),
    )


@st.composite
def outputs(draw):
    status = draw(
        st.sampled_from(["extracted", "no_symptoms", "needs_clarification"])
    )
    items = ()
    if status != "no_symptoms":
        items = tuple(
            draw(
                st.lists(
                    mentions(),
                    min_size=1 if status == "extracted" else 0,
                    max_size=4,
                    unique_by=lambda m: (
                        m.name.casefold(),
                        m.reported_text.casefold(),
                        m.polarity,
                    ),
                )
            )
        )
    follow_ups = ()
    if status == "needs_clarification":
        follow_ups = tuple(
            draw(st.lists(_word, min_size=1, max_size=5))
        )
    return SymptomExtractionOutput(
        status=status, symptoms=items, follow_up_questions=follow_ups
    )


def _sufficient(m):
    return bool(m.onset_text or m.duration_text) and bool(m.severity_text)


_asked = st.frozensets(st.sampled_from(["temporal", "severity"]))


def _completeness(m):
    return int(bool(m.onset_text or m.duration_text)) + int(bool(m.severity_text))


def _missing(m):
    out = []
    if not (m.onset_text or m.duration_text):
        out.append("temporal")
    if not m.severity_text:
        out.append("severity")
    return out


@settings(max_examples=400, deadline=None)
@given(outputs(), st.integers(min_value=0, max_value=5), _asked)
def test_gate_invariants(output, rounds, asked):
    d = evaluate_sufficiency(output, rounds=rounds, policy=POLICY, asked=asked)
    present = [m for m in output.symptoms if m.polarity == "present"]

    # Deterministic.
    assert d == evaluate_sufficiency(
        output, rounds=rounds, policy=POLICY, asked=asked
    )
    # Question hygiene.
    assert len(d.questions) <= 3
    assert len(set(d.questions)) == len(d.questions)
    assert all(q.strip() for q in d.questions)
    if d.allow:
        assert d.questions == () and d.asked == ()

    if rounds >= POLICY.max_clarification_rounds:
        assert d.allow == bool(present)
        enough = any(_sufficient(m) for m in present)
        # Limited only when the round budget, not the user, released it.
        assert d.limited_information == (d.allow and not enough)
        if d.allow and enough:
            assert d.reason_code == "sufficient"
    else:
        if d.allow:
            assert output.status != "needs_clarification"
            if d.limited_information:
                assert d.reason_code == "already_asked"
                target = max(present, key=_completeness)
                assert set(_missing(target)) <= set(asked)
            else:
                assert any(_sufficient(m) for m in present)
        else:
            assert d.questions, "a blocked early round must ask something"
            if d.reason_code == "insufficient_attributes":
                # Never asks an attribute that was already asked.
                assert d.asked and set(d.asked).isdisjoint(asked)
                assert len(d.questions) == len(d.asked)


@settings(max_examples=300, deadline=None)
@given(outputs(), st.integers(min_value=0, max_value=1), _asked)
def test_adding_information_never_turns_allow_into_deny(output, rounds, asked):
    before = evaluate_sufficiency(output, rounds=rounds, policy=POLICY, asked=asked)
    enriched = tuple(
        m.model_copy(
            update={
                "onset_text": m.onset_text or "x",
                "severity_text": m.severity_text or "y",
            }
        )
        for m in output.symptoms
    )
    after_output = SymptomExtractionOutput(
        status=output.status,
        symptoms=enriched,
        follow_up_questions=output.follow_up_questions,
    )
    after = evaluate_sufficiency(
        after_output, rounds=rounds, policy=POLICY, asked=asked
    )
    if before.allow:
        assert after.allow


class _CountingAgent(BaseAgent):
    def __init__(self):
        self.calls = 0

    @property
    def name(self):
        return "medical_rag"

    def execute(self, task, context):
        self.calls += 1
        return "inner-output"


def _task():
    return AgentTask(
        task_id="task_2",
        agent="medical_rag",
        objective="Answer with evidence.",
        depends_on=("task_1",),
    )


def _context(output):
    return {
        "dependency_results": {
            "task_1": AgentExecutionResult(
                task_id="task_1",
                agent="symptom",
                status="succeeded",
                output=output,
            )
        }
    }


def _vague():
    return SymptomExtractionOutput(
        status="extracted",
        symptoms=(
            SymptomMention(
                name="a", reported_text="a", polarity="present",
                onset_text=None, duration_text=None,
                severity_text=None, body_site_text=None,
            ),
        ),
    )


def test_gated_agent_blocks_without_calling_inner():
    inner = _CountingAgent()
    agent = GatedAgent(inner, rounds=0)
    out = agent.execute(_task(), _context(_vague()))
    assert isinstance(out, ClarificationNeeded)
    assert inner.calls == 0
    assert agent.last_decision is not None and not agent.last_decision.allow


def test_gated_agent_passes_when_not_enforced():
    inner = _CountingAgent()
    out = GatedAgent(inner, rounds=0, enforce=False).execute(_task(), {})
    assert out == "inner-output" and inner.calls == 1


def test_gated_agent_fails_closed_without_symptom_result():
    inner = _CountingAgent()
    with pytest.raises(ValueError):
        GatedAgent(inner, rounds=0).execute(_task(), {})
    assert inner.calls == 0


def test_questions_use_the_vietnamese_label_when_present():
    output = SymptomExtractionOutput(
        status="extracted",
        symptoms=(
            SymptomMention(
                name="fever", name_vi="sốt", reported_text="sốt", polarity="present",
                onset_text=None, duration_text=None,
                severity_text=None, body_site_text=None,
            ),
        ),
    )
    decision = evaluate_sufficiency(output, rounds=0)
    assert not decision.allow
    assert decision.questions
    assert all("fever" not in q for q in decision.questions)
    assert any("sốt" in q.lower() for q in decision.questions)


class _Clarifier:
    def __init__(self, decision):
        self.decision, self.calls = decision, 0

    def decide(self, **kwargs):
        self.calls += 1
        return self.decision


def _final_round_gate(clarifier):
    return GatedAgent(_CountingAgent(), rounds=1, policy=GatePolicy(max_clarification_rounds=1), clarifier=clarifier)


def test_final_round_clarifier_may_judge_enough():
    from ai_healthcare.schemas.conversation import GateDecision

    clarifier = _Clarifier(GateDecision(allow=True, reason_code="clarifier_enough"))
    agent = _final_round_gate(clarifier)
    assert agent.execute(_task(), {**_context(_vague()), "user_message": "ợ nóng"}) == "inner-output"
    assert agent.last_decision.reason_code == "clarifier_enough"
    assert not agent.last_decision.limited_information


def test_final_round_clarifier_never_asks():
    from ai_healthcare.schemas.conversation import GateDecision

    clarifier = _Clarifier(GateDecision(allow=False, reason_code="clarifier_asked", questions=("Q?",)))
    agent = _final_round_gate(clarifier)
    assert agent.execute(_task(), {**_context(_vague()), "user_message": "ợ nóng"}) == "inner-output"
    assert agent.last_decision.reason_code == "max_rounds_reached"
    assert agent.last_decision.limited_information and clarifier.calls == 1


# --- Questions name a relative the symptoms belong to (2026-12-18) ---------

@pytest.mark.parametrize(
    "text, expected",
    [
        ("mẹ tôi bị bệnh từ tối qua", "mẹ bạn"),
        ("Mẹ mình sốt cao", "mẹ bạn"),
        ("mẹ em bị đau đầu", "mẹ bạn"),
        ("con tôi bị ho", "con bạn"),
        ("bé nhà mình bị sốt", "bé nhà bạn"),
        ("bố mẹ tôi bị cảm", "bố mẹ bạn"),
        ("bà ngoại tôi bị ngã", "bà ngoại của bạn"),
        ("bạn tôi bị dị ứng", "bạn của bạn"),
        ("tôi đau đầu", None),
        ("con bị đau bụng", None),  # a child speaking of themself
        ("bé bị sốt", None),
        ("anh em tôi đều ho", None),
    ],
)
def test_patient_subject(text, expected):
    assert patient_subject(text) == expected


def test_no_symptom_question_names_the_relative():
    empty = SymptomExtractionOutput(status="no_symptoms", symptoms=())
    own = evaluate_sufficiency(empty, rounds=0)
    other = evaluate_sufficiency(empty, rounds=0, subject="mẹ bạn")
    assert own.questions[0].startswith("Bạn đang gặp")
    assert other.questions == (
        "Mẹ bạn đang gặp triệu chứng cụ thể nào? Hãy mô tả bằng lời của bạn.",
    )


def test_attribute_questions_name_the_relative():
    fever = SymptomExtractionOutput(
        status="extracted",
        symptoms=(
            SymptomMention(
                name="fever", name_vi="sốt", reported_text="sốt",
                polarity="present", onset_text=None, duration_text=None,
                severity_text=None, body_site_text=None,
            ),
        ),
    )
    decision = evaluate_sufficiency(fever, rounds=0, subject="mẹ bạn")
    assert decision.questions == (
        "Mẹ bạn bị sốt từ khi nào và đã kéo dài bao lâu?",
        "Mẹ bạn bị sốt ở mức nào (nhẹ, vừa hay nặng; có ảnh hưởng sinh hoạt không)?",
    )
    assert not any("của bạn" in q for q in decision.questions)


def test_gated_agent_passes_the_subject():
    agent = GatedAgent(_CountingAgent(), rounds=0, subject="con bạn")
    out = agent.execute(_task(), _context(SymptomExtractionOutput(status="no_symptoms", symptoms=())))
    assert isinstance(out, ClarificationNeeded)
    assert out.decision.questions[0].startswith("Con bạn đang gặp")


def test_which_symptom_is_asked_once_and_marks_the_episode():
    empty = SymptomExtractionOutput(status="no_symptoms", symptoms=())
    first = evaluate_sufficiency(empty, rounds=0)
    assert first.reason_code == "no_symptom_extracted" and first.asked == ("symptom",)
    again = evaluate_sufficiency(empty, rounds=0, asked=frozenset({"symptom"}))
    assert again.reason_code == "no_symptom_identified" and not again.questions


@pytest.mark.parametrize("name, reported, name_vi, nonspecific", [
    ("illness", "ốm", "ốm", True),
    ("general feeling of being unwell", "không khỏe", "cảm thấy không khỏe", True),
    ("x", "bị bệnh", None, True),
    ("x", "khó chịu trong người", None, True),
    ("general fatigue", "mệt trong người", "mệt trong người", False),  # fatigue is a symptom
    ("abdominal pain", "đau bụng", "đau bụng", False),
    ("x", "bụng khó chịu", None, False),  # names a body site
])
def test_nonspecific_complaints(name, reported, name_vi, nonspecific):
    from ai_healthcare.orchestration.sufficiency_gate import is_nonspecific

    m = SymptomMention(name=name, reported_text=reported, name_vi=name_vi, polarity="present",
                       onset_text=None, duration_text=None, severity_text=None, body_site_text=None)
    assert is_nonspecific(m) is nonspecific


def test_a_nonspecific_complaint_gets_the_free_which_symptom_question():
    out = SymptomExtractionOutput(status="extracted", symptoms=(
        SymptomMention(name="illness", reported_text="ốm", polarity="present", onset_text=None,
                       duration_text=None, severity_text=None, body_site_text=None),))
    decision = evaluate_sufficiency(out, rounds=0, subject="mẹ bạn")
    assert decision.reason_code == "no_symptom_extracted" and decision.asked == ("symptom",)
