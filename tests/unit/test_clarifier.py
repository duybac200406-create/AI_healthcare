import json

from hypothesis import given, settings, strategies as st

from ai_healthcare.orchestration.clarifier import (
    EvidenceGroundedClarifier,
    filter_questions,
    is_repeat,
)
from ai_healthcare.schemas.clarifier import ClarifierOutput
from tests.integration.test_medical_rag_orchestration import (
    FakeRetriever,
    make_search_result,
)


class Provider:
    model = "stub"

    def __init__(self, output=None, error=None):
        self.output, self.error, self.payloads = output, error, []

    def generate_json(self, system, user, schema, *, config=None):
        self.payloads.append(json.loads(user))
        if self.error:
            raise self.error
        out = self.output(self.payloads[-1]) if callable(self.output) else self.output
        return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)


def make(provider, results=None):
    retriever = FakeRetriever(
        (make_search_result(),) if results is None else results
    )
    return EvidenceGroundedClarifier(
        provider=provider, retriever=retriever, system_prompt="T"
    ), retriever


def ask(*texts, ids=("E1",)):
    return {
        "decision": "ask",
        "questions": [{"text": t, "evidence_ids": list(ids)} for t in texts],
    }


ANSWER = {"decision": "answer", "questions": []}


def decide(clarifier, message="Placeholder message here.", asked=()):
    return clarifier.decide(message=message, symptom_names=["symptom-X"], asked=asked)


def test_valid_questions_become_a_blocking_decision():
    c, retriever = make(Provider(ask("Where exactly is it located?", "Does anything make it worse?")))
    d = decide(c)
    assert not d.allow and d.reason_code == "clarifier_asked"
    assert d.questions == ("Where exactly is it located?", "Does anything make it worse?")
    assert "symptom-X" in retriever.queries[0]


def test_model_sees_evidence_and_what_was_already_asked():
    p = Provider(ANSWER)
    c, _ = make(p)
    decide(c, asked=("Earlier question text?",))
    payload = p.payloads[0]
    assert payload["already_asked"] == ["Earlier question text?"]
    assert payload["evidence"][0]["evidence_id"] == "E1"


def test_answer_decision_allows():
    c, _ = make(Provider(ANSWER))
    d = decide(c)
    assert d.allow and d.reason_code == "clarifier_enough"


def test_question_citing_unsupplied_evidence_is_dropped():
    c, _ = make(Provider(ask("A question that cites a ghost?", ids=("E99",))))
    d = decide(c)
    assert d.allow and d.reason_code == "clarifier_enough"


def test_repeats_and_close_rephrasings_are_dropped():
    c, _ = make(Provider(ask("When did this start?", "Is anything else going on?")))
    d = decide(c, asked=("When did it start?",))
    assert d.questions == ("Is anything else going on?",)


def test_failures_return_none_so_the_caller_falls_back():
    assert decide(make(Provider(error=RuntimeError("down")))[0]) is None
    assert decide(make(Provider("not json"))[0]) is None
    assert decide(make(Provider({"decision": "ask", "questions": []}))[0]) is None
    assert decide(make(Provider(ANSWER), results=())[0]) is None


def test_non_vietnamese_questions_for_a_vietnamese_conversation_are_rejected():
    c, _ = make(Provider(ask("Where exactly is it located on the body?")))
    assert decide(c, message="Tôi bị đau ở đây từ sáng nay rồi.") is None


def test_vietnamese_questions_for_a_vietnamese_conversation_are_accepted():
    c, _ = make(Provider(ask("Cơn đau nằm ở vị trí nào trên cơ thể?")))
    d = decide(c, message="Tôi bị đau ở đây từ sáng nay rồi.")
    assert not d.allow


def test_schema_rejects_inconsistent_output():
    import pytest
    with pytest.raises(ValueError):
        ClarifierOutput(decision="ask")
    with pytest.raises(ValueError):
        ClarifierOutput.model_validate(ask("x" * 10) | {"decision": "answer"})


_text = st.text(alphabet="abcdefghij ", min_size=8, max_size=40).filter(lambda t: t.strip())


@settings(max_examples=200, deadline=None)
@given(st.lists(_text, max_size=5), st.lists(_text, min_size=1, max_size=3), st.integers(1, 3))
def test_filter_never_repeats_or_exceeds_the_limit(asked, proposed, limit):
    output = ClarifierOutput.model_validate(ask(*proposed))
    kept = filter_questions(
        output, allowed_ids=frozenset({"E1"}), asked=asked, max_questions=limit
    )
    assert len(kept) <= limit
    for i, q in enumerate(kept):
        assert not is_repeat(q, [*asked, *kept[:i]])


def test_evidence_ids_written_inside_question_text_are_removed():
    c, _ = make(Provider(ask("Where exactly is it located? (E1, E2)")))
    d = decide(c)
    assert d.questions == ("Where exactly is it located?",)


# Live probe 2026-12-11: questions that only restate the user's complaint, and CJK leaks.
def test_question_echoing_the_user_complaint_is_dropped():
    c, _ = make(Provider(ask("Bạn có bị ngứa mắt không?", "Bạn bị như vậy từ khi nào?")))
    d = c.decide(message="Mắt tôi bị đỏ, ngứa, chảy nước mắt", symptom_names=["itch"], asked=())
    assert d.questions == ("Bạn bị như vậy từ khi nào?",)


def test_only_echoes_means_enough():
    c, _ = make(Provider(ask("Bạn có bị ngứa mắt không?")))
    d = c.decide(message="Mắt tôi bị đỏ, ngứa", symptom_names=["itch"], asked=())
    assert d.allow and d.reason_code == "clarifier_enough"


def test_question_with_cjk_characters_is_dropped():
    c, _ = make(Provider(ask("Bạn có bị ngứa do côn trùng叮咬 không?", "Vùng ngứa có lan rộng ra không?")))
    d = c.decide(message="Tôi bị ngứa khắp người", symptom_names=["itch"], asked=())
    assert d.questions == ("Vùng ngứa có lan rộng ra không?",)


def test_missing_information_reaches_the_model():
    p = Provider(ANSWER)
    c, _ = make(p)
    c.decide(message="Placeholder message here.", symptom_names=["x"], asked=(), missing=("temporal",))
    assert p.payloads[0]["missing_information"] == ["temporal"]
