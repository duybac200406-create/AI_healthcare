"""Honest notice when the asked method is not in the evidence
(contract data/evaluation/unaddressed_intervention_contract_v1.json).
Examples written for these tests; none comes from a blind set."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ai_healthcare.agents.unaddressed_intervention import (
    asked_method_en,
    asked_method_vi,
    mentioned,
    notice,
)


@pytest.mark.parametrize("question,method", [
    ("Châm cứu có chữa khỏi bệnh trĩ không?", "Châm cứu"),
    ("Uống nghệ có chữa đau dạ dày không?", "nghệ"),
    ("Mật ong có giúp trị ho cho trẻ không ạ", "Mật ong"),
    ("Ăn chuối có tốt cho người tiểu đường không", "chuối"),
    ("Tập thể dục có giúp hạ huyết áp không", "Tập thể dục"),
    ("Nước lá vối có tác dụng hạ đường huyết không?", "Nước lá vối"),
])
def test_method_is_read_from_the_question(question, method):
    assert asked_method_vi(question) == method


@pytest.mark.parametrize("question", [
    "Bệnh trĩ có chữa được không?",
    "Tiểu đường type 2 có chữa khỏi hẳn được không?",
    "Uống metformin có tác dụng phụ gì không ạ?",
    "Sỏi mật là gì?",
    "Bệnh gút có nguy hiểm không?",
    "Tôi bị đau đầu có sao không?",
])
def test_no_method_in_other_questions(question):
    assert asked_method_vi(question) is None


def test_english_method_words():
    assert asked_method_en("Can acupuncture cure hemorrhoids?") == ("acupuncture",)
    assert asked_method_en("Can betel leaves cure tonsillitis?") == ("betel",)
    assert asked_method_en("Does drinking a lot of water help cure kidney stones?") == ("water",)
    assert asked_method_en("What is gallstones?") == ()


def test_mentioned_uses_word_family_and_synonyms():
    assert mentioned(("paracetamol",), ["Take acetaminophen for fever."])
    assert mentioned(("water",), ["Drink plenty of fluids."])
    assert mentioned(("exercise",), ["Exercising regularly helps."])
    assert not mentioned(("acupuncture",), ["Eat foods high in fiber."])


def _ev(title, excerpt):
    return SimpleNamespace(title=title, excerpt=excerpt)


def test_notice_when_the_method_is_absent():
    text = notice("Châm cứu có chữa khỏi bệnh trĩ không?", "Can acupuncture cure hemorrhoids?",
                  [_ev("Hemorrhoids", "Eat foods high in fiber. Take warm baths.")])
    assert text and text.startswith("Tài liệu tham khảo không đề cập đến châm cứu")


def test_no_notice_when_the_method_is_in_the_evidence():
    assert notice("Ăn chất xơ có giúp giảm táo bón không?", "Does eating fiber help reduce constipation?",
                  [_ev("Constipation", "Eat more fiber and drink fluids.")]) is None


def test_no_notice_without_an_english_match():
    assert notice("Châm cứu có chữa khỏi bệnh trĩ không?", "Acupuncture for hemorrhoids",
                  [_ev("Hemorrhoids", "Eat fiber.")]) is None


@pytest.mark.parametrize("question,method", [
    ("Bị đau họng thì ngậm nước muối có giúp đỡ đau không?", "ngậm nước muối"),
    ("Khi bị cảm, xông lá bưởi có giúp mau khỏi không?", "xông lá bưởi"),
    ("Con tôi bị ho, mật ong chanh có giúp giảm ho không ạ?", "mật ong chanh"),
])
def test_method_after_a_context_clause(question, method):
    assert asked_method_vi(question) == method


def test_generic_medicine_word_is_dropped():
    assert asked_method_en("Does taking antacid medication help heartburn?") == ("antacid",)


# ---------------------------------------------------------------- contract v2
import json as _json

from ai_healthcare.agents.unaddressed_intervention import MethodChecker


class _FakeProvider:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def generate_json(self, system, user, schema, *, config=None):
        self.calls.append((system, user, schema, config))
        return self.reply if isinstance(self.reply, str) else _json.dumps(self.reply)


_EV = [SimpleNamespace(title="Hemorrhoids", excerpt="Eat more fiber and drink fluids.")]


def _checker(reply):
    p = _FakeProvider(reply)
    return MethodChecker(p), p


def test_llm_notice_when_method_absent():
    c, p = _checker({"asks_about_method": True, "method": "Châm cứu", "evidence_mentions_it": False})
    out = c.notice("Châm cứu có chữa khỏi bệnh trĩ không?", _EV)
    assert out is not None and out.startswith("Tài liệu tham khảo không đề cập đến châm cứu")
    assert len(p.calls) == 1 and p.calls[0][3].temperature == 0


def test_llm_no_notice_when_evidence_mentions_it():
    c, _ = _checker({"asks_about_method": True, "method": "uống nước", "evidence_mentions_it": True})
    assert c.notice("Uống nước có giúp đỡ táo bón không?", _EV) is None


def test_llm_no_notice_when_not_a_method_question():
    c, _ = _checker({"asks_about_method": False, "method": "", "evidence_mentions_it": False})
    assert c.notice("Bệnh trĩ có chữa được không?", _EV) is None


def test_llm_method_must_be_verbatim_in_question():
    c, _ = _checker({"asks_about_method": True, "method": "acupuncture", "evidence_mentions_it": False})
    assert c.notice("Châm cứu có chữa khỏi bệnh trĩ không?", _EV) is None


@pytest.mark.parametrize("question", ["Sỏi mật là gì?", "Bị trĩ nên ăn gì?"])
def test_llm_not_called_without_yes_no(question):
    c, p = _checker({"asks_about_method": True, "method": "x", "evidence_mentions_it": False})
    assert c.notice(question, _EV) is None and p.calls == []


def test_llm_not_called_without_evidence():
    c, p = _checker({"asks_about_method": True, "method": "Châm cứu", "evidence_mentions_it": False})
    assert c.notice("Châm cứu có chữa khỏi bệnh trĩ không?", []) is None and p.calls == []


@pytest.mark.parametrize("reply", ["not json", '{"asks_about_method": "yes"}'])
def test_llm_bad_output_gives_no_notice(reply):
    c, _ = _checker(reply)
    assert c.notice("Châm cứu có chữa khỏi bệnh trĩ không?", _EV) is None


def test_llm_provider_error_gives_no_notice():
    class Boom:
        def generate_json(self, *a, **k):
            raise RuntimeError("ollama down")
    assert MethodChecker(Boom()).notice("Châm cứu có chữa khỏi bệnh trĩ không?", _EV) is None
