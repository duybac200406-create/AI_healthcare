import json

import httpx
import pytest

from ai_healthcare.agents.medical_rag import MedicalRAGGenerationError
from ai_healthcare.services.medical_translator import (
    MedicalTranslator,
    MedicalTranslatorError,
    Translation,
    clean_translation,
    glossary_violations,
)
from tests.unit.test_medical_rag import make_agent, make_generation, make_result, make_task


def translator_with(replies):
    prompts = []
    queue = list(replies)

    def handler(request):
        body = json.loads(request.content)
        prompts.append(body["messages"][0]["content"])
        assert "system" not in [m["role"] for m in body["messages"]]
        assert body["options"]["num_ctx"] == 4096
        return httpx.Response(200, json={"message": {"content": queue.pop(0)}})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    return MedicalTranslator(client=client), prompts


def test_clean_translation_removes_invented_glosses_markdown_and_911():
    assert clean_translation("Fibro fog is common.", "**Sương mù não (viêm màng hoạt dịch)** là phổ biến.") \
        == "Sương mù não là phổ biến."
    # A parenthesis present in the source is kept.
    assert clean_translation("Lung function tests (spirometry) help.", "Xét nghiệm (đo hô hấp) giúp ích.") \
        == "Xét nghiệm (đo hô hấp) giúp ích."
    assert clean_translation("Call 911 right away.", "Hãy gọi ngay 911.") == "Hãy gọi ngay 115."
    assert clean_translation("x", "Bản dịch: “Chào”") == "Chào"


def test_glossary_violations():
    assert glossary_violations("Pulmonary embolism is serious.", "Huyết khối tĩnh mạch phổi rất nguy hiểm.",
                               {"pulmonary embolism": ("thuyên tắc phổi",)}) == ["pulmonary embolism"]
    assert glossary_violations("Pulmonary embolism is serious.", "Thuyên tắc phổi rất nguy hiểm.",
                               {"pulmonary embolism": ("thuyên tắc phổi",)}) == []
    assert glossary_violations("Risk factors include age.", "Tuổi là yếu tố.",
                               {"risk factor": ("yếu tố nguy cơ",), "risk factors": ("yếu tố nguy cơ",)}) \
        == ["risk factors"]


def test_glossary_retry_states_the_term_and_rejects_if_still_wrong():
    t, prompts = translator_with(["Huyết khối phổi.", "Thuyên tắc phổi."])
    result = t.translate("Pulmonary embolism.")
    assert result == Translation(source="Pulmonary embolism.", text="Thuyên tắc phổi.", retried=True)
    assert "pulmonary embolism translates to thuyên tắc phổi" in prompts[1]

    t, _ = translator_with(["Huyết khối phổi.", "Huyết khối phổi."])
    assert t.translate("Pulmonary embolism.").text is None


def test_runaway_output_is_rejected_and_server_errors_raise():
    t, _ = translator_with(["Chào. " * 40])
    assert t.translate("Hello.").text is None

    client = httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(404)))
    with pytest.raises(MedicalTranslatorError):
        MedicalTranslator(client=client).translate("Hello.")


class FakeTranslator:
    def __init__(self, table, fail=False):
        self.table, self.fail, self.calls = table, fail, []

    def translate_many(self, texts):
        if self.fail:
            raise MedicalTranslatorError("down")
        self.calls.append(list(texts))
        return [Translation(source=t, text=self.table.get(t)) for t in texts]


EVIDENCE = "Khám lâm sàng và xét nghiệm có thể được sử dụng để đánh giá dị ứng latex."


def test_agent_translates_english_claims_then_applies_the_guards():
    claims = [
        {"text": "Exams and tests can assess latex allergy.", "evidence_ids": ["E1"],
         "source_quotes": [EVIDENCE], "section": "Diagnosis"},
        {"text": "Untranslatable claim.", "evidence_ids": ["E1"], "source_quotes": [EVIDENCE]},
        {"text": "Fabricated quote claim.", "evidence_ids": ["E1"], "source_quotes": ["This sentence is not in the evidence."]},
    ]
    translator = FakeTranslator({"Exams and tests can assess latex allergy.": "Khám và xét nghiệm có thể đánh giá dị ứng latex.",
                                 "Diagnosis": "Chẩn đoán"})
    agent, provider, _ = make_agent(make_generation(claims=claims), results=[make_result()],
                                    require_quotes=True, translator=translator)
    output = agent.execute(make_task(), {"user_message": "Dị ứng latex được đánh giá thế nào?"})
    assert output.status == "answered"
    assert [(c.text, c.section, c.english_text) for c in output.claims] == [
        ("Khám và xét nghiệm có thể đánh giá dị ứng latex.", "Chẩn đoán", "Exams and tests can assess latex allergy.")]
    assert output.dropped_claims == 2
    # The fabricated-quote claim was never sent to the translator.
    assert "Fabricated quote claim." not in translator.calls[0]
    assert "restates" in json.dumps(provider.calls[0][2])


def test_agent_translator_failure_is_a_generation_error():
    claims = [{"text": "Exams can assess latex allergy.", "evidence_ids": ["E1"], "source_quotes": [EVIDENCE]}]
    agent, _, _ = make_agent(make_generation(claims=claims), results=[make_result()],
                             require_quotes=True, translator=FakeTranslator({}, fail=True))
    with pytest.raises(MedicalRAGGenerationError):
        agent.execute(make_task(), {"user_message": "Dị ứng latex?"})


def test_agent_keeps_claims_the_generator_already_wrote_in_vietnamese():
    vi = "Khám lâm sàng và xét nghiệm có thể đánh giá dị ứng latex."
    claims = [{"text": vi, "evidence_ids": ["E1"], "source_quotes": [EVIDENCE], "section": "Chẩn đoán"}]
    translator = FakeTranslator({})
    agent, provider, _ = make_agent(make_generation(claims=claims), results=[make_result()],
                                    require_quotes=True, translator=translator)
    output = agent.execute(make_task(), {"user_message": "Dị ứng latex được đánh giá thế nào?"})
    assert [(c.text, c.section) for c in output.claims] == [(vi, "Chẩn đoán")]
    assert translator.calls == [[""]]  # nothing real sent for translation
    assert "output_language" in provider.calls[0][1]


def test_frame_mode_translates_the_quotes_of_a_claim_that_is_only_a_section_name():
    # Dev4: the generator wrote only the section name as `text`; its quote is
    # verbatim evidence, so the quote itself is translated.
    from ai_healthcare.agents.medical_rag import FRAME_SECTIONS
    act = FRAME_SECTIONS[0]
    quote = "Exams and tests can be used to assess latex allergy."
    claims = [{"text": act, "evidence_ids": ["E1"], "source_quotes": [quote], "section": act}]
    translator = FakeTranslator({quote: "Khám và xét nghiệm giúp đánh giá dị ứng latex."})
    agent, _, _ = make_agent(make_generation(claims=claims), results=[make_result(content=quote)],
                             require_quotes=True, translator=translator, answer_frame=True)
    output = agent.execute(make_task(), {"user_message": "Dị ứng latex được đánh giá thế nào?"})
    assert output.status == "answered"
    assert [(c.text, c.section, c.english_text) for c in output.claims] == [
        ("Khám và xét nghiệm giúp đánh giá dị ứng latex.", act, quote)]
    assert translator.calls[0][0] == quote
