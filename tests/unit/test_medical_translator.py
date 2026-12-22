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


def test_frame_mode_translates_the_quotes_when_the_claim_adds_words_absent_from_the_page():
    # Round 5: "worse with sunlight or sweating" is not on the page (the user's own details).
    from ai_healthcare.agents.medical_rag import FRAME_SECTIONS
    act = FRAME_SECTIONS[3]
    quote = "Many rashes are itchy, red, painful, and irritated."
    added = "Rashes can be itchy and get worse with sunlight or sweating."
    claims = [{"text": added, "evidence_ids": ["E1"], "source_quotes": [quote], "section": act}]
    translator = FakeTranslator({quote: "Nhiều loại phát ban gây ngứa, đỏ, đau và kích ứng.",
                                 added: "Phát ban có thể ngứa và nặng hơn khi ra nắng hoặc đổ mồ hôi."})
    agent, _, _ = make_agent(make_generation(claims=claims), results=[make_result(content=quote)],
                             require_quotes=True, translator=translator, answer_frame=True)
    output = agent.execute(make_task(), {"user_message": "Tôi nổi ban ngứa, ra nắng càng ngứa."})
    assert [c.text for c in output.claims] == ["Nhiều loại phát ban gây ngứa, đỏ, đau và kích ứng."]


def test_novel_words_ignores_paraphrase_from_the_page():
    from ai_healthcare.agents.medical_rag import _novel_words
    page = make_result(content="Sucking on lozenges, drinking lots of liquids, and gargling may ease the pain.")
    ev = {"E1": type("E", (), {"excerpt": page.content})()}
    assert _novel_words("Sucking lozenges, drinking liquids and gargling may ease the pain.", ["E1"], ev) == []
    assert _novel_words("Lozenges ease pain worse with sunlight and sweating.", ["E1"], ev) == ["worse", "sunlight", "sweating"]


def test_glossary_covers_the_round5_terms():
    from ai_healthcare.services.medical_translator import GLOSSARY, glossary_violations
    assert glossary_violations("Palpitations are often harmless.", "Đau thắt ngực thường vô hại.", GLOSSARY) == ["palpitations"]
    assert glossary_violations("Vertigo is a spinning feeling.", "Chóng mặt là cảm giác quay cuồng.", GLOSSARY) == []


def test_glossary_air_does_not_count_as_gas():
    """2026-12-12: "nhiên liệu" (fuel) passed because "không khí" contains "khí"."""
    from ai_healthcare.services.medical_translator import GLOSSARY, glossary_violations
    src = "You can reduce the amount of gas you have by:\n- Eating more slowly so you swallow less air when you eat"
    fuel = "Bạn có thể giảm lượng nhiên liệu tiêu thụ bằng cách:\n- Ăn chậm hơn để nuốt ít không khí hơn khi ăn."
    assert glossary_violations(src, fuel, GLOSSARY) == ["gas"]
    good_khi = "Bạn có thể giảm lượng khí trong bụng bằng cách:\n- Ăn chậm hơn để nuốt ít không khí hơn khi ăn."
    assert glossary_violations(src, good_khi, GLOSSARY) == []
    good_hoi = "Bạn có thể giảm lượng hơi trong bụng bằng cách:\n- Ăn chậm hơn để nuốt ít không khí hơn khi ăn."
    assert glossary_violations(src, good_hoi, GLOSSARY) == []


def test_glossary_matches_whole_words_only():
    from ai_healthcare.services.medical_translator import GLOSSARY, glossary_violations
    assert glossary_violations("Hemorrhoids can itch.", "Cảm giác trĩu nặng có thể gây ngứa.", GLOSSARY) == ["hemorrhoids"]
    assert glossary_violations("Hemorrhoids can itch.", "Bệnh trĩ có thể gây ngứa.", GLOSSARY) == []
    assert glossary_violations("Hemorrhoids can itch.", "Trĩ có thể gây ngứa.", GLOSSARY) == []


COLD = ("There is no cure for the common cold. Taking over-the-counter pain or cold and cough "
        "medicines can make you feel better. If you have questions, ask your provider or a pharmacist.")
COLD_QUOTE = "Taking over-the-counter pain or cold and cough medicines can make you feel better."
COLD_VI = "Dùng thuốc giảm đau hoặc thuốc cảm, ho không kê đơn có thể giúp bạn dễ chịu hơn."
HEADING = "Nên uống thuốc gì và khi nào cần đi khám"


def test_text_from_quotes_replaces_a_vietnamese_heading_and_audits_reasons():
    # Diagnosis 2026-12-12: this heading was written as `text` over verbatim
    # quotes; it stayed untranslated and was dropped by the consistency check.
    claims = [
        {"text": HEADING, "evidence_ids": ["E1"], "source_quotes": [COLD_QUOTE], "section": "Nên làm gì"},
        {"text": "Bad.", "evidence_ids": ["E1"], "source_quotes": ["Not in the evidence at all, sorry."]},
    ]
    agent, _, _ = make_agent(make_generation(claims=claims), results=[make_result(content=COLD)],
                             require_quotes=True, translator=FakeTranslator({COLD_QUOTE: COLD_VI}),
                             text_from_quotes=True)
    output = agent.execute(make_task(), {"user_message": "bị cảm nên uống thuốc gì"})
    assert [(c.text, c.english_text) for c in output.claims] == [(COLD_VI, COLD_QUOTE)]
    assert agent.last_audit == {"raw": 2, "quotes_unverified": 1, "text_from_quotes": 1, "kept": 1}


def test_without_the_flag_the_heading_stays_and_its_drop_is_audited():
    claims = [{"text": HEADING, "evidence_ids": ["E1"], "source_quotes": [COLD_QUOTE], "section": "Nên làm gì"}]
    agent, _, _ = make_agent(make_generation(claims=claims), results=[make_result(content=COLD)],
                             require_quotes=True, translator=FakeTranslator({COLD_QUOTE: COLD_VI}))
    output = agent.execute(make_task(), {"user_message": "bị cảm nên uống thuốc gì"})
    # "đi khám" in the heading is advice that the quote does not give.
    assert output.status == "insufficient_evidence"
    assert agent.last_audit == {"raw": 1, "text_from_quotes": 0, "unsupported_advice": 1, "kept": 0}


HEMORRHOIDS = """Hemorrhoids happen when there is too much pressure on the veins around the anus. This can be caused by:
- A low-fiber diet.
- Sitting on the toilet for long periods of time.
You can most often treat your hemorrhoids at home by:
- Drinking enough fluids every day.
- Taking warm baths several times a day to help relieve pain.
- Using over-the-counter medicines. But be careful:
- Children should not take aspirin."""


def test_list_lead_joined_to_its_own_items_is_verified():
    from ai_healthcare.agents.medical_rag import list_quote_verified
    lead = "You can most often treat your hemorrhoids at home by:"
    assert list_quote_verified(f"{lead} - Drinking enough fluids every day.", HEMORRHOIDS)
    assert list_quote_verified(f"{lead} - Drinking enough fluids every day. - Taking warm baths several times a day",
                               HEMORRHOIDS)
    assert list_quote_verified(f"{lead}\n- Using over-the-counter medicines. But be careful:", HEMORRHOIDS)


def test_list_quote_rejects_other_lists_invented_items_and_plain_text():
    from ai_healthcare.agents.medical_rag import list_quote_verified
    causes = "Hemorrhoids happen when there is too much pressure on the veins around the anus. This can be caused by:"
    treat = "You can most often treat your hemorrhoids at home by:"
    assert list_quote_verified(f"{causes} - A low-fiber diet.", HEMORRHOIDS)
    assert not list_quote_verified(f"{causes} - Drinking enough fluids every day.", HEMORRHOIDS)  # other list
    assert not list_quote_verified(f"{treat} - Children should not take aspirin.", HEMORRHOIDS)  # nested list
    assert not list_quote_verified(f"{treat} - Eating spicy food.", HEMORRHOIDS)  # invented item
    assert not list_quote_verified("Hemorrhoids are common - Drinking enough fluids every day.", HEMORRHOIDS)


def test_list_quotes_flag_keeps_the_claim_in_the_agent():
    # Not the first item: lead + first item is already contiguous once punctuation is ignored.
    quote = "You can most often treat your hemorrhoids at home by: - Taking warm baths several times a day to help relieve pain."
    vi = "Bạn thường có thể tự điều trị trĩ tại nhà bằng cách: tắm nước ấm vài lần mỗi ngày để giảm đau."
    claims = [{"text": "Drink enough fluids.", "evidence_ids": ["E1"], "source_quotes": [quote], "section": "Nên làm gì"}]
    for flag, shown in ((False, 0), (True, 1)):
        agent, _, _ = make_agent(make_generation(claims=claims), results=[make_result(content=HEMORRHOIDS)],
                                 require_quotes=True, translator=FakeTranslator({quote: vi}),
                                 text_from_quotes=True, allow_list_quotes=flag)
        output = agent.execute(make_task(), {"user_message": "bị trĩ nên làm gì"})
        assert len(output.claims) == shown
    assert output.claims[0].text == vi


# Cache repair contract (2026-12-15): disease substitutions and abbreviations.
def test_abbreviation_is_matched_case_sensitively():
    from ai_healthcare.services.medical_translator import GLOSSARY
    assert glossary_violations("People with SCD may have pain.", "Người mắc bệnh thalassemia có thể bị đau.",
                               GLOSSARY) == ["SCD"]
    assert glossary_violations("People with SCD may have pain.", "Người mắc bệnh hồng cầu hình liềm có thể bị đau.",
                               GLOSSARY) == []
    assert glossary_violations("Use a pe test, i.e. this one.", "Dùng xét nghiệm này.", GLOSSARY) == []


def test_abbreviation_kept_in_the_output_is_accepted():
    from ai_healthcare.services.medical_translator import GLOSSARY
    assert glossary_violations("Signs of PE include:", "Các dấu hiệu của PE gồm:", GLOSSARY) == []


def test_thalassemia_must_not_become_sickle_cell():
    from ai_healthcare.services.medical_translator import GLOSSARY
    assert glossary_violations("This form of thalassemia causes anemia.",
                               "Dạng bệnh hồng cầu hình liềm này gây thiếu máu.", GLOSSARY) == ["thalassemia"]


def test_appendix_must_not_become_gallbladder():
    # Demo rerun 2026-12-22: the cache read "cắt bỏ túi mật" for "removing the appendix".
    from ai_healthcare.services.medical_translator import GLOSSARY
    src = "Treatment almost always involves removing the appendix."
    assert glossary_violations(src, "Phương pháp điều trị hầu như luôn bao gồm việc cắt bỏ túi mật.",
                               GLOSSARY) == ["appendix"]
    assert glossary_violations(src, "Phương pháp điều trị hầu như luôn bao gồm việc cắt bỏ ruột thừa.",
                               GLOSSARY) == []
