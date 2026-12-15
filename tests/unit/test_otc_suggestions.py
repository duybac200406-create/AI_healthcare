"""Tier 3/4 OTC suggestions: deterministic safety rules."""

from datetime import date

from ai_healthcare.schemas.profile import MedicalProfile, ProfileItem
from ai_healthcare.schemas.symptom import SymptomExtractionOutput, SymptomMention
from ai_healthcare.services.otc_suggestions import render_text, suggest_otc


def _symptoms(*pairs, polarity="present"):
    return SymptomExtractionOutput(
        status="extracted",
        symptoms=tuple(
            SymptomMention(
                name=en, name_vi=vi, reported_text=vi, polarity=polarity,
                onset_text=None, duration_text=None, severity_text=None, body_site_text=None,
            )
            for en, vi in pairs
        ),
    )


def _names(advice):
    return [i.ingredient for g in advice.groups for i in g.ingredients]


def _adult(**kw):
    return MedicalProfile(date_of_birth=date(1990, 1, 1), sex=kw.pop("sex", "nam"), **kw)


def test_heartburn_gets_antacids_and_the_notice():
    advice = suggest_otc(_symptoms(("heartburn", "ợ nóng")))
    assert advice.status == "suggest"
    assert "calcium carbonate" in _names(advice)
    text = render_text(advice)
    assert "dược sĩ hoặc bác sĩ" in text
    assert "Nên đi khám nếu" in text
    assert "2 tuần" in text


def test_red_flag_stops_all_suggestions():
    assert suggest_otc(_symptoms(("heartburn", "ợ nóng")), red_flag=object()) is None


def test_negated_or_absent_symptoms_do_not_match():
    assert suggest_otc(_symptoms(("cough", "ho"), polarity="absent")) is None
    assert suggest_otc(texts=["Tôi không ho, chỉ mệt"]) is None


def test_chest_or_abdominal_pain_never_gets_a_painkiller():
    assert suggest_otc(_symptoms(("chest pain", "đau ngực"))) is None
    assert suggest_otc(_symptoms(("abdominal pain", "đau bụng"))) is None


def test_child_and_pregnancy_get_no_ingredients():
    child = MedicalProfile(date_of_birth=date(date.today().year - 5, 1, 1))
    advice = suggest_otc(_symptoms(("fever", "sốt")), profile=child)
    assert advice.status == "child" and not advice.groups
    pregnant = _adult(sex="nữ", pregnant=True)
    advice = suggest_otc(_symptoms(("fever", "sốt")), profile=pregnant)
    assert advice.status == "pregnancy" and not advice.groups


def test_profile_condition_withholds_the_ingredient():
    advice = suggest_otc(_symptoms(("fever", "sốt")), profile=_adult(chronic_conditions=("Xơ gan",)))
    assert "acetaminophen" not in _names(advice)
    assert any("paracetamol" in w for g in advice.groups for w in g.withheld)
    advice = suggest_otc(_symptoms(("nasal congestion", "nghẹt mũi")),
                         profile=_adult(chronic_conditions=("Tăng huyết áp",)))
    assert not _names(advice)


def test_allergy_withholds_the_ingredient():
    profile = _adult(allergies=(ProfileItem(text="Paracetamol"),))
    advice = suggest_otc(_symptoms(("headache", "đau đầu")), profile=profile)
    assert "acetaminophen" not in _names(advice)


def test_self_care_only_groups_name_no_ingredient():
    advice = suggest_otc(_symptoms(("diarrhea", "tiêu chảy")))
    assert advice.groups[0].self_care_only and not _names(advice)


def test_unknown_profile_states_eligibility():
    advice = suggest_otc(_symptoms(("cough", "ho")))
    assert "12 tuổi" in advice.eligibility_note
    assert suggest_otc(_symptoms(("cough", "ho")), profile=_adult()).eligibility_note is None


def test_user_words_match_when_no_symptom_output():
    advice = suggest_otc(texts=["Bị say xe thì nên uống thuốc gì?"])
    assert _names(advice) == ["dimenhydrinate"]


def test_no_forbidden_ingredient_is_ever_named():
    every = [("headache", "đau đầu"), ("heartburn", "ợ nóng"), ("diarrhea", "tiêu chảy"),
             ("cough", "ho"), ("sore throat", "đau họng"), ("constipation", "táo bón")]
    text = render_text(suggest_otc(_symptoms(*every))).casefold()
    for bad in ("ibuprofen", "aspirin", "loperamid", "kháng sinh", "amoxicillin", "mg/kg"):
        assert bad not in text


def test_presenter_block_only_after_an_answer_without_red_flag():
    from ai_healthcare.schemas.conversation import ConversationState, TurnResult
    from ai_healthcare.web.presenter import otc_block

    state = ConversationState.new("otc-1")
    sym = _symptoms(("heartburn", "ợ nóng"))
    block = otc_block(TurnResult(kind="answer", state=state, symptom_output=sym))
    assert block["type"] == "otc" and "dược sĩ hoặc bác sĩ" in block["notice"]
    assert any("calci carbonat" in item for g in block["groups"] for item in g["items"])
    assert otc_block(TurnResult(kind="clarification", state=state, symptom_output=sym)) is None
    assert otc_block(TurnResult(kind="answer", state=state)) is None


def test_information_answer_gets_otc_only_when_treatment_is_asked():
    from ai_healthcare.schemas.conversation import ConversationState, TurnResult
    from ai_healthcare.services.otc_suggestions import asks_for_treatment
    from ai_healthcare.web.presenter import otc_block

    assert asks_for_treatment("Bị muỗi đốt ngứa quá thì bôi gì?")
    assert asks_for_treatment("uống j cho đỡ v")  # teen-code expanded first
    assert not asks_for_treatment("Ợ nóng là gì?")
    info = TurnResult(kind="answer", state=ConversationState.new("otc-2"))
    block = otc_block(info, None, "Bị muỗi đốt ngứa quá thì bôi gì?")
    assert [g["title"] for g in block["groups"]] == ["Cho triệu chứng ngứa da, mẩn ngứa"]
    assert otc_block(info, None, "Ợ nóng là gì?") is None
    assert otc_block(info, None, "bị xước tay lúc nấu ăn, sát trùng bằng gì") is not None
