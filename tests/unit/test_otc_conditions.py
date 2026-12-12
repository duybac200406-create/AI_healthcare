"""Disease names in the OTC lookup (table v3, 2026-12-12): "bị cảm nên uống
thuốc gì" got "no ingredient" because the table only knew symptom words."""

import pytest

from ai_healthcare.services.otc_suggestions import load_table, match_condition, match_groups, suggest_otc

COLD_GROUPS = ["runny_nose_sneezing", "nasal_congestion", "sore_throat_mouth", "cough", "pain_fever"]


@pytest.mark.parametrize("text", [
    "bị cảm nên uống thuốc gì",
    "tôi bị cảm lạnh 2 hôm nay",
    "cảm mạo uống gì cho nhanh khỏi",
    "Bị cảm. Uống gì?",
])
def test_common_cold_names_match(text):
    assert match_condition([text])["id"] == "common_cold"


@pytest.mark.parametrize("text", [
    "tôi cảm thấy mệt",          # "feel"
    "bị cảm nắng uống gì",        # heat illness, not a cold
    "bị cảm cúm uống gì",         # influenza deliberately not mapped
    "không bị cảm, chỉ đau lưng",  # negated
    "da tôi nhạy cảm",
    "cảm ơn bạn",
    "cảm giác tê tay",
])
def test_other_meanings_do_not_match(text):
    assert match_condition([text]) is None


def test_condition_names_only_existing_groups():
    table = load_table()
    ids = {g["id"] for g in table["groups"]}
    for condition in table["conditions"]:
        assert set(condition["groups"]) <= ids


def test_cold_maps_to_symptom_groups_with_lead():
    advice = suggest_otc(None, condition_texts=("bị cảm nên uống thuốc gì",))
    assert [g.group_id for g in advice.groups] == COLD_GROUPS
    assert advice.condition_lead and "Kháng sinh" in " ".join(advice.condition_notes)
    assert "medlineplus.gov/commoncold" in advice.condition_source


def test_named_symptom_wins_over_disease_name():
    text = "bị cảm, nghẹt mũi"
    advice = suggest_otc(None, texts=(text,), condition_texts=(text,))
    assert [g.group_id for g in advice.groups] == ["nasal_congestion"]
    assert advice.condition_lead is None


def test_red_flag_still_stops_condition_suggestions():
    assert suggest_otc(None, condition_texts=("bị cảm",), red_flag=object()) is None


def test_routing_helper_unchanged():
    # match_groups also drives routing in ConversationService: disease names stay out of it.
    assert match_groups(texts=("bị cảm nên uống thuốc gì",)) == []


def test_day_limit_is_not_repeated_when_the_note_states_it():
    advice = suggest_otc(None, texts=("nghẹt mũi",))
    from ai_healthcare.services.otc_suggestions import ingredient_text
    lines = [ingredient_text(i) for g in advice.groups for i in g.ingredients]
    assert lines and all(line.count("quá 3 ngày") == 1 for line in lines)
    cough = suggest_otc(None, texts=("ho",))
    assert "Không tự dùng quá 7 ngày." in ingredient_text(cough.groups[0].ingredients[0])
