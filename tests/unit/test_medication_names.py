from ai_healthcare.services.medication_data_store import MedicationDataStore
from ai_healthcare.services.medication_names import (
    food_herb_terms,
    look_alike_names,
    mentions_wrong_drug,
    name_variants,
    to_rxnorm_text,
)


def test_name_variants_cover_inn_and_us_names():
    assert name_variants("Aspirin") == ("aspirin", "acetylsalicylic acid")
    assert name_variants("Acetylsalicylic acid") == ("aspirin", "acetylsalicylic acid")
    assert name_variants("metformin") == ("metformin",)


def test_to_rxnorm_text_replaces_whole_words_only():
    assert to_rxnorm_text("Paracetamol và Salbutamol").startswith("acetaminophen va albuterol")
    assert "acetaminophen" not in to_rxnorm_text("paracetamolxyz")


def test_food_terms_use_diacritics_to_avoid_false_matches():
    assert food_herb_terms("Uống warfarin có ăn rau muống được không?") == ("rau muống",)
    # Covered by FDA labels, so answered from them (user decision 2026-12-01).
    assert food_herb_terms("Uống thuốc với nước ép bưởi hoặc sữa được không?") == ()
    assert food_herb_terms("Tôi bị cảm, uống aspirin được không?") == ()
    assert food_herb_terms("Toi uong thuoc gi") == ()
    assert food_herb_terms("Có ăn tỏi khi uống warfarin không") == ("tỏi",)


def test_look_alike_pairs_and_wrong_drug_phrases():
    assert look_alike_names("Tôi nhầm Zyrtec với Xanax") == ("zyrtec", "xanax")
    assert look_alike_names("Zyrtec có gây buồn ngủ không?") == ()
    assert mentions_wrong_drug("Tôi lỡ uống nhầm thuốc của mẹ")
    assert not mentions_wrong_drug("Tôi uống thuốc đúng giờ")


def test_non_us_brand_gets_ingredient_for_lookup_and_canxi_is_calcium():
    assert to_rxnorm_text("Efferalgan với warfarin").startswith("efferalgan acetaminophen voi warfarin")
    assert "calcium" in to_rxnorm_text("uống canxi cùng levothyroxine")


def test_non_us_brand_ingredients_without_database():
    store = object.__new__(MedicationDataStore)  # the fixed map needs no connection
    assert store.ingredients_for_brand("Hapacol") == ("acetaminophen",)


def test_look_alike_tolerates_vietnamese_spelling_without_final_e():
    assert look_alike_names("thuốc tên clonidin hay clonazepam ấy") == ("clonidine", "clonazepam")


def test_unsure_which_drug_phrase_counts_as_wrong_drug_risk():
    assert mentions_wrong_drug("Tôi đọc đơn không rõ chữ, hình như là clonazepam")


def test_salt_names_are_stripped_for_ddinter():
    from ai_healthcare.services.medication_data_store import _strip_salt
    assert _strip_salt("sertraline hydrochloride") == "sertraline"
    assert _strip_salt("calcium") == "calcium"


def test_vietnamese_spelling_without_final_e_is_looked_up_with_it():
    text = to_rxnorm_text("Bà uống hydralazin và thiamazol")
    assert " hydralazine" in f" {text}" and " methimazole" in f" {text}"


def test_vietnamese_herbal_products_are_guarded_and_coffee_is_not():
    assert food_herb_terms("ông uống Pradaxa với hoạt huyết dưỡng não") == ("hoạt huyết dưỡng não",)
    assert food_herb_terms("uống nước lá sen cho dễ ngủ")  # "nước lá" or "lá sen": guarded either way
    assert food_herb_terms("uống Fosamax với cà phê") == ()


def test_common_vitamin_names_map_to_rxnorm_ingredients():
    from ai_healthcare.services.medication_names import to_rxnorm_text

    assert to_rxnorm_text("Vitamin D3 với canxi", spelling_variants=False) == "cholecalciferol voi calcium"
    assert to_rxnorm_text("cyanocobalamin", spelling_variants=False) == "vitamin b12"
    assert "folic acid" in to_rxnorm_text("axit folic cho bà bầu")
    assert "diazepam" in to_rxnorm_text("Seduxen có gây nghiện không")


def test_misspelled_international_names_get_alias_candidates():
    from ai_healthcare.services.medication_names import alias_spelling_candidates

    found = alias_spelling_candidates("paracetamon uống lúc đói được không")
    assert [(c[0], c[1], c[2]) for c in found] == [("paracetamon", "paracetamol", "acetaminophen")]
    assert alias_spelling_candidates("salbutamon xịt mấy lần")[0][2] == "albuterol"
    assert alias_spelling_candidates("efferagan sủi")[0][2] == "acetaminophen"
    # Exact names and ordinary words are not candidates.
    assert alias_spelling_candidates("paracetamol uống lúc đói") == []
    assert alias_spelling_candidates("thuốc này uống trước hay sau khi ăn") == []
