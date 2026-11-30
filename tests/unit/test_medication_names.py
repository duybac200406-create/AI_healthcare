from ai_healthcare.services.medication_names import food_herb_terms, name_variants, to_rxnorm_text


def test_name_variants_cover_inn_and_us_names():
    assert name_variants("Aspirin") == ("aspirin", "acetylsalicylic acid")
    assert name_variants("Acetylsalicylic acid") == ("aspirin", "acetylsalicylic acid")
    assert name_variants("metformin") == ("metformin",)


def test_to_rxnorm_text_replaces_whole_words_only():
    assert to_rxnorm_text("Paracetamol và Salbutamol") == "acetaminophen va albuterol"
    assert "acetaminophen" not in to_rxnorm_text("paracetamolxyz")


def test_food_terms_use_diacritics_to_avoid_false_matches():
    assert food_herb_terms("Uống thuốc với nước bưởi được không?") == ("nước bưởi",)
    assert food_herb_terms("Tôi bị cảm, uống aspirin được không?") == ()
    assert food_herb_terms("Toi uong thuoc gi") == ()
    assert food_herb_terms("Có ăn tỏi khi uống warfarin không") == ("tỏi",)
