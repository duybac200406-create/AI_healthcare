import sqlite3

from ai_healthcare.services.medication_data_store import (
    DDL,
    MedicationDataStore,
    normalize_drug_name,
)


def test_normalize_drug_name_handles_case_accents_and_punctuation():
    assert normalize_drug_name("  Metformin-HCl 500 mg ") == "metformin hcl 500 mg"
    assert normalize_drug_name("Café aspirin") == "cafe aspirin"


def test_normalize_drug_name_rejects_non_string_values():
    assert normalize_drug_name(None) == ""
    assert normalize_drug_name(123) == ""


def test_store_opens_schema_and_reports_empty_counts(tmp_path):
    path = tmp_path / "medication.sqlite3"
    connection = sqlite3.connect(path)
    connection.executescript(DDL)
    connection.commit()
    connection.close()

    with MedicationDataStore(path) as store:
        counts = store.counts()

    assert counts["rxnorm_terms"] == 0
    assert counts["onsides_products"] == 0
    assert counts["ddinter_interactions"] == 0
    assert counts["fda_labels"] == 0


def test_fda_labels_fall_back_to_exact_source_name_when_rxcui_is_ingredient(tmp_path):
    path = tmp_path / "medication.sqlite3"
    connection = sqlite3.connect(path)
    connection.executescript(DDL)
    connection.execute(
        """INSERT INTO fda_labels VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
        )""",
        (
            "FDA-LABEL-1", "SET-1", "20260101", '["Aspirin Brand"]',
            '["aspirin"]', '["Manufacturer"]', '[]', '["PRODUCT-RXCUI"]',
            '["tablet"]', '["ORAL"]', '["aspirin"]',
            '{"indications_and_usage":["label content"]}', "label.json",
        ),
    )
    connection.commit()
    connection.close()

    with MedicationDataStore(path) as store:
        results = store.fda_labels_for_rxcui("INGREDIENT-RXCUI", term="aspirin")

    assert len(results) == 1
    assert results[0]["label_id"] == "FDA-LABEL-1"
    assert results[0]["sections"]["indications_and_usage"] == ["label content"]


def test_onsides_adverse_effect_query_resolves_ingredient_to_product(tmp_path):
    path = tmp_path / "medication.sqlite3"
    connection = sqlite3.connect(path)
    connection.executescript(DDL)
    connection.execute(
        "INSERT INTO onsides_products VALUES (?, ?, ?, ?, ?)",
        ("ON-LABEL-1", "FDA", "Aspirin tablet", "P-1", "https://example.org/label"),
    )
    connection.execute(
        "INSERT INTO onsides_product_rxnorm VALUES (?, ?)",
        ("ON-LABEL-1", "PRODUCT-RXCUI"),
    )
    connection.execute(
        "INSERT INTO onsides_product_ingredients VALUES (?, ?)",
        ("PRODUCT-RXCUI", "INGREDIENT-RXCUI"),
    )
    connection.execute(
        "INSERT INTO onsides_adverse_effects VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("ON-LABEL-1", "EF-1", "AR", "MD-1", "label extraction", "0.8", "0.2"),
    )
    connection.execute(
        "INSERT INTO onsides_products VALUES (?, ?, ?, ?, ?)",
        ("ON-LABEL-2", "FDA", "Aspirin generic tablet", "P-2", "https://example.org/label-2"),
    )
    connection.execute(
        "INSERT INTO onsides_product_rxnorm VALUES (?, ?)",
        ("ON-LABEL-2", "PRODUCT-RXCUI-2"),
    )
    connection.execute(
        "INSERT INTO onsides_product_ingredients VALUES (?, ?)",
        ("PRODUCT-RXCUI-2", "INGREDIENT-RXCUI"),
    )
    connection.execute(
        "INSERT INTO onsides_adverse_effects VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("ON-LABEL-2", "EF-1B", "AR", "MD-1", "label extraction", "0.7", "0.3"),
    )
    connection.execute(
        "INSERT INTO meddra_terms VALUES (?, ?, ?)",
        ("MD-1", "stomach discomfort", "PT"),
    )
    # Combination product: the same ingredient must not inherit its partner's effects.
    connection.execute("INSERT INTO onsides_products VALUES (?, ?, ?, ?, ?)",
        ("ON-LABEL-COMBO", "FDA", "combo product", "P-C", "https://example.org/combo"))
    connection.execute("INSERT INTO onsides_product_rxnorm VALUES (?, ?)",
        ("ON-LABEL-COMBO", "PRODUCT-COMBO"))
    connection.executemany("INSERT INTO onsides_product_ingredients VALUES (?, ?)", [
        ("PRODUCT-COMBO", "INGREDIENT-RXCUI"),
        ("PRODUCT-COMBO", "OTHER-INGREDIENT"),
    ])
    connection.execute("INSERT INTO onsides_adverse_effects VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("ON-LABEL-COMBO", "EF-2", "AR", "MD-2", "label extraction", "0.1", "0.9"))
    connection.execute("INSERT INTO meddra_terms VALUES (?, ?, ?)",
        ("MD-2", "unrelated combination effect", "PT"))
    # Warning/precaution rows are not adverse-reaction rows.
    connection.execute("INSERT INTO onsides_adverse_effects VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("ON-LABEL-1", "EF-3", "WARN", "MD-3", "label extraction", "0.1", "0.9"))
    connection.execute("INSERT INTO meddra_terms VALUES (?, ?, ?)",
        ("MD-3", "warning-only term", "PT"))
    connection.commit()
    connection.close()

    with MedicationDataStore(path) as store:
        results = store.adverse_effects_for_rxcui("INGREDIENT-RXCUI")

    assert len(results) == 1
    assert results[0]["meddra_name"] == "stomach discomfort"
    assert "Aspirin tablet" in results[0]["source_product_names"]
    assert "Aspirin generic tablet" in results[0]["source_product_names"]
    assert "ON-LABEL-1" in results[0]["source_label_ids"]
    assert "ON-LABEL-2" in results[0]["source_label_ids"]
    assert results[0]["label_section"] == "AR"
    assert results[0]["effect_meddra_id"] == "MD-1"


def test_suggest_mentions_returns_candidate_without_treating_it_as_exact(tmp_path):
    path = tmp_path / "medication.sqlite3"
    connection = sqlite3.connect(path)
    connection.executescript(DDL)
    connection.execute(
        "INSERT INTO rxnorm_terms VALUES (?, ?, ?, ?, ?, ?, ?)",
        ("7243", "naltrexone", "naltrexone", "IN", "ENG", "RXNORM", "N"),
    )
    connection.commit()
    connection.close()

    with MedicationDataStore(path) as store:
        exact = store.find_mentions("Naltreone")
        suggestions = store.suggest_mentions("Naltreone")

    assert exact == ()
    assert suggestions
    assert suggestions[0].query_term == "naltreone"
    assert suggestions[0].match.term == "naltrexone"
    assert suggestions[0].similarity >= 0.82
