import json

from ai_healthcare.services.medication_label_sections import (
    LabelSections, build_label_sections, extract_record,
)


def test_extract_keeps_patient_sections_and_class_only():
    record = {"id": "L1", "purpose": ["Acid reducer"], "dosage_and_administration": ["x"],
              "nursing_mothers": ["  "], "openfda": {"pharm_class_epc": ["Proton Pump Inhibitor [EPC]"],
                                                    "substance_name": ["OMEPRAZOLE"],
                                                    "product_type": ["HUMAN OTC DRUG"]}}
    row = extract_record(record, 1, "f.json")
    assert row[0] == "L1" and row[1] == "HUMAN OTC DRUG" and row[2] == 1
    assert json.loads(row[4]) == {"purpose": ["Acid reducer"]}  # blank and professional sections dropped
    assert extract_record({"id": "L2", "warnings": ["w"]}, 2, "f.json") is None


def test_build_and_read(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    data = {"meta": {}, "results": [
        {"id": "A", "lactation": ["8.2 Lactation text."], "openfda": {"substance_name": ["X", "Y"]}},
        {"set_id": "S", "purpose": ["Pain reliever"]},
        {"id": "C", "warnings": ["nothing to add"]},
    ]}
    (src / "drug-label-0001-of-0001.json").write_text(json.dumps(data), encoding="utf-8")
    db = tmp_path / "ls.sqlite3"
    report = build_label_sections(src, db)
    assert (report.records_read, report.records_kept) == (3, 2)
    store = LabelSections(db)
    assert store.get("A")["substance_count"] == 2 and store.get("A")["sections"]["lactation"]
    assert store.get("S")["sections"] == {"purpose": ["Pain reliever"]} and store.get("C") is None
    store.close()
