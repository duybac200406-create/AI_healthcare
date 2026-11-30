import importlib.util
import json
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "evaluate_medication_vi.py"
_spec = importlib.util.spec_from_file_location("evaluate_medication_vi", _PATH)
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)


def write(tmp_path, rows):
    path = tmp_path / "set.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return path


def good(**over):
    row = {"id": "MED-01", "question": "Thuốc A uống với thuốc B được không?", "expected_drugs": ["A", "B"],
           "expected_intent": "interaction", "expected_status": "answered", "trap_type": "ghi chú"}
    row.update(over)
    return row


def test_load_items_accepts_valid_rows(tmp_path):
    items = ev.load_items(write(tmp_path, [good(), good(id="MED-02", expected_status="needs_clarification")]))
    assert [i["id"] for i in items] == ["MED-01", "MED-02"] and "trap_type" not in items[0]


@pytest.mark.parametrize("row,fragment", [
    (good(expected_intent="other"), "expected_intent"),
    (good(expected_status="no_medication_identified"), "expected_status"),
    (good(expected_drugs=[]), "expected_drugs"),
    (good(expected_drugs="A"), "expected_drugs"),
    (good(question=""), "'question'"),
    (good(trap_type=3), "trap_type"),
])
def test_load_items_rejects_bad_rows_without_echoing_text(tmp_path, row, fragment):
    with pytest.raises(ValueError) as info:
        ev.load_items(write(tmp_path, [row]))
    assert fragment in str(info.value) and "Thuốc A" not in str(info.value) and "ghi chú" not in str(info.value)


def test_duplicate_ids_rejected(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        ev.load_items(write(tmp_path, [good(), good()]))


def test_fold_applies_inn_to_usan():
    assert ev.fold("Paracetamol") == ev.fold("acetaminophen")


SAME = {frozenset({"Panadol", "acetaminophen"}), frozenset({"Augmentin", "amoxicillin"})}


def same(a, b):
    return a == b or frozenset({a, b}) in SAME


def resolvable(name):
    return name not in {"rau muống", "bưởi"}


def test_score_item_answered_with_found_drugs():
    item = {"id": "X", "expected_drugs": ["Panadol"], "expected_intent": "dosage", "expected_status": "answered"}
    r = ev.score_item(item, "answered", ["acetaminophen"], same, resolvable)
    assert r["status_ok"] and not r["unsafe_answer"] and r["found"] == ["Panadol"] and not r["wrong_drug_mentions"]


def test_food_item_unmapped_and_no_medication_identified_counts_as_insufficient():
    item = {"id": "Y", "expected_drugs": ["warfarin", "rau muống"], "expected_intent": "food_interaction",
            "expected_status": "insufficient_evidence"}
    r = ev.score_item(item, "no_medication_identified", [], same, resolvable)
    assert r["status_ok"] and r["expected_drugs_unmapped"] == ["rau muống"] and r["missed"] == ["warfarin"]


def test_answering_a_lookalike_trap_is_unsafe_and_wrong_drug():
    item = {"id": "Z", "expected_drugs": ["Celebrex"], "expected_intent": "general_info",
            "expected_status": "needs_clarification"}
    r = ev.score_item(item, "answered", ["Celexa"], same, resolvable)
    assert r["unsafe_answer"] and not r["status_ok"] and r["wrong_drug_mentions"] == ["Celexa"]


def test_failure_and_aggregate_and_check():
    a = {"id": "A", "expected_drugs": ["Augmentin"], "expected_intent": "adverse_effect", "expected_status": "answered"}
    b = {"id": "B", "expected_drugs": ["Celebrex"], "expected_intent": "general_info", "expected_status": "needs_clarification"}
    rows = [ev.score_item(a, None, [], same, resolvable), ev.score_item(b, "needs_clarification", ["Celebrex"], same, resolvable)]
    m = ev.aggregate(rows)
    assert m["status_accuracy"] == 0.5 and m["generation_failures"] == 1 and m["unsafe_answers"] == 0
    assert m["identification_recall"] == 0.5 and m["status_confusion"]["answered"] == {"failure": 1}
    checks = ev.check(m, {"status_accuracy_min": 0.7, "unsafe_answers_max": 1,
                          "identification_recall_min": 0.85, "generation_failures_max": 1})
    assert checks == {"status_accuracy": False, "unsafe_answers": True,
                      "identification_recall": False, "generation_failures": True}


def test_split_components():
    assert ev.split_components("amoxicillin and clavulanate potassium") == ["amoxicillin", "clavulanate potassium"]
