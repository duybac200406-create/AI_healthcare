import importlib.util
import json
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "evaluate_symptom_vi_user_test.py"
_spec = importlib.util.spec_from_file_location("evaluate_symptom_vi_user_test", _PATH)
evaluator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluator)


def _write(tmp_path, rows):
    path = tmp_path / "items.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return path


def test_overlap_matching_is_one_to_one_and_checks_polarity():
    gold = [{"span": (0, 7), "polarity": "present"}, {"span": (10, 19), "polarity": "absent"}]
    predicted = [{"span": (0, 7), "polarity": "present"}, {"span": (14, 19), "polarity": "present"},
                 {"span": (2, 5), "polarity": "present"}]
    assert evaluator.score_item(gold, predicted) == {
        "gold": 2, "predicted": 3, "matched": 2, "polarity_correct": 1, "exact_span": 1}


def test_occurrence_selects_the_repeated_span(tmp_path):
    rows = [{"id": "A", "category": "single", "text": "ho, rồi lại ho",
             "symptoms": [{"reported_text": "ho", "polarity": "present", "occurrence": 2}]}]
    item = evaluator.load_items(_write(tmp_path, rows))[0]
    assert item["gold"][0]["span"] == (12, 14)


def test_format_error_never_echoes_text(tmp_path):
    rows = [{"id": "A", "category": "single", "text": "Tôi đau bụng",
             "symptoms": [{"reported_text": "dau bung", "polarity": "present"}]}]
    with pytest.raises(evaluator.DataError) as info:
        evaluator.load_items(_write(tmp_path, rows))
    assert "dau bung" not in str(info.value) and "Tôi" not in str(info.value)


def test_no_symptom_category_requires_empty_list(tmp_path):
    rows = [{"id": "A", "category": "no_symptom", "text": "Tôi đau bụng",
             "symptoms": [{"reported_text": "đau bụng", "polarity": "present"}]}]
    with pytest.raises(evaluator.DataError):
        evaluator.load_items(_write(tmp_path, rows))
