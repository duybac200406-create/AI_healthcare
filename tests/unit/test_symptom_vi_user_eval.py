import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "evaluate_symptom_vi_user_test.py"
_spec = importlib.util.spec_from_file_location("evaluate_symptom_vi_user_test", _PATH)
evaluator = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(evaluator)


def mention(name, reported_text=None, polarity="present", **fields):
    base = {"name": name, "reported_text": reported_text or name, "polarity": polarity,
            "onset_text": None, "duration_text": None, "severity_text": None, "body_site_text": None}
    base.update(fields)
    return base


def no_judge(a, b):
    raise AssertionError("tier 1 should have matched")


def flat(text, candidates):
    return [0.5] * len(candidates)


def test_fold_removes_diacritics_and_punctuation():
    assert evaluator.fold("Đau  bụng, dưới!") == "dau bung duoi"


def test_tier1_matches_unaccented_span_without_judge():
    item = {"id": "A", "text": "x", "entities": [{"type": "SYMPTOM", "text": "đau bụng dưới"}]}
    row = evaluator.score_item(item, [mention("abdominal", reported_text="dau bung duoi")], no_judge, flat)
    assert row["matched"] == 1 and row["judged_pairs"] == []


def test_tier2_uses_judge_one_to_one_and_scores_negation():
    item = {"id": "A", "text": "x", "entities": [
        {"type": "SYMPTOM", "text": "đau khớp gối"}, {"type": "SYMPTOM", "text": "sốt", "negation": True}]}
    mentions = [mention("đau đầu gối"), mention("sốt", "không sốt", polarity="absent")]
    judge = lambda a, b: (a, b) == ("đau khớp gối", "đau đầu gối")  # noqa: E731
    row = evaluator.score_item(item, mentions, judge, flat)
    assert row["matched"] == 2 and row["polarity_correct"] == 2 and row["polarity_total"] == 2


def test_resolved_symptom_polarity_is_not_scored():
    item = {"id": "A", "text": "x", "entities": [
        {"type": "SYMPTOM", "text": "tiêu chảy", "current_status": "đã khỏi"}]}
    row = evaluator.score_item(item, [mention("tiêu chảy", polarity="absent")], no_judge, flat)
    assert row["matched"] == 1 and row["polarity_total"] == 0


def test_attribute_strict_and_lenient():
    gold = {"type": "SYMPTOM", "text": "đau đầu", "severity": "dữ dội", "location": "bên trái", "time": "sáng nay"}
    m = mention("đau đầu", reported_text="đau đầu bên trái", severity_text="đau dữ dội", onset_text="sáng nay")
    hits = {h["attribute"]: (h["strict"], h["lenient"]) for h in evaluator.attribute_hits(gold, m)}
    assert hits == {"severity": (True, True), "location": (False, True), "time": (True, True)}


def test_out_of_scope_extraction_is_counted():
    item = {"id": "A", "text": "x", "entities": [{"type": "DISEASE", "text": "huyết áp cao"}]}
    row = evaluator.score_item(item, [mention("huyết áp cao")], no_judge, flat)
    assert row["out_of_scope_extractions"] == ["DISEASE:huyết áp cao"] and row["matched"] == 0


def test_negated_recall_needs_an_absent_mention():
    item = {"id": "A", "text": "x", "entities": [
        {"type": "SYMPTOM", "text": "ho", "negation": True},
        {"type": "SYMPTOM", "text": "sổ mũi", "negation": True}]}
    row = evaluator.score_item(item, [mention("cough", name_vi="ho", reported_text="không ho", polarity="absent")],
                               no_judge, flat)
    assert (row["negated_found"], row["negated_total"]) == (1, 2)


def test_tier1_ignores_a_leading_negation_word():
    item = {"id": "A", "text": "x", "entities": [{"type": "SYMPTOM", "text": "sổ mũi", "negation": True}]}
    m = mention("absence of nasal discharge", name_vi="không sổ mũi", reported_text="không sổ mũi", polarity="absent")
    row = evaluator.score_item(item, [m], no_judge, flat)
    assert row["matched"] == 1 and row["negated_found"] == 1
