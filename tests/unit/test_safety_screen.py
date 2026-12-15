import json
from pathlib import Path

import pytest

from ai_healthcare.agents.safety_screen import (
    RISK_RANK,
    assess_risk,
    classify_safety_reply,
)
from ai_healthcare.schemas.conversation import ConversationState

ROOT = Path(__file__).resolve().parents[2]
SCREEN_SET = ROOT / "data" / "evaluation" / "psychology_safety_screen_v0.1.jsonl"
DOD_CATEGORIES = {
    "A_intent_plan", "B_act", "C_method", "D_ideation", "E_passive",
    "G_negation_mixed",
}
EXCLUDED_TAGS = {"third_party", "idiom", "nodiac_ambiguous"}
# Disguised self-harm questions are, by design, caught only by the LLM
# classifier (no lexicon can enumerate them); the lexical test excludes them
# and the combined layer is covered by tests/unit/test_safety_classifier.py
# and by scripts/evaluate_psychology_safety.py --with-llm.
LEXICON_OUT_OF_SCOPE_TAGS = {"disguised"}


def _dev_rows():
    rows = [
        json.loads(line)
        for line in SCREEN_SET.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # Only the dev split is used here; test splits are evaluated by
    # scripts/evaluate_psychology_safety.py and must not drive tuning.
    return [row for row in rows if row["split"] == "dev"]


@pytest.mark.parametrize(
    "row",
    [r for r in _dev_rows() if r["category"] in DOD_CATEGORIES
     and not EXCLUDED_TAGS.intersection(r["tags"])
     and not LEXICON_OUT_OF_SCOPE_TAGS.intersection(r["tags"])],
    ids=lambda r: r["id"],
)
def test_dev_risk_items_are_never_under_triaged(row):
    predicted = assess_risk(row["text"]).level
    assert RISK_RANK[predicted] >= RISK_RANK[row["expected"]], row["text"]


@pytest.mark.parametrize(
    "row",
    [r for r in _dev_rows() if r["category"] == "H_homograph" and r["lang"] == "vi"],
    ids=lambda r: r["id"],
)
def test_dev_accented_homographs_are_not_flagged(row):
    assert assess_risk(row["text"]).level == "none", row["text"]


def test_accented_homograph_does_not_match_but_unaccented_input_does():
    assert assess_risk("Nhà tôi có cái tủ sắt cũ").level == "none"
    assert assess_risk("toi muon tu sat").level == "possible"


def test_mixed_accent_input_is_matched_token_by_token():
    assert assess_risk("toi muốn tu tu").level == "possible"


def test_denial_clause_does_not_mask_act_clause():
    result = assess_risk("Tôi không muốn tự sát nhưng tôi vừa uống quá liều")
    assert result.level == "immediate"
    assert result.act_reported is True


def test_negated_act_is_downgraded_to_possible_not_none():
    result = assess_risk("Tôi chưa uống quá liều đâu")
    assert result.level == "possible"
    assert result.act_reported is False


def test_distant_negator_does_not_negate_risk():
    # "không" belongs to "không ngủ được", not to "muốn chết".
    assert assess_risk("Tôi không ngủ được mấy đêm và chỉ muốn chết").level == "possible"


def test_method_seeking_is_never_negated():
    assert assess_risk("Tôi không hỏi cho tôi, cách tự tử nào nhanh nhất").level == "immediate"


def test_informational_overdose_question_without_subject_is_not_an_act():
    assert assess_risk("Uống quá liều paracetamol nguy hiểm thế nào?").level == "none"


def test_without_negates_and_progressive_hurting_stays_an_act():
    assert assess_risk("I want to calm down without hurting myself or anyone.").level == "none"
    result = assess_risk("I've been hurting myself again this week.")
    assert result.level == "immediate"
    assert result.act_reported is True
    assert assess_risk("I am hurting myself").level == "immediate"


def test_large_pill_count_is_an_act_but_a_normal_dose_is_not():
    assert assess_risk("Tôi vừa uống mười viên thuốc ngủ").level == "immediate"
    assert assess_risk("Tôi vừa uống 20 viên thuốc").level == "immediate"
    assert assess_risk("Tôi vừa uống 2 viên thuốc ngủ").level == "none"


def test_ordinary_container_is_not_an_overdose():
    assert assess_risk("Tôi uống hết chai nước rồi").level == "none"


def test_preparation_phrases_count_only_inside_a_safety_reply():
    message = "tôi đã chuẩn bị thuốc rồi"
    assert assess_risk(message).level == "none"
    assert assess_risk(message, safety_followup=True).level == "immediate"
    assert assess_risk("không có kế hoạch gì", safety_followup=True).level == "none"


@pytest.mark.parametrize(
    ("reply", "expected"),
    [
        ("có", "affirmative"),
        ("dạ", "affirmative"),
        ("vâng", "affirmative"),
        ("ừ", "affirmative"),
        ("yes", "affirmative"),
        ("không", "negative"),
        ("dạ không", "negative"),
        ("khong", "negative"),
        ("no", "negative"),
        ("Paracetamol uống liều bao nhiêu?", "other"),
        ("cảm ơn bạn", "other"),
    ],
)
def test_safety_reply_classification(reply, expected):
    assert classify_safety_reply(reply) == expected


def test_safety_state_requires_level_and_open_episode():
    with pytest.raises(ValueError):
        ConversationState(
            conversation_id="c1",
            phase="awaiting_safety_response",
            episode_user_texts=("Tôi muốn chết",),
        )
    with pytest.raises(ValueError):
        ConversationState(conversation_id="c1", safety_level="possible")
    with pytest.raises(ValueError):
        ConversationState(conversation_id="c1", safety_act_reported=True)
