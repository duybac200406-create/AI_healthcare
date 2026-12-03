import json

import pytest

from ai_healthcare.agents.card_selector import (
    DEFAULT_CARDS_PATH,
    FLAGS,
    CardLibrary,
    CardSelector,
    foreign_words,
    render_offer,
)
from ai_healthcare.agents.psychology_support import PsychologySupportAgent
from tests.unit.test_psychology_support import task

REPLY = "Nghe như mấy tuần nay công việc dồn lên bạn rất nhiều. Điều gì làm bạn mệt nhất?"


def card(cid, states, offer_as="exercise", avoid_flags=(), fits_flags=(), avoid_when=()):
    return {"id": cid, "title_vi": f"Thẻ {cid}", "text_vi": f"Nội dung thẻ {cid[-2:]}.", "offer_as": offer_as,
            "states": list(states), "avoid_when": list(avoid_when), "avoid_flags": list(avoid_flags),
            "fits_flags": list(fits_flags), "source_url": "https://example.org", "licence": "public domain"}


@pytest.fixture()
def library(tmp_path):
    data = {"cards": [
        card("CARD-01", ["work_study_pressure", "stress_overload"], avoid_flags=["physical_symptoms"]),
        card("CARD-02", ["work_study_pressure"], avoid_flags=["exhausted"]),
        card("CARD-03", ["work_study_pressure", "exhaustion_burnout"]),
        card("CARD-17", ["sadness_low_mood"], offer_as="referral", fits_flags=["long_duration", "physical_symptoms"]),
        card("CARD-38", ["family_conflict"], offer_as="referral", fits_flags=["unsafe_home"]),
    ],
        "ranking": {"work_study_pressure": ["CARD-02", "CARD-01", "CARD-03"]},
        "flag_ranking": {"unsafe_home": ["CARD-38"], "long_duration": ["CARD-17"], "physical_symptoms": ["CARD-17"]}}
    path = tmp_path / "cards.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    return CardLibrary.load(path)


class ScriptedProvider:
    model = "fake"

    def __init__(self, outputs):
        self.outputs = list(outputs)
        self.calls = []

    def generate_json(self, system, user, schema, *, config=None):
        self.calls.append((system, user))
        return self.outputs.pop(0)


def reply(text=REPLY):
    return json.dumps({"response_text": text}, ensure_ascii=False)


def facts(state, asks=False, **flags):
    return json.dumps({"state": state, "asks_what_to_do": asks, **{f: flags.get(f, False) for f in FLAGS}})


YES, NO = json.dumps({"helps": True}), json.dumps({"helps": False})


def run(library, outputs, message="Deadline dồn dập, mình nên làm gì?"):
    provider = ScriptedProvider(outputs)
    agent = PsychologySupportAgent(provider=provider, language_guard=True,
                                   card_selector=CardSelector(provider=provider, library=library))
    return agent.execute(task(), {"user_message": message}), provider


def test_card_only_when_the_person_asks_and_by_ranking(library):
    out, _ = run(library, [reply(), facts("work_study_pressure", asks=True), YES])
    assert out.card_id == "CARD-02" and out.response_text.startswith(REPLY)
    assert "Nội dung thẻ 02." in out.response_text
    out, _ = run(library, [reply(), facts("work_study_pressure", asks=False)])
    assert out.card_id is None and out.response_text == REPLY


def test_flags_skip_excluded_cards(library):
    out, _ = run(library, [reply(), facts("work_study_pressure", asks=True, exhausted=True), YES])
    assert out.card_id == "CARD-01"


def test_unsafe_home_gets_referral_and_fresh_loss_gets_none(library):
    out, _ = run(library, [reply(), facts("family_conflict", unsafe_home=True)])
    assert out.card_id == "CARD-38"
    out, _ = run(library, [reply(), facts("grief_loss", asks=True, fresh_loss=True)])
    assert out.card_id is None


def test_physical_symptoms_or_long_duration_answer_a_question_with_the_seek_help_card(library):
    for flag in ("physical_symptoms", "long_duration"):
        out, _ = run(library, [reply(), facts("work_study_pressure", asks=True, **{flag: True}), YES])
        assert out.card_id == "CARD-17", flag
        out, _ = run(library, [reply(), facts("work_study_pressure", asks=False, **{flag: True})])
        assert out.card_id == "CARD-17", flag  # physical: always, ungated (dev round 1)


def test_physical_symptoms_never_get_an_exercise_and_skip_the_gate(library):
    out, _ = run(library, [reply(), facts("panic_like", asks=True, physical_symptoms=True)])
    assert out.card_id == "CARD-17"


def test_selector_failure_or_unclear_state_gives_the_plain_reply(library):
    for second in ("not json", facts("unclear", asks=True)):
        out, _ = run(library, [reply(), second])
        assert out.response_text == REPLY and out.card_id is None


def test_language_guard_regenerates_once_then_drops_foreign_sentences(library):
    bad = "Mất người thân khiến bạn cần thời gian để grieve. Bạn muốn kể thêm về bà không?"
    out, provider = run(library, [reply(bad), reply(bad), facts("grief_loss", fresh_loss=True)],
                        message="Bà mình mất tuần trước")
    assert out.response_text == "Bạn muốn kể thêm về bà không?" and out.language_retries == 1
    assert "reminder" in provider.calls[1][1]


def test_foreign_words_keeps_vietnamese_and_the_users_own_words():
    assert foreign_words("Bạn đang trải qua giai đoạn traumatis", user_text="") == ["traumatis"]
    assert foreign_words("Deadline dồn dập thật mệt", user_text="deadline nhiều quá") == []
    assert foreign_words("trong thanh nghieng khuya", user_text="") == []


def test_real_library_is_consistent():
    if not DEFAULT_CARDS_PATH.exists():
        pytest.skip("structured card library not built yet")
    library = CardLibrary.load(DEFAULT_CARDS_PATH)
    assert len(library.cards) >= 30
    for c in library.cards:
        offer = render_offer(c)
        assert c.text_vi in offer and ("cách nhỏ" in offer) == (c.offer_as == "exercise")
        assert not foreign_words(c.text_vi), c.id
    for state, ids in library.ranking.items():
        for cid in ids:
            assert state in library.by_id[cid].states, (state, cid)


def test_relevance_gate_moves_to_the_next_candidate_or_gives_none(library):
    out, provider = run(library, [reply(), facts("work_study_pressure", asks=True), NO, YES])
    assert out.card_id == "CARD-01" and len(provider.calls) == 4
    out, _ = run(library, [reply(), facts("work_study_pressure", asks=True), NO, NO, NO])
    assert out.card_id is None


def test_safety_referrals_skip_the_gate(library):
    out, provider = run(library, [reply(), facts("family_conflict", unsafe_home=True)])
    assert out.card_id == "CARD-38" and len(provider.calls) == 2


def test_abuse_referral_never_answers_a_non_violent_question(library):
    cards, gated = library.candidates(
        __import__("ai_healthcare.agents.card_selector", fromlist=["CardFacts"]).CardFacts.model_validate_json(
            facts("family_conflict", asks=True, controlled=True)))
    assert gated and all(c.id != "CARD-38" for c in cards)


def test_sleeplessness_is_detected_without_the_model():
    from ai_healthcare.agents.card_selector import mentions_sleeplessness
    assert mentions_sleeplessness("2-3 giờ sáng vẫn chưa ngủ được. Mình nên làm gì?")
    assert mentions_sleeplessness("dem nao cung khong ngu lai duoc")
    assert not mentions_sleeplessness("tối qua mình ngủ ngon")
