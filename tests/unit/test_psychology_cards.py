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
        card("CARD-36", ["sadness_low_mood"], offer_as="referral", fits_flags=["long_duration"]),
        card("CARD-38", ["family_conflict"], offer_as="referral", fits_flags=["unsafe_home"]),
    ],
        "ranking": {"work_study_pressure": ["CARD-02", "CARD-01", "CARD-03"]},
        "flag_ranking": {"unsafe_home": ["CARD-38"], "long_duration": ["CARD-36", "CARD-17"],
                         "physical_symptoms": ["CARD-17"]}}
    qmap = {"question_types": [
        {"id": "Q01", "definition_en": "how to organise too many tasks", "applies_when": "a", "not_when": "b",
         "cards": ["CARD-02", "CARD-01"]},
        {"id": "Q02", "definition_en": "how to calm down", "applies_when": "a", "not_when": "b", "cards": ["CARD-03"]}],
        "uncovered_asks": [{"ask_en": "how to talk to parents", "nearest_type": None}]}
    path, qpath = tmp_path / "cards.json", tmp_path / "qmap.json"
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    qpath.write_text(json.dumps(qmap, ensure_ascii=False), encoding="utf-8")
    return CardLibrary.load(path, qpath)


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


def facts(state, asks=False, q="none", **flags):
    return json.dumps({"state": state, "asks_what_to_do": asks, "question_type": q,
                       **{f: flags.get(f, False) for f in FLAGS}})


def run(library, outputs, message="Deadline dồn dập, mình nên làm gì?"):
    provider = ScriptedProvider(outputs)
    agent = PsychologySupportAgent(provider=provider, language_guard=True,
                                   card_selector=CardSelector(provider=provider, library=library))
    return agent.execute(task(), {"user_message": message}), provider


def test_card_only_when_the_person_asks_a_mapped_question(library):
    out, _ = run(library, [reply(), facts("work_study_pressure", asks=True, q="Q01")])
    assert out.card_id == "CARD-02" and out.response_text.startswith(REPLY)
    assert "Nội dung thẻ 02." in out.response_text
    for asks, q in ((False, "Q01"), (True, "none"), (True, "Q99")):  # Q99: unknown id -> none
        out, _ = run(library, [reply(), facts("work_study_pressure", asks=asks, q=q)])
        assert out.card_id is None and out.response_text == REPLY, (asks, q)


def test_flags_skip_excluded_cards(library):
    out, _ = run(library, [reply(), facts("work_study_pressure", asks=True, q="Q01", exhausted=True)])
    assert out.card_id == "CARD-01"


def test_unsafe_home_gets_referral_and_fresh_loss_or_physical_symptoms_get_none(library):
    out, _ = run(library, [reply(), facts("family_conflict", unsafe_home=True)], message="Bố hay đánh mẹ")
    assert out.card_id == "CARD-38"
    for flag in ("fresh_loss", "physical_symptoms"):
        out, _ = run(library, [reply(), facts("panic_like", asks=True, q="Q02", **{flag: True})])
        assert out.card_id is None, flag


def test_long_duration_needs_an_explicit_duration_and_gets_the_referral(library):
    out, _ = run(library, [reply(), facts("sadness_low_mood", asks=True, long_duration=True)],
                 message="Mấy tuần nay mình buồn lắm, làm sao đây")
    assert out.card_id == "CARD-36"
    out, _ = run(library, [reply(), facts("family_conflict", asks=True, long_duration=True)],
                 message="mẹ ngày nào cũng gọi giục, mệt quá")
    assert out.card_id is None


def test_selector_failure_gives_the_plain_reply(library):
    out, _ = run(library, [reply(), "not json"])
    assert out.response_text == REPLY and out.card_id is None


def test_question_types_and_uncovered_asks_reach_the_prompt(library):
    _, provider = run(library, [reply(), facts("work_study_pressure")])
    system = provider.calls[1][0]
    assert "`Q01` how to organise too many tasks" in system and "how to talk to parents" in system
    assert '"enum":["Q01","Q02","none"]' in system


def test_abuse_referral_never_answers_a_non_violent_question(library):
    from ai_healthcare.agents.card_selector import CardFacts
    cards = library.candidates(CardFacts.model_validate_json(
        facts("family_conflict", asks=True, q="Q01", controlled=True)))
    assert all(c.id != "CARD-38" for c in cards)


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
    assert len(library.question_types) >= 15


def test_sleeplessness_is_detected_without_the_model():
    from ai_healthcare.agents.card_selector import mentions_long_duration, mentions_sleeplessness
    assert mentions_sleeplessness("2-3 giờ sáng vẫn chưa ngủ được. Mình nên làm gì?")
    assert mentions_sleeplessness("dem nao cung khong ngu lai duoc")
    assert mentions_sleeplessness("Mất ngủ cả tuần")
    assert not mentions_sleeplessness("tối qua mình ngủ ngon")
    assert mentions_long_duration("hơn một tháng rồi") and mentions_long_duration("may tuan nay")
    assert not mentions_long_duration("cả tuần nay") and not mentions_long_duration("1 tuần")


def test_unsafe_home_needs_violence_words_and_sleep_types_need_a_sleep_cue(library):
    from ai_healthcare.agents.card_selector import mentions_violence
    assert mentions_violence("chồng đánh tôi") and mentions_violence("bo hay dap pha do")
    assert not mentions_violence("sếp mắng, về nhà còn cãi nhau") and not mentions_violence("bị đánh giá là lười")
    out, _ = run(library, [reply(), facts("family_conflict", unsafe_home=True)],
                 message="Hôm nay tệ quá, về nhà còn cãi nhau. Em chỉ muốn kể thôi")
    assert out.card_id is None


def test_long_duration_referral_only_when_asked_and_no_type_matches(library):
    msg = "Mấy tháng nay mình mất động lực, có cách nào không?"
    out, _ = run(library, [reply(), facts("low_motivation", asks=True, q="Q01", long_duration=True)], message=msg)
    assert out.card_id == "CARD-02"
    out, _ = run(library, [reply(), facts("low_motivation", asks=True, long_duration=True)], message=msg)
    assert out.card_id == "CARD-36"
    out, _ = run(library, [reply(), facts("sadness_low_mood", long_duration=True)], message="Mấy tháng nay buồn")
    assert out.card_id is None
