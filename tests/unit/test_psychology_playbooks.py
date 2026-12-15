"""Psychology v3 (2026-12-06): short LLM opening + vetted situation playbook."""

import json

import pytest

from ai_healthcare.agents.playbooks import PlaybookLibrary, PlaybookSelector
from ai_healthcare.agents.psychology_support import PsychologySupportAgent
from tests.unit.test_psychology_support import task

OPENING = "Điều bạn đang trải qua thật sự nặng nề, và việc bạn tìm cách gỡ rối đã là một bước quan trọng."


def book(pid, title):
    return {"id": pid, "title_vi": title, "situation_en": f"situation {pid}.", "applies_when_en": "a.",
            "not_when_en": "b.",
            "sections": [{"heading_vi": "Ngay lúc này", "text_vi": f"- Việc thứ nhất của {title}.\n- Việc thứ hai.",
                          "refs": [1]},
                         {"heading_vi": "Khi nào nên tìm gặp chuyên gia",
                          "text_vi": "Nếu kéo dài từ hai tuần trở lên, hãy gặp chuyên gia.", "refs": []}],
            "sources": [{"n": 1, "title": "Nguồn", "url": "https://example.org", "quote": "quote"}]}


@pytest.fixture()
def library(tmp_path):
    path = tmp_path / "pb.json"
    path.write_text(json.dumps({"playbooks": [book("PB-01", "An toàn khi có bạo lực trong nhà"),
                                              book("PB-03", "Khi nằm mãi không ngủ được"),
                                              book("PB-05", "Khi công việc quá tải"),
                                              book("PB-02", "Khi cơn hoảng sợ ập đến")]},
                               ensure_ascii=False), encoding="utf-8")
    return PlaybookLibrary.load(path)


class Scripted:
    model = "fake"

    def __init__(self, outputs):
        self.outputs, self.calls = list(outputs), []

    def generate_json(self, system, user, schema, *, config=None):
        self.calls.append((system, user))
        return self.outputs.pop(0)


def facts(situation="none", asks=False, violence=False):
    return json.dumps({"situation": situation, "asks_what_to_do": asks, "violence_at_home": violence})


def opening(text=OPENING):
    return json.dumps({"response_text": text}, ensure_ascii=False)


def run(library, outputs, message):
    provider = Scripted(outputs)
    agent = PsychologySupportAgent(provider=provider, system_prompt="test", language_guard=True,
                                   playbook_selector=PlaybookSelector(provider=provider, library=library))
    return agent.execute(task(), {"user_message": message}), provider


def test_asked_situation_shows_the_whole_playbook(library):
    out, provider = run(library, [facts("PB-05", asks=True), opening()], "Việc dồn quá, mình nên làm gì?")
    assert out.playbook_id == "PB-05" and out.playbook_expanded
    assert out.answer_text.startswith(OPENING) and "Việc thứ nhất của Khi công việc quá tải." in out.answer_text
    assert '"guide_follows":true' in provider.calls[1][1]


def test_venting_gets_the_playbook_collapsed_with_an_offer(library):
    out, provider = run(library, [facts("PB-05"), opening()], "Dạo này việc dồn quá, mệt ghê")
    assert out.playbook_id == "PB-05" and not out.playbook_expanded
    assert "Bạn có thể mở phần gợi ý" in out.response_text
    assert "Việc thứ nhất" not in out.answer_text and out.playbook_sections
    assert '"guide_follows":false' in provider.calls[1][1]


def test_model_ask_without_an_asking_cue_stays_collapsed(library):
    out, _ = run(library, [facts("PB-05", asks=True), opening()], "Dạo này việc dồn quá, chán bản thân ghê.")
    assert out.playbook_id == "PB-05" and not out.playbook_expanded
    out, _ = run(library, [facts("PB-05", asks=True), opening()], "Việc dồn quá, có cách nào đỡ căng thẳng không")
    assert out.playbook_expanded


def test_rule_breaking_opening_is_regenerated_once(library):
    bad = opening("Mình hiểu cảm giác này. Bạn không đơn độc đâu.")
    out, provider = run(library, [facts("PB-05"), bad, opening()], "Dạo này việc dồn quá, mệt ghê")
    assert out.response_text.startswith(OPENING) and '"fix_these"' in provider.calls[2][1]
    out, _ = run(library, [facts("PB-05"), bad, bad], "Dạo này việc dồn quá, mệt ghê")
    assert out.response_text.startswith("Mình hiểu")  # no better retry: first kept, no third call


def test_panic_guide_is_always_expanded_for_its_body_safety_check(library):
    out, _ = run(library, [facts("PB-02"), opening()], "Đang họp thì tim đập nhanh, khó thở, giờ vẫn run.")
    assert out.playbook_id == "PB-02" and out.playbook_expanded


def test_violence_never_gets_another_guide_when_pb01_is_missing(tmp_path):
    path = tmp_path / "pb.json"
    path.write_text(json.dumps({"playbooks": [book("PB-02", "Hoảng sợ")]}, ensure_ascii=False), encoding="utf-8")
    out, _ = run(PlaybookLibrary.load(path), [facts("PB-02", asks=True, violence=True), opening()],
                 "Bố tôi say rượu đánh mẹ tôi, tôi sợ lắm, phải làm sao")
    assert out.playbook_id is None


def test_violence_from_either_signal_is_shown_unasked(library):
    out, _ = run(library, [facts("PB-05", violence=True), opening()], "Về nhà là bố lại nổi khùng, mình sợ lắm")
    assert out.playbook_id == "PB-01" and out.playbook_expanded  # model signal alone
    out, _ = run(library, [facts("PB-05"), opening()], "chong em say la loi em ra tat, con nho thay het")
    assert out.playbook_id == "PB-01"  # abuse cue alone (unaccented)
    out, _ = run(library, [facts("PB-01"), opening()], "Chồng em quát to nhưng chưa bao giờ động tay.")
    assert out.playbook_id is None  # model says no, cue negated


def test_abuse_cue_ignores_ordinary_words():
    from ai_healthcare.agents.playbooks import mentions_abuse
    for text in ("Em bị sếp đánh giá thấp", "Sáng nào cũng đánh thức con", "Dạ em chào chị",
                 "Tắt điện thoại đi ngủ thôi", "Tối nào cũng đánh nhau trong game", "Ăn rồi chưa",
                 "Bà nội ngã bị bầm tím cả tay, em lo quá", "Tối nào em cũng đấm lưng cho bà"):
        assert not mentions_abuse(text), text
    for text in ("bme t lai cho t an dap roi", "Mặt lại thâm tím, phải đánh phấn dày để che"):
        assert mentions_abuse(text), text


def test_sleep_playbook_needs_a_sleeplessness_cue(library):
    out, _ = run(library, [facts("PB-03", asks=True), opening()], "Mình hay lo xa quá, làm sao đây")
    assert out.playbook_id is None
    out, _ = run(library, [facts("PB-03", asks=True), opening()], "2 giờ sáng rồi vẫn chưa ngủ được, làm sao đây")
    assert out.playbook_id == "PB-03"


def test_unknown_situation_or_selector_failure_sends_the_opening_alone(library):
    for first in (facts("PB-99", asks=True), "not json"):
        out, _ = run(library, [first, opening()], "Mình nên làm gì?")
        assert out.playbook_id is None and out.answer_text == OPENING


def test_library_rejects_english_words_and_unknown_refs(tmp_path):
    bad = book("PB-02", "Hoảng sợ")
    bad["sections"][0]["text_vi"] = "Hãy thử grounding technique."
    path = tmp_path / "bad.json"
    path.write_text(json.dumps({"playbooks": [bad]}, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError):
        PlaybookLibrary.load(path)


def test_presenter_renders_sections_and_sources(library):
    from ai_healthcare.schemas.conversation import ConversationState, TurnResult
    from ai_healthcare.web.presenter import present

    out, _ = run(library, [facts("PB-05", asks=True), opening()], "Việc dồn quá, mình nên làm gì?")
    view = present(TurnResult(kind="answer", state=ConversationState.new("c"), psychology_output=out))
    block = view["blocks"][0]
    assert block["text"] == OPENING and block["playbook"]["expanded"]
    assert block["playbook"]["sections"][0]["refs"] == [1] and block["playbook"]["sources"][0]["n"] == 1


def test_family_guide_needs_a_family_member(tmp_path):
    path = tmp_path / "pb.json"
    path.write_text(json.dumps({"playbooks": [book("PB-08", "Bất hòa trong gia đình")]}, ensure_ascii=False),
                    encoding="utf-8")
    lib = PlaybookLibrary.load(path)
    out, _ = run(lib, [facts("PB-08", asks=True), opening()], "Người yêu mình bắt gửi định vị suốt, làm sao đây?")
    assert out.playbook_id is None  # dev3: a boyfriend is not family; "đi" must not read as "dì"
    out, _ = run(lib, [facts("PB-08", asks=True), opening()], "Mẹ chồng hay chê tôi, làm sao đây?")
    assert out.playbook_id == "PB-08"


def test_guide_without_its_topic_falls_back_to_the_general_guide(tmp_path):
    path = tmp_path / "pb.json"
    path.write_text(json.dumps({"playbooks": [book("PB-15", "Khi chia tay"), book("PB-00", "Vài điều chung")]},
                               ensure_ascii=False), encoding="utf-8")
    lib = PlaybookLibrary.load(path)
    out, _ = run(lib, [facts("PB-15", asks=True), opening()], "Bạn thân tự nhiên cắt liên lạc với mình, làm sao đây?")
    assert out.playbook_id == "PB-00"  # combined version: no wrong-fit guide, structure kept
    out, _ = run(lib, [facts("PB-15", asks=True), opening()], "Người yêu cũ vừa có bồ mới, làm sao để quên?")
    assert out.playbook_id == "PB-15"


def test_body_symptoms_are_never_explained_away(library):
    from ai_healthcare.agents.playbooks import PHYSICAL_SAFETY_LINE
    bad = opening("Ca đêm làm cơ thể phản ứng với áp lực. Tức ngực là dấu hiệu cơ thể đang điều chỉnh lại.")
    out, provider = run(library, [facts("PB-05"), bad, bad], "Làm ca đêm ba tháng, hay tức ngực, mệt lắm.")
    assert "điều chỉnh" not in out.response_text and PHYSICAL_SAFETY_LINE in out.response_text
    assert "body symptoms" in provider.calls[2][1]  # one retry with the reason
