"""Lever E (contract latency_frame_v2_contract_v1): segment selection, the
deterministic repairs, the translation cache and the Medical RAG selection path."""

from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace

import pytest

from ai_healthcare.agents.medical_rag import FRAME_CLOSING, MedicalRAGGenerationError, claim_quotes_verified
from ai_healthcare.agents.segment_selection import (
    HEADING,
    AssembledClaim,
    SegmentTranslator,
    SelectionGeneration,
    TranslationCache,
    assemble,
    cache_key,
    keep_translated,
    self_contained,
    number_segments,
    quotes_for,
    split_segments,
    vietnamese_text,
)
from tests.unit.test_medical_rag import make_agent, make_result, make_task

PAGE = ("Gallstones can block the bile ducts. Call your doctor if you have:\n- fever\n- yellow skin\n"
        "Who is at risk for gallstones?\nWomen are more likely to get gallstones.")
VI = {
    "Gallstones can block the bile ducts.": "Sỏi mật có thể làm tắc ống mật.",
    "Call your doctor if you have:": "Hãy gọi bác sĩ nếu bạn có:",
    "- fever": "- sốt",
    "- yellow skin": "- vàng da",
    "Women are more likely to get gallstones.": "Phụ nữ dễ bị sỏi mật hơn.",
}


def _evidence(text=PAGE, evidence_id="E1"):
    return SimpleNamespace(evidence_id=evidence_id, excerpt=text, title="Gallstones", section_title=None)


def _gen(*claims, status="answered"):
    return SelectionGeneration.model_validate(
        {"status": status, "claims": [{"section": s, "segments": list(n)} for s, n in claims]})


class FakeCache:
    def __init__(self, table):
        self.table = table

    def lookup(self, segment):
        if segment not in self.table:
            return False, None
        return True, self.table[segment]


class FakeLive:
    def __init__(self):
        self.calls = []

    def translate(self, text):
        self.calls.append(text)
        return SimpleNamespace(text="bản dịch trực tiếp")


def test_segments_are_numbered_across_items_with_list_structure():
    numbered = number_segments([_evidence(), _evidence("Rest helps. Drink water.", "E2")])
    segs = numbered.segments
    assert [segs[n].text for n in (1, 2, 3)] == ["Gallstones can block the bile ducts.",
                                                "Call your doctor if you have:", "- fever"]
    assert segs[2].lead and segs[3].bullet and segs[3].lead_number == 2 and segs[4].lead_number == 2
    assert segs[7].evidence_id == "E2" and segs[8].text == "Drink water."
    assert numbered.payload[0]["segments"][0] == "1: Gallstones can block the bile ducts."
    assert split_segments("a\n\nOk.  B") == ["Ok."]  # short pieces dropped, like the cache builder


def test_assemble_orders_by_frame_and_repairs_the_selection():
    numbered = number_segments([_evidence()])
    claims = assemble(_gen(("causes", (6,)), ("direct_answer", (1, 99)), ("more_info", (1,)),
                           ("when_to_see_doctor", (3, 4)), ("more_info", (5,)), ("what_to_do", (2,))),
                      numbered)
    assert [(c.section, [s.number for s in c.segments]) for c in claims] == [
        ("direct_answer", [1]),              # unknown number 99 ignored
        ("when_to_see_doctor", [2, 3, 4]),   # lead attached to its items
        ("causes", [6]),
    ]                                        # repeat of 1, question heading 5, lone lead 2: dropped


def test_quotes_pass_the_verbatim_check_and_text_joins_the_list():
    numbered = number_segments([_evidence()])
    (claim,) = assemble(_gen(("when_to_see_doctor", (3, 4))), numbered)
    quotes = quotes_for(claim)
    assert quotes == ("Call your doctor if you have: - fever - yellow skin",)
    gen = SimpleNamespace(source_quotes=quotes, evidence_ids=("E1",))
    assert claim_quotes_verified(gen, {"E1": _evidence()}, allow_list_items=True)
    vi = {n: VI[s.text] for n, s in numbered.segments.items() if s.text in VI}
    assert vietnamese_text(claim, vi) == "Hãy gọi bác sĩ nếu bạn có: sốt; vàng da."


def test_keep_translated_drops_untranslated_segments_and_orphan_leads():
    numbered = number_segments([_evidence()])
    (claim,) = assemble(_gen(("when_to_see_doctor", (2, 3, 4))), numbered)
    kept = keep_translated(claim, {2: "Hãy gọi bác sĩ nếu bạn có:", 4: "- vàng da"})
    assert [s.number for s in kept.segments] == [2, 4]
    assert keep_translated(claim, {2: "Hãy gọi bác sĩ nếu bạn có:"}) is None


def test_segment_translator_uses_cache_then_live_but_never_retries_a_failure():
    numbered = number_segments([_evidence()])
    live = FakeLive()
    table = {"Gallstones can block the bile ducts.": "Sỏi mật có thể làm tắc ống mật.", "- fever": None}
    translator = SegmentTranslator(FakeCache(table), live=live)
    out = translator.translate([numbered.segments[n] for n in (1, 3, 6)])
    assert out == {1: "Sỏi mật có thể làm tắc ống mật.", 6: "bản dịch trực tiếp"}
    assert live.calls == ["Women are more likely to get gallstones."]
    assert translator.last_counts == {"cache_hit": 1, "cache_failed": 1, "live": 1, "live_failed": 0}


def test_translation_cache_reads_the_builder_table(tmp_path):
    path = tmp_path / "cache.sqlite3"
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE segment (key TEXT PRIMARY KEY, en TEXT, vi TEXT, status TEXT)")
    db.execute("INSERT INTO segment VALUES (?,?,?,?)", (cache_key("- fever"), "- fever", "- sốt", "ok"))
    db.execute("INSERT INTO segment VALUES (?,?,?,?)", (cache_key("CAD"), "CAD", None, "failed"))
    db.commit()
    db.close()
    cache = TranslationCache(path)
    assert cache.lookup("- fever") == (True, "- sốt")
    assert cache.lookup("CAD") == (True, None)
    assert cache.lookup("unknown") == (False, None)
    cache.close()
    with pytest.raises(FileNotFoundError):
        TranslationCache(tmp_path / "missing.sqlite3")


def test_schema_accepts_integers_only():
    with pytest.raises(ValueError):
        SelectionGeneration.model_validate({"status": "answered",
                                            "claims": [{"section": "causes", "segments": ["S1: text"]}]})


# --- Medical RAG selection path -------------------------------------------

def _rag(output, table=VI, **kwargs):
    agent, provider, _ = make_agent(json.dumps(output), results=[make_result(content=PAGE)],
                                    segment_translator=SegmentTranslator(FakeCache(table)),
                                    require_quotes=True, allow_list_quotes=True, answer_frame=True, **kwargs)
    return agent, provider


def test_selection_path_shows_cached_translations_in_frame_order():
    agent, provider = _rag({"status": "answered", "reason": None, "claims": [
        {"section": "causes", "segments": [6]},
        {"section": "direct_answer", "segments": [1]},
        {"section": "when_to_see_doctor", "segments": [3, 4]}]})
    out = agent.execute(make_task(), {"user_message": "Sỏi mật có nguy hiểm không?"})
    assert out.status == "answered"
    assert [c.section for c in out.claims] == [HEADING["direct_answer"], HEADING["when_to_see_doctor"],
                                               HEADING["causes"]]
    assert out.claims[0].text == "Sỏi mật có thể làm tắc ống mật."
    assert out.claims[1].text == "Hãy gọi bác sĩ nếu bạn có: sốt; vàng da."
    assert out.claims[1].english_text == "Call your doctor if you have: - fever - yellow skin"
    assert out.opening is None and out.closing_note == FRAME_CLOSING
    payload = json.loads(provider.calls[0][1])
    assert payload["retrieved_evidence"][0]["segments"][0] == "1: Gallstones can block the bile ducts."
    assert "segments" in json.dumps(provider.calls[0][2])  # selection schema, not the quote schema


def test_selection_path_drops_a_claim_without_translation_and_abstains_when_nothing_remains():
    agent, _ = _rag({"status": "answered", "reason": None,
                     "claims": [{"section": "direct_answer", "segments": [6]}]}, table={})
    out = agent.execute(make_task(), {"user_message": "Ai dễ bị sỏi mật?"})
    assert out.status == "insufficient_evidence"
    assert agent.last_audit.get("translation_failed") == 1


def test_selection_path_keeps_the_number_guard():
    page = "Adults need 7 hours of sleep."
    agent, _, _ = make_agent(json.dumps({"status": "answered", "reason": None,
                                         "claims": [{"section": "direct_answer", "segments": [1]}]}),
                             results=[make_result(content=page)], require_quotes=True,
                             segment_translator=SegmentTranslator(FakeCache({page: "Người lớn cần ngủ 9 giờ."})))
    out = agent.execute(make_task(), {"user_message": "Cần ngủ bao lâu?"})
    assert out.status == "insufficient_evidence"


def test_selection_path_abstains_and_rejects_invalid_json():
    agent, _ = _rag({"status": "insufficient_evidence", "reason": "khác chủ đề", "claims": []})
    assert agent.execute(make_task(), {"user_message": "Sỏi thận là gì?"}).status == "insufficient_evidence"
    agent, _ = _rag({"status": "answered", "claims": [{"section": "causes", "segments": ["x"]}]})
    with pytest.raises(MedicalRAGGenerationError):
        agent.execute(make_task(), {"user_message": "Sỏi mật là gì?"})


def test_assembled_claim_is_a_plain_value():
    assert AssembledClaim("causes", ()) == AssembledClaim("causes", ())


def test_a_sentence_referring_back_gets_the_sentence_before_it():
    page = "Smoking harms the heart. As a result, the arteries narrow. Who smokes?\nThis is common."
    numbered = number_segments([_evidence(page)])
    claims = assemble(_gen(("direct_answer", (2,)), ("more_info", (4,))), numbered)
    assert [[s.number for s in c.segments] for c in claims] == [[1, 2], [4]]  # never a question heading


def test_when_to_see_doctor_needs_a_care_instruction():
    page = ("Doctors diagnose gallstones with blood tests. Call your doctor if the pain lasts. "
            "Get medical help right away if you have a fever. Also called: Cholelithiasis")
    numbered = number_segments([_evidence(page)])
    claims = assemble(_gen(("when_to_see_doctor", (1,)), ("when_to_see_doctor", (2,)),
                           ("when_to_see_doctor", (3,)), ("causes", (4,))), numbered)
    assert [(c.section, c.segments[0].number) for c in claims] == [
        ("when_to_see_doctor", 2), ("when_to_see_doctor", 3), ("more_info", 1)]


# --- B1: shown claims are self-contained (2026-12-19) -----------------------

ABDOMEN = ("Your abdomen extends from below your chest to your groin. Some people call it the stomach, "
           "but your abdomen contains many other important organs. Pain in the abdomen can come from "
           "any one of them. The pain may start somewhere else, such as your chest.")
ABDOMEN_VI = {
    2: "Một số người gọi đó là dạ dày, nhưng bụng của bạn chứa nhiều cơ quan quan trọng khác.",
    3: "Cơn đau ở vùng bụng có thể xuất phát từ bất kỳ nguyên nhân nào trong số các nguyên nhân đã nêu trên.",
    4: "Cơn đau có thể bắt đầu ở nơi khác, chẳng hạn như ngực.",
}


def test_a_strong_back_reference_gets_its_context_and_such_as_is_not_one():
    numbered = number_segments([_evidence(ABDOMEN)])
    [claim, other] = assemble(_gen(("direct_answer", (3,)), ("more_info", (4,))), numbered)
    assert [s.number for s in claim.segments] == [2, 3]
    assert claim.context_for == ((2, 3),)
    assert [s.number for s in other.segments] == [4]  # "such as" is no back-reference


def test_the_abdominal_pain_claim_is_dropped_with_its_context():
    """The live failure of 2026-12-18: "them" (organs) became "các nguyên nhân đã nêu trên"."""
    numbered = number_segments([_evidence(ABDOMEN)])
    [claim, _] = assemble(_gen(("direct_answer", (3,)), ("more_info", (4,))), numbered)
    kept, removed = self_contained(claim, ABDOMEN_VI)
    assert kept is None and removed == 2


def test_context_chosen_by_the_model_stays_when_the_dependent_is_dropped():
    numbered = number_segments([_evidence(ABDOMEN)])
    [claim, _] = assemble(_gen(("direct_answer", (2, 3)), ("more_info", (4,))), numbered)
    assert claim.context_for == ()
    kept, removed = self_contained(claim, ABDOMEN_VI)
    assert [s.number for s in kept.segments] == [2] and removed == 1


def test_a_strong_back_reference_without_context_is_dropped():
    page = "- fever\nThese signs need care. Wash your hands."
    numbered = number_segments([_evidence(page)])
    claims = assemble(_gen(("what_to_do", (2,)), ("what_to_do", (3,))), numbered)
    assert [[s.text for s in c.segments] for c in claims] == [["Wash your hands."]]


def test_weak_openers_keep_today_behaviour_without_context():
    numbered = number_segments([_evidence("It is caused by a virus.")])
    [claim] = assemble(_gen(("causes", (1,))), numbered)
    assert [s.number for s in claim.segments] == [1]


def test_forward_reference_is_kept_only_as_a_lead_with_items():
    page = "Here are some tips:\n- drink water\n- rest\nThe following tests may help."
    numbered = number_segments([_evidence(page)])
    vi = {1: "Dưới đây là một số mẹo:", 2: "- uống nước", 3: "- nghỉ ngơi",
          4: "Các xét nghiệm sau đây có thể giúp ích."}
    [lead_claim, orphan] = assemble(_gen(("what_to_do", (2, 3)), ("more_info", (4,))), numbered)
    assert self_contained(lead_claim, vi) == (lead_claim, 0)
    assert self_contained(orphan, vi) == (None, 1)


@pytest.mark.parametrize("vi_text, dropped", [
    ("Kính có thể giúp một số vấn đề nêu trên.", True),
    ("Hãy làm theo các bước được liệt kê ở trên.", True),
    ("Thoa kem ở trên da hai lần mỗi ngày.", False),  # "on the skin", not a reference
    ("Nốt ban nổi lên trên bề mặt da.", False),
])
def test_vietnamese_back_markers(vi_text, dropped):
    numbered = number_segments([_evidence("Use the cream twice a day.")])
    [claim] = assemble(_gen(("what_to_do", (1,))), numbered)
    kept, _ = self_contained(claim, {1: vi_text})
    assert (kept is None) is dropped
