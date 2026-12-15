"""Symptom lexicon and anchoring (contract data/evaluation/symptom_lexicon_contract_v1.json)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from ai_healthcare.retrieval.query_translation import TranslatingRetriever
from ai_healthcare.retrieval.symptom_anchor import SymptomAnchoredRetriever
from ai_healthcare.services.symptom_lexicon import LexiconEntry, SymptomLexicon


def _lexicon() -> SymptomLexicon:
    rows = {
        ("đau", "đầu"): "Headache", ("nhức", "đầu"): "Headache",
        ("đau", "đầu", "gối"): "Knee Injuries and Disorders",
        ("ù", "tai"): "Tinnitus", ("sốt",): "Fever", ("ho",): "Cough",
        ("đau", "bụng"): "Abdominal Pain",
    }
    return SymptomLexicon({k: (LexiconEntry(english=v.lower(), document_id=f"doc_{v}", title=v),)
                           for k, v in rows.items()})


@pytest.fixture(scope="module")
def real() -> SymptomLexicon:
    return SymptomLexicon.load()


def titles(lexicon: SymptomLexicon, text: str) -> list[str]:
    return [m.entry.title for m in lexicon.anchors(text)]


def test_longest_match_wins():
    assert titles(_lexicon(), "Tôi bị đau đầu gối khi leo cầu thang") == ["Knee Injuries and Disorders"]
    assert titles(_lexicon(), "Tôi bị đau đầu từ sáng") == ["Headache"]


def test_negation_within_two_words_in_the_same_clause():
    lex = _lexicon()
    assert titles(lex, "Mình ho nhiều nhưng không sốt") == ["Cough"]
    assert titles(lex, "không bị sốt, hết đau đầu rồi") == []
    assert titles(lex, "không biết có phải sốt không") == ["Fever"]  # 'không' is 3 words before
    assert titles(lex, "Tôi không ăn được. Sốt từ tối qua") == ["Fever"]  # new clause


def test_one_word_per_document_and_reading_order():
    assert titles(_lexicon(), "ù tai, đau bụng, lại ù tai") == ["Tinnitus", "Abdominal Pain"]


def test_whole_words_only():
    assert titles(_lexicon(), "hoa mắt") == []  # 'ho' must not match inside 'hoa'


def test_real_lexicon_core_complaints(real):
    assert titles(real, "Mấy hôm nay tôi bị ù tai") == ["Tinnitus"]
    assert titles(real, "đau bụng âm ỉ quanh rốn từ tối qua") == ["Abdominal Pain"]
    assert "Nausea and Vomiting" in titles(real, "buồn nôn cả ngày")
    assert titles(real, "ê buốt răng khi uống nước lạnh") == ["Tooth Disorders"]


def test_old_and_new_tone_placement_match_the_same_entry(real):
    assert titles(real, "bé bị thuỷ đậu") == titles(real, "bé bị thủy đậu") == ["Chickenpox"]


def test_real_lexicon_ambiguous_one_word_terms_do_not_anchor(real):
    for text in ("mô tả triệu chứng", "lao động nặng", "đau", "mệt", "có thai không"):
        assert titles(real, text) == [], text


def test_real_lexicon_excluded_aliases(real):
    assert "Bell's Palsy" not in titles(real, "bị méo miệng")
    assert "Dementia" not in titles(real, "dạo này hay quên")


def _hit(doc: str, chunk: int, score: float):
    return SimpleNamespace(document_id=doc, chunk_id=f"{doc}_{chunk}", chunk_index=chunk, score=score, title=doc)


class _Inner:
    def __init__(self, hits, english="english query"):
        self.hits, self.calls, self.last_english_query, self.english = hits, [], None, english

    def retrieve(self, query, **kwargs):
        self.calls.append((query, kwargs))
        self.last_english_query = self.english + (f"\n{kwargs['english_terms']}" if kwargs.get("english_terms") else "")
        return self.hits


class _Search:
    def __init__(self, by_doc):
        self.by_doc, self.queries = by_doc, []

    def retrieve(self, query, *, top_k, filters, score_threshold):
        self.queries.append(query)
        if filters is None:  # plain search on the user's words (key None)
            return self.by_doc.get(None, [])[:top_k]
        return self.by_doc.get(filters.document_ids[0], [])[:top_k]


def test_no_match_is_the_inner_retriever_unchanged():
    inner = _Inner([_hit("doc_X", 0, 0.7)])
    r = SymptomAnchoredRetriever(inner, search=_Search({}), lexicon=_lexicon())
    assert r.retrieve("Bệnh gút là gì?", top_k=5) == tuple(inner.hits)
    assert "english_terms" not in inner.calls[0][1]
    assert r.last_anchor is None


def test_anchor_replaces_a_neighbouring_document_and_keeps_reading_order():
    inner = _Inner([])  # below the threshold: the normal search found nothing
    search = _Search({"doc_Tinnitus": [_hit("doc_Tinnitus", 3, 0.55), _hit("doc_Tinnitus", 0, 0.60)]})
    r = SymptomAnchoredRetriever(inner, search=search, lexicon=_lexicon(), expand_chunks=8)
    out = r.retrieve("Mấy hôm nay tôi bị ù tai", top_k=5, score_threshold=0.62)
    assert [h.chunk_index for h in out] == [0, 3]
    assert inner.calls[0][1]["english_terms"] == "Symptoms: tinnitus"
    # Anchor search with the terms, then the plain search on the user's words (2026-12-15).
    assert search.queries == ["english query\nSymptoms: tinnitus", "english query"]
    assert r.last_anchor == "doc_Tinnitus"


def test_anchor_below_min_score_keeps_the_normal_result():
    inner = _Inner([_hit("doc_Other", 0, 0.7)])
    search = _Search({"doc_Tinnitus": [_hit("doc_Tinnitus", 0, 0.40)]})
    r = SymptomAnchoredRetriever(inner, search=search, lexicon=_lexicon())
    assert r.retrieve("ù tai", top_k=5) == tuple(inner.hits)
    assert r.last_anchor is None


def test_highest_scoring_anchor_wins_and_other_hits_follow_the_limit():
    inner = _Inner([_hit("doc_Other", 0, 0.64), _hit("doc_Other", 1, 0.63)])
    search = _Search({"doc_Fever": [_hit("doc_Fever", 0, 0.50)],
                      "doc_Cough": [_hit("doc_Cough", 2, 0.66), _hit("doc_Cough", 1, 0.58)]})
    r = SymptomAnchoredRetriever(inner, search=search, lexicon=_lexicon(), max_other_hits=1)
    out = r.retrieve("sốt và ho", top_k=5)
    assert [(h.document_id, h.chunk_index) for h in out] == [("doc_Cough", 1), ("doc_Cough", 2), ("doc_Other", 0)]


def test_with_several_symptoms_a_page_above_threshold_is_kept_unless_an_anchor_scores_higher():
    inner = _Inner([_hit("doc_Dengue", 0, 0.70)])
    lower = _Search({"doc_Fever": [_hit("doc_Fever", 0, 0.60)], "doc_Cough": [_hit("doc_Cough", 0, 0.55)]})
    assert SymptomAnchoredRetriever(inner, search=lower, lexicon=_lexicon()).retrieve("sốt và ho", top_k=5) == tuple(inner.hits)
    higher = _Search({"doc_Fever": [_hit("doc_Fever", 0, 0.75)], "doc_Cough": [_hit("doc_Cough", 0, 0.55)]})
    out = SymptomAnchoredRetriever(inner, search=higher, lexicon=_lexicon()).retrieve("sốt và ho", top_k=5)
    assert [h.document_id for h in out] == ["doc_Fever"]


def test_with_one_named_symptom_its_page_wins_over_a_higher_normal_hit():
    inner = _Inner([_hit("doc_Other", 0, 0.70)])
    search = _Search({"doc_Fever": [_hit("doc_Fever", 0, 0.60)]})
    out = SymptomAnchoredRetriever(inner, search=search, lexicon=_lexicon()).retrieve("sốt", top_k=5)
    assert [h.document_id for h in out] == ["doc_Fever"]


def test_real_lexicon_dengue_is_not_split_into_fever_and_bleeding(real):
    assert titles(real, "Sốt xuất huyết có những triệu chứng gì") == ["Dengue"]


def test_anchor_already_expanded_by_the_normal_search_is_kept():
    inner = _Inner([_hit("doc_Headache", 0, 0.7), _hit("doc_Headache", 1, 0.66)])
    search = _Search({"doc_Headache": [_hit("doc_Headache", 5, 0.71)]})
    r = SymptomAnchoredRetriever(inner, search=search, lexicon=_lexicon())
    assert r.retrieve("đau đầu", top_k=5) == tuple(inner.hits)


class _Translator:
    def __init__(self, result):
        self.result = result

    def translate(self, text):
        return self.result


class _Dense:
    def __init__(self):
        self.queries = []

    def retrieve(self, query, **kwargs):
        self.queries.append(query)
        return ()


def test_translating_retriever_appends_terms_after_translation():
    dense = _Dense()
    t = TranslatingRetriever(dense, _Translator("I have hearing loss"), mode="english")
    t.retrieve("ù tai", english_terms="Symptoms: tinnitus")
    assert dense.queries == ["I have hearing loss\nSymptoms: tinnitus"]
    assert t.last_english_query == "I have hearing loss\nSymptoms: tinnitus"


def test_translating_retriever_without_terms_is_unchanged():
    dense = _Dense()
    t = TranslatingRetriever(dense, _Translator("headache"), mode="english")
    t.retrieve("đau đầu")
    assert dense.queries == ["headache"] and t.last_english_query == "headache"
    t2 = TranslatingRetriever(dense, _Translator(None), mode="english")
    t2.retrieve("đau đầu")
    assert dense.queries[-1] == "đau đầu" and t2.last_english_query is None


def test_a_phrase_that_only_says_what_makes_it_worse_does_not_anchor():
    lex = SymptomLexicon.load()
    titles = [m.entry.title for m in lex.anchors("hai bàn tay lúc nào cũng đổ mồ hôi ướt nhẹp, lo lắng hay thi cử thì càng nhiều")]
    assert titles == ["Sweat"]
    assert [m.entry.title for m in lex.anchors("khi ho thì đau ngực")] == ["Chest Pain"]


def test_lexicon_v2_everyday_phrasing():
    lex = SymptomLexicon.load()
    assert [m.entry.title for m in lex.anchors("Tai tôi cứ kêu ù ù suốt")] == ["Tinnitus"]
    assert [m.entry.title for m in lex.anchors("gội đầu là tóc rụng từng nắm")] == ["Hair Loss"]
    assert "Period Pain" in [m.entry.title for m in lex.anchors("tới ngày đèn đỏ là đau quặn bụng dưới")]


def _care_lexicon() -> SymptomLexicon:
    topic = LexiconEntry(english="pink eye", document_id="doc_mplus_pinkeye", title="Pink Eye")
    care = LexiconEntry(english="pink eye", document_id="doc_selfcare_cdc_pink_eye", title="How to treat pink eye")
    return SymptomLexicon({("đau", "mắt", "đỏ"): (topic, care)})


def test_selfcare_page_above_threshold_wins_over_a_higher_topic_page():
    inner = _Inner([_hit("doc_mplus_pinkeye", 0, 0.73)])
    search = _Search({"doc_mplus_pinkeye": [_hit("doc_mplus_pinkeye", 0, 0.73)],
                      "doc_selfcare_cdc_pink_eye": [_hit("doc_selfcare_cdc_pink_eye", 2, 0.60),
                                                    _hit("doc_selfcare_cdc_pink_eye", 0, 0.65)]})
    r = SymptomAnchoredRetriever(inner, search=search, lexicon=_care_lexicon())
    out = r.retrieve("đau mắt đỏ", top_k=5, score_threshold=0.62)
    assert [h.chunk_id for h in out] == ["doc_selfcare_cdc_pink_eye_0", "doc_selfcare_cdc_pink_eye_2"]
    assert r.last_anchor == "doc_selfcare_cdc_pink_eye"


def test_selfcare_page_below_threshold_does_not_win():
    inner = _Inner([_hit("doc_mplus_pinkeye", 0, 0.73)])
    search = _Search({"doc_mplus_pinkeye": [_hit("doc_mplus_pinkeye", 0, 0.73)],
                      "doc_selfcare_cdc_pink_eye": [_hit("doc_selfcare_cdc_pink_eye", 0, 0.61)]})
    r = SymptomAnchoredRetriever(inner, search=search, lexicon=_care_lexicon())
    assert r.retrieve("đau mắt đỏ", top_k=5, score_threshold=0.62) == tuple(inner.hits)


def _titled(doc: str, chunk: int, score: float, title: str):
    return SimpleNamespace(document_id=doc, chunk_id=f"{doc}_{chunk}", chunk_index=chunk, score=score, title=title)


def test_more_specific_titles():
    # 2026-12-13: "ung thư gan" anchored "ung thư" (Cancer); dense search chose Liver Cancer.
    from ai_healthcare.retrieval.symptom_anchor import more_specific
    assert more_specific("Liver Cancer", "Cancer") and more_specific("Hiatal Hernia", "Hernia")
    assert more_specific("Aplastic Anemia", "Anemia") and more_specific("Fever in Children", "Fevers")
    assert not more_specific("Cancer", "Cancer") and not more_specific("Enlarged Prostate (BPH)", "Urination")
    assert not more_specific("Liver Cancer", "") and not more_specific("", "Cancer")
    # With the query: the added words must be ones the user asked about (web smoke 2026-12-13).
    assert more_specific("Liver Cancer", "Cancer", "What are the signs of liver cancer?")
    assert not more_specific("How to Prevent High Blood Pressure", "High Blood Pressure",
                             "What is hypertension and what should people with high blood pressure monitor?")
    assert more_specific("How to Prevent High Blood Pressure", "High Blood Pressure",
                         "How can I prevent high blood pressure?")
    assert not more_specific("Fever in Kids", "Fever", "How long does a fever last?")
    # Word forms: dev FU-037 "small intestine cancer" vs the page "Intestinal Cancer".
    assert more_specific("Intestinal Cancer", "Cancer", "Information about small intestine cancer")
    assert more_specific("Fever in Children", "Fever", "My child has a fever")
    # Word family by prefix (dev 2026-12-15): "colon cancer" names "Colorectal Cancer".
    assert more_specific("Colorectal Cancer", "Cancer", "What are the early signs of colon cancer?")
    assert not more_specific("Colorectal Cancer", "Cancer", "What are the early signs of cancer?")
    # every=True (plain-search override): nobody said "chronic" (blind v2 LB2-33).
    one_day = "My 3-year-old child has had diarrhea since yesterday. What should I do?"
    assert not more_specific("Chronic Diarrhea in Children", "Diarrhea", one_day, every=True)
    assert more_specific("Chronic Diarrhea in Children", "Diarrhea",
                         "My child has had chronic diarrhea for a month", every=True)
    assert more_specific("Colorectal Cancer", "Cancer", "Signs of colon cancer?", every=True)
    # A word matched only by prefix needs every added word asked.
    assert not more_specific("Colorectal Cancer Screening", "Cancer", "Signs of colon cancer?")


def test_narrower_title_rule_end_to_end():
    inner = _Inner([_titled("doc_fk", 0, 0.70, ""), _titled("doc_fk", 2, 0.66, "Fever in Kids")],
                   english="My kids have a fever")
    search = _Search({"doc_Fever": [_titled("doc_Fever", 0, 0.60, "Fever")]})
    r = SymptomAnchoredRetriever(inner, search=search, lexicon=_lexicon())
    assert [h.document_id for h in r.retrieve("sốt", top_k=5)] == ["doc_fk", "doc_fk"]
    assert r.last_anchor is None
    # The narrower page wins only when the user asked about its added words.
    inner = _Inner([_titled("doc_fk", 0, 0.70, ""), _titled("doc_fk", 2, 0.66, "Fever in Kids")],
                   english="How long does a fever last")
    r = SymptomAnchoredRetriever(inner, search=search, lexicon=_lexicon())
    assert [h.document_id for h in r.retrieve("sốt", top_k=5)] == ["doc_Fever"]
    # Not narrower: the named symptom's page still wins.
    inner = _Inner([_titled("doc_o", 0, 0.70, "Common Cold")])
    r = SymptomAnchoredRetriever(inner, search=search, lexicon=_lexicon())
    assert [h.document_id for h in r.retrieve("sốt", top_k=5)] == ["doc_Fever"]


def test_selfcare_preference_is_skipped_when_the_question_does_not_ask_what_to_do():
    # Dev 2026-12-15: "đau mắt đỏ lây qua đường nào" got the treatment page.
    inner = _Inner([_hit("doc_mplus_pinkeye", 0, 0.73)])
    search = _Search({"doc_mplus_pinkeye": [_hit("doc_mplus_pinkeye", 0, 0.73)],
                      "doc_selfcare_cdc_pink_eye": [_hit("doc_selfcare_cdc_pink_eye", 0, 0.65)]})
    r = SymptomAnchoredRetriever(inner, search=search, lexicon=_care_lexicon())
    assert r.retrieve("đau mắt đỏ lây qua đường nào", top_k=5, score_threshold=0.62) == tuple(inner.hits)
    out = r.retrieve("đau mắt đỏ phải làm sao", top_k=5, score_threshold=0.62)
    assert out[0].document_id == "doc_selfcare_cdc_pink_eye"


def test_a_plain_search_naming_a_narrower_page_beats_the_anchor():
    # Dev 2026-12-15: "ung thư đại tràng" + "Symptoms: cancer" pulled the normal
    # search to Cancer; the plain search found Colorectal Cancer.
    cancer = [_titled("doc_cancer", 0, 0.68, "Cancer")]
    colo = [_titled("doc_colo", 1, 0.64, "Colorectal Cancer"), _titled("doc_colo", 0, 0.60, "Colorectal Cancer")]
    lex = SymptomLexicon({("ung", "thư"): (LexiconEntry(english="cancer", document_id="doc_cancer", title="Cancer"),)})
    inner = _Inner([_titled("doc_other", 0, 0.70, "Other")], english="What are the early signs of colon cancer?")
    search = _Search({"doc_cancer": cancer, "doc_colo": colo, None: colo[:1]})
    r = SymptomAnchoredRetriever(inner, search=search, lexicon=lex)
    out = r.retrieve("ung thư đại tràng có dấu hiệu sớm nào", top_k=5, score_threshold=0.62)
    assert [h.chunk_id for h in out] == ["doc_colo_0", "doc_colo_1"] and r.last_anchor is None
    inner.english = "What are the early signs of cancer?"
    out = r.retrieve("ung thư có dấu hiệu sớm nào", top_k=5, score_threshold=0.62)
    assert out[0].document_id == "doc_cancer"


def test_a_comparison_of_kinds_keeps_the_broad_page():
    from ai_healthcare.retrieval.symptom_anchor import _names_several_kinds
    assert _names_several_kinds("Bronchitis", "What is the difference between chronic bronchitis and acute bronchitis?")
    assert not _names_several_kinds("Cancer", "What are the early signs of colon cancer?")
