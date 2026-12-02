"""Document expansion (contract: data/evaluation/medical_rag_depth_contract_v1.json, change A)."""

from ai_healthcare.retrieval.document_expansion import DocumentExpandingRetriever
from tests.integration.test_medical_rag_orchestration import make_search_result


def chunk(doc, index, score):
    base = make_search_result()
    return base.model_copy(update={"document_id": doc, "chunk_id": f"{doc}_{index}", "chunk_index": index,
                                   "point_id": f"00000000-0000-4000-8000-{index:012d}", "score": score})


class Inner:
    def __init__(self, hits, by_doc):
        self.hits, self.by_doc, self.calls = hits, by_doc, []

    def retrieve(self, query, *, top_k=5, filters=None, score_threshold=None):
        self.calls.append((top_k, filters, score_threshold))
        if filters is None:
            return self.hits
        return tuple(self.by_doc[filters.document_ids[0]][:top_k])


def test_best_document_is_expanded_in_reading_order_and_other_hits_follow():
    hits = (chunk("hbp", 5, 0.63), chunk("hypo", 2, 0.62))
    siblings = [chunk("hbp", 9, 0.60), chunk("hbp", 5, 0.63), chunk("hbp", 1, 0.58), chunk("hbp", 7, 0.50)]
    inner = Inner(hits, {"hbp": siblings})
    out = DocumentExpandingRetriever(inner, expand_chunks=3).retrieve("q", top_k=8, score_threshold=0.62)
    assert [(c.document_id, c.chunk_index) for c in out] == [("hbp", 1), ("hbp", 5), ("hbp", 9), ("hypo", 2)]
    # The sibling search is restricted to the document and has no threshold.
    restricted = [c for c in inner.calls if c[1] is not None]
    assert restricted[0][1].document_ids == ("hbp",) and restricted[0][2] is None


def test_matched_chunks_are_always_kept_even_if_siblings_score_higher():
    hits = (chunk("d", 4, 0.70), chunk("d", 8, 0.65))
    siblings = [chunk("d", 1, 0.90), chunk("d", 2, 0.89), chunk("d", 3, 0.88)]
    out = DocumentExpandingRetriever(Inner(hits, {"d": siblings}), expand_chunks=3).retrieve("q", top_k=8)
    assert {c.chunk_index for c in out} == {1, 4, 8}


def test_no_hits_or_expansion_off_returns_the_original_hits():
    assert DocumentExpandingRetriever(Inner((), {}), expand_chunks=8).retrieve("q") == ()
    hits = (chunk("d", 4, 0.7),)
    inner = Inner(hits, {"d": [chunk("d", 1, 0.6)]})
    assert DocumentExpandingRetriever(inner, expand_chunks=0).retrieve("q") == hits
    assert len(inner.calls) == 1


def test_best_document_only_drops_other_documents():
    hits = (chunk("hbp", 5, 0.63), chunk("pregnancy_hbp", 2, 0.62), chunk("cholesterol", 1, 0.62))
    inner = Inner(hits, {"hbp": [chunk("hbp", 5, 0.63), chunk("hbp", 9, 0.6)]})
    out = DocumentExpandingRetriever(inner, expand_chunks=3, max_other_hits=0).retrieve("q", top_k=8)
    assert {c.document_id for c in out} == {"hbp"}


def test_best_document_is_chosen_by_aggregate_score_not_by_one_chunk():
    # Dev check 2026-12-02: one "High Blood Pressure in Pregnancy" chunk outscored
    # the many "High Blood Pressure" chunks and the whole answer was about pregnancy.
    hits = (chunk("pregnancy", 5, 0.67), chunk("hbp", 8, 0.66), chunk("hbp", 2, 0.65))
    pool = hits + (chunk("hbp", 6, 0.64), chunk("other", 1, 0.60))

    class PoolInner(Inner):
        def retrieve(self, query, *, top_k=5, filters=None, score_threshold=None):
            self.calls.append((top_k, filters, score_threshold))
            if filters is not None:
                return tuple(self.by_doc[filters.document_ids[0]][:top_k])
            return self.hits if score_threshold is not None else pool

    inner = PoolInner(hits, {"hbp": [chunk("hbp", 8, 0.66), chunk("hbp", 2, 0.65)]})
    out = DocumentExpandingRetriever(inner, expand_chunks=3, max_other_hits=0).retrieve(
        "q", top_k=8, score_threshold=0.62)
    assert {c.document_id for c in out} == {"hbp"}


def test_a_lookalike_document_above_the_threshold_does_not_hide_the_right_one():
    hits = (chunk("hypotension", 3, 0.63),)
    pool = hits + (chunk("hbp", 1, 0.625), chunk("hbp", 2, 0.61), chunk("hbp", 8, 0.60))

    class PoolInner(Inner):
        def retrieve(self, query, *, top_k=5, filters=None, score_threshold=None):
            if filters is not None:
                return tuple(self.by_doc[filters.document_ids[0]][:top_k])
            return self.hits if score_threshold is not None else pool

    inner = PoolInner(hits, {"hbp": list(pool[1:])})
    out = DocumentExpandingRetriever(inner, expand_chunks=3, max_other_hits=0).retrieve(
        "q", top_k=8, score_threshold=0.62)
    assert {c.document_id for c in out} == {"hbp"}


def test_a_short_document_with_the_strongest_chunk_beats_a_long_weaker_one():
    hits = (chunk("stones", 0, 0.69),)
    pool = hits + (chunk("cysts", 1, 0.60), chunk("cysts", 2, 0.60), chunk("cysts", 3, 0.59), chunk("cysts", 4, 0.59))

    class PoolInner(Inner):
        def retrieve(self, query, *, top_k=5, filters=None, score_threshold=None):
            if filters is not None:
                return tuple(c for c in pool if c.document_id == filters.document_ids[0])
            return self.hits if score_threshold is not None else pool

    out = DocumentExpandingRetriever(PoolInner(hits, {}), expand_chunks=3, max_other_hits=0).retrieve(
        "q", top_k=8, score_threshold=0.62)
    assert {c.document_id for c in out} == {"stones"}
