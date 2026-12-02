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
    assert inner.calls[1][1].document_ids == ("hbp",) and inner.calls[1][2] is None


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
