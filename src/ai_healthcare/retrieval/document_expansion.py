"""Expand the best-matching document (contract: medical_rag_depth_contract_v1, change A).

A question such as "Is high blood pressure dangerous?" often matches one chunk
of the right document above the score threshold while the chunks on
complications, warning signs and treatment of that same document fall just
below it. After the normal search, a second search restricted to the best
document returns its most relevant chunks, which are given to the model in
reading order. Other documents' hits keep their place after it. Read-only.
"""

from __future__ import annotations

from typing import Any

from ai_healthcare.schemas.vector import VectorSearchFilter


class DocumentExpandingRetriever:
    def __init__(self, inner: Any, *, expand_chunks: int = 8, max_other_hits: int = 4,
                 reranker: Any = None, rerank_docs: int = 5) -> None:
        self._inner = inner
        self._expand = max(0, int(expand_chunks))
        self._max_other = max(0, int(max_other_hits))
        self._reranker = reranker
        self._rerank_docs = max(1, int(rerank_docs))
        self.last_rerank_top: float | None = None  # best reranker score of the last choice (evaluation)

    def retrieve(self, query: str, *, top_k: int = 5, filters: Any = None,
                 score_threshold: float | None = None) -> tuple[Any, ...]:
        hits = tuple(self._inner.retrieve(query, top_k=top_k, filters=filters, score_threshold=score_threshold))
        if not hits or self._expand == 0:
            return hits
        best = self._best_document(query, hits, filters)
        matched = [h for h in hits if h.document_id == best]
        siblings = self._inner.retrieve(
            query, top_k=min(20, max(self._expand, len(matched))),
            filters=VectorSearchFilter(document_ids=(best,)), score_threshold=None,
        )
        chosen: dict[str, Any] = {h.chunk_id: h for h in matched}  # matched chunks always stay
        for chunk in sorted(siblings, key=lambda c: c.score, reverse=True):
            if len(chosen) >= max(self._expand, len(matched)):
                break
            chosen.setdefault(chunk.chunk_id, chunk)
        document = sorted(chosen.values(), key=lambda c: c.chunk_index)
        others = [h for h in hits if h.document_id != best][: self._max_other]
        return tuple(document + others)

    def _best_document(self, query: str, hits: tuple[Any, ...], filters: Any) -> str:
        """The document with the strongest evidence, not just the single top chunk.

        Strength = its best chunk score, + 0.01 for each further chunk among the
        20 nearest (at most 2), + 0.05 when its title appears in the query.
        A sum of chunk scores would favour long documents (blind dev 2026-12-02:
        "Kidney Cysts" beat the short "Kidney Stones" page). The threshold has
        already decided that the question is in scope; any document among the
        nearest chunks can then be chosen, so a look-alike title just above the
        threshold ("Hypotension" for "hypertension") cannot hide the right one.
        """
        pool = tuple(self._inner.retrieve(query, top_k=20, filters=filters, score_threshold=None)) or hits
        by_chunk: dict[str, Any] = {}
        for chunk in (*hits, *pool):
            by_chunk.setdefault(chunk.chunk_id, chunk)
        if self._reranker is not None:
            return self._reranked_document(query, tuple(by_chunk.values()), hits[0].document_id)
        scores: dict[str, list[float]] = {}
        titles: dict[str, str] = {}
        for chunk in by_chunk.values():
            scores.setdefault(chunk.document_id, []).append(chunk.score)
            titles.setdefault(chunk.document_id, chunk.title or "")
        folded_query = f" {' '.join(query.casefold().split())} "

        def strength(document_id: str) -> float:
            values = sorted(scores[document_id], reverse=True)
            title = " ".join(titles[document_id].casefold().split())
            bonus = 0.05 if title and f" {title} " in folded_query else 0.0
            return values[0] + 0.01 * min(len(values) - 1, 2) + bonus

        return max(sorted(scores), key=lambda d: (strength(d), d == hits[0].document_id))

    def _reranked_document(self, query: str, chunks: tuple[Any, ...], first: str) -> str:
        """Post-demo step 1: the cross-encoder reorders the nearest documents.

        Each of the ``rerank_docs`` documents with the best dense chunk is read
        through that chunk only: about 0.5 s per pair on CPU (step 1 timing,
        PROGRESS section 23), so 20 chunks would add about 9 s to a turn.
        """
        from ai_healthcare.retrieval.reranker import chunk_text

        top: dict[str, Any] = {}
        for chunk in sorted(chunks, key=lambda c: c.score, reverse=True):
            if chunk.document_id not in top and len(top) < self._rerank_docs:
                top[chunk.document_id] = chunk
        candidates = list(top.values())
        scores = self._reranker.score(query, [chunk_text(c) for c in candidates])
        best = {c.document_id: value for c, value in zip(candidates, scores)}
        self.last_rerank_top = max(best.values()) if best else None
        return max(sorted(best), key=lambda d: (best[d], d == first))
