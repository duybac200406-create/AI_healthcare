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
    def __init__(self, inner: Any, *, expand_chunks: int = 8, max_other_hits: int = 4) -> None:
        self._inner = inner
        self._expand = max(0, int(expand_chunks))
        self._max_other = max(0, int(max_other_hits))

    def retrieve(self, query: str, *, top_k: int = 5, filters: Any = None,
                 score_threshold: float | None = None) -> tuple[Any, ...]:
        hits = tuple(self._inner.retrieve(query, top_k=top_k, filters=filters, score_threshold=score_threshold))
        if not hits or self._expand == 0:
            return hits
        best = hits[0].document_id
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
