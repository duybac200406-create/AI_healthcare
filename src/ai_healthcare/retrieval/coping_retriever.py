"""Retriever for the Psychology Support corpus.

Dev smoke 2026-12-03 (before the blind run of psychology_grounded_contract_v1):
searching with the user's message alone returned passages that DESCRIBE a
condition ("Anxiety is the body's reaction to stress"), and the generator then
attached invented advice to those quotes (the consistency guard dropped 7 of
8 suggestions). A second, coping-oriented query brings back the passages that
state what a person can do. Result = topic passages + coping passages.
"""

from __future__ import annotations

from typing import Any

from ai_healthcare.retrieval.query_translation import merge_results

COPING_PREFIX = "What can I do to cope with this? Self-help steps: "


class CopingRetriever:
    def __init__(self, dense: Any, translator: Any, *, topic_k: int = 3, coping_k: int = 3) -> None:
        self._dense = dense
        self._translator = translator
        self._topic_k = topic_k
        self._coping_k = coping_k
        self.last_english_query: str | None = None

    def retrieve(self, query: str, *, top_k: int = 6, filters: Any = None,
                 score_threshold: float | None = None) -> tuple[Any, ...]:
        kwargs = {"filters": filters, "score_threshold": score_threshold}
        english = self._translator.translate(query) if self._translator is not None else None
        self.last_english_query = english
        topic = self._dense.retrieve(query, top_k=self._topic_k, **kwargs)
        if english:
            topic = merge_results(topic, self._dense.retrieve(english, top_k=self._topic_k, **kwargs), self._topic_k)
        coping = self._dense.retrieve(COPING_PREFIX + (english or query), top_k=self._coping_k + self._topic_k, **kwargs)
        seen = {(h.document_id, h.chunk_id) for h in topic}
        extra = [h for h in coping if (h.document_id, h.chunk_id) not in seen][: self._coping_k]
        return (*tuple(topic), *extra)[: max(top_k, 1)]
