"""Cross-lingual semantic consistency between a claim and its cited evidence.

Contract: data/evaluation/medical_rag_depth_contract_v4.json. Depth blind
v1-v3 showed one dominant failure: the English quote is real, but the
Vietnamese claim does not say what it says (for example six prevention tips
written from a page with no prevention content). The verbatim-quote check
cannot see this. bge-m3, the retrieval embedding model, is multilingual, so
the claim can be compared with the evidence sentences directly.

score = max cosine between the claim and any sentence, or pair of adjacent
sentences, of the evidence items the claim cites.
"""

from __future__ import annotations

import math
import re
from typing import Any, Sequence

_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_MIN_SEGMENT_CHARS = 15


def evidence_segments(texts: Sequence[str]) -> list[str]:
    segments: list[str] = []
    for text in texts:
        parts = [p.strip(" -•\t") for p in _SPLIT.split(text or "")]
        parts = [p for p in parts if len(p) >= _MIN_SEGMENT_CHARS]
        segments.extend(parts)
        segments.extend(f"{a} {b}" for a, b in zip(parts, parts[1:]))
    return list(dict.fromkeys(segments))


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


class SemanticConsistency:
    def __init__(self, embedder: Any, threshold: float) -> None:
        if not callable(getattr(embedder, "embed_many", None)):
            raise TypeError("embedder must implement embed_many().")
        self._embedder = embedder
        self.threshold = float(threshold)
        self._cache: dict[str, list[float]] = {}

    def _vectors(self, texts: list[str]) -> list[list[float]]:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if missing:
            for text, vector in zip(missing, self._embedder.embed_many(missing)):
                self._cache[text] = vector
        if len(self._cache) > 5000:  # bounded memory in a long-running server
            self._cache = {t: self._cache[t] for t in texts}
        return [self._cache[t] for t in texts]

    def score(self, claim_text: str, evidence_texts: Sequence[str]) -> float:
        segments = evidence_segments(evidence_texts)
        if not segments or not claim_text.strip():
            return 0.0
        claim_vector, *segment_vectors = self._vectors([claim_text, *segments])
        return max(_cosine(claim_vector, v) for v in segment_vectors)

    def consistent(self, claim_text: str, evidence_texts: Sequence[str]) -> bool:
        return self.score(claim_text, evidence_texts) >= self.threshold
