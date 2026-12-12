"""Cross-encoder reranker for choosing the best document (post-demo step 1).

bge-reranker-v2-m3 (BAAI, Apache-2.0), run on CPU from a local copy so the GPU
stays with Ollama. It reads the query and a chunk together and returns a
relevance score in [0, 1]. It only reorders chunks; whether a question is in
scope stays decided by the dense score threshold.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence


class CrossEncoderReranker:
    def __init__(self, model_path: str | Path, *, max_length: int = 512, batch_size: int = 8,
                 threads: int | None = None) -> None:
        self._path = Path(model_path)
        if not (self._path / "config.json").is_file():
            raise FileNotFoundError(f"reranker model not found at {self._path}")
        self._max_length = max_length
        self._batch_size = max(1, batch_size)
        self._threads = threads
        self._model: Any = None
        self._tokenizer: Any = None

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        if self._threads:
            torch.set_num_threads(self._threads)
        self._tokenizer = AutoTokenizer.from_pretrained(self._path)
        self._model = AutoModelForSequenceClassification.from_pretrained(self._path).eval()

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        if not passages:
            return []
        if self._model is None:
            self._load()
        import torch

        out: list[float] = []
        with torch.inference_mode():
            for start in range(0, len(passages), self._batch_size):
                batch = list(passages[start:start + self._batch_size])
                encoded = self._tokenizer([query] * len(batch), batch, padding=True, truncation=True,
                                          max_length=self._max_length, return_tensors="pt")
                logits = self._model(**encoded).logits.view(-1).float()
                out.extend(torch.sigmoid(logits).tolist())
        return out


def chunk_text(chunk: Any) -> str:
    """What the reranker reads: the page title, then the chunk."""
    title = (getattr(chunk, "title", "") or "").strip()
    return f"{title}\n{chunk.content}" if title else chunk.content
