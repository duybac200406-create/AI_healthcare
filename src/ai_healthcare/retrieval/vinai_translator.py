"""Vietnamese -> English query translation with VinAI Translate vi2en-v2.

Contract: data/evaluation/query_translation_vinai_contract_v1.json. Same
interface as ``QueryTranslator`` (``translate(text) -> str | None``,
``failures``) so ``TranslatingRetriever`` can use either. Runs on CPU; the
model (AGPL-3.0, local research use) is loaded on first use from the Hugging
Face cache (HF_HOME). A failure returns None and the caller falls back to the
original query.
"""

from __future__ import annotations

import logging
import threading
from typing import Any

logger = logging.getLogger(__name__)

VINAI_VI2EN_MODEL = "vinai/vinai-translate-vi2en-v2"
MAX_INPUT_CHARS = 2000


class VinAIQueryTranslator:
    def __init__(self, *, model_name: str = VINAI_VI2EN_MODEL, num_beams: int = 5, max_new_tokens: int = 160) -> None:
        self._model_name = model_name
        self._num_beams = int(num_beams)
        self._max_new_tokens = int(max_new_tokens)
        self._tokenizer: Any = None
        self._model: Any = None
        self._lock = threading.Lock()
        self.failures = 0

    def _load(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is None:
                from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(self._model_name, src_lang="vi_VN")
                model = AutoModelForSeq2SeqLM.from_pretrained(self._model_name)
                model.eval()
                self._model = model

    def translate(self, text: str) -> str | None:
        text = (text or "").strip()[:MAX_INPUT_CHARS]
        if not text:
            return None
        try:
            import torch

            self._load()
            batch = self._tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            with torch.no_grad():
                out = self._model.generate(
                    **batch,
                    decoder_start_token_id=self._tokenizer.lang_code_to_id["en_XX"],
                    num_beams=self._num_beams,
                    early_stopping=True,
                    max_new_tokens=self._max_new_tokens,
                )
            english = self._tokenizer.batch_decode(out, skip_special_tokens=True)[0].strip()
            return english or None
        except Exception as exc:  # missing package/model, OOM: fall back to the original query
            self.failures += 1
            logger.warning("VinAI query translation failed: %s", type(exc).__name__)
            return None
