"""Vietnamese -> English query translation for retrieval over an English corpus.

Contract: data/evaluation/medical_rag_retrieval_fix_contract_v1.json.
The translation is used for search only; the answer is generated from the
user's original question. A translation failure falls back to the original
query (counted in ``failures``), so retrieval never stops because of it.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ai_healthcare.providers.base import GenerationConfig, LLMProvider

logger = logging.getLogger(__name__)

DEFAULT_TRANSLATION_PROMPT_PATH = (
    Path(__file__).resolve().parents[3] / "prompts" / "rag_query_translation_system.md"
)
DEFAULT_TRANSLATION_CONFIG = GenerationConfig(temperature=0, num_predict=128)
MAX_INPUT_CHARS = 2000

QueryMode = Literal["original", "english", "both"]
QUERY_MODES: tuple[str, ...] = ("original", "english", "both")


class QueryTranslation(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    english_query: str = Field(min_length=1, max_length=400)


class RestoredQueryTranslation(BaseModel):
    """Restore-diacritics-first variant (contract medical_rag_unaccented_v1, V1)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    vietnamese_restored: str = Field(min_length=1, max_length=2000)
    english_query: str = Field(min_length=1, max_length=400)


RESTORE_TRANSLATION_PROMPT_PATH = DEFAULT_TRANSLATION_PROMPT_PATH.with_name("rag_query_translation_system_v2.md")
RESTORE_TRANSLATION_CONFIG = GenerationConfig(temperature=0, num_predict=320)


class QueryTranslator:
    def __init__(
        self,
        *,
        provider: LLMProvider,
        prompt_path: Path | None = None,
        generation_config: GenerationConfig | None = None,
        restore_first: bool = False,
    ) -> None:
        self.restore_first = restore_first
        self._model = RestoredQueryTranslation if restore_first else QueryTranslation
        if prompt_path is None:
            prompt_path = RESTORE_TRANSLATION_PROMPT_PATH if restore_first else DEFAULT_TRANSLATION_PROMPT_PATH
        if generation_config is None:
            generation_config = RESTORE_TRANSLATION_CONFIG if restore_first else DEFAULT_TRANSLATION_CONFIG
        if not callable(getattr(provider, "generate_json", None)):
            raise TypeError("provider must implement generate_json().")
        prompt = prompt_path.read_text(encoding="utf-8")
        if not prompt.strip():
            raise ValueError("Translation prompt must not be empty.")
        self._provider = provider
        self._config = generation_config
        self._schema = self._model.model_json_schema()
        self._system_prompt = (
            f"{prompt.rstrip()}\n\n## Required JSON Schema\n\n"
            f"{json.dumps(self._schema, ensure_ascii=False, separators=(',', ':'))}\n"
        )
        self.failures = 0
        self.last_latency_ms: int | None = None

    def translate(self, text: str) -> str | None:
        """English query, or None when the model output is unusable."""
        if not isinstance(text, str) or not text.strip():
            return None
        started = time.perf_counter()
        try:
            raw = self._provider.generate_json(
                self._system_prompt,
                json.dumps({"text": text.strip()[:MAX_INPUT_CHARS]}, ensure_ascii=False),
                self._schema,
                config=self._config,
            )
            result = self._model.model_validate_json(raw).english_query.strip()
        except (ValidationError, ValueError, TypeError) as exc:
            self.failures += 1
            logger.warning("query translation rejected: %s", type(exc).__name__)
            return None
        except Exception as exc:  # provider/network failures
            self.failures += 1
            logger.warning("query translation failed: %s", type(exc).__name__)
            return None
        finally:
            self.last_latency_ms = int((time.perf_counter() - started) * 1000)
        return result or None


class TranslatingRetriever:
    """Retriever decorator: search with the English translation ("english"),
    or with both the original and the translation ("both", merged by chunk
    keeping the higher score). "original" passes the query through."""

    def __init__(self, inner: Any, translator: QueryTranslator | None, *, mode: QueryMode = "english") -> None:
        if not callable(getattr(inner, "retrieve", None)):
            raise TypeError("inner must implement retrieve().")
        if mode not in QUERY_MODES:
            raise ValueError(f"mode must be one of {QUERY_MODES}.")
        if mode != "original" and translator is None:
            raise ValueError("a translator is required unless mode is 'original'.")
        self._inner = inner
        self._translator = translator
        self.mode: QueryMode = mode
        self.last_english_query: str | None = None

    def retrieve(self, query: str, *, top_k: int = 5, filters: Any = None,
                 score_threshold: float | None = None, english_terms: str | None = None) -> tuple[Any, ...]:
        """``english_terms`` (symptom lexicon, contract symptom_lexicon_contract_v1) are
        appended to the search query after translation, so the translator cannot change them."""
        self.last_english_query = None
        kwargs = {"top_k": top_k, "filters": filters, "score_threshold": score_threshold}
        suffix = f"\n{english_terms}" if english_terms else ""
        if self.mode == "original":
            self.last_english_query = f"{query}{suffix}" if suffix else None
            return tuple(self._inner.retrieve(f"{query}{suffix}", **kwargs))
        english = self._translator.translate(query)  # type: ignore[union-attr]
        if english is None:  # fall back to the original query
            self.last_english_query = f"{query}{suffix}" if suffix else None
            return tuple(self._inner.retrieve(f"{query}{suffix}", **kwargs))
        english = f"{english}{suffix}"
        self.last_english_query = english
        if self.mode == "english":
            return tuple(self._inner.retrieve(english, **kwargs))
        return merge_results(
            self._inner.retrieve(query, **kwargs), self._inner.retrieve(english, **kwargs), top_k
        )


def merge_results(first: Any, second: Any, top_k: int) -> tuple[Any, ...]:
    best: dict[tuple[str, str], Any] = {}
    for item in (*first, *second):
        key = (item.document_id, item.chunk_id)
        if key not in best or item.score > best[key].score:
            best[key] = item
    return tuple(sorted(best.values(), key=lambda r: r.score, reverse=True)[:top_k])
