import json
from types import SimpleNamespace

import pytest

from ai_healthcare.retrieval.query_translation import (
    QueryTranslator,
    TranslatingRetriever,
    merge_results,
)
from ai_healthcare.services.runtime import RuntimeConfig, _optional_float


class _Provider:
    model = "fake"

    def __init__(self, output=None, error=None):
        self.output, self.error, self.calls, self.user_prompts = output, error, 0, []

    def generate_json(self, system_prompt, user_prompt, json_schema, *, config=None):
        self.calls += 1
        self.user_prompts.append(user_prompt)
        if self.error:
            raise self.error
        return self.output


class _Inner:
    def __init__(self, by_query):
        self.by_query, self.queries, self.kwargs = by_query, [], []

    def retrieve(self, query, **kwargs):
        self.queries.append(query)
        self.kwargs.append(kwargs)
        return self.by_query.get(query, ())


def hit(doc, chunk, score):
    return SimpleNamespace(document_id=doc, chunk_id=chunk, score=score)


def translator(english="asthma treatment", error=None):
    return QueryTranslator(provider=_Provider(json.dumps({"english_query": english}), error=error))


def test_translator_returns_english_and_sends_text_as_data():
    t = translator()
    assert t.translate("hen suyễn chữa thế nào") == "asthma treatment"
    assert json.loads(t._provider.user_prompts[0]) == {"text": "hen suyễn chữa thế nào"}


@pytest.mark.parametrize("output,error", [("not json", None), (json.dumps({"english_query": ""}), None),
                                          (None, RuntimeError("down"))])
def test_translator_failure_returns_none_and_counts(output, error):
    t = QueryTranslator(provider=_Provider(output, error))
    assert t.translate("câu hỏi") is None and t.failures == 1


def test_english_mode_searches_with_translation_and_passes_threshold():
    inner = _Inner({"asthma treatment": (hit("doc_asthma", "c1", 0.8),)})
    r = TranslatingRetriever(inner, translator(), mode="english")
    out = r.retrieve("hen suyễn chữa thế nào", top_k=8, score_threshold=0.6)
    assert [x.document_id for x in out] == ["doc_asthma"]
    assert inner.queries == ["asthma treatment"] and inner.kwargs[0]["score_threshold"] == 0.6


def test_translation_failure_falls_back_to_original_query():
    inner = _Inner({"q": (hit("doc_a", "c1", 0.5),)})
    r = TranslatingRetriever(inner, translator(error=RuntimeError("down")), mode="english")
    assert [x.document_id for x in r.retrieve("q", top_k=8)] == ["doc_a"]
    assert inner.queries == ["q"] and r.last_english_query is None


def test_both_mode_merges_by_chunk_keeping_higher_score():
    inner = _Inner({
        "q": (hit("doc_a", "c1", 0.50), hit("doc_b", "c2", 0.40)),
        "asthma treatment": (hit("doc_a", "c1", 0.70), hit("doc_c", "c3", 0.60)),
    })
    out = TranslatingRetriever(inner, translator(), mode="both").retrieve("q", top_k=2)
    assert [(x.document_id, x.score) for x in out] == [("doc_a", 0.70), ("doc_c", 0.60)]


def test_original_mode_needs_no_translator_and_does_not_call_it():
    inner = _Inner({"q": (hit("doc_a", "c1", 0.5),)})
    assert len(TranslatingRetriever(inner, None, mode="original").retrieve("q")) == 1
    with pytest.raises(ValueError):
        TranslatingRetriever(inner, None, mode="english")


def test_merge_results_sorts_and_truncates():
    out = merge_results((hit("a", "1", 0.1),), (hit("b", "2", 0.9), hit("c", "3", 0.5)), 2)
    assert [x.document_id for x in out] == ["b", "c"]


def test_runtime_defaults_apply_when_env_is_unset(monkeypatch):
    # Regression: from_env used to return None for an unset threshold, so
    # production ran without the 0.62 threshold (found in the blind v2 run).
    monkeypatch.delenv("AI_HEALTHCARE_RAG_QUERY_MODE", raising=False)
    monkeypatch.delenv("AI_HEALTHCARE_RAG_SCORE_THRESHOLD", raising=False)
    config = RuntimeConfig.from_env()
    assert config.rag_query_mode == RuntimeConfig.rag_query_mode == "english"
    assert config.rag_score_threshold == RuntimeConfig.rag_score_threshold == 0.62
    # Symptom mode (lexicon + Hunyuan) is the default since 2026-12-09, with
    # segment selection (prompt v13) since 2026-12-15; with it off the prompt is still v5.
    assert config.rag_prompt_path.name == "medical_rag_system_v13.md"
    monkeypatch.setenv("AI_HEALTHCARE_SYMPTOM_LEXICON", "off")
    monkeypatch.delenv("AI_HEALTHCARE_RAG_TRANSLATOR", raising=False)
    assert RuntimeConfig.from_env().rag_prompt_path.name == "medical_rag_system_v5.md"
    assert config.rag_require_quotes is True


def test_runtime_threshold_can_be_disabled(monkeypatch):
    monkeypatch.setenv("AI_HEALTHCARE_RAG_SCORE_THRESHOLD", "off")
    assert RuntimeConfig.from_env().rag_score_threshold is None


def test_runtime_threshold_parsing(monkeypatch):
    assert _optional_float(None) is None and _optional_float("off") is None
    assert _optional_float("0.55") == 0.55
    monkeypatch.setenv("AI_HEALTHCARE_RAG_QUERY_MODE", "english")
    monkeypatch.setenv("AI_HEALTHCARE_RAG_SCORE_THRESHOLD", "0.6")
    config = RuntimeConfig.from_env()
    assert config.rag_query_mode == "english" and config.rag_score_threshold == 0.6


def test_restore_first_variant_reads_english_query_from_two_field_output():
    provider = _Provider(json.dumps({"vietnamese_restored": "trào ngược dạ dày", "english_query": "GERD"}))
    t = QueryTranslator(provider=provider, restore_first=True)
    assert t.translate("trao nguoc da day") == "GERD"
    assert "vietnamese_restored" in t._schema["properties"]


def test_restore_first_variant_rejects_missing_field():
    t = QueryTranslator(provider=_Provider(json.dumps({"english_query": "GERD"})), restore_first=True)
    assert t.translate("x") is None and t.failures == 1
