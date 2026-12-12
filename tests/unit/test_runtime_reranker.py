"""AI_HEALTHCARE_RAG_RERANKER parsing (post-demo step 1)."""

from ai_healthcare.services.runtime import DEFAULT_RERANKER_PATH, _reranker_path


def test_reranker_is_off_by_default_and_on_means_the_local_copy():
    assert _reranker_path("off") is None
    assert _reranker_path("") is None
    assert _reranker_path("on") == DEFAULT_RERANKER_PATH
    assert _reranker_path(" D:/models/x ") == "D:/models/x"
