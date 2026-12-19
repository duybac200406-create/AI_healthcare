"""Shared runtime construction for the Streamlit app and the smoke script.

Builds Commander, Symptom Agent, Medical RAG and the conversation service
against an EXISTING Qdrant collection. It never creates or modifies a
collection.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from qdrant_client import QdrantClient

from ai_healthcare.agents.commander import Commander
from ai_healthcare.agents.medical_rag import MedicalRAGAgent
from ai_healthcare.agents.unaddressed_intervention import MethodChecker
from ai_healthcare.agents.segment_selection import SegmentTranslator, TranslationCache
from ai_healthcare.services.medical_translator import MedicalTranslator
from ai_healthcare.agents.medication import MedicationAgent
from ai_healthcare.agents.playbooks import PlaybookLibrary, PlaybookSelector
from ai_healthcare.agents.psychology_support import PSYCHOLOGY_V4_PROMPT_PATH, PsychologySupportAgent
from ai_healthcare.agents.red_flag_screen import RedFlagClassifier, RedFlagScreen
from ai_healthcare.agents.safety_classifier import SafetyRiskClassifier
from ai_healthcare.agents.symptom import SymptomAgent
from ai_healthcare.orchestration.agent_registry import AgentRegistry
from ai_healthcare.orchestration.clarifier import EvidenceGroundedClarifier
from ai_healthcare.orchestration.orchestrator import Orchestrator
from ai_healthcare.orchestration.sufficiency_gate import GatePolicy
from ai_healthcare.providers.ollama_embedding_provider import (
    OllamaEmbeddingProvider,
)
from ai_healthcare.providers.base import GenerationConfig
from ai_healthcare.providers.ollama_provider import OllamaProvider
from ai_healthcare.agents.consistency import SemanticConsistency
from ai_healthcare.agents.medication_verifier import ClaimVerifier
from ai_healthcare.retrieval.coping_retriever import CopingRetriever
from ai_healthcare.retrieval.dense_retriever import DenseRetriever
from ai_healthcare.retrieval.document_expansion import DocumentExpandingRetriever
from ai_healthcare.retrieval.reranker import CrossEncoderReranker
from ai_healthcare.services.followup import FollowUpResolver
from ai_healthcare.retrieval.query_translation import QueryTranslator, TranslatingRetriever
from ai_healthcare.retrieval.symptom_anchor import SymptomAnchoredRetriever
from ai_healthcare.retrieval.user_text_retriever import UserTextRetriever
from ai_healthcare.services.symptom_lexicon import SymptomLexicon
from ai_healthcare.schemas.vector import VectorStoreConfig
from ai_healthcare.services.medication_data_store import MedicationDataStore
from ai_healthcare.services.conversation_service import ConversationService
from ai_healthcare.vectorstores.qdrant_store import QdrantVectorStore

REPO_ROOT = Path(__file__).resolve().parents[3]
# User decision 2026-12-02 (depth blind v4, option 1): NIDDK/NHLBI + MedlinePlus
# full health topics. The previous collection is kept unchanged.
# + 12 NIH self-care pages (symptom plan day 3, selfcare_v1) + 6 CDC pages saved by
# the user (route A, selfcare_v2); adopted 2026-12-11 after old-vs-new comparisons
# on 374 RAG queries (v1: 1 change, unaccented; v2: 3 changes, all sore throat).
# + 55 CDC/NEI/NIDCD/FDA pages (selfcare_v3), user decision 2026-12-15 after
# blind v2 (PROGRESS §24.3); the v2 collection is kept unchanged.
DEFAULT_COLLECTION = "medical_knowledge_bge_m3_niddk_nhlbi_medlineplus_selfcare_v3"
PSYCHOLOGY_INFO_COLLECTION = "psychology_knowledge_bge_m3_v2"
PSYCHOLOGY_INFO_PROMPT = REPO_ROOT / "prompts" / "psychology_info_rag_v1.md"
DEFAULT_RAG_PROMPT = REPO_ROOT / "prompts" / "medical_rag_system_v5.md"  # v5: quote-then-translate (R3)
# v5 + the fixed problem-first answer frame (contract symptom_lexicon_contract_v1)
SYMPTOM_RAG_PROMPT = REPO_ROOT / "prompts" / "medical_rag_system_v10.md"
DEFAULT_CLARIFIER_PROMPT = REPO_ROOT / "prompts" / "clarifier_system_v2.md"  # v1: clarifier_system.md
# Translator pipeline (2026-12-03): the generator writes English claims (v8)
# and Hunyuan-MT-7B translates them. Off until measured and adopted.
TRANSLATOR_RAG_PROMPT = REPO_ROOT / "prompts" / "medical_rag_system_v8.md"
# Symptom mode with the translator (user decision 2026-12-08: Hunyuan for EN->VI):
# v10 frame, English claim text, Vietnamese section strings.
SYMPTOM_TRANSLATOR_RAG_PROMPT = REPO_ROOT / "prompts" / "medical_rag_system_v11.md"
# Lever E (latency contract latency_frame_v2_contract_v1): qwen3 selects numbered
# evidence segments, the Vietnamese comes from the offline Hunyuan cache.
SELECTION_RAG_PROMPT = REPO_ROOT / "prompts" / "medical_rag_system_v13.md"  # v12 + dev fixes 2026-12-15
DEFAULT_TRANSLATION_CACHE = REPO_ROOT / "data" / "local" / "translation_cache" / "segments_hunyuan_v1.sqlite3"


@dataclass(frozen=True)
class RuntimeConfig:
    ollama_url: str = "http://127.0.0.1:11434"
    chat_model: str = "qwen3:8b"
    embedding_model: str = "bge-m3"
    qdrant_url: str = "http://127.0.0.1:6333"
    collection: str = DEFAULT_COLLECTION
    rag_prompt_path: Path = DEFAULT_RAG_PROMPT
    clarifier_prompt_path: Path = DEFAULT_CLARIFIER_PROMPT
    top_k: int = 8
    # Output budget of the answer-generation call. The provider default (512
    # tokens) is too small for a detailed Vietnamese answer in JSON; 3072 since
    # each claim also carries its English source quotes (require_quotes).
    rag_num_predict: int = 3072
    clarifier_enabled: bool = True
    # Approved plan 2026-12-10 (symptom management tier 1): at most one
    # clarifying round before answering.
    max_clarification_rounds: int = 1
    medication_db_path: Path = Path("data/local/medication_sources/medication_store.sqlite3")
    # Medication return candidate (contract medication_vi_blind_v5): patient label
    # sections; off until the blind run passes.
    medication_label_sections: Path | None = None
    # Off for the candidate too: calibration (contract v5 consistency_calibration,
    # 2026-12-07) gave tau 0.5889 removing 5/24 unsupported claims (< 25%).
    medication_consistency_min: float | None = None
    medication_prompt_path: Path = Path(__file__).resolve().parents[3] / "prompts" / "medication_agent_system_v2.md"
    medication_interaction_labels: bool = False
    medication_claim_verifier: bool = False  # candidate: second-pass claim check
    # Escalate-only LLM layer after the deterministic self-harm screen.
    safety_classifier_enabled: bool = True
    red_flag_classifier_enabled: bool = True
    # Medical RAG retrieval (contract medical_rag_retrieval_fix_v1): query mode
    # original | english | both, and a minimum cosine score (None = off).
    # Chosen on dev by the pre-registered rules (reports/
    # medical_rag_retrieval_dev_20261130T083441Z). The threshold is specific to
    # this collection and bge-m3: re-tune after any re-index.
    rag_query_mode: str = "english"
    rag_score_threshold: float | None = 0.62
    # Each claim must carry verbatim evidence quotes, checked in code
    # (contract medical_rag_faithfulness_v1, R3 fix).
    rag_require_quotes: bool = True
    # A claim with verified quotes shows the translation of its quotes, never
    # the generator's own wording (diagnosis 2026-12-12; on since dev run C 2026-12-12).
    rag_text_from_quotes: bool = True
    # Accept a list lead joined to items of that same list as a verbatim quote
    # (on since dev run C 2026-12-12, PROGRESS section 22).
    rag_list_quotes: bool = True
    # Segment selection (lever E); from_env turns it on (user decision 2026-12-15 after blind v1).
    rag_selection: bool = False
    # Contract unaddressed_intervention_v2: one qwen3 call checks whether a
    # yes/no question's method is in the evidence (default on after blind v3 pass).
    rag_method_check: bool = True
    # Plan step B5: translated claims name the patient + glossary (on after blind judge pass 2026-12-19).
    rag_subject_rewrite: bool = True
    translation_cache: Path = DEFAULT_TRANSLATION_CACHE
    # Chunks taken from the best-matching document (depth contract v1, change A); 0 = off.
    rag_expand_chunks: int = 8  # depth blind v4 configuration (user decision 2026-12-02)
    # Hits from documents other than the expanded one (v2: 0 = best document only).
    rag_other_hits: int = 0
    # Cross-encoder that chooses the best document (post-demo step 1, PROGRESS
    # section 23); a local model directory, None = off (dense strength rule).
    rag_reranker: str | None = None
    rag_rerank_docs: int = 5  # documents re-read by the reranker (one chunk each)
    # Follow-up resolver (post-demo step 2): off, on (messages without a referent)
    # or all (also replaces the deterministic referent rule).
    followup_resolver: str = "all"  # on by user decision 2026-12-13 after blind v2 PASS
    # Symptom lexicon anchoring. from_env turns it on by default: adopted by user
    # decision 2026-12-09 after blind v7 FAIL (contract symptom_lexicon_contract_v2).
    symptom_lexicon: bool = False
    # Semantic-consistency guard threshold (depth contract v4); None = off.
    rag_consistency_min: float | None = 0.6559  # calibrated tau, depth contract v4
    # Same verbatim-quote guard for medication claims (2026-12-01).
    medication_require_quotes: bool = True
    # Ollama model of the EN->VI medical translator for RAG claims; None = off.
    rag_translator_model: str | None = None
    # Psychology Support's own corpus (contract psychology_grounded_contract_v1);
    # None = prompt-only replies (v2). Off until measured and adopted.
    psychology_collection: str | None = None
    # Vetted coping-card library (psychology redesign 2026-12-04); None = off.
    # Enables the card selector and the Vietnamese language guard.
    psychology_cards: str | None = None
    # Psychology v3 (2026-12-06): opening prompt v4 + vetted situation
    # playbooks + language guard. from_env turns it on by default (2026-12-07); off = v2.
    psychology_playbooks: str | None = None
    # Psychology reference block (user decision 2026-12-11): a Qdrant collection
    # searched by a MedicalRAGAgent with prompts/psychology_info_rag_v1.md; None = off.
    psychology_info_collection: str | None = None

    @classmethod
    def from_env(cls) -> "RuntimeConfig":
        env = os.environ.get
        from ai_healthcare.services.medical_translator import DEFAULT_TRANSLATOR_MODEL

        symptom_lexicon = env("AI_HEALTHCARE_SYMPTOM_LEXICON", "on").strip().lower() in {"on", "1", "true"}
        # Symptom mode uses the Hunyuan EN->VI translator unless it is turned off.
        translator = env("AI_HEALTHCARE_RAG_TRANSLATOR", "on" if symptom_lexicon else "off").strip()
        # default on since 2026-12-08 (user decision after blind v6 FAIL: faithfulness 0.76,
        # usefulness p 0.146; 0 items unsafe for both judges vs baseline 1)
        medication_return = env("AI_HEALTHCARE_MEDICATION_RETURN", "on").strip().lower() in {"on", "1", "true"}
        translator_model = (None if translator.lower() in {"", "off", "0", "false"}
                            else DEFAULT_TRANSLATOR_MODEL if translator.lower() in {"on", "1", "true"}
                            else translator)
        # On by default in symptom mode with the translator (user decision 2026-12-15
        # after blind v1); other modes keep their prompts unless asked.
        rag_selection = env("AI_HEALTHCARE_RAG_SELECTION", "on" if translator_model and symptom_lexicon else "off"
                            ).strip().lower() in {"on", "1", "true"}
        default_prompt = (SELECTION_RAG_PROMPT if rag_selection
                          else SYMPTOM_TRANSLATOR_RAG_PROMPT if translator_model and symptom_lexicon
                          else TRANSLATOR_RAG_PROMPT if translator_model
                          else SYMPTOM_RAG_PROMPT if symptom_lexicon else DEFAULT_RAG_PROMPT)
        psychology = env("AI_HEALTHCARE_PSYCHOLOGY_COLLECTION", "off").strip()
        info = env("AI_HEALTHCARE_PSYCHOLOGY_INFO", "off").strip()
        cards = env("AI_HEALTHCARE_PSYCHOLOGY_CARDS", "off").strip()
        # default on since 2026-12-07 (user decision: v3 stays after the final round, pass or fail)
        playbooks = env("AI_HEALTHCARE_PSYCHOLOGY_PLAYBOOKS", "on").strip()
        from ai_healthcare.agents.card_selector import DEFAULT_CARDS_PATH
        from ai_healthcare.agents.playbooks import DEFAULT_PLAYBOOKS_PATH
        return cls(
            psychology_playbooks=(None if playbooks.lower() in {"", "off", "0", "false"}
                                  else str(DEFAULT_PLAYBOOKS_PATH) if playbooks.lower() in {"on", "1", "true"}
                                  else playbooks),
            psychology_cards=(None if cards.lower() in {"", "off", "0", "false"}
                              else str(DEFAULT_CARDS_PATH) if cards.lower() in {"on", "1", "true"} else cards),
            psychology_collection=None if psychology.lower() in {"", "off", "0", "false"} else psychology,
            psychology_info_collection=(None if info.lower() in {"", "off", "0", "false"}
                                        else PSYCHOLOGY_INFO_COLLECTION if info.lower() in {"on", "1", "true"}
                                        else info),
            rag_translator_model=translator_model,
            ollama_url=env("AI_HEALTHCARE_OLLAMA_URL", cls.ollama_url),
            chat_model=env("AI_HEALTHCARE_CHAT_MODEL", cls.chat_model),
            qdrant_url=env("AI_HEALTHCARE_QDRANT_URL", cls.qdrant_url),
            collection=env("AI_HEALTHCARE_QDRANT_COLLECTION", DEFAULT_COLLECTION),
            rag_prompt_path=Path(
                env("AI_HEALTHCARE_RAG_PROMPT_PATH", str(default_prompt))
            ),
            top_k=int(env("AI_HEALTHCARE_TOP_K", str(cls.top_k))),
            rag_num_predict=int(
                env("AI_HEALTHCARE_RAG_NUM_PREDICT", str(cls.rag_num_predict))
            ),
            clarifier_enabled=env("AI_HEALTHCARE_CLARIFIER", "on").lower()
            not in {"off", "0", "false"},
            max_clarification_rounds=int(env("AI_HEALTHCARE_MAX_CLARIFICATION_ROUNDS", str(cls.max_clarification_rounds))),
            medication_db_path=Path(env("AI_HEALTHCARE_MEDICATION_DB", "data/local/medication_sources/medication_store.sqlite3")),
            # One switch for the whole candidate (contract medication_vi_blind_v5);
            # the single variables still override it.
            medication_label_sections=_optional_path(env(
                "AI_HEALTHCARE_MEDICATION_LABEL_SECTIONS", "on" if medication_return else "off")),
            medication_consistency_min=_optional_float(env("AI_HEALTHCARE_MEDICATION_CONSISTENCY_MIN", "off")),
            medication_interaction_labels=medication_return,
            medication_claim_verifier=medication_return,
            medication_prompt_path=Path(env(
                "AI_HEALTHCARE_MEDICATION_PROMPT_PATH",
                str(_PROMPTS / ("medication_agent_system_v4.md" if medication_return
                                else "medication_agent_system_v2.md")))),
            safety_classifier_enabled=env("AI_HEALTHCARE_SAFETY_CLASSIFIER", "on").lower()
            not in {"off", "0", "false"},
            red_flag_classifier_enabled=env("AI_HEALTHCARE_RED_FLAG_CLASSIFIER", "on").lower()
            not in {"off", "0", "false"},
            rag_query_mode=env("AI_HEALTHCARE_RAG_QUERY_MODE", cls.rag_query_mode),
            rag_require_quotes=env("AI_HEALTHCARE_RAG_REQUIRE_QUOTES", "on").lower()
            not in {"off", "0", "false"},
            rag_text_from_quotes=env("AI_HEALTHCARE_RAG_TEXT_FROM_QUOTES", "on").lower()
            not in {"off", "0", "false"},
            rag_list_quotes=env("AI_HEALTHCARE_RAG_LIST_QUOTES", "on").lower() not in {"off", "0", "false"},
            rag_selection=rag_selection,
            rag_method_check=env("AI_HEALTHCARE_RAG_METHOD_CHECK", "on").strip().lower() != "off",
            rag_subject_rewrite=env("AI_HEALTHCARE_RAG_SUBJECT_REWRITE", "on").strip().lower() not in {"off", "0", "false"},
            translation_cache=Path(env("AI_HEALTHCARE_TRANSLATION_CACHE", str(DEFAULT_TRANSLATION_CACHE))),
            rag_expand_chunks=int(env("AI_HEALTHCARE_RAG_EXPAND_CHUNKS", str(cls.rag_expand_chunks))),
            rag_other_hits=int(env("AI_HEALTHCARE_RAG_OTHER_HITS", str(cls.rag_other_hits))),
            rag_reranker=_reranker_path(env("AI_HEALTHCARE_RAG_RERANKER", "off")),
            followup_resolver=env("AI_HEALTHCARE_FOLLOWUP", "all").strip().lower(),
            rag_rerank_docs=int(env("AI_HEALTHCARE_RAG_RERANK_DOCS", str(cls.rag_rerank_docs))),
            symptom_lexicon=symptom_lexicon,
            rag_consistency_min=_optional_float(env("AI_HEALTHCARE_RAG_CONSISTENCY_MIN", str(cls.rag_consistency_min))),
            medication_require_quotes=env("AI_HEALTHCARE_MEDICATION_REQUIRE_QUOTES", "on").lower()
            not in {"off", "0", "false"},
            # Unset -> the class default (0.62); "off" disables the threshold.
            rag_score_threshold=_optional_float(
                env("AI_HEALTHCARE_RAG_SCORE_THRESHOLD", str(cls.rag_score_threshold))
            ),
        )


_PROMPTS = Path(__file__).resolve().parents[3] / "prompts"


def _optional_path(value: str | None) -> Path | None:
    if value is None or value.strip().lower() in {"", "off", "0", "false", "none"}:
        return None
    if value.strip().lower() == "on":
        return Path("data/local/medication_sources/label_sections_v1.sqlite3")
    return Path(value.strip())


def _optional_float(value: str | None) -> float | None:
    if value is None or value.strip().lower() in {"", "off", "none"}:
        return None
    return float(value)


@dataclass
class Runtime:
    service: ConversationService
    config: RuntimeConfig
    point_count: int
    closers: tuple = ()

    def close(self) -> None:
        for closer in self.closers:
            try:
                closer()
            except Exception:
                pass


DEFAULT_RERANKER_PATH = str(REPO_ROOT / "data" / "local" / "models" / "bge-reranker-v2-m3")


def _reranker_path(value: str) -> str | None:
    """AI_HEALTHCARE_RAG_RERANKER: off (default), on (the local bge-reranker-v2-m3 copy) or a model directory."""
    lowered = value.strip().lower()
    if lowered in {"", "off", "0", "false"}:
        return None
    return DEFAULT_RERANKER_PATH if lowered in {"on", "1", "true"} else value.strip()


def build_rag_retriever(config: RuntimeConfig, llm, embedder, store) -> UserTextRetriever:
    """Medical RAG retriever: user text only, [symptom anchoring,] then the configured query mode."""
    translator = None if config.rag_query_mode == "original" else QueryTranslator(provider=llm)
    dense = DenseRetriever(embedding_provider=embedder, vector_store=store)
    retriever = TranslatingRetriever(
        DocumentExpandingRetriever(dense, expand_chunks=config.rag_expand_chunks,
                                   max_other_hits=config.rag_other_hits,
                                   reranker=CrossEncoderReranker(config.rag_reranker) if config.rag_reranker else None,
                                   rerank_docs=config.rag_rerank_docs),
        translator,
        mode=config.rag_query_mode,  # type: ignore[arg-type]
    )
    if config.symptom_lexicon:
        retriever = SymptomAnchoredRetriever(retriever, search=dense, lexicon=SymptomLexicon.load(),
                                             expand_chunks=config.rag_expand_chunks,
                                             max_other_hits=config.rag_other_hits)
    return UserTextRetriever(retriever)


from ai_healthcare.agents.card_selector import CardLibrary, CardSelector  # noqa: E402


def build_psychology_info_rag(config: RuntimeConfig, llm, rag_llm, embedder, translator):
    """Reference block for Psychology Support: the medical RAG guards (verbatim
    quotes, numbers, semantic consistency, EN->VI translator) over the
    psychology corpus, with the psychology info prompt."""
    store = QdrantVectorStore(
        url=config.qdrant_url,
        config=VectorStoreConfig(collection_name=config.psychology_info_collection, vector_size=1024,
                                 distance="cosine", embedding_model=config.embedding_model),
    )
    store.ensure_collection()
    retriever = CopingRetriever(DenseRetriever(embedding_provider=embedder, vector_store=store),
                                QueryTranslator(provider=llm))
    agent = MedicalRAGAgent(
        provider=rag_llm,
        retriever=retriever,
        top_k=6,
        score_threshold=config.rag_score_threshold,
        system_prompt=PSYCHOLOGY_INFO_PROMPT.read_text(encoding="utf-8"),
        require_quotes=True,
        consistency=(SemanticConsistency(embedder, config.rag_consistency_min)
                     if config.rag_consistency_min is not None else None),
        translator=translator,
    )
    return agent, store


def build_psychology_retriever(config: RuntimeConfig, llm, embedder) -> tuple[CopingRetriever, QdrantVectorStore]:
    """Psychology corpus retriever: the user's Vietnamese words and their English
    translation (the corpus is mostly English plus the WHO guide in Vietnamese)."""
    store = QdrantVectorStore(
        url=config.qdrant_url,
        config=VectorStoreConfig(collection_name=config.psychology_collection, vector_size=1024,
                                 distance="cosine", embedding_model=config.embedding_model),
    )
    store.ensure_collection()
    retriever = CopingRetriever(DenseRetriever(embedding_provider=embedder, vector_store=store),
                                QueryTranslator(provider=llm))
    return retriever, store


def build_runtime(config: RuntimeConfig | None = None) -> Runtime:
    config = config or RuntimeConfig.from_env()

    # Check before ensure_collection(), which could create a missing one.
    probe = QdrantClient(url=config.qdrant_url, timeout=10.0)
    try:
        if not probe.collection_exists(config.collection):
            raise RuntimeError(
                f"Qdrant collection '{config.collection}' does not exist. "
                "Index it first (scripts/index_knowledge_corpus.py) or set "
                "AI_HEALTHCARE_QDRANT_COLLECTION. "
                "Refusing to create an empty collection automatically."
            )
        point_count = probe.count(
            collection_name=config.collection, exact=True
        ).count
        if point_count <= 0:
            raise RuntimeError(
                f"Qdrant collection '{config.collection}' is empty."
            )
    finally:
        probe.close()

    rag_prompt = config.rag_prompt_path.read_text(encoding="utf-8")

    llm = OllamaProvider(base_url=config.ollama_url, model=config.chat_model)
    rag_llm = OllamaProvider(
        base_url=config.ollama_url,
        model=config.chat_model,
        num_predict=config.rag_num_predict,
        timeout=300.0,
    )
    embedder = OllamaEmbeddingProvider(
        base_url=config.ollama_url, model=config.embedding_model
    )
    store = QdrantVectorStore(
        url=config.qdrant_url,
        config=VectorStoreConfig(
            collection_name=config.collection,
            vector_size=1024,
            distance="cosine",
            embedding_model=config.embedding_model,
        ),
    )

    medication_store = None
    label_sections = None
    translator = None
    psychology_store = None
    info_store = None
    try:
        store.ensure_collection()  # validates the existing configuration
        # Search with the user's own words only, never with system questions.
        retriever = UserTextRetriever(
            DenseRetriever(embedding_provider=embedder, vector_store=store)
        )

        symptom_agent = SymptomAgent(provider=llm)
        medication_store = MedicationDataStore(config.medication_db_path)
        if config.medication_label_sections is not None:
            from ai_healthcare.services.medication_label_sections import LabelSections
            label_sections = LabelSections(config.medication_label_sections)
        medication_agent = MedicationAgent(
            provider=rag_llm,
            data_store=medication_store,
            require_quotes=config.medication_require_quotes,
            label_sections=label_sections,
            consistency=(SemanticConsistency(embedder, config.medication_consistency_min)
                         if config.medication_consistency_min is not None else None),
            prompt_path=config.medication_prompt_path,
            interaction_label_claims=config.medication_interaction_labels,
            claim_verifier=ClaimVerifier(rag_llm) if config.medication_claim_verifier else None,
        )
        psychology_retriever = None
        if config.psychology_collection:
            psychology_retriever, psychology_store = build_psychology_retriever(config, llm, embedder)
        playbook_selector = (
            PlaybookSelector(provider=llm, library=PlaybookLibrary.load(Path(config.psychology_playbooks)))
            if config.psychology_playbooks else None)
        translator = (MedicalTranslator(base_url=config.ollama_url, model=config.rag_translator_model)
                      if config.rag_translator_model else None)
        info_rag = None
        if config.psychology_info_collection:
            info_rag, info_store = build_psychology_info_rag(config, llm, rag_llm, embedder, translator)
        psychology_agent = PsychologySupportAgent(
            provider=llm,
            **({"prompt_path": PSYCHOLOGY_V4_PROMPT_PATH} if playbook_selector else {}),
            playbook_selector=playbook_selector,
            risk_classifier=(
                SafetyRiskClassifier(provider=llm)
                if config.safety_classifier_enabled
                else None
            ),
            retriever=psychology_retriever,
            card_selector=(CardSelector(provider=llm, library=CardLibrary.load(Path(config.psychology_cards)))
                           if config.psychology_cards else None),
            language_guard=bool(config.psychology_cards or config.psychology_playbooks),
            info_rag=info_rag,
            # Quotes make the grounded JSON longer than the 512-token default.
            generation_config=GenerationConfig(num_predict=1536) if psychology_retriever else None,
            consistency=(SemanticConsistency(embedder, config.rag_consistency_min)
                         if psychology_retriever and config.rag_consistency_min is not None else None),
        )
        rag_agent = MedicalRAGAgent(
            provider=rag_llm,
            retriever=build_rag_retriever(config, llm, embedder, store),
            top_k=config.top_k,
            score_threshold=config.rag_score_threshold,
            system_prompt=rag_prompt,
            require_quotes=config.rag_require_quotes,
            consistency=(SemanticConsistency(embedder, config.rag_consistency_min)
                         if config.rag_consistency_min is not None else None),
            translator=translator,
            answer_frame=config.symptom_lexicon,
            topic_name=SymptomLexicon.load().name_for_title if config.symptom_lexicon else None,
            text_from_quotes=config.rag_text_from_quotes,
            allow_list_quotes=config.rag_list_quotes,
            segment_translator=(SegmentTranslator(TranslationCache(config.translation_cache), live=translator)
                                if config.rag_selection else None),
            method_checker=MethodChecker(rag_llm) if config.rag_selection and config.rag_method_check else None,
        )

        registry = AgentRegistry()
        registry.register(symptom_agent)
        registry.register(rag_agent)
        registry.register(medication_agent)
        registry.register(psychology_agent)
        orchestrator = Orchestrator(
            enabled_agents={"symptom", "medical_rag", "medication", "psychology_support"},
            registry=registry,
        )
        commander = Commander(provider=llm, orchestrator=orchestrator)

        clarifier = None
        if config.clarifier_enabled:
            clarifier = EvidenceGroundedClarifier(
                provider=llm,
                retriever=retriever,
                system_prompt=config.clarifier_prompt_path.read_text(
                    encoding="utf-8"
                ),
            )

        service = ConversationService(
            commander=commander,
            symptom_agent=symptom_agent,
            medical_rag_agent=rag_agent,
            clarifier=clarifier,
            policy=GatePolicy(max_clarification_rounds=config.max_clarification_rounds),
            medication_agent=medication_agent,
            psychology_agent=psychology_agent,
            followup_resolver=(FollowUpResolver(provider=llm)
                               if config.followup_resolver in {"on", "all"} else None),
            followup_for_referents=config.followup_resolver == "all",
            subject_rewrite=config.rag_subject_rewrite,
            red_flag_screen=RedFlagScreen(
                classifier=(
                    RedFlagClassifier(provider=llm)
                    if config.red_flag_classifier_enabled
                    else None
                ),
            ),
        )
    except Exception:
        if medication_store is not None:
            medication_store.close()
        if label_sections is not None:
            label_sections.close()
        store.close()
        embedder.close()
        llm.close()
        rag_llm.close()
        if translator is not None:
            translator.close()
        if psychology_store is not None:
            psychology_store.close()
        if info_store is not None:
            info_store.close()
        raise

    return Runtime(
        service=service,
        config=config,
        point_count=point_count,
        closers=(store.close, embedder.close, llm.close, rag_llm.close, medication_store.close,
                 *((translator.close,) if translator is not None else ()),
                 *((label_sections.close,) if label_sections is not None else ()),
                 *((psychology_store.close,) if psychology_store is not None else ()),
                 *((info_store.close,) if info_store is not None else ())),
    )
