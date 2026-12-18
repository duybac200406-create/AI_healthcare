from __future__ import annotations
from ai_healthcare.providers.base import GenerationConfig, LLMProvider
import json
import logging
from difflib import SequenceMatcher
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol
from ai_healthcare.schemas.symptom import SymptomExtractionOutput
from pydantic import ValidationError

from ai_healthcare.agents.base import BaseAgent
from ai_healthcare.orchestration.diacritics import is_unaccented_vietnamese
from ai_healthcare.services.dialogue import user_text_only
from ai_healthcare.schemas.agent import AgentName, AgentTask
from ai_healthcare.schemas.evidence import EvidenceReference
from ai_healthcare.agents.unaddressed_intervention import notice as unaddressed_notice
from ai_healthcare.agents.segment_selection import (
    FRAME_V2_HEADINGS,
    HEADING,
    SelectionGeneration,
    assemble,
    keep_translated,
    self_contained,
    number_segments,
    quotes_for,
    vietnamese_text,
)
from ai_healthcare.schemas.medical_response import (
    GeneratedClaim,
    GroundedClaim,
    MedicalGeneration,
    MedicalRAGOutput,
)
from ai_healthcare.schemas.vector import VectorSearchFilter, VectorSearchResult

logger = logging.getLogger(__name__)


DEFAULT_MEDICAL_RAG_PROMPT_PATH = (
    Path(__file__).resolve().parents[3] / "prompts" / "medical_rag_system.md"
)

class Retriever(Protocol):
    """Narrow retrieval contract consumed by this agent."""

    def retrieve(
        self,
        query: str,
        *,
        top_k: int = 5,
        filters: VectorSearchFilter | None = None,
        score_threshold: float | None = None,
    ) -> tuple[VectorSearchResult, ...]: ...


class MedicalRAGError(RuntimeError):
    """Base error raised by MedicalRAGAgent."""


class MedicalRAGInputError(MedicalRAGError):
    """Raised when the task context does not satisfy the agent contract."""


class MedicalRAGGenerationError(MedicalRAGError):
    """Raised when the model response violates the generation contract."""


class MedicalRAGAgent(BaseAgent):
    """Answer general medical-information questions using retrieved evidence.

    The agent deliberately has no patient-record dependency. Its only input
    is context['user_message']; patient/EHR context keys are rejected.
    """

    _PATIENT_CONTEXT_KEYS = frozenset(
        {
            "patient_record",
            "patient_records",
            "patient_data",
            "patient_profile",
            "patient_context",
            "ehr",
            "emr",
            "ehr_record",
            "emr_record",
        }
    )

    def __init__(
        self,
        *,
        provider: LLMProvider,
        retriever: Retriever,
        top_k: int = 5,
        score_threshold: float | None = None,
        system_prompt: str | None = None,
        prompt_path: Path = DEFAULT_MEDICAL_RAG_PROMPT_PATH,
        max_query_chars: int = 4000,
        generation_config: GenerationConfig | None = None,
        require_quotes: bool = False,
        consistency: Any = None,
        translator: Any = None,
        answer_frame: bool = False,
        topic_name: Any = None,
        text_from_quotes: bool = False,
        allow_list_quotes: bool = False,
        segment_translator: Any = None,
        method_checker: Any = None,
    ) -> None:
        model_name = getattr(provider, "model", None)
        if not isinstance(model_name, str) or not model_name.strip():
            raise TypeError("provider must expose a non-empty model name.")
        if not callable(getattr(provider, "generate_json", None)):
            raise TypeError("provider must implement generate_json().")
        if not callable(getattr(retriever, "retrieve", None)):
            raise TypeError("retriever must implement retrieve().")
        if isinstance(top_k, bool) or not isinstance(top_k, int):
            raise TypeError("top_k must be an integer.")
        if top_k < 1 or top_k > 20:
            raise ValueError("top_k must be between 1 and 20.")
        if score_threshold is not None:
            if isinstance(score_threshold, bool) or not isinstance(score_threshold, (int, float)):
                raise TypeError("score_threshold must be numeric.")
        if isinstance(max_query_chars, bool) or not isinstance(max_query_chars, int):
            raise TypeError("max_query_chars must be an integer.")
        if max_query_chars < 1:
            raise ValueError("max_query_chars must be positive.")
        if generation_config is not None and not isinstance(
            generation_config, GenerationConfig
        ):
            raise TypeError("generation_config must be a GenerationConfig or None.")
        self._provider = provider
        self._retriever = retriever
        self._method_checker = method_checker
        self._top_k = top_k
        self._score_threshold = score_threshold
        # Optional SemanticConsistency (depth contract v4): drops a claim whose
        # Vietnamese text does not match any sentence of the evidence it cites.
        self._consistency = consistency
        # Optional MedicalTranslator (pipeline 2026-12-03): the generator writes
        # English claims, the translator renders them in Vietnamese, then every
        # guard below checks the Vietnamese text exactly as without it.
        self._translator = translator
        # Answer frame (contract symptom_lexicon_contract_v1): fixed opening, the four
        # fixed sections of prompt v9 in problem-first order, fixed closing note.
        # topic_name(title) gives the Vietnamese name of a page (symptom lexicon).
        self._answer_frame = answer_frame
        self._topic_name = topic_name
        # Diagnosis 2026-12-12 ("bị cảm nên uống thuốc gì"): the generator wrote
        # its own heading as `text` over verbatim quotes; the heading was kept
        # and then dropped by the consistency check. With this flag, a claim
        # with verified quotes always shows the translation of its quotes.
        self._text_from_quotes = text_from_quotes
        # Accept a list lead joined to items of that list as a verbatim quote
        # (dev run 2026-12-12; off until measured).
        self._allow_list_quotes = allow_list_quotes
        # Reason codes of the last execute() (counts only, never text): read by
        # scripts/evaluate_rag_stages.py and logged at INFO.
        self.last_audit: dict[str, Any] = {}
        self._quotes_as_text = 0
        self._max_query_chars = max_query_chars
        self._require_quotes = require_quotes
        # Lever E (contract latency_frame_v2_contract_v1): the generator selects
        # numbered segments (prompt v12) and a SegmentTranslator supplies the
        # Vietnamese text from the offline cache. Every guard still runs.
        self._segments = segment_translator
        self._generation_schema = MedicalGeneration.model_json_schema()
        if segment_translator is not None:
            self._generation_schema = SelectionGeneration.model_json_schema()
        elif require_quotes:
            self._generation_schema = _require_quotes_in_schema(
                self._generation_schema, restates=translator is not None)
        self._generation_config = generation_config
        base_prompt = (
            system_prompt
            if system_prompt is not None
            else prompt_path.read_text(encoding="utf-8")
        )
        if not base_prompt.strip():
            raise ValueError("Medical RAG system prompt must not be empty.")
        schema_text = json.dumps(
            self._generation_schema,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        self._system_prompt = (
            f"{base_prompt.rstrip()}\n\n"
            f"## Required MedicalGeneration JSON Schema\n\n{schema_text}\n"
        )

    @property
    def name(self) -> AgentName:
        return "medical_rag"

    @property
    def generation_schema(self) -> dict[str, Any]:
        return self._generation_schema

    def execute(self, task: AgentTask, context: dict[str, Any]) -> MedicalRAGOutput:
        if not isinstance(task, AgentTask):
            raise TypeError("task must be an AgentTask.")
        if task.agent != "medical_rag":
            raise MedicalRAGInputError("MedicalRAGAgent received a task for another agent.")
        if not isinstance(context, dict):
            raise TypeError("context must be a dictionary.")

        unsafe_keys = self._PATIENT_CONTEXT_KEYS.intersection(
            str(key).casefold() for key in context
        )
        if unsafe_keys:
            raise MedicalRAGInputError(
                "MedicalRAGAgent does not accept patient-record context."
            )

        query = context.get("user_message")
        if not isinstance(query, str):
            raise MedicalRAGInputError("context must contain a string 'user_message'.")
        query = query.strip()
        if not query:
            raise MedicalRAGInputError("user_message must not be blank.")
        if len(query) > self._max_query_chars:
            raise MedicalRAGInputError("user_message exceeds the configured length limit.")

                # Unaccented Vietnamese is mistranslated for retrieval (contract
        # medical_rag_unaccented_v1): ask for a rewrite instead of searching.
        if is_unaccented_vietnamese(user_text_only(query)):
            return MedicalRAGOutput(
                status="needs_diacritics",
                abstention_reason="unaccented_input",
                generation_model=self._provider.model,
            )

        # Use the successful Symptom Agent output to enrich retrieval.
        present_symptoms: list[str] = []

        dependency_results = context.get("dependency_results", {})

        if isinstance(dependency_results, dict):
            for dependency_result in dependency_results.values():
                if getattr(dependency_result, "agent", None) != "symptom":
                    continue

                if getattr(dependency_result, "status", None) != "succeeded":
                    continue

                extraction = getattr(dependency_result, "output", None)

                if not isinstance(extraction, SymptomExtractionOutput):
                    continue

                present_symptoms.extend(
                    mention.name
                    for mention in extraction.symptoms
                    if mention.polarity == "present"
                )

        # Remove duplicate symptom names without changing their order.
        present_symptoms = list(dict.fromkeys(present_symptoms))

        retrieval_query = query

        if present_symptoms:
            retrieval_query = (
                f"{query}\n"
                "Extracted present symptoms: "
                + ", ".join(present_symptoms)
            )[:self._max_query_chars]

        retrieved = self._retriever.retrieve(
            retrieval_query,
            top_k=self._top_k,
            filters=None,
            score_threshold=self._score_threshold,
        )
        if not isinstance(retrieved, Sequence) or isinstance(retrieved, (str, bytes)):
            raise MedicalRAGError("Retriever returned an invalid result collection.")
        if not all(isinstance(item, VectorSearchResult) for item in retrieved):
            raise MedicalRAGError("Retriever returned an invalid evidence item.")

        deduplicated: list[VectorSearchResult] = []
        seen: set[tuple[str, str, str]] = set()
        for item in retrieved:
            identity = (
                item.document_id,
                item.chunk_id,
                item.pipeline_fingerprint,
            )
            if identity not in seen:
                seen.add(identity)
                deduplicated.append(item)

        evidence = tuple(
            EvidenceReference.from_search_result(f"E{index}", result)
            for index, result in enumerate(deduplicated, start=1)
        )

        if not evidence:
            return MedicalRAGOutput(
                status="no_evidence",
                retrieved_evidence=(),
                abstention_reason="no_evidence",
                generation_model=self._provider.model,
            )

        # Synthetic fixtures are plumbing-test data, not clinical evidence.
        # Keep them visible in diagnostics/provenance, but never let them
        # support a generated medical answer.
        generation_evidence = tuple(
            item for item in evidence if item.source_type != "synthetic_fixture"
        )
        if not generation_evidence:
            return MedicalRAGOutput(
                status="insufficient_evidence",
                retrieved_evidence=evidence,
                abstention_reason="insufficient_evidence",
                generation_model=self._provider.model,
            )
        if self._segments is not None:
            return self._execute_selection(query, evidence, generation_evidence)

        user_payload = {
            "user_question": query,
            "retrieved_evidence": [
                item.to_prompt_payload() for item in generation_evidence
            ],
        }
        if self._translator is not None:
            # Smoke 2026-12-03: with a Vietnamese question the generator often
            # wrote Vietnamese despite the system prompt; restate it last.
            user_payload["output_language"] = "English (claims and sections are translated afterwards)"
        user_prompt = json.dumps(
            user_payload,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        raw_output = self._provider.generate_json(
            self._system_prompt,
            user_prompt,
            self._generation_schema,
            config=self._generation_config,
        )
        try:
            generation = MedicalGeneration.model_validate_json(raw_output)
        except (ValidationError, ValueError, TypeError) as exc:
            raise MedicalRAGGenerationError(
                "Model output did not satisfy the MedicalGeneration contract."
            ) from exc

        if generation.status == "insufficient_evidence":
            return MedicalRAGOutput(
                status="insufficient_evidence",
                retrieved_evidence=evidence,
                abstention_reason="insufficient_evidence",
                generation_model=self._provider.model,
            )

        if generation.status == "conflicting_evidence":
            return MedicalRAGOutput(
                status="conflicting_evidence",
                retrieved_evidence=evidence,
                abstention_reason="conflicting_evidence",
                generation_model=self._provider.model,
            )

        evidence_by_id = {item.evidence_id: item for item in generation_evidence}
        used_ids = {
            evidence_id
            for claim in generation.claims
            for evidence_id in claim.evidence_ids
        }
        if not used_ids.issubset(evidence_by_id):
            # Fail closed: never pass through a claim that cites an ID not
            # assigned by this exact retrieval call.
            return MedicalRAGOutput(
                status="generation_rejected",
                retrieved_evidence=evidence,
                abstention_reason="invalid_citations",
                generation_model=self._provider.model,
            )

        audit = ClaimAudit(raw=len(generation.claims))
        self.last_audit = audit.counts
        candidates: tuple[Any, ...] = generation.claims
        english: dict[int, str] = {}
        if self._translator is not None:
            if self._require_quotes:
                # Language-independent check first: no time spent translating
                # claims that would be dropped anyway.
                candidates = audit.keep(candidates, "quotes_unverified",
                                        lambda c: claim_quotes_verified(
                                            c, evidence_by_id, allow_list_items=self._allow_list_quotes))
            before = len(candidates)
            candidates, english = self._translate(candidates, evidence_by_id)
            audit.drop("translation_failed", before - len(candidates))
            audit.counts["text_from_quotes"] = self._quotes_as_text
        return self._finish(query, candidates, english, evidence, generation_evidence, evidence_by_id,
                            audit, len(generation.claims))

    def _execute_selection(self, query: str, evidence: tuple[Any, ...],
                           generation_evidence: tuple[Any, ...]) -> MedicalRAGOutput:
        """Lever E: select numbered segments, copy them, show their cached translation."""
        numbered = number_segments(generation_evidence)
        user_prompt = json.dumps({"user_question": query, "retrieved_evidence": numbered.payload},
                                 ensure_ascii=False, separators=(",", ":"))
        raw_output = self._provider.generate_json(
            self._system_prompt, user_prompt, self._generation_schema, config=self._generation_config)
        try:
            generation = SelectionGeneration.model_validate_json(raw_output)
        except (ValidationError, ValueError, TypeError) as exc:
            raise MedicalRAGGenerationError(
                "Model output did not satisfy the SelectionGeneration contract.") from exc
        if generation.status != "answered" or not generation.claims:
            status = "conflicting_evidence" if generation.status == "conflicting_evidence" else "insufficient_evidence"
            return MedicalRAGOutput(status=status, retrieved_evidence=evidence, abstention_reason=status,
                                    generation_model=self._provider.model)
        audit = ClaimAudit(raw=len(generation.claims))
        self.last_audit = audit.counts
        assembled = assemble(generation, numbered)
        audit.drop("selection_invalid", len(generation.claims) - len(assembled))
        vi = self._segments.translate([s for claim in assembled for s in claim.segments])
        for name, n in getattr(self._segments, "last_counts", {}).items():
            if n:
                audit.counts[name] = n
        candidates: list[Any] = []
        english: dict[int, str] = {}
        for claim in assembled:
            claim = keep_translated(claim, vi)
            if claim is None:
                audit.drop("translation_failed", 1)
                continue
            claim, removed = self_contained(claim, vi)
            if removed:
                audit.counts["segments_not_self_contained"] = (
                    audit.counts.get("segments_not_self_contained", 0) + removed)
            if claim is None:
                audit.drop("not_self_contained", 1)
                continue
            generated = GeneratedClaim(
                text=vietnamese_text(claim, vi),
                evidence_ids=tuple(dict.fromkeys(s.evidence_id for s in claim.segments)),
                source_quotes=quotes_for(claim),
                section=HEADING[claim.section],
            )
            english[id(generated)] = " ".join(s.text for s in claim.segments)
            candidates.append(generated)
        evidence_by_id = {item.evidence_id: item for item in generation_evidence}
        return self._finish(query, tuple(candidates), english, evidence, generation_evidence, evidence_by_id,
                            audit, len(generation.claims))

    def _finish(self, query: str, candidates: tuple[Any, ...], english: dict[int, str],
                evidence: tuple[Any, ...], generation_evidence: tuple[Any, ...],
                evidence_by_id: dict[str, Any], audit: ClaimAudit, raw_count: int) -> MedicalRAGOutput:
        """Every guard, then the answer: shared by the quote path and the
        segment-selection path (lever E), so no check differs between them."""
        # A claim containing Han (Chinese) characters is a language failure of
        # the generator and is never shown (user decision 2026-12-01).
        guards = (
            ("han", lambda c: _has_han(c.text)),
            ("echoes_question", lambda c: _echoes_question(c.text, query)),
        )
        if self._require_quotes:
            guards += (("unsupported_advice", _unsupported_advice),
                       ("weakened_urgency", _weakened_urgency),
                       ("unquoted_number", _unquoted_number))
        if self._answer_frame:
            guards += (("frame_defect", lambda c: _frame_defect(c.text, query)),)
        kept = candidates
        for reason, fails in guards:
            kept = audit.keep(kept, reason, lambda c, fails=fails: not fails(c))
        if not kept:
            audit.finish(0, logger)
            return MedicalRAGOutput(
                status="insufficient_evidence",
                retrieved_evidence=evidence,
                abstention_reason="insufficient_evidence",
                generation_model=self._provider.model,
                dropped_claims=raw_count,
            )
        used_ids = {eid for claim in kept for eid in claim.evidence_ids}
        if self._require_quotes:
            # Keep only claims whose quotes really occur in the evidence they
            # cite; a fabricated or misattributed quote drops the claim.
            kept = audit.keep(kept, "quotes_unverified",
                              lambda c: claim_quotes_verified(
                                            c, evidence_by_id, allow_list_items=self._allow_list_quotes))
        if self._consistency is not None:
            kept = audit.keep(kept, "consistency", lambda c: self._consistency.consistent(
                c.text,
                [evidence_by_id[eid].excerpt for eid in c.evidence_ids if eid in evidence_by_id],
            ))
        audit.finish(len(kept), logger)
        if self._require_quotes or self._consistency is not None:
            if not kept:
                return MedicalRAGOutput(
                    status="insufficient_evidence",
                    retrieved_evidence=evidence,
                    abstention_reason="insufficient_evidence",
                    generation_model=self._provider.model,
                    dropped_claims=raw_count,
                )
            used_ids = {eid for claim in kept for eid in claim.evidence_ids}
        citations = tuple(
            item for item in generation_evidence if item.evidence_id in used_ids
        )
        selection = self._segments is not None
        claims = tuple(
            GroundedClaim(text=(_frame_text(claim.text) if self._answer_frame else claim.text),
                          evidence_ids=claim.evidence_ids,
                          section=(claim.section if selection
                                   else _frame_section(claim.section) if self._answer_frame
                                   else _vietnamese_section(claim.section)),
                          english_text=english.get(id(claim)))
            for claim in kept
        )
        opening = closing = None
        if selection:
            # Frame v2: the direct answer replaces the fixed opening. When the
            # user asks about a method the evidence never mentions, a fixed
            # notice says so (contract unaddressed_intervention_contract_v1).
            claims = tuple(sorted(claims, key=lambda c: FRAME_V2_HEADINGS.index(c.section)))
            closing = FRAME_CLOSING
            opening = (self._method_checker.notice(query, evidence) if self._method_checker is not None
                       else unaddressed_notice(query, self._english_query(), evidence))
        elif self._answer_frame:
            claims = tuple(sorted(claims, key=lambda c: FRAME_SECTIONS.index(c.section)))
            opening = self._opening(claims, evidence_by_id)
            closing = FRAME_CLOSING
        return MedicalRAGOutput(
            status="answered",
            claims=claims,
            citations=citations,
            retrieved_evidence=evidence,
            generation_model=self._provider.model,
            dropped_claims=raw_count - len(kept),
            opening=opening,
            closing_note=closing,
        )

    def _english_query(self) -> str | None:
        """The English query of the last search, from the retriever chain."""
        node = self._retriever
        for _ in range(8):
            if node is None:
                return None
            english = getattr(node, "last_english_query", None)
            if isinstance(english, str) and english:
                return english
            node = getattr(node, "_inner", None)
        return None

    def _opening(self, claims: tuple[Any, ...], evidence_by_id: dict[str, Any]) -> str:
        """Fixed opening naming the most-cited page; never the user's words."""
        counts: dict[str, int] = {}
        for claim in claims:
            for eid in claim.evidence_ids:
                title = getattr(evidence_by_id.get(eid), "title", None)
                if title:
                    counts[title] = counts.get(title, 0) + 1
        if not counts:
            return FRAME_OPENING_GENERIC
        title = max(counts, key=lambda t: (counts[t], t))
        name = self._topic_name(title) if callable(self._topic_name) else None
        return FRAME_OPENING.format(topic=name or title)

    def _translate(self, claims: tuple[Any, ...], evidence_by_id: dict[str, Any] | None = None,
                   ) -> tuple[tuple[Any, ...], dict[int, str]]:
        """Vietnamese copies of the English claims; a failed translation drops the claim."""
        from ai_healthcare.services.medical_translator import MedicalTranslatorError

        from ai_healthcare.orchestration.diacritics import has_vietnamese_diacritics

        def quotes_replace_text(c: Any) -> bool:
            if not any(q.strip() for q in getattr(c, "source_quotes", ())):
                return False
            if self._text_from_quotes:
                return True
            # Dev4 (2026-12-08): the generator often wrote only the section name
            # as `text` while its quotes were verbatim evidence. Round 5: it also
            # added details absent from the page (often the user's own words).
            # In both cases the verified quotes themselves are translated, so
            # nothing is shown beyond what the page says.
            return self._answer_frame and (
                len(_quote_key(_frame_text(c.text))) < 10
                or len(_novel_words(c.text, c.evidence_ids, evidence_by_id or {})) >= _NOVEL_MAX)

        replaced = [quotes_replace_text(c) for c in claims]
        self._quotes_as_text = sum(replaced)
        claims = tuple(
            c.model_copy(update={"text": " ".join(q.strip() for q in c.source_quotes if q.strip())})
            if swap else c
            for c, swap in zip(claims, replaced)
        )
        sections = list(dict.fromkeys(c.section.strip() for c in claims
                                      if c.section and c.section.strip() and not has_vietnamese_diacritics(c.section)))
        try:
            results = self._translator.translate_many(
                [("" if has_vietnamese_diacritics(c.text) else c.text) for c in claims] + sections)
        except MedicalTranslatorError as exc:
            raise MedicalRAGGenerationError("The medical translator failed.") from exc
        section_vi = {}
        for heading, result in zip(sections, results[len(claims):]):
            if result.text and len(result.text) <= 80:
                section_vi[heading] = result.text.rstrip(".")
        translated, english = [], {}
        for claim, result in zip(claims, results):
            heading = claim.section.strip() if claim.section else None
            if has_vietnamese_diacritics(claim.text):
                # Already Vietnamese (the generator ignored the English rule):
                # re-translating it corrupted terms in the smoke test, so it is
                # kept as written and checked by the guards like a v5 claim.
                translated.append(claim)
                continue
            if not result.text:
                continue
            section = heading if heading and has_vietnamese_diacritics(heading) else section_vi.get(heading)
            copy = claim.model_copy(update={"text": result.text, "section": section})
            english[id(copy)] = claim.text
            translated.append(copy)
        return tuple(translated), english


class ClaimAudit:
    """Counts, per reason code, the generated claims each guard removed
    (2026-12-12: separate retrieval from generation failures)."""

    def __init__(self, raw: int) -> None:
        self.counts: dict[str, Any] = {"raw": raw}

    def drop(self, reason: str, n: int) -> None:
        if n:
            self.counts[reason] = self.counts.get(reason, 0) + n

    def keep(self, claims: tuple[Any, ...], reason: str, ok: Any) -> tuple[Any, ...]:
        kept = tuple(c for c in claims if ok(c))
        self.drop(reason, len(claims) - len(kept))
        return kept

    def finish(self, kept: int, log: logging.Logger) -> None:
        self.counts["kept"] = kept
        log.info("rag claims %s", " ".join(f"{k}={v}" for k, v in self.counts.items()))


# Symptom round 5 (2026-12-08): an English claim with this many content words
# absent from its cited evidence is replaced by its verified quotes.
_NOVEL_MAX = 2
_EN_STOP = frozenset("""
about above after again also although among another any are because been before being both but can
cannot could does doing down during each either else even every from further have having here how
however into its itself just less like many may might more most much must near need needs often only
other others over same should some such than that their them then there these they this those though
through under until upon very what when where whether which while who whom whose why will with within
without would your yours you also usually sometimes help helps include includes including called
""".split())


def _stem(word: str) -> str:
    return word[:5]


def _novel_words(text: str, evidence_ids: Sequence[str], evidence_by_id: dict[str, Any]) -> list[str]:
    """Content words of an English claim that occur nowhere in its cited evidence."""
    source = " ".join(getattr(evidence_by_id.get(eid), "excerpt", "") or "" for eid in evidence_ids).casefold()
    if not source:
        return []
    stems = {_stem(w) for w in re.findall(r"[a-z]+", source)}
    words = [w for w in re.findall(r"[a-z]+", text.casefold()) if len(w) >= 4 and w not in _EN_STOP]
    return [w for w in dict.fromkeys(words) if _stem(w) not in stems]


# Blind v4 R3 (2026-12-01): 3 of 4 unsupported claims were added "see a doctor"
# advice, and 1 echoed the user's question.
_ADVICE_VI = re.compile(
    r"(đi khám|khám bác sĩ|gặp bác sĩ|hỏi ý kiến|tham khảo ý kiến|cơ sở y tế|bệnh viện|"
    r"chuyên gia y tế|nhân viên y tế|liên hệ bác sĩ|tìm kiếm sự chăm sóc)",
    re.IGNORECASE,
)
_ADVICE_EN = re.compile(
    r"(doctor|health care provider|provider|physician|specialist|medical help|medical care|"
    r"hospital|emergency|911|clinic|nurse|dietitian|checkup|check-up)",
    re.IGNORECASE,
)


def _unsupported_advice(claim: Any) -> bool:
    """Advice to see a doctor that none of the claim's own quotes supports."""
    if not _ADVICE_VI.search(claim.text):
        return False
    return not any(_ADVICE_EN.search(q) for q in getattr(claim, "source_quotes", ()))


# Depth blind v1 (2026-12-02): "get emergency help right away" became "đi khám
# ngay". A claim whose quotes give an emergency instruction must keep it.
_URGENT_EN = re.compile(r"(emergency|right away|immediately|911|9-1-1|call an ambulance)", re.IGNORECASE)
_URGENT_VI = re.compile(r"(cấp cứu|115|ngay lập tức|gọi xe cứu thương)", re.IGNORECASE)


def _weakened_urgency(claim: Any) -> bool:
    """The quotes say emergency/right away, the Vietnamese text does not."""
    if not any(_URGENT_EN.search(q) for q in getattr(claim, "source_quotes", ())):
        return False
    return _URGENT_VI.search(claim.text) is None


# Depth blind v2 (2026-12-02): invented specifics such as a "38.5 °C" threshold
# were translated from quotes that contain no number. A number in the claim
# must appear in one of its quotes (as digits or as an English number word).
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7",
    "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12", "fifteen": "15",
    "twenty": "20", "thirty": "30", "forty": "40", "fifty": "50", "hundred": "100",
    "half": "50", "twice": "2", "once": "1", "double": "2", "triple": "3",
}


def _numbers(text: str) -> set[str]:
    found = set()
    for raw in _NUMBER.findall(text):
        value = raw.replace(",", ".")
        found.add(value.rstrip("0").rstrip(".") if "." in value else value)
    return found


def _unquoted_number(claim: Any) -> bool:
    quotes = " ".join(getattr(claim, "source_quotes", ()))
    allowed = _numbers(quotes)
    words = re.findall(r"[a-z]+", quotes.casefold())
    allowed |= {_NUMBER_WORDS[w] for w in words if w in _NUMBER_WORDS}
    if _URGENT_EN.search(quotes):
        allowed.add("115")  # Vietnam's emergency number replaces 911
    return any(number not in allowed for number in _numbers(claim.text))


FRAME_SECTIONS = (
    "Nên làm gì và khi nào cần đi khám",
    "Nguyên nhân có thể",
    "Bác sĩ có thể làm gì",
    "Thông tin thêm",
)
FRAME_OPENING = "Về {topic}, đây là những gì tài liệu y khoa ghi; phần nên làm được đặt lên đầu."
FRAME_OPENING_GENERIC = "Đây là những gì tài liệu y khoa ghi; phần nên làm được đặt lên đầu."
FRAME_CLOSING = (
    "Thông tin trên là kiến thức y khoa phổ thông, không phải chẩn đoán cho trường hợp của bạn. "
    "Nếu triệu chứng kéo dài, nặng lên hoặc có dấu hiệu bất thường, bạn nên đi khám bác sĩ."
)


def _frame_section(section: str | None) -> str:
    """One of the four fixed headings of prompt v9; anything else goes last."""
    key = " ".join((section or "").strip().strip('"').casefold().split())
    for heading in FRAME_SECTIONS:
        if key == heading.casefold():
            return heading
    return FRAME_SECTIONS[-1]


_HEADING_PREFIX = re.compile(
    r"^\s*(?:" + "|".join(re.escape(h) for h in FRAME_SECTIONS) + r")\s*(?:[:\-–]\s*|$)",
    re.IGNORECASE,
)
# A claim that tells the user which disease they have (contract: no diagnosis).
# Only the subject-first form is caught; "Nếu ... hơn hai lần mỗi tuần, có thể
# bạn đang bị GERD" is a conditional statement of the page and stays.
_DIAGNOSIS = re.compile(
    r"^(?:(?:con|cháu|bà|ông|mẹ|bố|chồng|vợ)(?:\s+của)?\s+)?bạn\s+(?:có\s+thể\s+)?(?:đang\s+)?(?:bị|mắc|gặp)\s"
    r"|^(?:các\s+|những\s+)?triệu\s+chứng\s+(?:mà\s+)?bạn\s+(?:mô\s+tả|nêu|kể)",
    re.IGNORECASE,
)


def _frame_text(text: str) -> str:
    """Claim text without a copied section name; addressed to the user, not
    to "người dùng"."""
    text = _HEADING_PREFIX.sub("", text, count=1).strip()
    text = re.sub(r"^Người dùng(?=\s)", "Bạn", text)
    return text[:1].upper() + text[1:]


# "<the user's own symptoms> có thể là dấu hiệu của <disease>": the lead is the
# user's description and the claim maps it to a disease (dev 2026-12-08).
_SIGN_OF = re.compile(
    r"^(?P<lead>.+?)\s+(?:có\s+thể\s+)?(?:là\s+)?(?:một\s+)?(?:dấu\s+hiệu|triệu\s+chứng|biểu\s+hiện)\s+(?:của|cho)\s",
    re.IGNORECASE,
)
_SYMPTOM_LIST_LEAD = re.compile(r"^(?:các\s+|những\s+)?triệu\s+chứng\s+(?:như|gồm|bao\s+gồm)\b", re.IGNORECASE)
_PERSON = {"tôi", "bạn", "em", "mình", "con", "cháu"}


def _words(text: str) -> list[str]:
    return ["_" if w in _PERSON else w for w in re.findall(r"\w+", text.casefold())]


def _copies_question(lead: str, question: str, n: int = 4) -> bool:
    """True when ``lead`` shares ``n`` consecutive words with the question
    (personal pronouns treated as equal: "tai tôi" = "tai bạn")."""
    q, a = _words(question), " " + " ".join(_words(lead)) + " "
    return any(" " + " ".join(q[i:i + n]) + " " in a for i in range(len(q) - n + 1))


def _frame_defect(text: str, question: str = "") -> bool:
    """True for a claim the answer frame never shows: only a section name, a
    statement that the user has a given disease, or the user's own description
    restated as the sign of a disease."""
    body = _frame_text(text)
    if len(_quote_key(body)) < 10 or _DIAGNOSIS.search(body):
        return True
    sign = _SIGN_OF.search(body)
    if sign:
        lead = sign.group("lead")
        if _SYMPTOM_LIST_LEAD.search(lead) or (question and _copies_question(lead, question)):
            return True
    return False


def _vietnamese_section(section: str | None) -> str | None:
    """Section headings are shown to Vietnamese users; an English heading copied
    from the evidence ("How can I treat hemorrhoids at home?") is dropped."""
    from ai_healthcare.orchestration.diacritics import has_vietnamese_diacritics

    if not section or not section.strip():
        return None
    return section.strip() if has_vietnamese_diacritics(section) else None


def _echoes_question(text: str, question: str) -> bool:
    a, b = _quote_key(text), _quote_key(question)
    if not a or not b:
        return False
    return a == b or (len(a) > 20 and SequenceMatcher(None, a, b).ratio() >= 0.85)


def _has_han(text: str) -> bool:
    """True if the text contains CJK ideographs (Chinese characters)."""
    return any(
        "一" <= ch <= "鿿" or "㐀" <= ch <= "䶿" or "豈" <= ch <= "﫿"
        for ch in text
    )


def _quote_key(text: str) -> str:
    """Letters and digits only, lower case: robust to spacing and punctuation."""
    return "".join(ch for ch in text.casefold() if ch.isalnum())


def claim_quotes_verified(claim: Any, evidence_by_id: dict[str, Any], *, min_chars: int = 20,
                          allow_list_items: bool = False) -> bool:
    """True when the claim has quotes and every quote occurs in an excerpt it cites.

    ``allow_list_items``: also accept a list lead joined to items of that same
    list ("... at home by: - Drinking enough fluids"), see list_quote_verified."""
    quotes = [q for q in getattr(claim, "source_quotes", ()) if q and q.strip()]
    if not quotes:
        return False
    raw = [evidence_by_id[eid].excerpt for eid in claim.evidence_ids if eid in evidence_by_id]
    excerpts = [_quote_key(text) for text in raw]
    for quote in quotes:
        key = _quote_key(quote)
        if len(key) < min_chars:
            return False
        if any(key in excerpt for excerpt in excerpts):
            continue
        if allow_list_items and any(list_quote_verified(quote, text) for text in raw):
            continue
        return False
    return True


# Dev run 2026-12-12 (MedlinePlus pages are bulleted): the generator quoted a
# list lead together with one of its items, "You can most often treat your
# hemorrhoids at home by: - Drinking enough fluids every day.", which is not a
# contiguous span, so the claim was dropped although every word is verbatim.
_LIST_SPLIT = re.compile(r"\s+[-•*]\s+|\n")
_BULLET = re.compile(r"^\s*[-•*]\s+")


def list_quote_verified(quote: str, excerpt: str) -> bool:
    """True when ``quote`` is a list lead (ending with ':') followed by items,
    each item being one bullet line of ``excerpt`` that comes after the lead,
    with no other lead line between them (an item of another list never
    counts). Every piece stays verbatim; only the joining is allowed."""
    parts = [p.strip() for p in _LIST_SPLIT.split(quote) if p.strip()]
    if len(parts) < 2 or not parts[0].rstrip().endswith(":"):
        return False
    lead_key = _quote_key(parts[0])
    if len(lead_key) < 10:
        return False
    lines = [line for line in excerpt.splitlines() if line.strip()]
    keys = [_quote_key(line) for line in lines]
    # The lead may span several lines: find the line where it ends.
    joined, ends = "", []
    for key in keys:
        joined += key
        ends.append(len(joined))
    at = joined.find(lead_key)
    if at < 0:
        return False
    lead_end = at + len(lead_key)
    lead_line = next(i for i, end in enumerate(ends) if end >= lead_end)
    for item in parts[1:]:
        item_key = _quote_key(item)
        if not item_key:
            return False
        found = False
        for j in range(lead_line + 1, len(lines)):
            is_bullet = bool(_BULLET.match(lines[j]))
            if is_bullet and item_key in keys[j]:
                found = True
                break
            if lines[j].rstrip().endswith(":"):
                break  # another (or a nested) list starts: its items are not this lead's
        if not found:
            return False
    return True


def _require_quotes_in_schema(schema: dict[str, Any], *, restates: bool = False) -> dict[str, Any]:
    import copy

    schema = copy.deepcopy(schema)
    claim = schema.get("$defs", {}).get("GeneratedClaim")
    if claim is not None:
        claim["properties"]["source_quotes"] = {
            "type": "array", "minItems": 1, "maxItems": 6,
            "items": {"type": "string", "minLength": 20},
            "description": ("Exact English sentences copied from the cited evidence that this claim restates."
                            if restates else
                            "Exact English sentences copied from the cited evidence that this claim translates."),
        }
        claim["required"] = list(dict.fromkeys([*claim.get("required", []), "source_quotes"]))
    return schema
