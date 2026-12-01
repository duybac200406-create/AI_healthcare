from __future__ import annotations
from ai_healthcare.agents.symptom_span_resolver import (
    resolve_present_carrier_spans,
)
import json
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from ai_healthcare.agents.base import BaseAgent
from ai_healthcare.providers.base import GenerationConfig, LLMProvider
from ai_healthcare.schemas.agent import AgentName, AgentTask
from ai_healthcare.schemas.symptom import AGENT_ONLY_FIELDS, SymptomExtractionOutput


# Output budget shared by production and the evaluators. 512 cut long
# extractions mid-JSON (S2/S4 were measured at 2048); name_vi (S6) pushed long
# CADEC extractions to 2167-2751 tokens, so the budget is 4096. Short outputs
# are unchanged (generation is deterministic and stops on its own).
DEFAULT_SYMPTOM_NUM_PREDICT = 4096

_NEGATION_PREFIX = re.compile(
    r"^\s*(không phải là|không phải|không hề|không còn|không bị|không có|"
    r"chưa bị|chưa|không|khong|ko|k)\s+",
    re.IGNORECASE,
)


def _fold(text: str) -> str:
    text = unicodedata.normalize("NFD", text.casefold().replace("đ", "d"))
    return "".join(ch for ch in text if unicodedata.category(ch) != "Mn").strip()


def _fold_chars(text: str) -> str:
    """Casefold and strip Vietnamese diacritics character by character, so the
    result has the same length as the input and offsets map back."""
    out = []
    for ch in unicodedata.normalize("NFC", text).casefold():
        base = "d" if ch == "đ" else "".join(
            c for c in unicodedata.normalize("NFD", ch) if unicodedata.category(c) != "Mn"
        )
        out.append(base if len(base) == 1 else ch)
    return "".join(out)


DEFAULT_SYMPTOM_PROMPT_PATH = (
    Path(__file__).resolve().parents[3]
    / "prompts"
    / "symptom_extraction_system_v2.md"
)

logger = logging.getLogger(__name__)
class SymptomAgentError(RuntimeError):
    """Base error raised by SymptomAgent."""


class SymptomInputError(SymptomAgentError):
    """Raised when the input violates the SymptomAgent contract."""


class SymptomGenerationError(SymptomAgentError):
    """Raised when model output violates the extraction contract."""


class SymptomAgent(BaseAgent):
    """Extract user-reported health manifestations without
    diagnosing conditions or inferring their causes.

    Include manifestations reported in connection with
    medication use without classifying them as adverse
    drug reactions.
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
        system_prompt: str | None = None,
        prompt_path: Path = DEFAULT_SYMPTOM_PROMPT_PATH,
        max_message_chars: int = 4000,
        generation_config: GenerationConfig | None = None,
    ) -> None:
        model_name = getattr(provider, "model", None)

        if not isinstance(model_name, str) or not model_name.strip():
            raise TypeError("provider must expose a non-empty model name.")

        if not callable(getattr(provider, "generate_json", None)):
            raise TypeError("provider must implement generate_json().")

        if (
            isinstance(max_message_chars, bool)
            or not isinstance(max_message_chars, int)
        ):
            raise TypeError("max_message_chars must be an integer.")

        if max_message_chars < 1:
            raise ValueError("max_message_chars must be positive.")

        if generation_config is not None and not isinstance(
            generation_config,
            GenerationConfig,
        ):
            raise TypeError(
                "generation_config must be a GenerationConfig or None."
            )

        if system_prompt is not None and not isinstance(
            system_prompt,
            str,
        ):
            raise TypeError("system_prompt must be a string or None.")

        self._provider = provider
        self._model_name = model_name.strip()
        self._max_message_chars = max_message_chars
        self._generation_config = (
            generation_config
            if generation_config is not None
            else GenerationConfig(num_predict=DEFAULT_SYMPTOM_NUM_PREDICT)
        )

        # The model never sees the agent-only rejection fields, so the
        # schema appended to the prompt is unchanged by them.
        schema = SymptomExtractionOutput.model_json_schema()
        for field_name in AGENT_ONLY_FIELDS:
            schema.get("properties", {}).pop(field_name, None)
        schema["$defs"] = {
            key: value for key, value in schema.get("$defs", {}).items()
            if key != "RejectionReason"
        } or None
        if schema["$defs"] is None:
            del schema["$defs"]
        # name_vi is optional in the application model (stored outputs) but
        # required from the model, so every new mention carries it.
        mention_schema = schema.get("$defs", {}).get("SymptomMention")
        if mention_schema is not None:
            name_vi = mention_schema["properties"]["name_vi"]
            mention_schema["properties"]["name_vi"] = {
                "type": "string", "minLength": 1, "maxLength": 120,
                "title": name_vi.get("title", "Name Vi"),
                "description": name_vi["description"],
            }
            required = mention_schema.setdefault("required", [])
            if "name_vi" not in required:
                required.insert(1, "name_vi")
        self._generation_schema = schema

        base_prompt = (
            system_prompt
            if system_prompt is not None
            else prompt_path.read_text(encoding="utf-8")
        )

        if not base_prompt.strip():
            raise ValueError("Symptom system prompt must not be empty.")

        schema_text = json.dumps(
            self._generation_schema,
            ensure_ascii=False,
            separators=(",", ":"),
        )

        self._system_prompt = (
            f"{base_prompt.rstrip()}\n\n"
            "## Required SymptomExtractionOutput JSON Schema\n\n"
            f"{schema_text}\n"
        )

    @property
    def name(self) -> AgentName:
        return "symptom"

    @property
    def generation_schema(self) -> dict[str, Any]:
        return self._generation_schema

    def execute(
        self,
        task: AgentTask,
        context: dict[str, Any],
    ) -> SymptomExtractionOutput:
        if not isinstance(task, AgentTask):
            raise TypeError("task must be an AgentTask.")

        if task.agent != "symptom":
            raise SymptomInputError(
                "SymptomAgent received a task for another agent."
            )

        if not isinstance(context, dict):
            raise TypeError("context must be a dictionary.")

        unsafe_keys = self._PATIENT_CONTEXT_KEYS.intersection(
            str(key).casefold() for key in context
        )

        if unsafe_keys:
            raise SymptomInputError(
                "SymptomAgent does not accept patient-record context."
            )

        message = context.get("user_message")

        if not isinstance(message, str):
            raise SymptomInputError(
                "context must contain a string 'user_message'."
            )

        message = message.strip()

        if not message:
            raise SymptomInputError("user_message must not be blank.")

        if len(message) > self._max_message_chars:
            raise SymptomInputError(
                "user_message exceeds the configured length limit."
            )

        user_prompt = json.dumps(
            {"user_message": message},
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
            extraction = SymptomExtractionOutput.model_validate_json(
                raw_output
            )
        except ValidationError as exc:
            error_details = []

            for error in exc.errors(include_input=False)[:8]:
                location = ".".join(
                    str(part)
                    for part in error.get("loc", ())
                ) or "$"

                error_type = error.get(
                    "type",
                    "validation_error",
                )
                entry = f"{location}:{error_type}"

                if error_type == "value_error":
                    message = str(error.get("msg", ""))
                    message = message.removeprefix("Value error, ")
                    entry += f" [{message[:120]}]"

                error_details.append(entry)

            detail = "; ".join(error_details)

            raise SymptomGenerationError(
                "Model output did not satisfy the "
                "SymptomExtractionOutput contract"
                + (f" ({detail})." if detail else ".")
            ) from exc

        except (ValueError, TypeError) as exc:
            raise SymptomGenerationError(
                "Model output could not be parsed "
                f"({type(exc).__name__})."
            ) from exc
        # Agent-only fields are never taken from the model.
        extraction = extraction.model_copy(
            update={"rejected_mention_count": 0, "rejected_reasons": ()}
        )

        extraction, rejections = self._align_reported_text_spans(
            extraction,
            message,
        )
        if rejections:
            if extraction.status == "extracted" and not extraction.symptoms:
                # Nothing valid is left: still an explicit failure, never a
                # silent "no symptoms".
                raise SymptomGenerationError(
                    "All extracted mentions were rejected; first rejection: "
                    + rejections[0][1]
                )
            extraction = extraction.model_copy(
                update={
                    "rejected_mention_count": len(rejections),
                    "rejected_reasons": tuple(code for code, _ in rejections),
                }
            )
            logger.info(
                "Rejected mentions without a valid exact source span: "
                "count=%d reasons=%s",
                len(rejections),
                sorted({code for code, _ in rejections}),
            )

        extraction = self._sanitize_optional_source_spans(
            extraction,
            message,
        )

        extraction = resolve_present_carrier_spans(
            extraction,
            message,
        )

        self._validate_source_spans(
            extraction,
            message,
        )

        extraction = self._canonicalize_duplicate_mentions(
            extraction,
            message,
        )

        return self._apply_vietnamese_label_rules(extraction)

    @staticmethod
    def _apply_vietnamese_label_rules(
        extraction: SymptomExtractionOutput,
    ) -> SymptomExtractionOutput:
        """Deterministic rules the model does not follow reliably (S6).

        - A mention whose span starts with "tiền sử" (medical history) is
          context, not a current manifestation: drop and count it.
        - The Vietnamese label of an absent mention names the manifestation
          without the negation word ("không ho" -> "ho").
        """
        kept = []
        dropped = 0
        for mention in extraction.symptoms:
            if _fold(mention.reported_text).startswith("tien su"):
                dropped += 1
                continue
            if mention.polarity == "absent" and mention.name_vi:
                stripped = _NEGATION_PREFIX.sub("", mention.name_vi, count=1).strip()
                if stripped and stripped != mention.name_vi:
                    mention = mention.model_copy(update={"name_vi": stripped})
            kept.append(mention)
        if not dropped and kept == list(extraction.symptoms):
            return extraction
        update: dict[str, Any] = {
            "symptoms": tuple(kept),
            "rejected_mention_count": extraction.rejected_mention_count + dropped,
            "rejected_reasons": extraction.rejected_reasons
            + ("medical_history_context",) * dropped,
        }
        if extraction.status == "extracted" and not kept:
            update.update(status="no_symptoms", follow_up_questions=())
        return extraction.model_copy(update=update)

    @staticmethod
    def _validate_source_spans(
        extraction: SymptomExtractionOutput,
        user_message: str,
    ) -> None:
        """Require every extracted source text field to exist in the input."""

        span_fields = (
            "reported_text",
            "onset_text",
            "duration_text",
            "severity_text",
            "body_site_text",
        )

        for index, symptom in enumerate(extraction.symptoms):
            for field_name in span_fields:
                span = getattr(symptom, field_name)

                if span is None:
                    continue

                if span not in user_message:
                    raise SymptomGenerationError(
                        "Model output contains a source span that "
                        f"does not match user_message "
                        f"(symptom index {index}, field {field_name})."
                    )

    @staticmethod
    def _count_exact_source_occurrences(
        span: str,
        user_message: str,
    ) -> int:
        """Count exact phrase occurrences with word boundaries."""

        if not span:
            return 0

        def is_word_char(char: str) -> bool:
            return char.isalnum() or char == "_"

        count = 0
        search_from = 0

        while True:
            start = user_message.find(span, search_from)

            if start < 0:
                break

            end = start + len(span)

            left_ok = (
                not is_word_char(span[0])
                or start == 0
                or not is_word_char(user_message[start - 1])
            )

            right_ok = (
                not is_word_char(span[-1])
                or end == len(user_message)
                or not is_word_char(user_message[end])
            )

            if left_ok and right_ok:
                count += 1

            # Count non-overlapping occurrences only.
            search_from = end

        return count

    @classmethod
    def _unaccented_source_span(cls, span: str, user_message: str) -> str | None:
        """The user's own unaccented phrase when the model only added diacritics.

        Users often type without diacritics ("tieu chay"), and the model then
        quotes the phrase with diacritics restored ("tiêu chảy"). Accept it only
        when the user's surface has no diacritics at all and occurs exactly once
        as complete words, so an accented user word is never replaced by a
        different accented word ("tỏi" vs "tôi").
        """
        folded_span = _fold_chars(span)
        folded_message = _fold_chars(user_message)
        if not folded_span.strip() or len(folded_message) != len(user_message):
            return None
        surfaces = []
        start = folded_message.find(folded_span)
        while start >= 0:
            surface = user_message[start:start + len(span)]
            if (
                _fold_chars(surface) == surface.casefold()
                and cls._count_exact_source_occurrences(surface, user_message) > 0
            ):
                surfaces.append(surface)
            start = folded_message.find(folded_span, start + 1)
        return surfaces[0] if len(set(surfaces)) == 1 and len(surfaces) == 1 else None

    @classmethod
    def _align_reported_text_spans(
        cls,
        extraction: SymptomExtractionOutput,
        user_message: str,
    ) -> tuple[SymptomExtractionOutput, list[tuple[str, str]]]:
        """Align case-only variants to exact source text.

        Never reconstruct, paraphrase, or join non-contiguous
        source fragments. A mention with no valid exact source span is
        dropped and returned as a (reason_code, message) rejection instead
        of failing the whole extraction.
        """

        aligned_mentions = []
        rejections: list[tuple[str, str]] = []
        case_aligned_count = 0

        for index, symptom in enumerate(extraction.symptoms):
            span = symptom.reported_text

            # Preserve an already valid, exact source span.
            if cls._count_exact_source_occurrences(
                span,
                user_message,
            ) > 0:
                aligned_mentions.append(symptom)
                continue

            # Search for contiguous, case-insensitive matches.
            pattern = re.compile(
                rf"(?=({re.escape(span)}))",
                flags=re.IGNORECASE,
            )

            matches = list(pattern.finditer(user_message))

            if not matches:
                unaccented_surface = cls._unaccented_source_span(span, user_message)
                if unaccented_surface is not None:
                    aligned_mentions.append(
                        symptom.model_copy(update={"reported_text": unaccented_surface})
                    )
                    case_aligned_count += 1
                    continue
                rejections.append((
                    "no_source_match",
                    "Model output contains a source span in "
                    "reported_text that does not match user_message "
                    f"(symptom index {index}, "
                    f"reported_text_length={len(span)}).",
                ))
                continue

            # Keep only complete source phrases, not partial tokens.
            valid_source_surfaces = set()

            for match in matches:
                source_surface = match.group(1)

                if cls._count_exact_source_occurrences(
                    source_surface,
                    user_message,
                ) > 0:
                    valid_source_surfaces.add(source_surface)

            if not valid_source_surfaces:
                rejections.append((
                    "partial_token_match",
                    "Model output contains a reported_text that only "
                    "matches part of a source token, not a complete "
                    f"source phrase (symptom index {index}).",
                ))
                continue

            # Different source casing creates ambiguity: never pick one.
            if len(valid_source_surfaces) > 1:
                rejections.append((
                    "ambiguous_source_casing",
                    "Model output contains a case-insensitive "
                    "reported_text that matches multiple source "
                    f"surfaces (symptom index {index}).",
                ))
                continue

            exact_source_span = next(
                iter(valid_source_surfaces)
            )

            aligned_mentions.append(
                symptom.model_copy(
                    update={
                        "reported_text": exact_source_span,
                    }
                )
            )

            case_aligned_count += 1

        if case_aligned_count:
            logger.info(
                "Aligned case-only reported_text spans "
                "to exact source casing: count=%d",
                case_aligned_count,
            )

        if case_aligned_count or rejections:
            return (
                extraction.model_copy(update={"symptoms": tuple(aligned_mentions)}),
                rejections,
            )

        return extraction, rejections

    @staticmethod
    def _normalize_mention_name(name: str) -> str:
        return " ".join(name.casefold().split())

    @classmethod
    def _canonicalize_duplicate_mentions(
        cls,
        extraction: SymptomExtractionOutput,
        user_message: str,
    ) -> SymptomExtractionOutput:
        """Remove over-reported identical mentions conservatively."""

        names_by_span: dict[str, set[str]] = {}

        polarities_by_span_name: dict[
            tuple[str, str], set[str]
        ] = {}

        occurrence_limits: dict[str, int] = {}

        # First pass: collect source occurrence counts and conflicts.
        for mention in extraction.symptoms:
            span = mention.reported_text
            name = cls._normalize_mention_name(mention.name)

            names_by_span.setdefault(span, set()).add(name)

            span_name_key = (span, name)

            polarities_by_span_name.setdefault(
                span_name_key, set()
            ).add(mention.polarity)

            if span not in occurrence_limits:
                occurrence_limits[span] = (
                    cls._count_exact_source_occurrences(
                        span,
                        user_message,
                    )
                )

            if occurrence_limits[span] == 0:
                raise SymptomGenerationError(
                    "Cannot canonicalize a reported_text without "
                    "a valid source occurrence."
                )

        # Identify conflicts, but never arbitrarily select a polarity.
        conflicting_polarity_groups = {
            key
            for key, polarities in polarities_by_span_name.items()
            if len(polarities) > 1
        }

        retained = []

        retained_counts: dict[
            tuple[str, str, str], int
        ] = {}

        removed_count = 0

        # Second pass: preserve each distinct group up to its
        # source occurrence count.
        for mention in extraction.symptoms:
            span = mention.reported_text
            name = cls._normalize_mention_name(mention.name)

            group_key = (
                span,
                name,
                mention.polarity,
            )

            occurrence_limit = occurrence_limits[span]
            retained_count = retained_counts.get(group_key, 0)

            if retained_count >= occurrence_limit:
                removed_count += 1
                continue

            retained.append(mention)
            retained_counts[group_key] = retained_count + 1

        shared_span_multiple_names = sum(
            len(names) > 1
            for names in names_by_span.values()
        )

        shared_span_multiple_polarities = len(
            conflicting_polarity_groups
        )

        if (
            removed_count
            or shared_span_multiple_names
            or shared_span_multiple_polarities
        ):
            logger.warning(
                "Symptom mention canonicalization: "
                "removed_duplicate_mentions=%d, "
                "shared_span_multiple_names=%d, "
                "shared_span_multiple_polarities=%d",
                removed_count,
                shared_span_multiple_names,
                shared_span_multiple_polarities,
            )

        if removed_count == 0:
            return extraction

        return extraction.model_copy(
            update={"symptoms": tuple(retained)}
        )

    @staticmethod
    def _sanitize_optional_source_spans(
        extraction: SymptomExtractionOutput,
        user_message: str,
    ) -> SymptomExtractionOutput:
        """Discard unsupported optional attributes without losing mentions."""

        optional_fields = (
            "onset_text",
            "duration_text",
            "severity_text",
            "body_site_text",
        )

        invalid_counts = {
            field_name: 0
            for field_name in optional_fields
        }

        sanitized_mentions = []

        for symptom in extraction.symptoms:
            updates = {}

            for field_name in optional_fields:
                span = getattr(symptom, field_name)

                if span is not None and span not in user_message:
                    updates[field_name] = None
                    invalid_counts[field_name] += 1

            if updates:
                symptom = symptom.model_copy(update=updates)

            sanitized_mentions.append(symptom)

        total_invalid = sum(invalid_counts.values())

        if total_invalid:
            details = ", ".join(
                f"{field_name}={count}"
                for field_name, count in invalid_counts.items()
                if count > 0
            )

            logger.warning(
                "Discarded optional source spans that did not match "
                "user_message: total=%d; %s",
                total_invalid,
                details,
            )

        return extraction.model_copy(
            update={
                "symptoms": tuple(sanitized_mentions),
            }
        )