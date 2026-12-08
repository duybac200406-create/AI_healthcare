"""Evidence-grounded Medication Agent with explicit clarification handling."""
from __future__ import annotations

import json
import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Protocol

from pydantic import ValidationError

from ai_healthcare.services.medication_data_store import normalize_drug_name
from ai_healthcare.services.medication_names import (
    LABEL_FOOD_TERMS,
    name_variants,
    food_herb_terms,
    look_alike_names,
    mentions_wrong_drug,
    non_us_ingredients,
    to_rxnorm_text,
    alias_spelling_candidates,
)
from ai_healthcare.agents.base import BaseAgent
from ai_healthcare.agents.medical_rag import _quote_key, _unsupported_advice
from ai_healthcare.providers.base import GenerationConfig, LLMProvider
from ai_healthcare.schemas.agent import AgentName, AgentTask
from ai_healthcare.schemas.medication import (
    MedicationAgentOutput,
    MedicationClaim,
    MedicationEvidence,
    MedicationGeneration,
    MedicationMention,
)
from ai_healthcare.services.medication_data_store import MedicationDataStore

DEFAULT_MEDICATION_NUM_PREDICT = 3072  # quotes add tokens (require_quotes)
GENERATION_RETRIES = 1
DEFAULT_MEDICATION_PROMPT_PATH = (
    Path(__file__).resolve().parents[3] / "prompts" / "medication_agent_system_v2.md"  # v2: quote first
)


LOOK_ALIKE_QUESTION = (
    "Các tên thuốc {names} rất dễ nhầm với nhau, nên mình chưa trả lời để tránh nói về nhầm thuốc. "
    "Bạn đọc giúp mình chính xác tên thuốc và hoạt chất in trên vỏ hộp (thuốc được kê và thuốc đã dùng). "
    "Nếu đã uống nhầm thuốc và thấy bất thường, hãy liên hệ ngay bác sĩ, dược sĩ hoặc gọi 115."
)
FOOD_HERB_ABSTENTION = (
    "Câu hỏi có nhắc đến {terms}. Dữ liệu thuốc của hệ thống (RxNorm, nhãn thuốc FDA, DDInter) "
    "không có thông tin về thực phẩm, thảo dược hay thuốc nam, nên mình không thể đánh giá "
    "an toàn khi dùng chung, kể cả phần liên quan đến các thuốc trong câu hỏi. "
    "Không có dữ liệu không có nghĩa là an toàn: bạn hãy hỏi bác sĩ hoặc dược sĩ trước khi dùng chung."
)
MISSED_DOSE_ABSENT = (
    "Nhãn thuốc FDA của {names} mà hệ thống có không ghi hướng dẫn khi quên một liều, nên mình "
    "không trả lời phần này để tránh đoán. Đừng tự uống gấp đôi liều để bù. Bạn hãy xem tờ hướng "
    "dẫn trong hộp thuốc hoặc hỏi dược sĩ, bác sĩ đã kê thuốc."
)
NON_US_ABSTENTION = (
    "Mình nhận ra hoạt chất {names}. Hoạt chất này không có trong RxNorm và không có nhãn thuốc FDA "
    "(thường vì thuốc không lưu hành ở Mỹ), nên nguồn dữ liệu của hệ thống không có thông tin để "
    "trả lời câu hỏi này, kể cả phần liên quan đến các thuốc khác trong câu hỏi. Bạn hãy đọc tờ "
    "hướng dẫn sử dụng trong hộp thuốc và hỏi dược sĩ hoặc bác sĩ. Không có dữ liệu không có "
    "nghĩa là an toàn."
)


class MedicationAgentError(RuntimeError):
    """Base class for Medication Agent errors."""


class MedicationAgentInputError(MedicationAgentError):
    """Invalid task or context supplied to Medication Agent."""


class MedicationAgentGenerationError(MedicationAgentError):
    """The model output did not match the constrained generation schema."""


class MedicationStore(Protocol):
    def find_mentions(self, message: str, *, max_mentions: int = 6): ...
    def suggest_mentions(self, message: str, *, max_suggestions: int = 3): ...
    def fda_labels_for_rxcui(self, rxcui: str, *, limit: int = 5, term: str | None = None): ...
    def adverse_effects_for_rxcui(self, rxcui: str, *, limit: int = 30): ...
    def ddinter_for_pair(self, drug_a: str, drug_b: str): ...


_INTERACTION_TERMS = (
    "tương tác", "tuong tac", "uống cùng", "uong cung", "dùng cùng", "dung cung",
    "dùng chung", "dung chung", "kết hợp với", "ket hop voi", "có dùng chung",
    "uống thêm", "uong them", "dùng thêm", "dung them", "cùng lúc", "cung luc",
    "uống chung", "uong chung", "uống cả hai", "uong ca hai",
    "interaction", "interact", "take together", "combine",
)
_SIDE_EFFECT_TERMS = (
    "tác dụng phụ", "tac dung phu", "phản ứng bất lợi", "phan ung bat loi",
    "tác dụng không mong muốn", "tac dung khong mong muon", "side effect",
    "adverse effect", "adverse reaction",
)
_DOSING_TERMS = (
    "liều", "lieu", "liều dùng", "lieu dung", "bao nhiêu", "bao nhieu", "mấy viên", "may vien",
    "tối đa", "toi da", "mỗi ngày", "moi ngay", "một ngày", "mot ngay", "mấy lần", "may lan",
    "cách dùng", "cach dung", "cách uống", "cach uong", "dosage", "dose", "administration",
    "how much", "how many",
)
# Section routing added 2026-12-01 (contract medication_vi_blind_v1, fix 3):
# overdose, special populations and long-term questions need their own label
# sections; before, they fell through to the default sections and abstained.
_OVERDOSE_TERMS = (
    "quá liều", "qua lieu", "uống quá nhiều", "uong qua nhieu", "lỡ uống", "lo uong",
    "uống nhầm", "uong nham", "ngộ độc", "ngo doc", "overdose", "too much",
)
_POPULATION_TERMS = (
    "chống chỉ định", "chong chi dinh", "mang thai", "có thai", "co thai", "bầu", "cho con bú",
    "cho con bu", "suy thận", "suy than", "suy gan", "người già", "nguoi gia", "trẻ em", "tre em",
    "dị ứng", "di ung", "pregnan", "breastfeed", "kidney", "renal", "liver", "contraindicat", "allerg",
)
_LONG_TERM_TERMS = (
    "lâu dài", "lau dai", "dài hạn", "dai han", "lâu ngày", "lau ngay", "dài ngày", "dai ngay",
    "nhiều năm", "nhieu nam", "long-term", "long term",
)
_INDICATION_TERMS = ("công dụng", "cong dung", "chỉ định", "chi dinh", "dùng để", "dung de", "what is", "used for")

# Medication return (2026-12-07): everyday questions that had no section route.
# Patterns run on folded text (no diacritics) with word boundaries.
_BREASTFEED_RE = r"cho con bu|dang cho bu|nuoi con bang sua|sua me|breastfeed\w*|nursing|lactat\w*"
_PREGNANCY_RE = r"mang thai|co thai|co bau|dang bau|ba bau|thai ky|pregnan\w*"
_MISSED_DOSE_RE = r"quen (uong|dung|lieu)|bo lo (lieu|cu)|quen mat|missed dose"
_TIMING_RE = (
    r"(truoc|sau) (khi |bua )?an|truoc hay sau|luc (doi|no)|bung (doi|no)|khi (doi|no)|bua an"
    r"|luc nao|khi nao|gio nao|thoi diem|buoi (sang|toi) hay|(uong|dung) (the|nhu the) nao"
    r"|nhai|nuot|be (doi|nho)|with food|empty stomach"
)
_WHAT_IS_RE = r"la thuoc gi|thuoc gi|la gi|nhom (thuoc )?gi|thuoc (nhom|loai) nao|tri (benh )?gi|chua (benh )?gi"

# Where to look inside a long section for each question type.
_FOCUS = {
    "breastfeeding": r"lactation|nursing|breast|human milk",
    "pregnancy": r"pregnan",
    "missed_dose": r"miss",
    "timing": r"\bfood\b|meal|\beat|empty stomach|breakfast|swallow|chew|crush",
}
SECTION_CHAR_LIMIT = 3000
LABEL_CANDIDATES = 40
# num_ctx 16384 tokens = system prompt (~3k) + evidence + answer (3072).
MAX_PROMPT_CHARS = 30000


def _first_items(value: Any, keep: int = 3) -> str:
    """'a, b, c, d, e' -> 'a, b, c (+2 more)'; provenance only, never shown as evidence text."""
    parts = [p.strip() for p in str(value).split(",") if p.strip()]
    if len(parts) <= keep:
        return ", ".join(parts)
    return ", ".join(parts[:keep]) + f" (+{len(parts) - keep} more)"
LABEL_CHAR_BUDGET = 9000


def _matches(pattern: str, question: str) -> bool:
    return re.search(rf"(?<!\w)(?:{pattern})(?!\w)", _fold(question)) is not None


_DEPENDENCE_RE = r"gay nghien|nghien thuoc|bi nghien|le thuoc|phu thuoc (vao )?thuoc|cai thuoc|addict\w*"
_DEPENDENCE_PLAN = ["boxed_warning", "drug_abuse_and_dependence", "warnings_and_cautions", "warnings"]


def _section_plan(question: str, interaction: bool = False) -> tuple[list[str], str | None]:
    """Label sections for every topic the question asks about, most useful first.

    A question can ask two things ("Seduxen là thuốc gì, uống có gây nghiện
    không?"); before 2026-12-07 only the first matching topic was routed. The
    plans of all asked topics are merged round-robin; the first focus wins.
    """
    plans = []
    if interaction:
        # execute() also detects "uống A cùng B", which the term list misses.
        plans.append(_INTERACTION_PLAN)
    clauses = [c for c in re.split(r"[,;?.!]|\bva\b|\bvà\b", question) if c.strip()] or [question]
    for clause in clauses:
        plan = _single_section_plan(clause, default=None)
        if plan is not None and plan not in plans:
            plans.append(plan)
    if _matches(_DEPENDENCE_RE, question):
        plans.append((_DEPENDENCE_PLAN, None))
    whole = _single_section_plan(question, default=None)
    if whole is not None and whole not in plans:
        plans.insert(0, whole)
    if not plans:
        return _single_section_plan(question)
    merged: list[str] = []
    for index in range(max(len(p) for p, _ in plans)):
        for priorities, _ in plans:
            if index < len(priorities) and priorities[index] not in merged:
                merged.append(priorities[index])
    focus = next((f for _, f in plans if f), None)
    return merged, focus


_INTERACTION_PLAN = (["drug_interactions", "boxed_warning", "contraindications", "do_not_use",
                      "ask_doctor_or_pharmacist", "warnings", "warnings_and_cautions"], None)
_DEFAULT_PLAN = (["boxed_warning", "purpose", "indications_and_usage", "adverse_reactions",
                  "contraindications", "warnings_and_cautions", "warnings"], None)


def _single_section_plan(question: str, default=_DEFAULT_PLAN):
    q = _fold(question)
    if any(_fold(term) in q for term in _INTERACTION_TERMS):
        return _INTERACTION_PLAN
    if any(term in question.casefold() for term in LABEL_FOOD_TERMS):
        # Foods the FDA labels do cover (grapefruit, milk, alcohol, ...).
        return ["drug_interactions", "dosage_and_administration", "information_for_patients",
                "warnings_and_cautions", "warnings", "boxed_warning", "contraindications"], None
    if any(_fold(term) in q for term in _OVERDOSE_TERMS):
        return ["overdosage", "boxed_warning", "warnings_and_cautions", "warnings"], None
    if _matches(_BREASTFEED_RE, question):
        return ["pregnancy_or_breast_feeding", "lactation", "nursing_mothers",
                "use_in_specific_populations", "information_for_patients", "boxed_warning",
                "contraindications"], _FOCUS["breastfeeding"]
    if _matches(_PREGNANCY_RE, question):
        return ["pregnancy_or_breast_feeding", "pregnancy", "use_in_specific_populations",
                "boxed_warning", "contraindications", "information_for_patients"], _FOCUS["pregnancy"]
    if any(_fold(term) in q for term in _POPULATION_TERMS):
        return ["contraindications", "boxed_warning", "use_in_specific_populations",
                "pregnancy", "do_not_use", "ask_doctor", "warnings_and_cautions", "warnings"], None
    if _matches(_MISSED_DOSE_RE, question):
        return ["information_for_patients", "spl_patient_package_insert", "spl_medguide",
                "dosage_and_administration"], _FOCUS["missed_dose"]
    # "nghiền" (crush) and "nghiện" (addiction) fold to the same word.
    if _matches(_TIMING_RE, question) or "nghiền" in question.casefold():
        return ["dosage_and_administration", "information_for_patients",
                "spl_patient_package_insert", "spl_medguide", "clinical_pharmacology"], _FOCUS["timing"]
    if any(_fold(term) in q for term in _LONG_TERM_TERMS):
        return ["warnings_and_cautions", "warnings", "adverse_reactions", "boxed_warning"], None
    if any(_fold(term) in q for term in _SIDE_EFFECT_TERMS):
        return ["boxed_warning", "adverse_reactions", "warnings_and_cautions", "warnings",
                "stop_use"], None
    if any(_fold(term) in q for term in _DOSING_TERMS):
        return ["boxed_warning", "dosage_and_administration", "warnings", "contraindications",
                "warnings_and_cautions", "use_in_specific_populations"], None
    if _matches(_WHAT_IS_RE, question) or any(_fold(term) in q for term in _INDICATION_TERMS):
        return ["purpose", "indications_and_usage", "mechanism_of_action", "boxed_warning",
                "contraindications"], None
    return default


def _focused_excerpt(text: str, focus: str | None, limit: int) -> str:
    """The part of a long section that the question is about, verbatim.

    Before 2026-12-07 every section was cut to its first 2600 characters, so a
    "Lactation" subsection late in "Use in Specific Populations" or the meal
    advice in a long dosage section was never shown.
    """
    if len(text) <= limit:
        return text
    if focus:
        hit = re.search(focus, text, flags=re.IGNORECASE)
        if hit:
            begin = max(0, hit.start() - 300)
            return text[begin:begin + limit]
    return text[:limit]


def _fold(value: str) -> str:
    text = unicodedata.normalize("NFKD", value.casefold())
    return "".join(ch for ch in text if not unicodedata.combining(ch))


_MEDICINE_WORDS = (
    "thuốc", "thuoc", "medication", "medicine", "drug", "drugs",
    "hoạt chất", "hoat chat", "tên thuốc", "ten thuoc",
)


def is_medication_question(message: str) -> bool:
    """Conservative deterministic fallback for clearly medication-focused requests."""
    value = _fold(message)
    markers = (
        *_INTERACTION_TERMS, *_SIDE_EFFECT_TERMS, *_DOSING_TERMS, *_INDICATION_TERMS,
        *_MEDICINE_WORDS,
    )
    return any(_fold(term) in value for term in markers)


def names_medicine_word(message: str) -> bool:
    """True when the message says "thuốc"/"hoạt chất"/"drug" and the like."""
    value = _fold(message)
    return any(_fold(term) in value for term in _MEDICINE_WORDS)


def _is_interaction_question(message: str) -> bool:
    value = _fold(message)
    return any(_fold(term) in value for term in _INTERACTION_TERMS)


class MedicationAgent(BaseAgent):
    """Retrieve medicine information from local source datasets and summarize it.

    Suggestions based on approximate spelling are always confirmed by the user.
    The agent does not prescribe, calculate personalized doses, or infer absence
    of risk from missing database rows.
    """

    def __init__(
        self,
        *,
        provider: LLMProvider,
        data_store: MedicationStore,
        system_prompt: str | None = None,
        prompt_path: Path = DEFAULT_MEDICATION_PROMPT_PATH,
        max_message_chars: int = 4000,
        max_mentions: int = 6,
        max_labels_per_medication: int = 2,
        max_adverse_effects_per_medication: int = 12,
        generation_config: GenerationConfig | None = None,
        require_quotes: bool = False,
        label_sections: Any | None = None,
        consistency: Any | None = None,
        interaction_label_claims: bool = False,
        claim_verifier: Any | None = None,
    ) -> None:
        model_name = getattr(provider, "model", None)
        if not isinstance(model_name, str) or not model_name.strip():
            raise TypeError("provider must expose a non-empty model name.")
        if not callable(getattr(provider, "generate_json", None)):
            raise TypeError("provider must implement generate_json().")
        if not callable(getattr(data_store, "find_mentions", None)):
            raise TypeError("data_store must implement find_mentions().")
        if max_message_chars < 1 or max_mentions < 1:
            raise ValueError("Message and mention limits must be positive.")
        if max_labels_per_medication < 1 or max_adverse_effects_per_medication < 1:
            raise ValueError("Evidence limits must be positive.")

        self._provider = provider
        self._store = data_store
        self._claim_verifier = claim_verifier
        self._max_message_chars = max_message_chars
        self._max_mentions = max_mentions
        self._max_labels = max_labels_per_medication
        self._max_adverse = max_adverse_effects_per_medication
        # 2048 tokens: room for long answers (the schema allows 8 claims x 2400
        # characters) while bounding a repetition loop; see GENERATION_RETRIES.
        self._generation_config = generation_config or GenerationConfig(
            temperature=0.0, num_ctx=16384, num_predict=DEFAULT_MEDICATION_NUM_PREDICT
        )
        base_prompt = (
            system_prompt
            if system_prompt is not None
            else prompt_path.read_text(encoding="utf-8")
        )
        if not base_prompt.strip():
            raise ValueError("Medication Agent system prompt must not be empty.")
        self._require_quotes = require_quotes
        # Patient label sections (services/medication_label_sections.py), optional.
        self._label_sections = label_sections
        # bge-m3 claim-vs-own-quotes check (agents/consistency.py), optional.
        self._consistency = consistency
        # Interaction answers also cite label text that names both medicines
        # (2026-12-07 candidate); off keeps the DDInter-only answer.
        self._interaction_labels = interaction_label_claims
        self._schema = MedicationGeneration.model_json_schema()
        if require_quotes:
            self._schema = _require_medication_quotes(self._schema)
        self._system_prompt = (
            base_prompt.rstrip()
            + "\n\n## Required MedicationGeneration JSON Schema\n\n"
            + json.dumps(self._schema, ensure_ascii=False, separators=(",", ":"))
        )

    @property
    def name(self) -> AgentName:
        return "medication"

    @property
    def generation_schema(self) -> dict[str, Any]:
        return self._schema

    @staticmethod
    def is_medication_question(message: str) -> bool:
        return is_medication_question(message)

    def has_medicine_signal(self, message: str) -> bool:
        """A medicine word, or a drug name found exactly or as a spelling suggestion.

        Question words alone ("bao nhiêu", "mỗi ngày") are not enough: the demo
        rehearsal 2026-12-09 (D14) sent "Giá vàng hôm nay bao nhiêu một chỉ?"
        to the medication workflow after the Commander had said unsupported.
        """
        if names_medicine_word(message):
            return True
        exact, suggestions = self.preview_mentions(message)
        return bool(exact or suggestions)

    @staticmethod
    def is_interaction_question(message: str) -> bool:
        return _is_interaction_question(message)

    @property
    def data_store(self) -> Any:
        return self._store

    def preview_mentions(self, message: str) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        """Return exact matches and non-binding spelling suggestions for routing."""
        # INN names (paracetamol, salbutamol) are looked up as their RxNorm
        # US names (acetaminophen, albuterol); see services/medication_names.py.
        lookup = to_rxnorm_text(message)
        exact = self._store.find_mentions(lookup, max_mentions=self._max_mentions)
        suggest = getattr(self._store, "suggest_mentions", None)
        # Spelling variants are for exact lookup only, never for suggestions.
        fuzzy = (suggest(to_rxnorm_text(message, spelling_variants=False), max_suggestions=3)
                 if callable(suggest) else ())
        if not exact and not fuzzy:
            fuzzy = self._alias_suggestions(message)
        return tuple(exact), tuple(fuzzy)

    def _alias_suggestions(self, message: str) -> tuple[Any, ...]:
        """Misspelled INN or non-US brand names, shown with the RxNorm name so a
        confirmed "đúng" resolves through the dialogue text."""
        from ai_healthcare.services.medication_data_store import RxNormMatch, RxNormSuggestion

        suggestions = []
        for token, alias, us_name, score in alias_spelling_candidates(message):
            matches = self._store.find_mentions(us_name, max_mentions=1)
            if not matches:
                continue
            m = matches[0]
            label = alias if normalize_drug_name(alias) == normalize_drug_name(m.term) else f"{alias} ({m.term})"
            suggestions.append(RxNormSuggestion(
                query_term=token,
                match=RxNormMatch(rxcui=m.rxcui, term=label, tty=m.tty, normalized_term=m.normalized_term),
                similarity=score,
            ))
        return tuple(suggestions)

    def execute(self, task: AgentTask, context: dict[str, Any]) -> MedicationAgentOutput:
        if not isinstance(task, AgentTask):
            raise TypeError("task must be an AgentTask.")
        if task.agent != "medication":
            raise MedicationAgentInputError("MedicationAgent received a task for another agent.")
        if not isinstance(context, dict):
            raise TypeError("context must be a dictionary.")
        forbidden = {
            "patient_record", "patient_records", "patient_context", "ehr", "emr",
            "patient_data", "patient_profile",
        }
        if forbidden.intersection(str(key).casefold() for key in context):
            raise MedicationAgentInputError("MedicationAgent does not accept patient-record context.")
        message = context.get("user_message")
        if not isinstance(message, str):
            raise MedicationAgentInputError("context must contain a string 'user_message'.")
        message = message.strip()
        if not message:
            raise MedicationAgentInputError("user_message must not be blank.")
        if len(message) > self._max_message_chars:
            raise MedicationAgentInputError("user_message exceeds the configured length limit.")

        matches, suggestions = self.preview_mentions(message)
        mentions = tuple(
            MedicationMention(rxcui=item.rxcui, term=item.term, term_type=item.tty)
            for item in matches
        )
        # Two or more identified medicines joined by "cùng / với / chung" is an
        # interaction question even when the verb is split ("uống A cùng B").
        interaction_requested = _is_interaction_question(message) or (
            len({m.rxcui for m in mentions}) >= 2
            and re.search(r"(?<!\w)(cùng|với|chung|cung|voi)(?!\w)", message.casefold()) is not None
        )

        # Look-alike names together, or a "took the wrong drug" question: ask
        # which medicine it really is; never answer about a guessed one
        # (blind MED-10, MED-03; ISMP confused drug names).
        look_alike = look_alike_names(message)
        if look_alike or (mentions_wrong_drug(message) and mentions):
            names = ", ".join(look_alike) if look_alike else ", ".join(m.term for m in mentions)
            return self._clarification(mentions, LOOK_ALIKE_QUESTION.format(names=names))

        # The local sources have no data on foods, herbs or traditional
        # medicine: answer insufficient_evidence for the whole question rather
        # than half an answer about the Western drug (user decision 2026-12-01).
        resolved = {normalize_drug_name(item.term) for item in mentions}
        unsupported = [t for t in food_herb_terms(message) if normalize_drug_name(t) not in resolved]
        if unsupported:
            return MedicationAgentOutput(
                status="insufficient_evidence",
                medication_mentions=mentions,
                generation_model=self._provider.model,
                abstention_reason=FOOD_HERB_ABSTENTION.format(terms=", ".join(unsupported)),
                abstention_for_user=True,
            )

        # Drugs sold in Vietnam but absent from RxNorm and FDA labels
        # (domperidone, diosmectite, berberine...): say why there is no data
        # instead of asking to re-spell a correct name (2026-12-07).
        non_us = [n for n in non_us_ingredients(message) if n not in resolved]
        if non_us:
            return MedicationAgentOutput(
                status="insufficient_evidence",
                medication_mentions=mentions,
                generation_model=self._provider.model,
                abstention_reason=NON_US_ABSTENTION.format(names=", ".join(non_us)),
                abstention_for_user=True,
            )

        # Do not silently autocorrect. Confirm one likely spelling candidate,
        # mentioning already-recognized medicines so the user is not asked twice.
        if len(mentions) < (2 if interaction_requested else 1):
            candidate = suggestions[0] if suggestions else None
            exact_names = [item.term for item in mentions]
            if candidate is not None:
                if exact_names:
                    recognized = ", ".join(exact_names)
                    question = (
                        f"Mình đã nhận diện {recognized}. Tên ‘{candidate.query_term}’ "
                        f"chưa khớp với RxNorm. Bạn có muốn nói đến **{candidate.match.term}** không?"
                    )
                else:
                    question = (
                        f"Mình chưa tìm thấy tên thuốc ‘{candidate.query_term}’. "
                        f"Có phải bạn muốn nói đến **{candidate.match.term}** không?"
                    )
                return self._clarification(mentions, question)

            if interaction_requested and len(mentions) == 1:
                return self._clarification(
                    mentions,
                    f"Mình đã nhận diện **{mentions[0].term}**. Bạn cho mình biết tên thuốc còn lại muốn kiểm tra nhé.",
                )
            if interaction_requested and not mentions:
                return self._clarification(
                    (),
                    "Bạn cho mình biết tên cả hai thuốc cần kiểm tra tương tác nhé. Mình sẽ đối chiếu từng tên trước khi kết luận.",
                )
            if not mentions:
                return self._clarification(
                    (),
                    "Mình chưa nhận diện được tên thuốc trong RxNorm. Bạn kiểm tra lại cách viết hoặc gửi tên hoạt chất ghi trên bao bì nhé.",
                )

        evidence: list[MedicationEvidence] = []
        evidence_keys: set[tuple[str, str]] = set()

        def add(
            source: str,
            record_id: str,
            title: str,
            content: dict[str, Any],
            *,
            source_url: str | None = None,
            effective_time: str | None = None,
        ) -> None:
            key = (source, str(record_id))
            if key in evidence_keys or len(evidence) >= 24:
                return
            evidence_keys.add(key)
            evidence.append(MedicationEvidence(
                evidence_id=f"M{len(evidence) + 1}",
                source_name=source,
                source_record_id=str(record_id),
                title=title,
                source_url=source_url,
                effective_time=effective_time,
                content=content,
            ))

        # Drug-interaction questions use DDInter as the sole source for the
        # interaction classification. Do not mix unrelated FDA warnings from
        # either medicine or ask the LLM to infer unsupported mechanisms.
        if interaction_requested:
            for index, left in enumerate(mentions):
                for right in mentions[index + 1:]:
                    for interaction in self._store.ddinter_for_pair(left.term, right.term):
                        add(
                            "DDInter 2.0",
                            f"{interaction.get('drug_a_id')}:{interaction.get('drug_b_id')}",
                            f"Drug interaction — {interaction.get('drug_a')} / {interaction.get('drug_b')}",
                            {
                                "drug_a": interaction.get("drug_a"),
                                "drug_b": interaction.get("drug_b"),
                                "level": interaction.get("level"),
                                "source_file": interaction.get("source_file"),
                                "note": (
                                    "DDInter ghi nhận tương tác trong phạm vi bộ dữ liệu. "
                                    "Không tìm thấy bản ghi không chứng minh không có tương tác."
                                ),
                            },
                        )

            ddinter_evidence = tuple(evidence)

            def ddinter_only() -> MedicationAgentOutput:
                if not ddinter_evidence:
                    return MedicationAgentOutput(
                        status="insufficient_evidence",
                        medication_mentions=mentions,
                        generation_model=self._provider.model,
                        abstention_reason=(
                            "DDInter 2.0 không có bản ghi tương ứng trong dữ liệu được truy xuất. "
                            "Điều này không chứng minh hai thuốc không tương tác."
                        ),
                        abstention_for_user=True,
                    )
                return MedicationAgentOutput(
                    status="answered",
                    medication_mentions=mentions,
                    claims=(ddinter_claim,),
                    citations=ddinter_evidence,
                    retrieved_evidence=ddinter_evidence,
                    generation_model=self._provider.model,
                    opening=_opening(mentions, ddinter_evidence),
                    closing_note=INTERACTION_CLOSING_NOTE,
                )

            ddinter_claim = None
            pair_texts = []
            for item in evidence:
                drug_a = str(item.content.get("drug_a") or "thuốc thứ nhất")
                drug_b = str(item.content.get("drug_b") or "thuốc thứ hai")
                level = str(item.content.get("level") or "không xác định")
                pair_texts.append(
                    f"DDInter 2.0 ghi nhận cặp {drug_a} – {drug_b} ở mức **{level}** "
                    "theo phân loại của bộ dữ liệu."
                )

            explanation = " ".join(dict.fromkeys(pair_texts))
            explanation += (
                " Đây là mức phân loại được ghi trong DDInter, không tự nó cho biết "
                "cơ chế, xác suất xảy ra hay mức độ nguy hiểm đối với một người cụ thể. "
                "Bản ghi này cũng không đủ để kết luận hai thuốc phù hợp với mọi trường hợp. "
                "Nếu hai thuốc đang được kê cùng nhau, hãy xác nhận với bác sĩ hoặc dược sĩ "
                "đang theo dõi điều trị; không tự ý ngừng hoặc thay đổi thuốc."
            )
            if ddinter_evidence:
                ddinter_claim = MedicationClaim(
                    text=explanation,
                    evidence_ids=tuple(item.evidence_id for item in ddinter_evidence),
                    section="Tương tác thuốc",
                )
            if not self._interaction_labels:
                return ddinter_only()
            fallback = ddinter_only
        else:
            fallback = None
            ddinter_claim = None

        for mention in mentions:
            for label in self._labels_for(mention, message, interaction_requested):
                sections = label.get("sections") or {}
                compact_sections = self._compact_label_sections(sections, message, interaction_requested)
                if compact_sections:
                    add(
                        "openFDA Drug Label",
                        str(label.get("label_id", "unknown")),
                        f"FDA label — {mention.term}",
                        {
                            "matched_medication": mention.term,
                            "set_id": label.get("set_id"),
                            "effective_time": label.get("effective_time"),
                            "brand_names": label.get("brand_names", []),
                            "generic_names": label.get("generic_names", []),
                            "manufacturer_names": label.get("manufacturer_names", []),
                            "dosage_forms": label.get("dosage_forms", []),
                            "routes": label.get("routes", []),
                            "substance_names": label.get("substance_names", []),
                            "pharmacologic_class": label.get("pharmacologic_class", []),
                            "sections": compact_sections,
                            **({"strength_differs_from_question": True} if label.get("_strength_mismatch") else {}),
                            "note": "Nhãn sản phẩm thuốc; nội dung do đơn vị đăng ký nộp lên openFDA.",
                        },
                        effective_time=label.get("effective_time"),
                    )

            if interaction_requested:
                continue
            if not any(_fold(term) in _fold(message) for term in _SIDE_EFFECT_TERMS):
                continue
            adverse = self._store.adverse_effects_for_rxcui(
                mention.rxcui, limit=self._max_adverse
            )
            for item in adverse:
                # Defensive validation: the store must return AR rows only.
                section = str(item.get("label_section") or "").upper()
                if section not in {"AR", "ADVERSE_REACTIONS"}:
                    continue
                # Provenance lists can hold hundreds of products (metformin: 9,000
                # characters of names per term), which pushed the prompt past
                # the 16k-token context so the model saw only the tail of the
                # evidence and abstained (2026-12-07). Keep the first three.
                label_ids = _first_items(item.get("source_label_ids") or item.get("label_id") or "unknown")
                label_urls = str(item.get("source_label_urls") or item.get("source_label_url") or "")
                source_url = next((u for u in label_urls.split(",") if u.startswith("http")), None)
                effect_id = str(item.get("effect_meddra_id") or "unknown")
                add(
                    "OnSIDES v3.1.1",
                    f"{label_ids}:{effect_id}",
                    f"Adverse-reaction term — {mention.term}",
                    {
                        "matched_medication": mention.term,
                        "meddra_id": effect_id,
                        "adverse_effect_term": item.get("meddra_name"),
                        "meddra_term_type": item.get("meddra_term_type"),
                        "label_section": "AR",
                        "source_product_names": _first_items(
                            item.get("source_product_names") or item.get("source_product_name") or ""),
                        "source_label_ids": label_ids,
                        "match_methods": item.get("match_methods") or item.get("match_method"),
                        "source_note": (
                            "OnSIDES trích xuất thuật ngữ từ mục Adverse Reactions của nhãn "
                            "sản phẩm một hoạt chất. Đây không phải tỷ lệ mắc hoặc bằng chứng "
                            "độc lập xác lập quan hệ nhân quả."
                        ),
                    },
                    source_url=source_url,
                )

        if interaction_requested:
            for index, left in enumerate(mentions):
                for right in mentions[index + 1:]:
                    for interaction in self._store.ddinter_for_pair(left.term, right.term):
                        add(
                            "DDInter 2.0",
                            f"{interaction.get('drug_a_id')}:{interaction.get('drug_b_id')}",
                            f"Drug interaction — {interaction.get('drug_a')} / {interaction.get('drug_b')}",
                            {
                                "drug_a": interaction.get("drug_a"),
                                "drug_b": interaction.get("drug_b"),
                                "level": interaction.get("level"),
                                "source_file": interaction.get("source_file"),
                                "note": (
                                    "DDInter ghi nhận tương tác trong phạm vi bộ dữ liệu. "
                                    "Không tìm thấy bản ghi không chứng minh không có tương tác."
                                ),
                            },
                        )

        if fallback is not None and len(evidence) == len(ddinter_evidence):
            return fallback()  # no label text to add
        labels_text = [json.dumps(e.content, ensure_ascii=False) for e in evidence
                       if e.source_name == "openFDA Drug Label"]
        if (not interaction_requested and labels_text
                and _section_plan(message)[1] == _FOCUS["missed_dose"]
                and not any(re.search(_FOCUS["missed_dose"], t, re.IGNORECASE) for t in labels_text)):
            # Blind v5 MED5-08: no amlodipine label covers a missed dose and the
            # model answered the maximum dose instead.
            return MedicationAgentOutput(
                status="insufficient_evidence",
                medication_mentions=mentions,
                generation_model=self._provider.model,
                abstention_reason=MISSED_DOSE_ABSENT.format(names=", ".join(m.term for m in mentions)),
                abstention_for_user=True,
            )
        if not evidence:
            return MedicationAgentOutput(
                status="insufficient_evidence",
                medication_mentions=mentions,
                generation_model=self._provider.model,
                abstention_reason=(
                    "No relevant source records were found for the identified RxNorm concepts. "
                    "Absence of a record is not evidence of absence of a drug effect or interaction."
                ),
            )

        payload = {
            "user_question": message,
            "identified_medications": [item.model_dump() for item in mentions],
            "interaction_question": interaction_requested,
            "retrieved_evidence": [item.to_prompt_payload() for item in evidence],
        }
        # qwen3:8b occasionally falls into a repetition loop ("thuốc chứa thuốc
        # chứa ...") until the budget ends, giving invalid JSON; the same request
        # usually succeeds when repeated (dev MDEV-07, 2026-12-01). One retry.
        user_prompt = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        # Never send more than the context can hold: a cut prompt silently
        # loses the system rules or the first evidence. Drop the last items.
        while len(user_prompt) > MAX_PROMPT_CHARS and len(evidence) > 1:
            evidence.pop()
            payload["retrieved_evidence"] = [item.to_prompt_payload() for item in evidence]
            user_prompt = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        generated = None
        for attempt in range(1 + GENERATION_RETRIES):
            raw = self._provider.generate_json(
                self._system_prompt, user_prompt, self._schema, config=self._generation_config,
            )
            try:
                generated = MedicationGeneration.model_validate_json(raw)
                break
            except (ValidationError, ValueError, TypeError) as exc:
                if attempt == GENERATION_RETRIES:
                    if fallback is not None:
                        return fallback()
                    raise MedicationAgentGenerationError(
                        "Model output did not satisfy the MedicationGeneration contract."
                    ) from exc

        if generated.status == "insufficient_evidence" and fallback is not None:
            return fallback()
        if generated.status == "insufficient_evidence":
            return MedicationAgentOutput(
                status="insufficient_evidence",
                medication_mentions=mentions,
                retrieved_evidence=tuple(evidence),
                generation_model=self._provider.model,
                abstention_reason=generated.reason,
            )

        evidence_by_id = {item.evidence_id: item for item in evidence}
        used_ids = {eid for claim in generated.claims for eid in claim.evidence_ids}
        if not used_ids.issubset(evidence_by_id) and fallback is not None:
            return fallback()
        if not used_ids.issubset(evidence_by_id):
            return MedicationAgentOutput(
                status="generation_rejected",
                medication_mentions=mentions,
                retrieved_evidence=tuple(evidence),
                generation_model=self._provider.model,
                abstention_reason="invalid_citations",
            )

        verified = generated.claims
        if self._require_quotes:
            # Keep only claims whose quotes occur verbatim in the evidence they
            # cite, and drop "see a doctor" advice that no quote supports.
            question_items = self._question_items(message, mentions)  # once, not per claim
            def text_ok(claim: Any) -> bool:
                return (not _unsupported_advice(claim)
                        and not _unsupported_directive(claim)
                        and not _echoes_question(claim)
                        and not _count_from_other_strength(claim, evidence_by_id)
                        and _named_items_grounded(claim, evidence_by_id, question_items)
                        # A real quote is not enough: the claim must say what its
                        # quotes say (2026-12-07: "uống trước khi ăn" cited the
                        # Uses section).
                        and (self._consistency is None
                             or self._consistency.consistent(claim.text, list(claim.source_quotes))))

            quoted = [claim for claim in generated.claims if _medication_quotes_verified(claim, evidence_by_id)]
            verified = tuple(claim for claim in quoted if text_ok(claim))
            if self._claim_verifier is not None and quoted:
                # Second pass: the claim must say only what its quotes say.
                verdicts = self._claim_verifier.supported(verified) if verified else []
                kept = {id(claim) for claim, ok in zip(verified, verdicts) if ok}
                if getattr(self._claim_verifier, "can_revise", False):
                    # Revise instead of drop (user priority on recall): claims
                    # with real quotes that a guard or the verifier rejected are
                    # rewritten from their own quotes and must pass everything again.
                    retry = [claim for claim in quoted if id(claim) not in kept and not _echoes_question(claim)]
                    texts = self._claim_verifier.revise(retry) if retry else []
                    pairs = [(old, old.model_copy(update={"text": text}))
                             for old, text in zip(retry, texts) if text]
                    pairs = [(old, new) for old, new in pairs if text_ok(new)]
                    again = self._claim_verifier.supported([new for _, new in pairs]) if pairs else []
                    fixed = {id(old): new for (old, new), ok in zip(pairs, again) if ok}
                    verified = tuple(fixed.get(id(c), c) for c in quoted if id(c) in kept or id(c) in fixed)
                else:
                    verified = tuple(c for c in verified if id(c) in kept)
            if fallback is not None:
                # Label text joins an interaction answer only when it names at
                # least two of the medicines asked about; DDInter levels stay
                # the deterministic claim.
                verified = tuple(
                    claim for claim in verified
                    if not any(evidence_by_id[e].source_name.startswith("DDInter") for e in claim.evidence_ids)
                    and _names_mentioned(claim.text, question_items[:len(mentions)]) >= 2
                )
                if not verified:
                    return fallback()
            if not verified:
                return MedicationAgentOutput(
                    status="insufficient_evidence",
                    medication_mentions=mentions,
                    retrieved_evidence=tuple(evidence),
                    generation_model=self._provider.model,
                    abstention_reason=(
                        "Nguồn dữ liệu thuốc được truy xuất không chứa đoạn nào xác nhận được câu trả lời. "
                        "Không có dữ liệu không có nghĩa là an toàn: hãy hỏi bác sĩ hoặc dược sĩ."
                    ),
                    abstention_for_user=True,
                )
        verified = _drop_repeated_quotes(verified)
        claims = self._deduplicate_claims(verified, evidence_by_id)
        if not claims:
            return MedicationAgentOutput(
                status="generation_rejected",
                medication_mentions=mentions,
                retrieved_evidence=tuple(evidence),
                generation_model=self._provider.model,
                abstention_reason="duplicate_or_unusable_claims",
            )
        claims = _with_sections(claims, verified, evidence_by_id, message, interaction_requested)
        if ddinter_claim is not None:
            claims = (ddinter_claim, *claims)[:8]
        used_ids = {eid for claim in claims for eid in claim.evidence_ids}
        citations = tuple(item for item in evidence if item.evidence_id in used_ids)
        return MedicationAgentOutput(
            status="answered",
            medication_mentions=mentions,
            claims=claims,
            citations=citations,
            retrieved_evidence=tuple(evidence),
            generation_model=self._provider.model,
            opening=_opening(mentions, citations),
            closing_note=LABEL_INTERACTION_CLOSING_NOTE if fallback is not None else LABEL_CLOSING_NOTE,
        )

    def _question_items(self, message: str, mentions) -> list[tuple[set[str], set[str]]]:
        """(names that may appear in a claim, names the cited source must contain)."""
        items: list[tuple[set[str], set[str]]] = []
        bridge = getattr(self._store, "interaction_names", None)
        for mention in mentions:
            names = set(name_variants(mention.term))
            if callable(bridge):
                names |= set(bridge(mention.term))
            names = {n for n in names if n}
            items.append((names, names))
        lowered = message.casefold()
        for term, english in LABEL_FOOD_TERMS.items():
            if term in lowered:
                items.append(({normalize_drug_name(term), *english}, set(english)))
        covered = {n for surfaces, _ in items for n in surfaces}
        for word in re.findall(r"[A-Za-z][A-Za-z-]{4,}", message):
            key = normalize_drug_name(word)
            # A Vietnamese spelling of an identified medicine ("omeprazol") is
            # that medicine, not another item the source must name (2026-12-07).
            same = [item for item in items if set(to_rxnorm_text(key).split()) & item[0]]
            if key and key not in covered and same:
                same[0][0].add(key)
                covered.add(key)
                continue
            if key and key not in covered and not _looks_vietnamese(key):
                items.append(({key}, set(name_variants(key)) | {key}))
        return items

    def _clarification(
        self, mentions: tuple[MedicationMention, ...], question: str
    ) -> MedicationAgentOutput:
        return MedicationAgentOutput(
            status="needs_clarification",
            medication_mentions=mentions,
            generation_model=self._provider.model,
            clarification_question=question,
        )

    @staticmethod
    def _deduplicate_claims(claims, evidence_by_id):
        kept: list[MedicationClaim] = []
        seen_texts: list[str] = []
        seen_adverse_signatures: set[tuple[str, str]] = set()
        for generated_claim in claims:
            normalized = re.sub(r"[^a-z0-9]+", " ", _fold(generated_claim.text)).strip()
            if not normalized:
                continue
            if any(
                SequenceMatcher(None, normalized, prior).ratio() >= 0.86
                for prior in seen_texts
            ):
                continue
            adverse_signatures = set()
            for evidence_id in generated_claim.evidence_ids:
                evidence = evidence_by_id.get(evidence_id)
                if evidence is None or evidence.source_name != "OnSIDES v3.1.1":
                    continue
                content = evidence.content
                effect_id = content.get("meddra_id")
                medication = _fold(str(content.get("matched_medication") or ""))
                if effect_id and medication:
                    adverse_signatures.add((medication, str(effect_id)))
            if adverse_signatures and adverse_signatures.issubset(seen_adverse_signatures):
                continue
            kept.append(MedicationClaim(
                text=generated_claim.text.strip(),
                evidence_ids=generated_claim.evidence_ids,
            ))
            seen_texts.append(normalized)
            seen_adverse_signatures.update(adverse_signatures)
        return tuple(kept)

    def _labels_for(self, mention: MedicationMention, message: str,
                    interaction: bool = False) -> list[dict[str, Any]]:
        """Labels to cite for one medicine, best first.

        Before 2026-12-07 the newest labels were used, so "amoxicillin" was
        answered from the amoxicillin/clavulanate (Augmentin) label and
        "paracetamol" from cold-and-flu combinations. For an ingredient the
        single-ingredient labels come first; then labels that have the section
        the question needs; then recency (store order). Same text is kept once.
        """
        candidates = self._store.fda_labels_for_rxcui(
            mention.rxcui, limit=LABEL_CANDIDATES, term=mention.term
        )
        priorities, focus = _section_plan(message, interaction)
        ingredient = mention.term_type in {"IN", "PIN"}
        single_lookup = getattr(self._store, "fda_single_ingredient_labels", None)
        if ingredient and callable(single_lookup) and not any(
                len(label.get("substance_names") or []) == 1 for label in candidates):
            # Blind v5 MED5-11: all labels on the ingredient RxCUI were
            # combinations; the single-ingredient ones sit on the salt.
            candidates = tuple(single_lookup(mention.term, limit=10)) + tuple(candidates)
        strength = _asked_strength(message)
        ranked = []
        for order, label in enumerate(candidates):
            label = dict(label)
            sections = dict(label.get("sections") or {})
            extra = self._label_sections.get(label.get("label_id")) if self._label_sections else None
            if extra:
                for key, value in extra["sections"].items():
                    sections.setdefault(key, value)
                label["pharmacologic_class"] = extra.get("pharm_class_epc") or []
            label["sections"] = sections
            substances = len(label.get("substance_names") or []) or (extra or {}).get("substance_count", 1)
            combination = ingredient and substances > 1
            first_hit = next((i for i, key in enumerate(priorities[:3]) if sections.get(key)), 3)
            # Blind v5 MED5-12: a 325 mg label answered "500 mg, how many
            # tablets"; MED5-08: a label without missed-dose text answered a
            # missed-dose question. Labels with the asked strength and with
            # the asked topic come first.
            text = json.dumps(sections, ensure_ascii=False) + " " + " ".join(label.get("brand_names") or [])
            label["_strength_mismatch"] = bool(strength) and not _has_strength(text, strength)
            focus_missing = bool(focus) and re.search(focus, text, re.IGNORECASE) is None
            ranked.append(((combination, label["_strength_mismatch"], focus_missing, first_hit, order), label))
        ranked.sort(key=lambda pair: pair[0])
        chosen, seen = [], set()
        for _, label in ranked:
            signature = (
                tuple(sorted(str(n).casefold() for n in label.get("generic_names") or [])),
                json.dumps(self._compact_label_sections(label["sections"], message, interaction),
                           sort_keys=True)[:400],
            )
            if signature in seen:
                continue
            seen.add(signature)
            chosen.append(label)
            if len(chosen) >= self._max_labels:
                break
        return chosen

    @staticmethod
    def _compact_label_sections(
        sections: dict[str, Any], question: str, interaction: bool = False
    ) -> dict[str, list[str]]:
        if not isinstance(sections, dict):
            return {}
        priorities, focus = _section_plan(question, interaction)
        result: dict[str, list[str]] = {}
        total_chars = 0
        for key in priorities:
            value = sections.get(key)
            if not value:
                continue
            values = value if isinstance(value, list) else [value]
            text_values = [
                _focused_excerpt(str(item).strip(), focus, SECTION_CHAR_LIMIT)
                for item in values if str(item).strip()
            ]
            if text_values:
                result[key] = text_values[:1]
                total_chars += sum(len(item) for item in result[key])
            if total_chars >= LABEL_CHAR_BUDGET:
                break
        return result


# Structured answers (2026-12-07, contract medication_vi_blind_v5): headings
# come from the label section that holds a claim's quotes; the asked topic
# comes first. Opening and closing are fixed text, never model output.
_SECTION_HEADINGS = {
    "purpose": "Công dụng", "indications_and_usage": "Công dụng", "mechanism_of_action": "Công dụng",
    "dosage_and_administration": "Cách dùng và liều", "directions": "Cách dùng và liều",
    "information_for_patients": "Điều cần biết khi dùng", "spl_medguide": "Điều cần biết khi dùng",
    "spl_patient_package_insert": "Điều cần biết khi dùng",
    "boxed_warning": "Cảnh báo quan trọng",
    "warnings": "Cảnh báo và thận trọng", "warnings_and_cautions": "Cảnh báo và thận trọng",
    "precautions": "Cảnh báo và thận trọng", "general_precautions": "Cảnh báo và thận trọng",
    "when_using": "Cảnh báo và thận trọng",
    "contraindications": "Khi nào không được dùng", "do_not_use": "Khi nào không được dùng",
    "ask_doctor": "Khi nào cần hỏi bác sĩ, dược sĩ", "ask_doctor_or_pharmacist": "Khi nào cần hỏi bác sĩ, dược sĩ",
    "stop_use": "Khi nào cần ngừng thuốc và hỏi bác sĩ",
    "pregnancy": "Thai kỳ và cho con bú", "nursing_mothers": "Thai kỳ và cho con bú",
    "lactation": "Thai kỳ và cho con bú", "pregnancy_or_breast_feeding": "Thai kỳ và cho con bú",
    "use_in_specific_populations": "Nhóm người cần lưu ý", "pediatric_use": "Nhóm người cần lưu ý",
    "geriatric_use": "Nhóm người cần lưu ý",
    "adverse_reactions": "Tác dụng phụ", "overdosage": "Quá liều",
    "drug_interactions": "Tương tác thuốc", "drug_abuse_and_dependence": "Lạm dụng và lệ thuộc thuốc",
    "clinical_pharmacology": "Thông tin dược lý",
}
LABEL_CLOSING_NOTE = (
    "Thông tin trên lấy từ nhãn thuốc FDA của sản phẩm bán ở Mỹ. Sản phẩm bạn đang dùng có thể khác "
    "về hàm lượng và cách dùng, nên hãy đối chiếu với tờ hướng dẫn trong hộp thuốc và hỏi dược sĩ "
    "hoặc bác sĩ cho trường hợp của bạn."
)
LABEL_INTERACTION_CLOSING_NOTE = (
    "Mức tương tác lấy từ DDInter 2.0, các ý còn lại từ nhãn thuốc FDA của sản phẩm bán ở Mỹ. "
    "Không có bản ghi không có nghĩa là an toàn; hãy hỏi dược sĩ hoặc bác sĩ trước khi dùng chung."
)


# Consistency calibration (2026-12-07, dev + spent blind v2-v4): most unsupported
# claims that passed every guard added an instruction the quotes never give
# ("cần theo dõi chặt chẽ", "cần thận trọng", "cân nhắc thay thuốc khác"). An
# instruction word in the claim needs a matching word in its own quotes. Only
# unambiguous instruction words are used ("ngừng" also occurs in "ngừng tim",
# "tránh" in "để tránh nguy cơ").
_DIRECTIVES = (
    (re.compile(r"theo dõi", re.IGNORECASE), re.compile(r"monitor|observ|watch|check|measure|follow", re.IGNORECASE)),
    (re.compile(r"thận trọng|cẩn thận|cẩn trọng", re.IGNORECASE), re.compile(r"caution|careful|warn", re.IGNORECASE)),
    (re.compile(r"điều chỉnh liều", re.IGNORECASE), re.compile(r"adjust|reduc|decreas|increas|lower", re.IGNORECASE)),
    (re.compile(r"cân nhắc", re.IGNORECASE), re.compile(r"consider|appropriate|weigh", re.IGNORECASE)),
    # Wrong drug class: antiplatelets (aspirin, clopidogrel) called anticoagulants
    # (dev MDEV-02/11, MED3-05). "Chống đông" needs an anticoagulant in the quotes.
    (re.compile(r"chống đông", re.IGNORECASE),
     re.compile(r"anticoagul|blood thin|warfarin|heparin|coagul", re.IGNORECASE)),
    # Severity the quotes do not state (prompt rule; 6 unsupported, 1 supported
    # on the calibration labels).
    (re.compile(r"nghiêm trọng", re.IGNORECASE),
     re.compile(r"serious|severe|fatal|death|life-threat|major|significant", re.IGNORECASE)),
)


def _unsupported_directive(claim: Any) -> bool:
    """An instruction, drug class or severity word that no quote of the claim gives."""
    quotes = " ".join(getattr(claim, "source_quotes", ()))
    return any(vi.search(claim.text) and not en.search(quotes) for vi, en in _DIRECTIVES)


def _echoes_question(claim: Any) -> bool:
    """The model returned a question (calibration: the user's question copied six times)."""
    return claim.text.rstrip().endswith("?")


_STRENGTH = re.compile(r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*(mg|mcg|µg)(?!\w)", re.IGNORECASE)


def _asked_strength(message: str) -> tuple[str, str] | None:
    """The tablet strength the user names ("paracetamol 500mg"), if any."""
    match = _STRENGTH.search(message)
    if not match:
        return None
    return match.group(1).replace(",", "."), match.group(2).lower().replace("µg", "mcg")


def _has_strength(text: str, strength: tuple[str, str]) -> bool:
    amount, unit = strength
    return any(m.group(1).replace(",", ".") == amount and m.group(2).lower().replace("µg", "mcg") == unit
               for m in _STRENGTH.finditer(text))


_TABLET_COUNT = re.compile(r"\d+\s*(viên|gói|ống|tablets?|capsules?)", re.IGNORECASE)


def _count_from_other_strength(claim: Any, evidence_by_id: dict[str, Any]) -> bool:
    """A tablet count taken from a label whose strength is not the one asked about."""
    if not _TABLET_COUNT.search(claim.text):
        return False
    return any(isinstance(evidence_by_id[e].content, dict)
               and evidence_by_id[e].content.get("strength_differs_from_question")
               for e in claim.evidence_ids if e in evidence_by_id)


def _drop_repeated_quotes(claims):
    """A claim with exactly the quotes of an earlier claim repeats that claim
    (amoxicillin 2026-12-07: two claims on one 'sensitization of infants' quote).
    A claim using only part of an earlier claim's quotes may say something new."""
    kept, seen = [], set()
    for claim in claims:
        keys = frozenset(_quote_key(q) for q in getattr(claim, "source_quotes", ()) if q)
        if keys and keys in seen:
            continue
        seen.add(keys)
        kept.append(claim)
    return tuple(kept)


def _names_mentioned(text: str, items) -> int:
    """How many of the asked medicines the claim names (any accepted surface form)."""
    folded = f" {normalize_drug_name(text)} "
    return sum(1 for surfaces, _ in items if any(f" {n} " in folded for n in surfaces if n))


INTERACTION_CLOSING_NOTE = (
    "Mức tương tác lấy từ bộ dữ liệu DDInter 2.0. Không có bản ghi cho một cặp thuốc khác không có "
    "nghĩa là cặp đó an toàn."
)


def _claim_section_key(claim: Any, evidence_by_id: dict[str, Any]) -> str | None:
    quotes = [_quote_key(q) for q in getattr(claim, "source_quotes", ()) if q]
    for eid in claim.evidence_ids:
        item = evidence_by_id.get(eid)
        if item is None:
            continue
        if item.source_name.startswith("OnSIDES"):
            return "adverse_reactions"
        if item.source_name.startswith("DDInter"):
            return "drug_interactions"
        for key, texts in (item.content.get("sections") or {}).items():
            joined = _quote_key(" ".join(texts if isinstance(texts, list) else [str(texts)]))
            if quotes and any(q and q in joined for q in quotes):
                return key
    return None


# A dose on one label is that product's dose (paracetamol 325 mg: 3,250 mg a
# day; 500 mg products differ), so these claims name the product (2026-12-07).
_PRODUCT_SPECIFIC_SECTIONS = {"dosage_and_administration", "directions", "overdosage"}
_DOSE_NUMBER = re.compile(r"\d[\d.,]*\s*(mg|mcg|µg|g|ml|viên|gói|ống|liều|lần)(?!\w)", re.IGNORECASE)


def _with_product(claim, evidence_by_id) -> str:
    brands = []
    for eid in claim.evidence_ids:
        item = evidence_by_id.get(eid)
        names = (item.content.get("brand_names") or []) if item is not None else []
        if names and str(names[0]).strip() and str(names[0]) not in brands:
            brands.append(str(names[0]).strip())
    if not brands:
        return claim.text
    label = "nhãn " + brands[0] if len(brands) == 1 else "các nhãn " + ", ".join(brands[:3])
    text = claim.text.strip()
    if text[:1].isupper() and not text.split()[0].isupper():
        text = text[0].lower() + text[1:]
    return f"Theo {label}: {text}"


def _with_sections(claims, generated, evidence_by_id, message: str, interaction: bool = False):
    """Attach a heading to each claim and put the asked topic first (stable)."""
    by_text = {c.text: c for c in generated}
    priorities, _ = _section_plan(message, interaction)
    rank = {_SECTION_HEADINGS.get(key): i for i, key in reversed(list(enumerate(priorities)))}
    out = []
    for order, claim in enumerate(claims):
        key = _claim_section_key(by_text.get(claim.text, claim), evidence_by_id)
        heading = _SECTION_HEADINGS.get(key) if key else None
        update = {"section": heading or "Thông tin khác"}
        if key in _PRODUCT_SPECIFIC_SECTIONS or _DOSE_NUMBER.search(claim.text):
            update["text"] = _with_product(claim, evidence_by_id)
        out.append((rank.get(heading, 50), order, claim.model_copy(update=update)))
    # group equal headings together, keeping the first position of each heading
    first = {}
    for r, order, claim in sorted(out, key=lambda t: (t[0], t[1])):
        first.setdefault(claim.section, (r, order))
    return tuple(c for _, _, c in sorted(out, key=lambda t: (first[t[2].section], t[1])))


def _opening(mentions, citations) -> str:
    names = ", ".join(dict.fromkeys(m.term for m in mentions)) or "thuốc bạn hỏi"
    sources = {item.source_name for item in citations}
    if sources == {"DDInter 2.0"}:
        return f"Mình đã kiểm tra cặp {names} trong bộ dữ liệu tương tác thuốc DDInter."
    return (f"Về {names}, đây là những gì nhãn thuốc ghi, phần liên quan trực tiếp đến câu hỏi "
            "của bạn được đặt lên đầu.")


def _evidence_strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        return [t for v in value.values() for t in _evidence_strings(v)]
    if isinstance(value, (list, tuple)):
        return [t for v in value for t in _evidence_strings(v)]
    return [str(value)] if value is not None else []


def _medication_quotes_verified(claim: Any, evidence_by_id: dict[str, Any], *, min_chars: int = 5) -> bool:
    """Every quote occurs (letters and digits compared) in an evidence item the claim cites."""
    quotes = [q for q in getattr(claim, "source_quotes", ()) if q and q.strip()]
    if not quotes:
        return False
    sources = [
        _quote_key(" ".join(_evidence_strings(evidence_by_id[eid].content)))
        for eid in claim.evidence_ids if eid in evidence_by_id
    ]
    for quote in quotes:
        key = _quote_key(quote)
        if len(key) < min_chars or not any(key in src for src in sources):
            return False
    return True


def _require_medication_quotes(schema: dict[str, Any]) -> dict[str, Any]:
    import copy

    schema = copy.deepcopy(schema)
    claim = schema.get("$defs", {}).get("MedicationGeneratedClaim")
    if claim is not None:
        claim["properties"]["source_quotes"] = {
            "type": "array", "minItems": 1, "maxItems": 6,
            "items": {"type": "string", "minLength": 5},
            "description": "Exact English text copied from the cited evidence that this claim translates.",
        }
        claim["required"] = list(dict.fromkeys([*claim.get("required", []), "source_quotes"]))
    return schema


def _looks_vietnamese(word: str) -> bool:
    from ai_healthcare.orchestration.diacritics import _SYLLABLE

    return bool(_SYLLABLE.match(word))


def _named_items_grounded(claim: Any, evidence_by_id: dict[str, Any], items) -> bool:
    """A claim that names a drug, food or product from the question must cite a
    source that names it too (blind v3: all 5 unsupported claims named an item
    absent from the cited label, e.g. Cordarone in the digoxin label)."""
    text = f" {normalize_drug_name(claim.text)} "
    sources = " ".join(
        normalize_drug_name(" ".join(_evidence_strings(evidence_by_id[eid].content)))
        for eid in claim.evidence_ids if eid in evidence_by_id
    )
    sources = f" {sources} "
    for surfaces, required in items:
        if any(f" {s} " in text for s in surfaces if s):
            if not any(f" {r} " in sources for r in required if r):
                return False
    return True
