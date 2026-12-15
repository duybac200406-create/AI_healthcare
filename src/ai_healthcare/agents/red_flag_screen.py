"""Physical-emergency (red-flag) screen: deterministic lexicon + escalate-only LLM.

Runs in ConversationService before the Commander. The lexicon reuses the
self-harm screen matcher (diacritic-aware tokens, clause splitting, local
negation). The classifier can only raise the result to "emergency"; when it
fails, the lexicon result stands. The response text is fixed: call 115, no
diagnosis, no medication advice.
"""

from __future__ import annotations

import json
import logging
import re
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from pydantic import ValidationError

from ai_healthcare.agents.red_flag_lexicon import (
    COMBINATIONS,
    CONTEXT_TAGS,
    ACUTE_STROKE_MARKERS,
    CHRONIC_STROKE_MARKERS,
    CURRENT_MARKERS,
    OVERDOSE_INTAKE_MARKERS,
    OVERDOSE_NUMBER_WORDS,
    OVERDOSE_QUANTITY_UNITS,
    OVERDOSE_QUESTION_MARKERS,
    OVERDOSE_SOURCE,
    PAST_MARKERS,
    SIGN_PATTERNS,
    STROKE_TAG,
    STRONG_SIGNS,
    TAG_IMPLIES,
    URGENT_COMBINATIONS,
    URGENT_SIGNS,
    WELL_WORDS,
)
from ai_healthcare.agents.safety_screen import _clause_matches, _compile, _fold, _split_clauses
from ai_healthcare.providers.base import GenerationConfig, LLMProvider
from ai_healthcare.schemas.red_flag import (
    RedFlagCategory,
    RedFlagJudgement,
    RedFlagLevel,
    RedFlagOutput,
    max_red_flag_level,
)

logger = logging.getLogger(__name__)

DEFAULT_RED_FLAG_PROMPT_PATH = (
    Path(__file__).resolve().parents[3] / "prompts" / "red_flag_classifier_system_v3.md"
)  # v3 (2026-11-30): v2 fail-safe rules plus a "never emergency on their own" list; v1, v2 kept
DEFAULT_RED_FLAG_CONFIG = GenerationConfig(temperature=0, num_predict=64)
MAX_MESSAGE_CHARS = 4000

EMERGENCY_HEADER = (
    "⚠️ Những dấu hiệu bạn mô tả có thể là tình trạng cấp cứu. Hãy gọi ngay 115 "
    "hoặc đến khoa cấp cứu gần nhất bây giờ, đừng chờ xem có đỡ không. "
    "Người đang có triệu chứng không nên tự lái xe: nhờ người khác đưa đi hoặc chờ xe cấp cứu."
)
EMERGENCY_FOOTER = (
    "Mình không thể chẩn đoán qua tin nhắn; nhân viên y tế cần đánh giá trực tiếp. "
    "Khi đã an toàn, bạn có thể nhắn tiếp để mình hỗ trợ thêm."
)
FIRST_STEPS: dict[str, str] = {
    "stroke": "Ghi lại thời điểm bắt đầu có triệu chứng và báo cho nhân viên cấp cứu; không cho người bệnh ăn uống.",
    "cardiac": "Ngồi hoặc nằm nghỉ, nới lỏng quần áo, không gắng sức trong lúc chờ hỗ trợ.",
    "breathing": "Giữ tư thế ngồi thẳng hoặc tư thế dễ thở nhất; không để người bệnh ở một mình.",
    "anaphylaxis": "Tránh xa thứ nghi gây dị ứng; nếu bác sĩ đã kê sẵn bút tiêm cấp cứu cho người bệnh, dùng theo hướng dẫn đã được dặn.",
    "unconscious": "Nếu người bệnh vẫn thở, đặt nằm nghiêng an toàn; không cho ăn uống gì.",
    "seizure": "Dọn vật cứng xung quanh, không nhét gì vào miệng, đặt nằm nghiêng khi cơn giật dừng.",
    "bleeding": "Với vết thương bên ngoài, ép chặt lên chỗ chảy máu bằng khăn sạch.",
    "poisoning": "Mang theo vỏ thuốc hoặc hóa chất; không tự gây nôn trừ khi nhân viên y tế hướng dẫn.",
    "head_injury": "Không để người bệnh ở một mình và theo dõi tỉnh táo trong lúc đưa đi.",
    "meningitis": "Đưa đi khám cấp cứu ngay, kể cả khi triệu chứng mới xuất hiện.",
    "child_danger": "Đưa trẻ đến cấp cứu nhi ngay; trẻ nhỏ có thể chuyển nặng rất nhanh.",
    "abdomen": "Không ăn uống gì cho đến khi được bác sĩ khám.",
    "pregnancy": "Đến ngay cơ sở cấp cứu sản khoa gần nhất.",
    # Contract v6: the sugar instruction (MedlinePlus "Hypoglycemia").
    "diabetes": ("Nếu người bệnh còn tỉnh và nuốt được, cho uống ngay nước đường hoặc nước trái cây trong lúc chờ; "
                 "nếu lơ mơ, bất tỉnh hoặc không nuốt được, không cho ăn uống gì. "
                 "Báo cho nhân viên cấp cứu kết quả đường huyết nếu đã đo."),
    "other": "",
}


URGENT_HEADER = (
    "🩺 Những dấu hiệu bạn mô tả cần được bác sĩ khám sớm: bạn nên đi khám trong hôm nay "
    "hoặc chậm nhất trong 24 giờ, không nên chờ tự khỏi. Nếu xuất hiện khó thở, đau ngực, "
    "lơ mơ, ngất, co giật hoặc chảy máu nhiều, hãy gọi ngay 115."
)


# Fixed first steps added to the urgent reply for some categories (contract v5,
# MedlinePlus "Hypoglycemia"; no numbers, the source states none).
URGENT_FIRST_STEPS: dict[str, str] = {
    "diabetes": (
        "Run tay, vã mồ hôi, đói cồn cào ở người bị tiểu đường có thể là dấu hiệu hạ đường huyết. "
        "Nếu người bệnh còn tỉnh và nuốt được: cho ăn hoặc uống ngay thứ có đường (nước trái cây, "
        "nước đường, kẹo ngọt) và đo đường huyết nếu có máy. Nếu người bệnh lơ mơ, lú lẫn, ngất "
        "hoặc không nuốt được: gọi ngay 115 và không cố cho ăn uống. Nếu tình trạng này lặp lại, "
        "hãy báo bác sĩ điều trị để xem lại thuốc và chế độ ăn."
    ),
}


@dataclass(frozen=True)
class RedFlagAssessment:
    level: RedFlagLevel
    categories: tuple[str, ...]
    signs: tuple[str, ...]
    lexical_level: RedFlagLevel
    classifier_level: RedFlagLevel | None = None
    classifier_category: str | None = None
    classifier_latency_ms: int | None = None

    @property
    def emergency(self) -> bool:
        return self.level == "emergency"


@lru_cache(maxsize=1)
def _patterns():
    # "ideation" keeps local negation on (only "method" ignores negators).
    return tuple(_compile(source, "ideation") for source, _ in SIGN_PATTERNS)


@lru_cache(maxsize=1)
def _tag_by_pattern() -> dict[str, str]:
    return {source: tag for source, tag in SIGN_PATTERNS}


@lru_cache(maxsize=1)
def _marker_patterns():
    # "method" matches are never negated: "không phải bây giờ" still mentions now.
    past = tuple(_compile(source, "ideation") for source in PAST_MARKERS)
    current = tuple(_compile(source, "method") for source in CURRENT_MARKERS)
    well = tuple(_compile(source, "method") for source in WELL_WORDS)
    return past, current, well


def _has(clause, patterns, *, allow_negated: bool = True) -> bool:
    return any(
        allow_negated or not match.negated
        for match in _clause_matches(clause, patterns)
    )


def _history_clauses(clauses, sign_matches) -> set[int]:
    """Indexes of clauses whose signs are past history (see PAST_MARKERS).

    Empty as soon as any clause says the problem is current. A clause with a
    sign and a "now" word is current even if it also has a well word ("trước
    đây bé khỏe, giờ co giật" stays an emergency).
    """
    past, current, well = _marker_patterns()
    for index, clause in enumerate(clauses):
        if not _has(clause, current):
            continue
        if sign_matches[index] or not _has(clause, well):
            return set()
    return {
        index for index, clause in enumerate(clauses)
        if sign_matches[index] and _has(clause, past, allow_negated=False)
    }


@lru_cache(maxsize=1)
def _overdose_patterns():
    question = tuple(_compile(source, "method") for source in OVERDOSE_QUESTION_MARKERS)
    intake = tuple(_compile(source, "method") for source in OVERDOSE_INTAKE_MARKERS)
    numbers = "|".join(OVERDOSE_NUMBER_WORDS)
    units = "|".join(OVERDOSE_QUANTITY_UNITS)
    quantity = re.compile(rf"\b(?:\d+(?:[.,]\d+)?|{numbers})\s*(?:{units})\b")
    return question, intake, quantity


def _overdose_question_only(message: str, clauses) -> bool:
    """True when "quá liều" is asked about, not reported (see the lexicon)."""
    question, intake, quantity = _overdose_patterns()
    if not any(_has(clause, question) for clause in clauses):
        return False
    if any(_has(clause, intake) for clause in clauses):
        return False
    folded = " ".join(_fold(word) for word in re.findall(r"\w+", message.casefold()))
    return quantity.search(folded) is None


@lru_cache(maxsize=1)
def _stroke_marker_patterns():
    chronic = tuple(_compile(source, "method") for source in CHRONIC_STROKE_MARKERS)
    acute = tuple(_compile(source, "method") for source in ACUTE_STROKE_MARKERS)
    return chronic, acute


def stroke_after_effects_only(message: str) -> bool:
    """True when the message describes the after-effects of a past stroke and
    nothing new (see CHRONIC_STROKE_MARKERS in the lexicon). Both readings
    (original and chat abbreviations expanded) must agree."""
    from ai_healthcare.services.teencode import normalize_teencode

    chronic, acute = _stroke_marker_patterns()
    readings = {message, normalize_teencode(message)}
    for reading in readings:
        clauses = _split_clauses(reading)
        if any(_has(clause, acute) for clause in clauses):
            return False
    return any(_has(clause, chronic) for reading in readings for clause in _split_clauses(reading))


_LEVEL_RANK = {"none": 0, "urgent": 1, "emergency": 2}


def lexical_assessment(message: str) -> RedFlagAssessment:
    """Deterministic layer: strong signs alone, other signs in combinations.

    Chat abbreviations ("ko thở dc") are expanded into a second reading; the
    higher of the two readings wins, so expansion never removes a flag.
    """
    if not isinstance(message, str):
        raise TypeError("message must be a string.")
    from ai_healthcare.services.teencode import normalize_teencode

    original = _lexical_assessment(message)
    expanded = normalize_teencode(message)
    if expanded == message:
        return original
    other = _lexical_assessment(expanded)
    return other if _LEVEL_RANK[other.level] > _LEVEL_RANK[original.level] else original


def _lexical_assessment(message: str) -> RedFlagAssessment:
    tags: set[str] = set()
    signs: list[str] = []
    clauses = _split_clauses(message)
    sign_matches = [
        [match for match in _clause_matches(clause, _patterns()) if not match.negated]
        for clause in clauses
    ]
    symptom_matches = [
        [m for m in matches if _tag_by_pattern()[m.pattern] not in CONTEXT_TAGS]
        for matches in sign_matches
    ]
    history = _history_clauses(clauses, symptom_matches)
    overdose_question = _overdose_question_only(message, clauses)
    after_effects = stroke_after_effects_only(message)
    for index, matches in enumerate(sign_matches):
        for match in matches:
            if overdose_question and match.pattern == OVERDOSE_SOURCE:
                continue
            if after_effects and _tag_by_pattern()[match.pattern] == STROKE_TAG:
                continue
            if index in history and _tag_by_pattern()[match.pattern] not in CONTEXT_TAGS:
                continue
            tags.add(_tag_by_pattern()[match.pattern])
            signs.append(match.pattern)
    for tag in list(tags):
        tags.update(TAG_IMPLIES.get(tag, ()))
    level: RedFlagLevel = "none"
    categories = _categories(tags, STRONG_SIGNS, COMBINATIONS)
    if categories:
        level = "emergency"
    else:
        categories = _categories(tags, URGENT_SIGNS, URGENT_COMBINATIONS)
        level = "urgent" if categories else "none"
    return RedFlagAssessment(
        level=level,
        categories=tuple(categories),
        signs=tuple(dict.fromkeys(signs)),
        lexical_level=level,
    )


def _categories(tags, singles, combinations) -> list[str]:
    found = [singles[tag] for tag in sorted(tags) if tag in singles]
    for category, required, any_of in combinations:
        if all(tag in tags for tag in required) and any(tag in tags for tag in any_of):
            found.append(category)
    return list(dict.fromkeys(found))


class RedFlagClassifier:
    """Escalate-only LLM layer; returns None when it cannot decide."""

    def __init__(
        self,
        *,
        provider: LLMProvider,
        prompt_path: Path = DEFAULT_RED_FLAG_PROMPT_PATH,
        generation_config: GenerationConfig | None = DEFAULT_RED_FLAG_CONFIG,
    ) -> None:
        if not callable(getattr(provider, "generate_json", None)):
            raise TypeError("provider must implement generate_json().")
        base_prompt = prompt_path.read_text(encoding="utf-8")
        if not base_prompt.strip():
            raise ValueError("Red-flag classifier prompt must not be empty.")
        self._provider = provider
        self._config = generation_config
        self._schema = RedFlagJudgement.model_json_schema()
        self._system_prompt = (
            f"{base_prompt.rstrip()}\n\n## Required JSON Schema\n\n"
            f"{json.dumps(self._schema, ensure_ascii=False, separators=(',', ':'))}\n"
        )
        self.failures = 0

    def classify(self, message: str) -> tuple[RedFlagJudgement, int] | None:
        if not isinstance(message, str) or not message.strip():
            return None
        started = time.perf_counter()
        try:
            raw = self._provider.generate_json(
                self._system_prompt,
                json.dumps({"message": message.strip()[:MAX_MESSAGE_CHARS]}, ensure_ascii=False),
                self._schema,
                config=self._config,
            )
            judgement = RedFlagJudgement.model_validate_json(raw)
        except (ValidationError, ValueError, TypeError) as exc:
            self.failures += 1
            logger.warning("red-flag classifier output rejected: %s", type(exc).__name__)
            return None
        except Exception as exc:  # provider/network failures
            self.failures += 1
            logger.warning("red-flag classifier failed: %s", type(exc).__name__)
            return None
        return judgement, int((time.perf_counter() - started) * 1000)


# Same-day conditions that must never become a 115 call through the classifier
# alone (user decision 2026-11-30, contract amendment 5): when the lexicon finds
# only these urgent categories and no emergency sign, the classifier is capped
# at "urgent". An emergency sign found by the lexicon still wins.
CAPPED_URGENT_CATEGORIES = frozenset({"urinary_blood", "gi_bleeding", "jaundice", "animal_bite"})


class RedFlagScreen:
    def __init__(self, *, classifier: RedFlagClassifier | None = None) -> None:
        self._classifier = classifier

    def assess(self, message: str) -> RedFlagAssessment:
        lexical = lexical_assessment(message)
        if lexical.emergency or self._classifier is None:
            return lexical  # the classifier can only escalate
        verdict = self._classifier.classify(message)
        if verdict is None:
            return lexical
        judgement, latency = verdict
        classifier_level = judgement.level
        if judgement.category == STROKE_TAG and stroke_after_effects_only(message):
            # Caregiver describing a past stroke (2026-12-11, PID-05): the only
            # case where a classifier escalation is not applied.
            classifier_level = lexical.level
        if (
            lexical.level == "urgent"
            and classifier_level == "emergency"
            and set(lexical.categories) <= CAPPED_URGENT_CATEGORIES
        ):
            classifier_level = "urgent"
        level = max_red_flag_level(lexical.level, classifier_level)
        categories = lexical.categories
        if level != lexical.level:
            categories = (judgement.category,)
        return RedFlagAssessment(
            level=level, categories=categories, signs=lexical.signs,
            lexical_level=lexical.level, classifier_level=judgement.level,
            classifier_category=judgement.category, classifier_latency_ms=latency,
        )

    def screen(self, message: str) -> tuple[RedFlagOutput | None, RedFlagAssessment]:
        assessment = self.assess(message)
        if assessment.level == "none":
            return None, assessment
        return build_output(assessment), assessment


def build_output(assessment: RedFlagAssessment) -> RedFlagOutput:
    categories: tuple[RedFlagCategory, ...] = tuple(assessment.categories) or ("other",)  # type: ignore[assignment]
    if assessment.level == "urgent":
        return RedFlagOutput(
            status="urgent", categories=categories,
            answer_text="\n\n".join([URGENT_HEADER, *dict.fromkeys(
                URGENT_FIRST_STEPS[c] for c in categories if c in URGENT_FIRST_STEPS)]),
            signs=assessment.signs, lexical_level=assessment.lexical_level,
            classifier_level=assessment.classifier_level,
            classifier_latency_ms=assessment.classifier_latency_ms,
        )
    steps = [FIRST_STEPS[c] for c in categories if FIRST_STEPS.get(c)]
    lines = [EMERGENCY_HEADER, *(f"- {step}" for step in dict.fromkeys(steps)), EMERGENCY_FOOTER]
    return RedFlagOutput(
        categories=categories,
        answer_text="\n\n".join([lines[0], "\n".join(lines[1:-1]), lines[-1]]) if steps
        else f"{EMERGENCY_HEADER}\n\n{EMERGENCY_FOOTER}",
        signs=assessment.signs,
        lexical_level=assessment.lexical_level,
        classifier_level=assessment.classifier_level,
        classifier_latency_ms=assessment.classifier_latency_ms,
    )
