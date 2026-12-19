"""Deterministic sufficiency gate between the Symptom and Medical RAG agents.

The gate is NOT an agent and is never part of a Commander plan, so no model
can alter or bypass it. It is applied by wrapping the Medical RAG agent in
``GatedAgent`` when the service builds a turn.

Scope of Phase 4A: only fields that already exist on ``SymptomMention`` are
inspected, and clarification questions are generic templates. No
symptom-specific clinical content is written here; that must come from
sourced data (later phases).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from ai_healthcare.agents.base import BaseAgent
from ai_healthcare.orchestration.patient import patient_subject  # noqa: F401  (re-export)
from ai_healthcare.orchestration.patient_facts import asks_known, known_attributes
from ai_healthcare.schemas.agent import AgentName, AgentTask
from ai_healthcare.schemas.conversation import (
    ClarificationNeeded,
    GateDecision,
)
from ai_healthcare.schemas.symptom import (
    SymptomExtractionOutput,
    SymptomMention,
)

_CONTROL_RE = re.compile(r"[\x00-\x1f\x7f]")
_MAX_NAME_CHARS = 60

ASK_DESCRIBE_SYMPTOM = (
    "Bạn đang gặp triệu chứng cụ thể nào? Hãy mô tả bằng lời của bạn."
)

# Who the questions name: orchestration/patient.py (plan step B3).


def _describe_question(subject: str | None) -> str:
    if subject is None:
        return ASK_DESCRIBE_SYMPTOM
    return (
        f"{subject[:1].upper()}{subject[1:]} đang gặp triệu chứng cụ thể nào? "
        "Hãy mô tả bằng lời của bạn."
    )


@dataclass(frozen=True)
class GatePolicy:
    """Tunable thresholds. The defaults are a proposal, not a validated value."""

    max_clarification_rounds: int = 2
    require_temporal: bool = True  # onset_text or duration_text
    require_severity: bool = True
    max_questions: int = 3

    def __post_init__(self) -> None:
        if self.max_clarification_rounds < 0:
            raise ValueError("max_clarification_rounds must be >= 0.")
        if not 1 <= self.max_questions <= 3:
            raise ValueError("max_questions must be between 1 and 3.")


def _clean_name(name: str) -> str:
    cleaned = _CONTROL_RE.sub(" ", name).strip()
    return cleaned[:_MAX_NAME_CHARS].strip() or "triệu chứng này"


# A complaint that names no symptom ("bị ốm", "không khỏe", "bị bệnh") is not a
# symptom to answer about (B2, 2026-12-19): the extractor turned "bị ốm" into
# "illness" but "bị bệnh" into nothing, so the round was spent or not by chance.
# Fatigue ("mệt") is a real symptom and stays.
_NONSPECIFIC_EN = frozenset({
    "illness", "sickness", "disease", "malaise", "unwell", "feeling unwell", "feeling sick",
    "general feeling of being unwell", "general discomfort", "discomfort", "being sick", "not feeling well",
})
_NONSPECIFIC_VI = re.compile(
    r"(?:(?:cảm thấy|thấy|bị|hơi|rất|người)\s+)*"
    r"(?:ốm(?: yếu)?|bệnh|không (?:được )?khỏe|không ổn|khó chịu|khó ở|mệt trong người khó chịu)"
    r"(?:\s+(?:trong người|lắm|quá))?",
    re.IGNORECASE,
)


def is_nonspecific(m: SymptomMention) -> bool:
    """True for a complaint that names no symptom."""
    if (m.name or "").strip().casefold() in _NONSPECIFIC_EN:
        return True
    texts = (m.reported_text, m.name_vi)
    return any(t and _NONSPECIFIC_VI.fullmatch(t.strip().rstrip(".!")) for t in texts)


def _has_temporal(m: SymptomMention) -> bool:
    return bool(m.onset_text or m.duration_text)


def _is_sufficient(m: SymptomMention, policy: GatePolicy, known: frozenset[str] = frozenset()) -> bool:
    if policy.require_temporal and not (_has_temporal(m) or "temporal" in known):
        return False
    if policy.require_severity and not (m.severity_text or "severity" in known):
        return False
    return True


def _completeness(m: SymptomMention) -> int:
    return int(_has_temporal(m)) + int(bool(m.severity_text))


def _dedupe(questions: list[str], limit: int) -> tuple[str, ...]:
    seen: list[str] = []
    for q in questions:
        q = q.strip()
        if q and q not in seen:
            seen.append(q)
    return tuple(seen[:limit])


_TEMPORAL_QUESTION = "{Name} của bạn bắt đầu từ khi nào và đã kéo dài bao lâu?"
_SEVERITY_QUESTION = (
    "Mức độ {name} của bạn như thế nào (nhẹ, vừa hay nặng; "
    "có ảnh hưởng sinh hoạt không)?"
)
_TEMPORAL_QUESTION_OTHER = "{Subject} bị {name} từ khi nào và đã kéo dài bao lâu?"
_SEVERITY_QUESTION_OTHER = (
    "{Subject} bị {name} ở mức nào (nhẹ, vừa hay nặng; "
    "có ảnh hưởng sinh hoạt không)?"
)


def _attribute_question(attribute: str, name: str, subject: str | None) -> str:
    if subject is not None:
        template = _TEMPORAL_QUESTION_OTHER if attribute == "temporal" else _SEVERITY_QUESTION_OTHER
        return template.format(Subject=f"{subject[:1].upper()}{subject[1:]}", name=name)
    if attribute == "temporal":
        return _TEMPORAL_QUESTION.format(Name=f"{name[:1].upper()}{name[1:]}")
    return _SEVERITY_QUESTION.format(name=name)


def evaluate_sufficiency(
    output: SymptomExtractionOutput,
    *,
    rounds: int,
    policy: GatePolicy = GatePolicy(),
    asked: frozenset[str] = frozenset(),
    subject: str | None = None,
    known: frozenset[str] = frozenset(),
) -> GateDecision:
    """Decide whether Medical RAG may run for a symptom-originated question.

    ``subject`` names a relative the symptoms belong to (``patient_subject``);
    None means the user.
    """

    if rounds < 0:
        raise ValueError("rounds must be >= 0.")

    present = [m for m in output.symptoms if m.polarity == "present" and not is_nonspecific(m)]
    out_of_rounds = rounds >= policy.max_clarification_rounds

    # 1. The agent itself asked for clarification and rounds remain.
    if output.status == "needs_clarification" and not out_of_rounds:
        return GateDecision(
            allow=False,
            reason_code="needs_clarification_from_agent",
            questions=_dedupe(
                list(output.follow_up_questions), policy.max_questions
            ),
        )

    # 2. Nothing to retrieve for. "Which symptom?" is asked once per episode
    #    and costs no round (B2): the round stays for the details.
    if not present:
        if out_of_rounds or "symptom" in asked:
            return GateDecision(
                allow=False, reason_code="no_symptom_identified"
            )
        return GateDecision(
            allow=False,
            reason_code="no_symptom_extracted",
            questions=(_describe_question(subject),),
            asked=("symptom",),
        )

    # 3. Enough information, whatever the round. Duration or severity stated
    #    in an earlier message about the same patient counts (B4).
    if any(_is_sufficient(m, policy, known) for m in present):
        return GateDecision(allow=True, reason_code="sufficient")

    # 4. Something is still missing. Work out what, and what was never asked.
    target = max(present, key=_completeness)
    missing: list[str] = []
    if policy.require_temporal and not _has_temporal(target) and "temporal" not in known:
        missing.append("temporal")
    if policy.require_severity and not target.severity_text and "severity" not in known:
        missing.append("severity")
    unresolved = [a for a in missing if a not in asked]

    # 5. Never ask the same attribute twice: the user already answered once,
    #    even if the extractor could not capture it. Proceed, flagged limited.
    if out_of_rounds or not unresolved:
        return GateDecision(
            allow=True,
            reason_code=(
                "max_rounds_reached" if out_of_rounds else "already_asked"
            ),
            limited_information=True,
        )

    name = _clean_name(target.display_name)
    questions = [_attribute_question(attribute, name, subject) for attribute in unresolved]
    return GateDecision(
        allow=False,
        reason_code="insufficient_attributes",
        questions=_dedupe(questions, policy.max_questions),
        asked=tuple(unresolved),
    )


class GatedAgent(BaseAgent):
    """Decorator that applies the gate in front of the Medical RAG agent.

    One instance is created per turn. ``last_decision`` records what the gate
    decided so the service can read it without widening the orchestrator's
    context policy.
    """

    def __init__(
        self,
        inner: BaseAgent,
        *,
        rounds: int,
        policy: GatePolicy = GatePolicy(),
        enforce: bool = True,
        asked: frozenset[str] = frozenset(),
        clarifier: Any = None,
        asked_questions: tuple[str, ...] = (),
        dialogue: str | None = None,
        subject: str | None = None,
        facts: tuple = (),
    ) -> None:
        if not isinstance(inner, BaseAgent):
            raise TypeError("inner must be a BaseAgent.")
        self._inner = inner
        self._rounds = rounds
        self._policy = policy
        self._enforce = enforce
        self._asked = asked
        self._clarifier = clarifier
        self._asked_questions = asked_questions
        self._dialogue = dialogue
        self._subject = subject
        self._facts = tuple(facts)
        self.last_decision: GateDecision | None = None

    @property
    def name(self) -> AgentName:
        return self._inner.name

    def execute(self, task: AgentTask, context: dict[str, Any]) -> Any:
        if not self._enforce:
            return self._inner.execute(task, context)

        symptom_output = self._find_symptom_output(context)
        decision = evaluate_sufficiency(
            symptom_output,
            rounds=self._rounds,
            policy=self._policy,
            asked=self._asked,
            subject=self._subject,
            known=known_attributes(self._facts),
        )
        decision = self._consult_clarifier(decision, symptom_output, context)
        self.last_decision = decision

        if not decision.allow:
            return ClarificationNeeded(decision=decision)
        if self._dialogue:
            # The answer must see which question each reply belongs to.
            context = {**context, "user_message": self._dialogue}
        return self._inner.execute(task, context)

    _CLARIFIABLE = frozenset({"sufficient", "insufficient_attributes", "already_asked"})

    def _consult_clarifier(self, decision, symptom_output, context):
        """Let the evidence-grounded clarifier replace slot logic while rounds remain.

        In the final round (out of rounds with attributes unresolved) the
        clarifier may still judge the dialogue sufficient, but never asks:
        with one round (approved plan 2026-12-10) slot logic alone labelled
        answered dialogues as limited information (demo re-run 2026-12-11).
        """

        if self._clarifier is None:
            return decision
        final_round = self._rounds >= self._policy.max_clarification_rounds
        if final_round:
            if decision.reason_code != "max_rounds_reached":
                return decision
        elif decision.reason_code not in self._CLARIFIABLE:
            return decision
        names = [m.display_name for m in symptom_output.symptoms if m.polarity == "present"]
        kwargs = dict(
            message=context["user_message"],
            symptom_names=names,
            asked=self._asked_questions,
            dialogue=self._dialogue,
        )
        if decision.reason_code == "insufficient_attributes" and decision.asked:
            kwargs["missing"] = tuple(decision.asked)
        proposed = self._clarifier.decide(**kwargs)
        if proposed is None or (final_round and not proposed.allow):
            return decision
        return self._without_known(proposed)

    def _without_known(self, proposed: GateDecision) -> GateDecision:
        """Drop clarifier questions about facts the user already stated (B4);
        with none left, the dialogue is enough."""
        if proposed.allow or not self._facts:
            return proposed
        kept = tuple(q for q in proposed.questions if not asks_known(q, self._facts))
        if kept == proposed.questions:
            return proposed
        if not kept:
            return GateDecision(allow=True, reason_code="clarifier_enough")
        return proposed.model_copy(update={"questions": kept})

    @staticmethod
    def _find_symptom_output(
        context: dict[str, Any],
    ) -> SymptomExtractionOutput:
        deps = context.get("dependency_results", {})
        for result in deps.values():
            if (
                result.agent == "symptom"
                and result.status == "succeeded"
                and isinstance(result.output, SymptomExtractionOutput)
            ):
                return result.output
        # Fail closed: an enforced gate with no symptom evidence must not
        # let the answer through.
        raise ValueError("Gate enforced but no symptom result was supplied.")
