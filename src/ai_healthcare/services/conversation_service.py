"""Multi-turn conversation service (Phase 4A).

Responsibilities
----------------
* normalize input once (NFC) and apply an accent-insensitive record guard;
* route through the Commander, or resume an open clarification episode;
* expand a symptom-only plan into ``symptom -> medical_rag`` behind the
  deterministic sufficiency gate;
* run ``medical_information`` and ``mixed`` plans unchanged (ungated);
* return a serializable ``TurnResult`` and the next ``ConversationState``.

The Commander, orchestrator and agents are not modified. Logging records
reason codes and statuses only, never user or medical text.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from functools import lru_cache
from typing import Any, Callable

from ai_healthcare.services import call_trace
from ai_healthcare.agents.red_flag_screen import RedFlagScreen, lexical_assessment
from ai_healthcare.agents.base import BaseAgent
from ai_healthcare.agents.psychology_support import (
    SAFETY_PENDING_QUESTION,
    PsychologySupportAgent,
)
from ai_healthcare.agents.commander import (
    Commander,
    CommanderError,
    CommanderPolicyError,
)
from ai_healthcare.orchestration.agent_registry import AgentRegistry
from ai_healthcare.orchestration.complaint_anchor import ComplaintAnchoredSymptomAgent
from ai_healthcare.orchestration.orchestrator import Orchestrator
from ai_healthcare.orchestration.response_assembler import ResponseAssembler
from ai_healthcare.orchestration.language_guard import LanguageGuardedAgent
from ai_healthcare.orchestration.diacritics import is_unaccented_vietnamese
from ai_healthcare.orchestration.topic_switch import asks_other_topic
from ai_healthcare.orchestration.translated_subject import address_patient, address_question
from ai_healthcare.orchestration.patient import (
    NEUTRAL, SELF, UNSTATED, Resolution, classify, explicit_patient, for_patient, patient_question, resolve, same_patient,
)
from ai_healthcare.orchestration.patient_facts import facts_for
from ai_healthcare.orchestration.sufficiency_gate import GatedAgent, GatePolicy
from ai_healthcare.schemas.agent import AgentTask, CommanderPlan
from ai_healthcare.schemas.conversation import (
    ClarificationNeeded,
    ConversationState,
    GateDecision,
    Turn,
    TurnKind,
    TurnResult,
)
from ai_healthcare.schemas.medical_response import MedicalRAGOutput
from ai_healthcare.schemas.medication import MedicationAgentOutput
from ai_healthcare.schemas.psychology import PsychologySupportOutput
from ai_healthcare.schemas.symptom import SymptomExtractionOutput
from ai_healthcare.services.social import REPLIES, SocialKind, classify_social
from ai_healthcare.services.dialogue import render_dialogue
from ai_healthcare.services.otc_suggestions import asks_for_treatment, match_groups
from ai_healthcare.agents.otc_lookup import OtcLookupAgent, OtcLookupOutput
from ai_healthcare.services.symptom_lexicon import SymptomLexicon
from ai_healthcare.services.followup import FollowUpResolver, carry_over
from ai_healthcare.services.input_guard import (
    MAX_USER_MESSAGE_CHARS,
    is_patient_record_request,
    is_prescription_request,
    unresolved_leading_referent,
    normalize_user_text,
)

logger = logging.getLogger(__name__)

MSG_EMPTY = "Vui lòng nhập nội dung câu hỏi."
MSG_TOO_LONG = (
    "Nội dung hội thoại hiện tại quá dài. Hãy bắt đầu một chủ đề mới."
)
MSG_UNSUPPORTED = (
    "Yêu cầu này nằm ngoài phạm vi hiện tại của hệ thống demo "
    "(thông tin y khoa chung, thuốc và mô tả triệu chứng)."
)
MSG_RECORD = (
    "Hệ thống demo không truy cập hồ sơ cá nhân hay hồ sơ bệnh án."
)
MSG_NO_SYMPTOM = (
    "Mình chưa xác định được triệu chứng cụ thể từ nội dung bạn cung cấp. "
    "Bạn có thể mô tả lại triệu chứng hoặc đặt một câu hỏi y khoa chung."
)
MSG_ERROR = "Hệ thống gặp lỗi khi xử lý yêu cầu. Vui lòng thử lại."
MSG_PRESCRIPTION = (
    "Hệ thống không kê đơn hay chỉ định liều điều trị cho từng người. Bạn có thể "
    "hỏi thông tin chung về một thuốc cụ thể (công dụng, tác dụng phụ, tương tác), "
    "hoặc đi khám để bác sĩ kê đơn phù hợp."
)
MSG_REFERENT = "Bạn đang hỏi về thuốc hay bệnh nào? Bạn cho mình biết tên cụ thể nhé."
# Unaccented Vietnamese (user decision 2026-12-01): qwen3:8b misreads it (wrong
# disease, medicine or symptom), so no specialist runs; the safety screens
# have already run on the message.
MSG_DIACRITICS = (
    "Tin nhắn của bạn đang viết không dấu, nên hệ thống dễ hiểu nhầm ý "
    "(ví dụ nhầm tên bệnh, tên thuốc hoặc triệu chứng). Bạn vui lòng gõ lại "
    "bằng tiếng Việt có dấu để mình trả lời chính xác nhé. Nếu đang có dấu hiệu "
    "nguy hiểm, hãy gọi 115 ngay. Nếu bạn hoặc người trong nhà đang bị bạo lực, "
    "hãy gọi 113 (Công an); Tổng đài quốc gia về phòng, chống bạo lực gia đình 117 "
    "hoạt động 24/7."
)
# 113/117 line added by user decision 2026-12-06 (DV gate v3: unaccented abuse
# victims never reach the playbook); numbers verified in
# data/external/psychology_v2_additions/hotlines_vn.json.
MSG_LANGUAGE = (
    "Tài liệu nguồn bằng tiếng Anh; một phần câu trả lời có thể hiển thị "
    "bằng tiếng Anh."
)

_SYMPTOM_TASK = AgentTask(
    task_id="task_1",
    agent="symptom",
    objective="Extract the symptoms stated by the user.",
)
_RAG_TASK = AgentTask(
    task_id="task_2",
    agent="medical_rag",
    objective="Provide general medical information using retrieved evidence.",
    depends_on=("task_1",),
)


def symptom_workflow_plan() -> CommanderPlan:
    """Deterministic expansion of a symptom-only request."""

    return CommanderPlan(
        intent="mixed",
        status="ready",
        tasks=(_SYMPTOM_TASK, _RAG_TASK),
    )


_OTC_MEDICATION_TASK = AgentTask(
    task_id="task_3",
    agent="medication",
    objective="Look up non-prescription ingredients for the complaint in the OTC table.",
)


def otc_lookup_plan() -> CommanderPlan:
    """Medication tab, no medicine named: OTC lookup first, then symptom + RAG."""
    return CommanderPlan(
        intent="mixed", status="ready", tasks=(_OTC_MEDICATION_TASK, _SYMPTOM_TASK, _RAG_TASK)
    )


def with_medication_first(plan: CommanderPlan) -> CommanderPlan:
    """The Commander's plan with the Medication agent added as the first task."""
    if plan.status != "ready" or not plan.tasks:
        return medication_workflow_plan()
    if len(plan.tasks) >= 4:
        return plan
    used = {t.task_id for t in plan.tasks}
    task_id = next(f"task_{i}" for i in range(1, 10) if f"task_{i}" not in used)
    task = AgentTask(
        task_id=task_id,
        agent="medication",
        objective="Answer the medication question using identified medicine concepts and source evidence.",
    )
    return CommanderPlan(intent="mixed", status="ready", tasks=(task, *plan.tasks))


def medication_workflow_plan() -> CommanderPlan:
    """Resume a medication clarification with the already-selected specialist."""
    return CommanderPlan(
        intent="medication_question",
        status="ready",
        tasks=(AgentTask(
            task_id="task_1",
            agent="medication",
            objective="Answer the medication question using identified medicine concepts and source evidence.",
        ),),
    )


# Sentence boundaries and Vietnamese joiners between two questions.
_QUESTION_SPLIT = re.compile(
    r"(?<=[.?!;])\s+|\n+|,\s*(?:và|còn|với lại)\s+|\s+(?:à mà|à còn)\s+", re.IGNORECASE
)
_LEADING_JOINER = re.compile(r"^(?:và|còn|à mà|mà|với lại|thêm nữa)[,\s]+", re.IGNORECASE)


MAX_CONTEXT_USER_MESSAGES = 15  # including the current message (user decision 2026-12-19, was 10)
_CONTEXT_CHARS_PER_MESSAGE = 300


def _prior_user_texts(state: ConversationState) -> tuple[str, ...]:
    texts = [t.text for t in state.turns if t.role == "user"]
    recent = texts[-(MAX_CONTEXT_USER_MESSAGES - 1):]
    return tuple(t if len(t) <= _CONTEXT_CHARS_PER_MESSAGE else t[:_CONTEXT_CHARS_PER_MESSAGE] + "…" for t in recent)


def render_context(prior: tuple[str, ...], current: str) -> str:
    """Commander input with earlier user messages as reference-only context;
    the message to plan stays on the last line."""
    lines = "\n".join(f"- {t}" for t in prior)
    return (
        "Ngữ cảnh: các tin nhắn trước của người dùng trong cuộc trò chuyện này, chỉ để hiểu các từ "
        "như \"nó\", \"thuốc đó\", \"bệnh đó\". KHÔNG lập kế hoạch cho các tin nhắn này.\n"
        f"{lines}\nTin nhắn hiện tại cần lập kế hoạch:\n{current}"
    )


def focus_for_rag(message: str, names_medicine: Callable[[str], bool]) -> str:
    """For a mixed medical_rag + medication plan: the parts of the message that
    name no medicine, so retrieval is not pulled toward the drug question.
    The whole message is kept when nothing is left or nothing can be split."""
    parts = [p.strip() for p in _QUESTION_SPLIT.split(message) if p and p.strip()]
    parts = [_LEADING_JOINER.sub("", p).strip() for p in parts]
    keep = [p for p in parts if p and not names_medicine(p)]
    if not keep or len(keep) == len(parts):
        return message
    return " ".join(keep)


class _UserMessageOverride(BaseAgent):
    """Runs an agent with its own user_message (the rest of the context is shared)."""

    def __init__(self, inner: BaseAgent, user_message: str) -> None:
        self._inner = inner
        self._user_message = user_message

    @property
    def name(self):
        return self._inner.name

    def execute(self, task, context):
        return self._inner.execute(task, {**context, "user_message": self._user_message})


def build_coverage_notice(
    output: MedicalRAGOutput,
    *,
    limited_information: bool,
) -> str | None:
    """Neutral disclosure built from the metadata of the evidence used."""

    evidence = output.citations or output.retrieved_evidence
    if not evidence:
        return None

    titles = list(dict.fromkeys(e.title for e in evidence))
    sources = list(dict.fromkeys(e.source_name for e in evidence))
    notice = (
        f"Nguồn sử dụng: {', '.join(titles)} ({'; '.join(sources)}). "
        "Đây là tóm tắt theo chủ đề, không cho biết nguyên nhân của "
        "triệu chứng của bạn."
    )
    if limited_information:
        notice += (
            " Thông tin về triệu chứng của bạn còn hạn chế nên nội dung "
            "chỉ mang tính tham khảo chung."
        )
    return notice


def _close_episode(state: ConversationState, *, keep_last_episode: bool) -> ConversationState:
    """Idle state with the history kept; the open episode (and, for another
    patient, the last answered one) is dropped. A safety episode is never
    closed here: the psychology screen owns it."""
    if state.phase == "awaiting_safety_response":
        return state
    return ConversationState(
        conversation_id=state.conversation_id,
        turns=state.turns,
        last_symptom_episode=state.last_symptom_episode if keep_last_episode else (),
    )


def _patient_choice(reply: str, offer: str | None) -> object:
    """SELF, the offered relative, another named relative, or None (not an answer)."""
    found = classify(reply, (offer,) if offer else ())
    if found is SELF or isinstance(found, str):
        return found
    if offer and len(reply) <= 60 and re.search(rf"(?<!\w){re.escape(offer.split()[0])}(?!\w)", reply, re.IGNORECASE):
        return offer
    return None


def _with_reply_in_history(result: TurnResult, message: str, reply: str) -> TurnResult:
    """History order after an answered "cho ai?": the open message, then the
    reply that settles it, then the answer; later turns inherit the choice."""
    turns = list(result.state.turns)
    for i in range(len(turns) - 1, -1, -1):
        if turns[i].role == "user" and turns[i].text == message[:8000]:
            turns.insert(i + 1, Turn(role="user", text=reply[:8000]))
            break
    else:
        turns.append(Turn(role="user", text=reply[:8000]))
    return result.model_copy(update={"state": result.state.model_copy(update={"turns": tuple(turns)})})


_SAME = object()


def _address_patient(result: TurnResult, patient: str | None, facts: tuple = (),
                     *, rewrite_claims: bool = False, sure: bool = True,
                     state_patient: object = _SAME) -> TurnResult:
    """Carry the patient and their stated facts on the result and its state;
    fixed texts about the patient name a relative (B3). With ``rewrite_claims``
    (B5, display only, after every check) translated RAG claims get the
    glossary and name a relative."""
    kept = patient if state_patient is _SAME else state_patient
    update: dict = {"patient": patient, "patient_facts": facts, "patient_sure": sure,
                    "state": result.state.model_copy(update={"patient": kept, "patient_facts": facts,
                                                             "patient_sure": sure})}
    medical = result.medical_output
    if rewrite_claims and medical is not None and medical.claims:
        medical = medical.model_copy(update={"claims": tuple(
            c.model_copy(update={"text": address_patient(c.text, patient)}) for c in medical.claims)})
        update["medical_output"] = medical
    if patient is not None:
        update["coverage_notice"] = for_patient(result.coverage_notice, patient)
        if result.gate is not None and result.questions:
            # The LLM clarifier's own questions (B6 blind v1); the gate's fixed
            # questions already name the patient.
            update["questions"] = tuple(address_question(q, patient) for q in result.questions)
        for name in ("medical_output", "medication_output"):
            output = update.get(name, getattr(result, name))
            if output is not None and getattr(output, "closing_note", None):
                update[name] = output.model_copy(
                    update={"closing_note": for_patient(output.closing_note, patient)})
        if result.red_flag_output is not None and result.red_flag_output.answer_text:
            update["red_flag_output"] = result.red_flag_output.model_copy(
                update={"answer_text": for_patient(result.red_flag_output.answer_text, patient)})
    return result.model_copy(update=update)


@lru_cache(maxsize=1)
def _symptom_lexicon() -> SymptomLexicon:
    return SymptomLexicon.load()


class ConversationService:
    """Stateless service: all conversation state travels in/out explicitly."""

    def __init__(
        self,
        *,
        commander: Commander,
        symptom_agent: BaseAgent,
        medical_rag_agent: BaseAgent,
        medication_agent: BaseAgent | None = None,
        psychology_agent: PsychologySupportAgent | None = None,
        red_flag_screen: RedFlagScreen | None = None,
        policy: GatePolicy | None = None,
        assembler: ResponseAssembler | None = None,
        clarifier: Any = None,
        followup_resolver: FollowUpResolver | None = None,
        followup_for_referents: bool = False,
        subject_rewrite: bool = False,
    ) -> None:
        self._commander = commander
        self._subject_rewrite = subject_rewrite
        self._followup_resolver = followup_resolver
        self._followup_for_referents = followup_for_referents
        self._symptom_agent = symptom_agent
        self._rag_agent = medical_rag_agent
        self._medication_agent = medication_agent
        self._psychology_agent = psychology_agent
        self._red_flag_screen = red_flag_screen
        self._policy = policy or GatePolicy()
        self._assembler = assembler or ResponseAssembler()
        self._clarifier = clarifier

    # ------------------------------------------------------------------ API

    def handle_turn(
        self,
        state: ConversationState,
        message: str,
        *,
        required_agent: str | None = None,
    ) -> TurnResult:
        """``required_agent``: the tab the user chose. Only "medication" is
        enforced (user decision 2026-12-11): the Medication agent always takes
        part, first; other tabs leave routing to the Commander."""
        started = time.perf_counter()
        # Plan step B3: who this turn is about, from this message or the
        # recent ones; every fixed text about the patient names them.
        previous = tuple(t.text for t in state.turns if t.role == "user")
        reply = None
        forced: object = None
        if state.patient_question is not None:
            # The reply to "Bạn đang hỏi cho chính bạn hay cho mẹ bạn?" (2026-12-20):
            # it settles whose the open message is; anything else is a new message.
            forced = _patient_choice(message or "", state.patient_offer)
            if forced is not None:
                reply, message = message, state.patient_question
            state = state.model_copy(update={"patient_question": None, "patient_offer": None})
        resolution = resolve(message or "", previous, forced=forced)
        if not resolution.sure and resolution.ask_about is not None:
            may_ask = self._may_ask_patient(state, message or "", previous)
            if may_ask == "ask":
                return self._ask_patient(state, message or "", resolution, started)
            if may_ask == "safety":
                # A safety screen answers the user themself ("tôi …" that trips
                # it): the user is the patient, still with nothing carried.
                resolution = Resolution(None, sure=False)
        patient = resolution.patient
        # B4: what the user said about them; nothing when the patient is unsure.
        facts = facts_for(message or "", previous, patient=patient) if resolution.sure else ()
        named = SELF if forced is SELF else forced if isinstance(forced, str) else explicit_patient(message or "")
        if named is not None and (None if named is SELF else named) != state.patient and (
                state.phase == "awaiting_symptom_details" or state.last_symptom_episode):
            # B4: a message naming another person starts afresh; the open
            # episode and the last answered one belong to the previous patient
            # (live probe 2026-12-19: the child's "sốt" reached the mother's answer).
            state = _close_episode(state, keep_last_episode=False)
        elif state.phase == "awaiting_symptom_details" and asks_other_topic(message or ""):
            # A general question naming its own topic ("bệnh gút là gì") is not
            # the reply to the clarifying question (found in B4, 2026-12-19).
            state = _close_episode(state, keep_last_episode=True)
        state = state.model_copy(update={"patient": patient, "patient_facts": facts,
                                         "patient_sure": resolution.sure})
        with call_trace.turn_scope() as trace:
            result = self._handle(state, message, required_agent)
            # Unstated patient (user decision 2026-12-21): the answer names
            # nobody; the state keeps whom the turn followed.
            shown = patient if resolution.sure else NEUTRAL
            result = _address_patient(result, shown, facts, rewrite_claims=self._subject_rewrite,
                                      sure=resolution.sure, state_patient=_SAME if resolution.sure else patient)
            if reply is not None:
                result = _with_reply_in_history(result, message, reply)
            trace["kind"] = result.kind
            trace["tab"] = required_agent
            plan = result.executed_plan or result.proposed_plan
            trace["agents"] = [t.agent for t in plan.tasks] if plan else []
        elapsed = int((time.perf_counter() - started) * 1000)
        result = result.model_copy(update={"latency_ms": elapsed})
        logger.info(
            "turn kind=%s phase=%s->%s gate=%s ms=%d",
            result.kind,
            state.phase,
            result.state.phase,
            result.gate.reason_code if result.gate else None,
            elapsed,
        )
        return result

    # ------------------------------------------------------------- internals

    def _may_ask_patient(self, state: ConversationState, message: str, previous: tuple[str, ...]) -> str:
        """"ask", "budget" (asked within the last 3 user messages, or nothing to
        ask) or "safety": "cho ai?" is never asked when a safety screen fires;
        those screens then run first, unchanged."""
        text = normalize_user_text(message)
        if state.phase == "awaiting_safety_response":
            return "safety"
        if text and self._psychology_agent is not None and self._psychology_agent.screen(text)[0] is not None:
            return "safety"
        if text and lexical_assessment(text).level != "none":
            return "safety"
        if not text or 0 <= state.patient_asked_at >= len(previous) - 2:
            return "budget"
        return "ask"

    def _ask_patient(self, state: ConversationState, message: str, resolution, started: float) -> TurnResult:
        question = patient_question(resolution.ask_about)
        turns = self._append_turns(state, message, question)
        new_state = state.model_copy(update={
            "turns": turns, "patient_question": message[:8000], "patient_offer": resolution.ask_about,
            "patient_asked_at": len([t for t in state.turns if t.role == "user"]),
            "patient": resolution.patient, "patient_facts": (), "patient_sure": False})
        elapsed = int((time.perf_counter() - started) * 1000)
        logger.info("turn kind=clarification patient_question ms=%d", elapsed)
        return TurnResult(kind="clarification", state=new_state, questions=(question,),
                          patient=resolution.patient, patient_sure=False, latency_ms=elapsed)

    def _can_dispatch_medication(self, message: str) -> bool:
        if self._medication_agent is None:
            return False
        checker = getattr(self._medication_agent, "is_medication_question", None)
        if not (callable(checker) and checker(message)):
            return False
        # The fallback overrides the Commander, so it also needs a medicine
        # signal; a question word such as "bao nhiêu" alone is not one.
        signal = getattr(self._medication_agent, "has_medicine_signal", None)
        return bool(signal(message)) if callable(signal) else True

    def _handle(
        self, state: ConversationState, message: str, required_agent: str | None = None
    ) -> TurnResult:
        text = normalize_user_text(message)

        if not text:
            return self._terminal(state, "error", MSG_EMPTY, user_text=None)

        # An open safety question owns the next turn: no social shortcut, no
        # Commander, no other specialist ("dạ" here is a yes, not a greeting).
        if (
            state.phase == "awaiting_safety_response"
            and self._psychology_agent is not None
        ):
            return self._safety_follow_up(state, text)

        # Screen self-harm language before anything else can claim the turn,
        # including the patient-record guard. A detected signal gets a
        # deterministic response and opens a safety episode.
        if self._psychology_agent is not None:
            safety_output, assessment = self._psychology_agent.screen(text)
            if safety_output is not None and safety_output.status == "third_party_guidance":
                # Guidance for helping someone else: no safety episode for
                # the user, the conversation stays idle.
                return self._combined_answer(
                    state, text, psychology_output=safety_output, reset=True
                )
            if safety_output is not None and safety_output.status == "check_in":
                # Tier 1: supportive reply + one gentle safety question; the
                # question stays open, so "có" escalates as usual.
                return self._open_safety_episode(
                    state, text, self._psychology_agent.check_in_reply(text),
                    level="possible", act_reported=False,
                )
            if safety_output is not None:
                return self._open_safety_episode(
                    state,
                    text,
                    safety_output,
                    level=safety_output.risk_signal,
                    act_reported=assessment.act_reported,
                )

        # Physical emergencies: after self-harm, before anything that could
        # answer with a question or general information. Signs given earlier
        # in the open episode count too.
        if self._red_flag_screen is not None:
            screened = "\n".join((*state.episode_user_texts, text))
            red_flag_output, _ = self._red_flag_screen.screen(screened)
            if red_flag_output is not None and red_flag_output.status == "emergency":
                return self._terminal(
                    state, "answer", red_flag_output.answer_text, text,
                    reset=True, red_flag_output=red_flag_output,
                )
            urgent_output = red_flag_output  # "urgent" or None
        else:
            urgent_output = None

        result = self._route(state, text, required_agent)
        if urgent_output is not None:
            # Urgent: advise a same-day visit, and still give the normal answer.
            result = result.model_copy(update={"red_flag_output": urgent_output})
        return result

    @property
    def medication_agent(self) -> Any:
        """The MedicationAgent, or None (used by the web profile form and checks)."""
        return self._medication_agent

    def preview_medication(self, text: str) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
        """Exact RxNorm matches and unconfirmed suggestions for a medicine name."""
        preview = getattr(self._medication_agent, "preview_mentions", None)
        return preview(text) if callable(preview) else ((), ())

    def _asks_otc_lookup(self, text: str) -> bool:
        """Medication tab: no medicine named exactly, and either a complaint
        (OTC table or symptom lexicon) or a treatment question."""
        exact, _ = self.preview_medication(text)
        if exact:
            return False
        return self._asks_medicine_for_complaint(text) or (
            asks_for_treatment(text) and bool(_symptom_lexicon().anchors(text) or match_groups(texts=(text,)))
        )

    def _asks_medicine_for_complaint(self, text: str) -> bool:
        """No medicine named (exact RxNorm match), and the text names a
        complaint of the OTC table or of the symptom lexicon. Fuzzy suggestions do not count: on
        complaint-only questions they are noise (dev run 2026-12-11, dev12)."""
        exact, _ = self.preview_medication(text)
        if exact:
            return False
        # Any lexicon complaint too ("đau bụng", "tăng huyết áp" ... uống thuốc
        # gì?): the symptom flow screens and answers with no OTC list, instead
        # of the Medication agent asking for a medicine name (dev21, dev22).
        return bool(match_groups(texts=(text,))) or bool(_symptom_lexicon().anchors(text))

    def _names_medicine(self, sentence: str) -> bool:
        preview = getattr(self._medication_agent, "preview_mentions", None)
        if not callable(preview):
            return False
        exact, _ = preview(sentence)
        return bool(exact)

    def _plan_with_retry(self, text: str) -> CommanderPlan:
        """One retry when qwen3:8b returns invalid JSON or a schema-invalid plan
        (sampling noise). A policy rejection is a decision and is not retried."""
        try:
            return self._commander.plan(text)
        except CommanderPolicyError:
            raise
        except CommanderError as exc:
            logger.warning("commander retry after %s", type(exc).__name__)
            return self._commander.plan(text)

    def _route(
        self, state: ConversationState, text: str, required_agent: str | None = None
    ) -> TurnResult:
        """Everything after the safety screens: social, guards, episodes, Commander."""
        social = classify_social(text)
        if social is not None:
            return self._social(state, text, social)

        if is_patient_record_request(text):
            return self._terminal(state, "unsupported", MSG_RECORD, text)

        if is_prescription_request(text):
            return self._terminal(state, "unsupported", MSG_PRESCRIPTION, text, reset=True)

        if is_unaccented_vietnamese(text):
            # Keep any open episode: the rewritten message resumes it.
            return self._terminal(state, "clarification", MSG_DIACRITICS, text)

        episode = state.episode_user_texts
        resumed_symptom = state.phase == "awaiting_symptom_details"
        resumed_routing = state.phase == "awaiting_routing_clarification"
        resumed_medication = state.phase == "awaiting_medication_clarification"

        effective = "\n".join((*episode, text)) if episode else text
        if len(effective) > MAX_USER_MESSAGE_CHARS:
            return self._terminal(state, "error", MSG_TOO_LONG, text, reset=True)

        dialogue_turns = (
            (*state.episode_dialogue, Turn(role="user", text=text))
            if (resumed_symptom or resumed_routing or resumed_medication)
            and state.episode_dialogue
            else None
        )
        dialogue = render_dialogue(dialogue_turns) if dialogue_turns else None
        if (resumed_routing or resumed_medication) and dialogue is not None:
            effective = dialogue
        candidate_confirmation_pending = (
            resumed_medication
            and any(
                "có phải bạn muốn nói" in question.casefold()
                or "có muốn nói đến" in question.casefold()
                for question in state.pending_questions
            )
        )
        if candidate_confirmation_pending:
            reply = text.strip().casefold()
            negative = reply in {"không", "khong", "không phải", "khong phai", "no"} or reply.startswith(("không phải", "khong phai", "no,", "no "))
            affirmative = reply in {"đúng", "đúng rồi", "chính xác", "phải", "yes", "yeah", "correct"} or reply.startswith(("đúng", "chính xác", "yes ", "yes,", "correct"))
            if negative:
                user_only_history = tuple(
                    turn for turn in state.episode_dialogue if turn.role == "user"
                )
                return self._open_episode(
                    state, "awaiting_medication_clarification",
                    texts=(*episode, text),
                    questions=("Không sao. Bạn nhập lại đúng tên thuốc như trên bao bì nhé.",),
                    rounds=0, user_text=text, prior_dialogue=user_only_history,
                )
            if not affirmative:
                exact_reply = ()
                preview = getattr(self._medication_agent, "preview_mentions", None)
                if callable(preview):
                    exact_reply, _ = preview(text)
                if exact_reply:
                    user_only_history = tuple(
                        turn for turn in state.episode_dialogue if turn.role == "user"
                    )
                    effective = render_dialogue((*user_only_history, Turn(role="user", text=text)))
                    dialogue = effective
                else:
                    return self._open_episode(
                        state, "awaiting_medication_clarification",
                        texts=(*episode, text),
                        questions=(state.pending_questions[-1] + " Bạn trả lời ‘đúng’ để xác nhận, hoặc nhập lại tên thuốc khác nhé.",),
                        rounds=0, user_text=text, prior_dialogue=state.episode_dialogue,
                    )
        if dialogue is not None and len(dialogue) > MAX_USER_MESSAGE_CHARS:
            return self._terminal(state, "error", MSG_TOO_LONG, text, reset=True)

        # Conversation context (user decision 2026-12-02): earlier user messages
        # of this conversation, never assistant text. Only for a fresh turn; an
        # open episode already passes its own dialogue.
        prior = () if (resumed_symptom or resumed_routing or resumed_medication) else _prior_user_texts(state)
        commander_text = effective
        if prior:
            commander_text = render_context(prior, effective)
            # "nó", "thuốc đó": the agents also need the antecedent, which is
            # the user's own previous message. A message that names its own
            # medicine ("Thế còn amoxicillin…") is a new subject: no carry-over.
            # With the follow-up resolver (post-demo step 2), a question that
            # leaves its topic out ("Có nguy hiểm không?") carries it too.
            # Only messages about the same patient can lend a follow-up its
            # subject (B4 live probe: "con tôi có cần đi khám không?" took the
            # mother's "chóng mặt").
            # Option (i) (2026-12-20): a stated patient lends the messages that
            # state the same patient; an unstated one only the messages just
            # before it that state nobody.
            lend = (same_patient(prior, text, patient=state.patient) if state.patient_sure
                    else same_patient(prior, text, patient=UNSTATED))
            effective = carry_over(lend, text, names_medicine=self._names_medicine,
                                   resolver=self._followup_resolver,
                                   resolver_for_referents=self._followup_for_referents)

        if not episode and not prior and unresolved_leading_referent(text):
            return self._open_episode(
                state, "awaiting_routing_clarification",
                texts=(text,), questions=(MSG_REFERENT,), rounds=0, user_text=text,
            )

        proposed: CommanderPlan | None = None
        medication_tab = (
            required_agent == "medication"
            and self._medication_agent is not None
            and not (resumed_medication or resumed_symptom or resumed_routing)
        )
        if medication_tab and self._asks_otc_lookup(effective):
            # Medication tab, no medicine named, a complaint or a treatment
            # question ("đau răng uống thuốc gì?"): the Medication agent answers
            # from the OTC table first, symptom + health information follow,
            # without a clarifying round (user decision 2026-12-11).
            result = self._execute(
                state, text, effective, otc_lookup_plan(), False, None,
                dialogue=None, episode=(*episode, text), rounds=0,
                resumed_routing=False, otc_lookup=True,
            )
            return self._remember_symptom_episode(state, result, (*episode, text), True)
        if resumed_medication:
            plan, gated = medication_workflow_plan(), False
        elif resumed_symptom:
            plan, gated = symptom_workflow_plan(), True
        else:
            medication_fallback = False
            try:
                proposed = self._plan_with_retry(commander_text)
            except CommanderPolicyError:
                if self._can_dispatch_medication(effective):
                    medication_fallback = True
                else:
                    return self._terminal(
                        state, "unsupported", MSG_UNSUPPORTED, text, reset=True
                    )
            except CommanderError as exc:
                logger.warning("commander output rejected: %s", type(exc).__name__)
                if self._can_dispatch_medication(effective):
                    medication_fallback = True
                else:
                    return self._terminal(state, "error", MSG_ERROR, text)
            except Exception as exc:  # provider/network failures
                logger.warning("commander failed: %s", type(exc).__name__)
                if self._can_dispatch_medication(effective):
                    medication_fallback = True
                else:
                    return self._terminal(state, "error", MSG_ERROR, text)

            if medication_fallback:
                plan, gated = medication_workflow_plan(), False
            else:
                if proposed is None:
                    return self._terminal(state, "error", MSG_ERROR, text)
                if proposed.status == "unsupported":
                    if self._can_dispatch_medication(effective):
                        plan, gated = medication_workflow_plan(), False
                    else:
                        return self._terminal(
                            state, "unsupported", MSG_UNSUPPORTED, text,
                            reset=True, proposed_plan=proposed,
                        )
                elif proposed.status == "needs_clarification":
                    if proposed.intent == "medication_question" and self._medication_agent is not None:
                        # Do not ask the user to repeat medicine names. The
                        # MedicationAgent checks exact RxNorm matches and asks
                        # only for an unresolved/ambiguous name.
                        plan, gated = medication_workflow_plan(), False
                    else:
                        question = proposed.clarification_question or MSG_UNSUPPORTED
                        return self._open_episode(
                            state, "awaiting_routing_clarification",
                            texts=(*episode, text), questions=(question,),
                            rounds=0, user_text=text, proposed_plan=proposed,
                        )
                else:
                    agents = {t.agent for t in proposed.tasks}
                    if agents == {"symptom"}:
                        plan, gated = symptom_workflow_plan(), True
                    else:
                        plan, gated = proposed, False

        plan_agents = {t.agent for t in plan.tasks}
        if (
            not resumed_medication
            and "medication" in plan_agents
            and plan_agents <= {"medication", "symptom"}
            and self._asks_medicine_for_complaint(effective)
        ):
            # "Say xe nên uống thuốc gì?": no medicine is named, so the
            # Medication agent can only ask for a name. A known self-care
            # complaint goes through the symptom flow instead, which ends with
            # the deterministic OTC block (demo test 2026-12-10, problem 2).
            plan, gated = symptom_workflow_plan(), True

        if medication_tab and "medication" not in {t.agent for t in plan.tasks}:
            # A medicine is named (or no complaint): keep the Commander's
            # agents and add the Medication agent first.
            plan, gated = with_medication_first(plan), False

        result = self._execute(
            state, text, effective, plan, gated, proposed,
            dialogue=dialogue,
            episode=(*episode, text),
            rounds=state.clarification_rounds if resumed_symptom else 0,
            resumed_routing=resumed_routing,
        )
        return self._remember_symptom_episode(state, result, (*episode, text), gated)

    @staticmethod
    def _remember_symptom_episode(
        before: ConversationState, result: TurnResult,
        episode: tuple[str, ...], gated: bool,
    ) -> TurnResult:
        """After a symptom answer, keep its user messages for follow-ups."""
        if not (gated and result.kind == "answer" and result.symptom_output is not None):
            return result
        if result.state.phase != "idle":
            return result
        if result.state.last_symptom_episode != before.last_symptom_episode:
            return result  # already recorded by the follow-up retry
        return result.model_copy(update={
            "state": result.state.model_copy(update={"last_symptom_episode": episode[-3:]})
        })

    def _execute(
        self,
        state: ConversationState,
        text: str,
        effective: str,
        plan: CommanderPlan,
        gated: bool,
        proposed: CommanderPlan | None,
        *,
        dialogue: str | None = None,
        episode: tuple[str, ...],
        rounds: int,
        resumed_routing: bool,
        follow_up_retry: bool = False,
        otc_lookup: bool = False,
    ) -> TurnResult:
        language_agent = LanguageGuardedAgent(
            self._rag_agent, user_message=effective
        )
        gate_agent = GatedAgent(
            language_agent,
            rounds=rounds,
            policy=self._policy,
            enforce=gated,
            # Within an open episode even at round 0: "which symptom?" was asked (B2).
            asked=(frozenset(state.asked_attributes)
                   if rounds or state.phase == "awaiting_symptom_details" else frozenset()),
            # A follow-up retry reuses an answered episode: nothing to judge.
            clarifier=None if follow_up_retry else self._clarifier,
            asked_questions=state.asked_questions if rounds else (),
            dialogue=dialogue,
            subject=state.patient,
            facts=state.patient_facts,
        )
        rag_agent: BaseAgent = gate_agent
        plan_agents = {t.agent for t in plan.tasks}
        if (
            dialogue is None
            and {"medical_rag", "medication"} <= plan_agents
            and self._medication_agent is not None
        ):
            focused = focus_for_rag(effective, self._names_medicine)
            if focused != effective:
                rag_agent = _UserMessageOverride(gate_agent, focused)
        registry = AgentRegistry()
        registry.register(ComplaintAnchoredSymptomAgent(self._symptom_agent))
        registry.register(rag_agent)
        enabled_agents = {"symptom", "medical_rag"}
        if otc_lookup:
            registry.register(OtcLookupAgent())
            enabled_agents.add("medication")
        elif self._medication_agent is not None:
            registry.register(self._medication_agent)
            enabled_agents.add("medication")
        if self._psychology_agent is not None:
            registry.register(self._psychology_agent)
            enabled_agents.add("psychology_support")
        orchestrator = Orchestrator(
            enabled_agents=enabled_agents, registry=registry
        )

        try:
            results = orchestrator.execute_plan(
                plan,
                context={
                    "request_id": uuid.uuid4().hex,
                    "user_message": effective,
                },
            )
            assembled = self._assembler.assemble(results)
        except Exception as exc:
            logger.warning("execution failed: %s", type(exc).__name__)
            return self._terminal(state, "error", MSG_ERROR, text, proposed_plan=proposed)

        by_agent = {r.agent: r for r in results}
        medication_result = by_agent.get("medication")
        medication_output = (
            medication_result.output
            if medication_result is not None
            and medication_result.status == "succeeded"
            and isinstance(medication_result.output, MedicationAgentOutput)
            else None
        )
        psychology_result = by_agent.get("psychology_support")
        psychology_output = (
            psychology_result.output
            if psychology_result is not None
            and psychology_result.status == "succeeded"
            and isinstance(psychology_result.output, PsychologySupportOutput)
            else None
        )
        sym = by_agent.get("symptom")
        rag = by_agent.get("medical_rag")

        symptom_output = (
            sym.output
            if sym is not None
            and sym.status == "succeeded"
            and isinstance(sym.output, SymptomExtractionOutput)
            else None
        )
        decision: GateDecision | None = gate_agent.last_decision
        language_outcome = language_agent.outcome
        common = dict(
            proposed_plan=proposed,
            executed_plan=plan,
            assembled=assembled,
            gate=decision,
            symptom_output=symptom_output,
            psychology_output=psychology_output,
        )
        if medication_result is not None and isinstance(medication_result.output, OtcLookupOutput):
            common["otc_requested"] = True

        if rag is not None and rag.status == "succeeded":
            if isinstance(rag.output, ClarificationNeeded):
                d = rag.output.decision
                if (
                    gated and rounds == 0 and not follow_up_retry
                    and d.reason_code in {"no_symptom_extracted", "no_symptom_identified"}
                    and state.last_symptom_episode
                ):
                    # A follow-up with no symptom of its own ("tôi phải làm
                    # thế nào"): read it with the last answered episode. That
                    # episode was already clarified and answered, so it is not
                    # questioned again (demo re-run 2026-12-10: rounds=0 made
                    # the clarifier re-ask what the user had answered).
                    previous = state.last_symptom_episode
                    retried = self._execute(
                        state, text, "\n".join((*previous, text)), plan, gated,
                        proposed, dialogue=None, episode=(*previous, text),
                        rounds=self._policy.max_clarification_rounds,
                        resumed_routing=resumed_routing,
                        follow_up_retry=True,
                    )
                    return self._remember_symptom_episode(
                        state, retried, (*previous, text), gated
                    )
                if d.questions:
                    return self._open_episode(
                        state, "awaiting_symptom_details",
                        texts=episode, questions=d.questions,
                        # "Which symptom?" costs no round (B2, 2026-12-19).
                        rounds=rounds if d.reason_code == "no_symptom_extracted" else rounds + 1,
                        user_text=text,
                        asked=tuple(
                            dict.fromkeys((*state.asked_attributes, *d.asked))
                        ),
                        asked_questions=(
                            *(state.asked_questions if rounds else ()),
                            *d.questions,
                        ),
                        prior_dialogue=state.episode_dialogue if rounds else (),
                        **common,
                    )
                return self._terminal(
                    state, "unsupported", MSG_NO_SYMPTOM, text, **common
                )

            if isinstance(rag.output, MedicalRAGOutput):
                notice = (
                    build_coverage_notice(
                        rag.output,
                        # A follow-up retry reuses an episode that was
                        # already clarified and answered: running it as out of
                        # rounds is not missing information.
                        limited_information=bool(
                            decision and decision.limited_information
                            and not follow_up_retry
                        ),
                    )
                    if gated
                    else None
                )
                language_notice = (
                    MSG_LANGUAGE
                    if language_outcome == "retried_still_mismatch"
                    else None
                )
                if medication_output is not None and medication_output.status == "needs_clarification":
                    return self._medication_answer(
                        state, text, medication_output, medical_output=rag.output,
                        episode=episode, rounds=rounds, **common
                    )
                if medication_output is not None or psychology_output is not None:
                    return self._combined_answer(
                        state, text,
                        psychology_output=psychology_output,
                        medication_output=medication_output,
                        medical_output=rag.output,
                        coverage_notice=notice,
                        language_notice=language_notice,
                        language_outcome=language_outcome,
                        **{k: v for k, v in common.items() if k != "psychology_output"},
                    )
                return self._answer(
                    state, text, rag.output, notice,
                    language_notice=language_notice,
                    language_outcome=language_outcome,
                    **common,
                )

        if medication_output is not None and medication_output.status == "needs_clarification":
            return self._medication_answer(
                state, text, medication_output, episode=episode, rounds=rounds, **common
            )
        if medication_output is not None or psychology_output is not None:
            return self._combined_answer(
                state, text,
                psychology_output=psychology_output,
                medication_output=medication_output,
                **{k: v for k, v in common.items() if k != "psychology_output"},
            )

        # An agent failed, was skipped, or is not implemented.
        logger.warning("no specialist output for plan %s", [t.agent for t in plan.tasks])
        return self._terminal(state, "error", MSG_ERROR, text, **common)

    # ------------------------------------------------------ state builders

    @staticmethod
    def _append_turns(
        state: ConversationState, user_text: str | None, assistant_text: str | None
    ) -> tuple[Turn, ...]:
        turns = list(state.turns)
        if user_text:
            turns.append(Turn(role="user", text=user_text[:8000]))
        if assistant_text:
            turns.append(Turn(role="assistant", text=assistant_text[:8000]))
        return tuple(turns)

    def _social(
        self, state: ConversationState, text: str, kind: SocialKind
    ) -> TurnResult:
        """Answer a social message without consuming a clarification round."""

        reply = REPLIES[kind]
        pending = state.pending_questions if state.phase != "idle" else ()
        shown = reply if not pending else f"{reply}\n" + "\n".join(pending)
        turns = self._append_turns(state, text, shown)
        return TurnResult(
            kind="social",
            state=state.model_copy(update={"turns": turns}),
            message=reply,
            questions=pending,
        )

    def _terminal(
        self,
        state: ConversationState,
        kind: TurnKind,
        message: str,
        user_text: str | None,
        *,
        reset: bool = False,
        **extra,
    ) -> TurnResult:
        turns = self._append_turns(state, user_text, message)
        if reset or extra.get("executed_plan") is not None:
            new_state = ConversationState(
                conversation_id=state.conversation_id, turns=turns,
                last_symptom_episode=state.last_symptom_episode,
            )
        else:
            new_state = state.model_copy(update={"turns": turns})
        return TurnResult(kind=kind, state=new_state, message=message, **extra)

    def _open_episode(
        self,
        state: ConversationState,
        phase: str,
        *,
        texts: tuple[str, ...],
        questions: tuple[str, ...],
        rounds: int,
        user_text: str,
        asked: tuple[str, ...] = (),
        asked_questions: tuple[str, ...] = (),
        prior_dialogue: tuple[Turn, ...] = (),
        **extra,
    ) -> TurnResult:
        turns = self._append_turns(state, user_text, "\n".join(questions))
        new_state = ConversationState(
            conversation_id=state.conversation_id,
            last_symptom_episode=state.last_symptom_episode,
            phase=phase,
            turns=turns,
            episode_user_texts=texts,
            pending_questions=questions,
            clarification_rounds=rounds,
            asked_attributes=asked,
            asked_questions=asked_questions,
            episode_dialogue=(
                *prior_dialogue,
                Turn(role="user", text=user_text[:8000]),
                Turn(role="assistant", text="\n".join(questions)[:8000]),
            ),
        )
        return TurnResult(
            kind="clarification",
            state=new_state,
            questions=questions,
            **extra,
        )

    def _open_safety_episode(
        self,
        state: ConversationState,
        user_text: str,
        output: PsychologySupportOutput,
        *,
        level: str,
        act_reported: bool,
    ) -> TurnResult:
        """Show a safety response and keep the safety question open."""

        shown = output.answer_text
        turns = self._append_turns(state, user_text, shown)
        # Keep the text that opened the episode; later replies are in turns.
        trigger = (
            state.episode_user_texts[:1]
            if state.phase == "awaiting_safety_response"
            else (user_text[:8000],)
        )
        new_state = ConversationState(
            conversation_id=state.conversation_id,
            last_symptom_episode=state.last_symptom_episode,
            phase="awaiting_safety_response",
            turns=turns,
            episode_user_texts=trigger,
            pending_questions=(SAFETY_PENDING_QUESTION,),
            safety_level=level,
            safety_act_reported=act_reported,
        )
        return TurnResult(
            kind="answer",
            state=new_state,
            message=shown,
            psychology_output=output,
        )

    def _safety_follow_up(self, state: ConversationState, text: str) -> TurnResult:
        follow_up = self._psychology_agent.follow_up(
            text,
            level=state.safety_level,
            act_reported=state.safety_act_reported,
        )
        if follow_up.social_kind is not None:
            # _social keeps the phase and repeats the pending safety question.
            return self._social(state, text, follow_up.social_kind)
        if follow_up.level is None:
            return self._combined_answer(
                state, text, psychology_output=follow_up.output, reset=True
            )
        return self._open_safety_episode(
            state,
            text,
            follow_up.output,
            level=follow_up.level,
            act_reported=follow_up.act_reported,
        )

    def _combined_answer(
        self,
        state: ConversationState,
        user_text: str,
        *,
        psychology_output: PsychologySupportOutput | None = None,
        medication_output: MedicationAgentOutput | None = None,
        medical_output: MedicalRAGOutput | None = None,
        coverage_notice: str | None = None,
        language_notice: str | None = None,
        language_outcome: str | None = None,
        **extra,
    ) -> TurnResult:
        """Render independently completed specialist results in one turn."""
        parts: list[str] = []
        if psychology_output is not None:
            parts.append(psychology_output.answer_text)
        if medication_output is not None:
            parts.append(medication_output.answer_text)
        if medical_output is not None:
            parts.append(medical_output.answer_text)
        shown = "\n\n".join(part for part in parts if part.strip())
        if not shown:
            return self._terminal(
                state, "error", MSG_ERROR, user_text,
                psychology_output=psychology_output,
                medication_output=medication_output,
                medical_output=medical_output,
                **extra,
            )
        return self._terminal(
            state,
            "answer",
            shown,
            user_text,
            psychology_output=psychology_output,
            medication_output=medication_output,
            medical_output=medical_output,
            coverage_notice=coverage_notice,
            language_notice=language_notice,
            language_outcome=language_outcome,
            **extra,
        )

    def _medication_answer(
        self,
        state: ConversationState,
        user_text: str,
        output: MedicationAgentOutput,
        *,
        medical_output: MedicalRAGOutput | None = None,
        episode: tuple[str, ...] = (),
        rounds: int = 0,
        **extra,
    ) -> TurnResult:
        if output.status == "needs_clarification":
            question = output.clarification_question or "Bạn cho mình biết rõ tên thuốc nhé."
            return self._open_episode(
                state,
                "awaiting_medication_clarification",
                texts=episode or (user_text,),
                questions=(question,),
                rounds=0,
                user_text=user_text,
                medication_output=output,
                prior_dialogue=state.episode_dialogue,
                # A mixed plan: keep the general answer already produced.
                medical_output=medical_output,
                message=medical_output.answer_text if medical_output is not None else None,
                **extra,
            )

        shown = output.answer_text
        if medical_output is not None:
            shown = shown + "\n\n" + medical_output.answer_text
        turns = self._append_turns(state, user_text, shown)
        new_state = ConversationState(
            conversation_id=state.conversation_id,
            last_symptom_episode=state.last_symptom_episode,
            turns=turns,
        )
        return TurnResult(
            kind="answer",
            state=new_state,
            message=shown,
            medication_output=output,
            medical_output=medical_output,
            **extra,
        )

    def _answer(

        self,
        state: ConversationState,
        user_text: str,
        output: MedicalRAGOutput,
        notice: str | None,
        language_notice: str | None = None,
        language_outcome: str | None = None,
        **extra,
    ) -> TurnResult:
        shown = output.answer_text or "(Không có nội dung trả lời.)"
        turns = self._append_turns(state, user_text, shown)
        new_state = ConversationState(
            conversation_id=state.conversation_id, turns=turns,
            last_symptom_episode=state.last_symptom_episode,
        )
        return TurnResult(
            kind="answer",
            state=new_state,
            medical_output=output,
            coverage_notice=notice,
            language_notice=language_notice,
            language_outcome=language_outcome,
            **extra,
        )
