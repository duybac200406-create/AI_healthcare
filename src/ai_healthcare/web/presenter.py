"""Turn a TurnResult into display blocks for the web UI (no logic, no I/O).

The order of blocks follows the safety order of the service: an emergency
alert first, then urgent advice, then the specialist answers, then any
follow-up question. Text is passed through as plain strings; the browser
escapes it.
"""

from __future__ import annotations

from typing import Any

from ai_healthcare.schemas.conversation import TurnResult
from ai_healthcare.services.text_hygiene import strip_evidence_markers

AGENT_LABELS = {
    "medical_rag": "Hỏi đáp sức khỏe",
    "symptom": "Triệu chứng",
    "medication": "Thuốc",
    "psychology_support": "Tâm sự",
}


def _medical_block(result: TurnResult) -> dict[str, Any]:
    output = result.medical_output
    by_id = {e.evidence_id: e for e in output.retrieved_evidence}
    notices = [n for n in (result.coverage_notice, result.language_notice) if n]
    if output.status != "answered":
        return {"type": "medical", "status": output.status, "text": output.answer_text,
                "claims": [], "sources": [], "notices": notices}
    numbers: dict[str, int] = {}
    sources: list[dict[str, Any]] = []
    claims = []
    for claim in output.claims:
        refs = []
        for evidence_id in claim.evidence_ids:
            evidence = by_id.get(evidence_id)
            if evidence is None:
                continue
            if evidence.title not in numbers:
                numbers[evidence.title] = len(numbers) + 1
                sources.append({"n": numbers[evidence.title], "title": evidence.title,
                                "source": evidence.source_name, "url": evidence.source_url,
                                "excerpt": evidence.excerpt})
            if numbers[evidence.title] not in refs:
                refs.append(numbers[evidence.title])
        claims.append({"text": _plain(claim.text), "refs": refs, "section": getattr(claim, "section", None)})
    if getattr(output, "closing_note", None):
        notices = [*notices, output.closing_note]
    return {"type": "medical", "status": "answered", "text": getattr(output, "opening", None), "claims": claims,
            "retrieved": len(output.retrieved_evidence),
            "sources": sources, "notices": notices}


INFO_NOTICE = ("Thông tin chung từ tài liệu y tế công cộng, không thay cho tư vấn của chuyên gia "
               "tâm lý hoặc bác sĩ.")


def _claims_with_sources(output: Any) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Claims numbered by source title (shared by the medical and reference blocks)."""
    by_id = {e.evidence_id: e for e in output.retrieved_evidence}
    numbers: dict[str, int] = {}
    sources: list[dict[str, Any]] = []
    claims = []
    for claim in output.claims:
        refs = []
        for evidence_id in claim.evidence_ids:
            evidence = by_id.get(evidence_id)
            if evidence is None:
                continue
            if evidence.title not in numbers:
                numbers[evidence.title] = len(numbers) + 1
                sources.append({"n": numbers[evidence.title], "title": evidence.title,
                                "source": evidence.source_name, "url": evidence.source_url,
                                "excerpt": evidence.excerpt})
            if numbers[evidence.title] not in refs:
                refs.append(numbers[evidence.title])
        claims.append({"text": _plain(claim.text), "refs": refs, "section": getattr(claim, "section", None)})
    return claims, sources


def _medication_block(result: TurnResult) -> dict[str, Any]:
    output = result.medication_output
    by_id = {e.evidence_id: e for e in output.retrieved_evidence}
    if output.status != "answered":
        return {"type": "medication", "status": output.status,
                "text": output.answer_text if output.status != "needs_clarification" else None,
                "claims": [], "sources": []}
    numbers: dict[str, int] = {}
    sources: list[dict[str, Any]] = []
    claims = []
    for claim in output.claims:
        refs = []
        for evidence_id in claim.evidence_ids:
            item = by_id.get(evidence_id)
            if item is None:
                continue
            if evidence_id not in numbers:
                numbers[evidence_id] = len(numbers) + 1
                sources.append({"n": numbers[evidence_id], "title": f"{item.title} ({item.source_record_id})",
                                "source": item.source_name, "url": item.source_url,
                                "excerpt": None})
            refs.append(numbers[evidence_id])
        claims.append({"text": _plain(claim.text), "refs": refs, "section": claim.section})
    return {"type": "medication", "status": "answered", "text": output.opening, "claims": claims,
            "retrieved": len(output.retrieved_evidence),
            "sources": sources, "notices": [output.closing_note] if output.closing_note else []}


def _psychology_block(result: TurnResult) -> dict[str, Any]:
    output = result.psychology_output
    level = {"urgent_help": "danger", "safety_check": "warning",
             "third_party_guidance": "warning", "check_in": "normal"}.get(output.status, "normal")
    block = {"type": "psychology", "level": level, "text": output.response_text}
    if output.playbook_id and output.playbook_sections:
        # v3: the vetted guide is rendered as sections with source references;
        # collapsed (opened by the user) when the person was only venting.
        block["playbook"] = {
            "title": output.playbook_title, "expanded": output.playbook_expanded,
            "sections": [{"heading": s.heading, "text": s.text, "refs": list(s.refs)}
                         for s in output.playbook_sections],
            "sources": [{"n": s.n, "title": s.title, "url": s.url, "quote": s.quote}
                        for s in output.playbook_sources],
        }
    if output.info is not None and output.info.claims:
        claims, sources = _claims_with_sources(output.info)
        block["info"] = {"claims": claims, "sources": sources,
                         "retrieved": len(output.info.retrieved_evidence), "notice": INFO_NOTICE}
    return block


def agents_ran(result: TurnResult) -> list[str]:
    ran = ["medication"] if result.otc_requested else []
    if result.symptom_output is not None:
        ran.append("symptom")
    if result.medical_output is not None:
        ran.append("medical_rag")
    if result.medication_output is not None and not result.otc_requested:
        ran.append("medication")
    if result.psychology_output is not None and result.psychology_output.status == "answered":
        ran.append("psychology_support")
    return ran


def present(result: TurnResult) -> dict[str, Any]:
    blocks: list[dict[str, Any]] = []
    red = result.red_flag_output
    if red is not None:
        blocks.append({"type": "alert", "level": "emergency" if red.status == "emergency" else "urgent",
                       "text": red.answer_text})
    if red is not None and red.status == "emergency":
        return {"kind": result.kind, "blocks": blocks, "meta": _meta(result)}

    line = _context_line(result)
    if line is not None:
        blocks.append({"type": "text", "level": "info", "text": line})
    if result.psychology_output is not None:
        blocks.append(_psychology_block(result))
    if result.medication_output is not None:
        block = _medication_block(result)
        if block["text"] or block["claims"]:
            blocks.append(block)
    if result.medical_output is not None:
        blocks.append(_medical_block(result))

    has_answer = any(b["type"] in ("psychology", "medication", "medical") for b in blocks)
    if result.questions:
        blocks.append({"type": "questions", "items": [_plain(q) for q in result.questions],
                       "intro": None if result.kind == "social" else "Để hiểu rõ hơn, bạn cho mình biết thêm:"})
        if result.kind == "social" and result.message:
            blocks.insert(len(blocks) - 1, {"type": "text", "level": "normal", "text": result.message})
    elif not has_answer and result.message:
        level = {"unsupported": "info", "error": "warning", "clarification": "info"}.get(result.kind, "normal")
        blocks.append({"type": "text", "level": level, "text": result.message})
    if not blocks:
        blocks.append({"type": "text", "level": "warning", "text": "Không thể xử lý yêu cầu."})
    return {"kind": result.kind, "blocks": blocks, "meta": _meta(result)}


def _context_line(result: TurnResult) -> str | None:
    """B4: what a health answer used from the conversation, so it can be corrected."""
    from ai_healthcare.orchestration.patient_facts import context_line
    from ai_healthcare.orchestration.sufficiency_gate import is_nonspecific

    if result.kind != "answer" or result.psychology_output is not None:
        return None
    if not getattr(result, "patient_sure", True):
        return None  # nothing about anyone was used (2026-12-20 redesign)
    if result.medical_output is None and result.medication_output is None:
        return None
    symptoms = [m.display_name for m in getattr(result.symptom_output, "symptoms", ())
                if m.polarity == "present" and not is_nonspecific(m)]
    if not symptoms:  # a general question ("bệnh gút là gì") is about no one's illness
        return None
    return context_line(result.patient, symptoms, result.patient_facts)


def _meta(result: TurnResult) -> dict[str, Any]:
    ran = agents_ran(result)
    return {"latency_ms": result.latency_ms, "agents": ran,
            "agent_labels": [AGENT_LABELS[a] for a in ran],
            "intent": result.proposed_plan.intent if result.proposed_plan is not None else None,
            "phase": result.state.phase}


def _plain(text: str) -> str:
    """Claim text for plain-text display: no evidence markers, no Markdown bold."""
    return strip_evidence_markers(text).replace("**", "")


# ------------------------------------------------------- tier 3/4 OTC block
OTC_SOURCE = (
    "FDA OTC monographs (bản cuối cùng) đối chiếu danh mục tham chiếu Thông tư 07/2017/TT-BYT "
    "(phần thuốc hóa dược hết hiệu lực từ 01/07/2025)"
)


UNSURE_PATIENT_NOTE = ("Mình chưa rõ bạn hỏi cho bản thân hay cho người thân nên không gợi ý thuốc cụ thể. "
                       "Hãy cho mình biết người dùng thuốc là ai, hoặc hỏi dược sĩ, bác sĩ.")


def otc_block(result: TurnResult, profile: Any = None, user_text: str = "") -> dict[str, Any] | None:
    """Add-only OTC suggestion block after a symptom or medication answer.

    Deterministic (services/otc_suggestions.py); never after a red flag. For a
    relative (plan step B3) the user's profile is not applied, and nothing is
    suggested for one who may be a child.
    """
    from ai_healthcare.orchestration.patient import child_medicine_note, for_patient, may_be_child

    from ai_healthcare.orchestration.patient_facts import medicine_restricted_note, restricts_medicine

    patient = getattr(result, "patient", None)
    block = _otc_block(result, None if patient is not None else profile, user_text)
    if block is None:
        return block
    if not getattr(result, "patient_sure", True):
        # Who the medicine would be for is not settled: suggest none (2026-12-20).
        from ai_healthcare.services.otc_suggestions import load_table

        return {"type": "otc", "status": "none", "intro": UNSURE_PATIENT_NOTE, "groups": [],
                "notice": load_table()["mandatory_notice_vi"], "source": OTC_SOURCE,
                **({"primary": True} if block.get("primary") else {})}
    # B4, add-only: a stated pregnancy or a child's age rules out any suggestion.
    reason = restricts_medicine(getattr(result, "patient_facts", ()))
    if reason is not None:
        from ai_healthcare.services.otc_suggestions import load_table

        return {"type": "otc", "status": "none", "intro": medicine_restricted_note(patient, reason),
                "groups": [], "notice": load_table()["mandatory_notice_vi"], "source": OTC_SOURCE,
                **({"primary": True} if block.get("primary") else {})}
    if patient is None:
        return block
    if may_be_child(patient):
        from ai_healthcare.services.otc_suggestions import load_table

        return {"type": "otc", "status": "none", "intro": child_medicine_note(patient), "groups": [],
                "notice": load_table()["mandatory_notice_vi"], "source": OTC_SOURCE,
                **({"primary": True} if block.get("primary") else {})}
    return {**block, "intro": for_patient(block.get("intro"), patient)}


def _otc_block(result: TurnResult, profile: Any, user_text: str) -> dict[str, Any] | None:
    from ai_healthcare.services.otc_suggestions import asks_for_treatment, suggest_otc

    if result.kind != "answer" or result.red_flag_output is not None:
        return None
    if result.otc_requested:
        return _otc_lookup_block(result, profile, user_text)
    if result.symptom_output is None and not asks_for_treatment(user_text):
        # A general information question ("ợ nóng là gì?") gets no drug list;
        # "muỗi đốt bôi gì?" routed to medical information does (dev run 2026-12-11).
        return None
    advice = suggest_otc(
        result.symptom_output,
        texts=(user_text,) if result.symptom_output is None else (),
        profile=profile,
        red_flag=result.red_flag_output,
        # A disease name alone ("cảm lạnh là gì?") is not a request for drugs.
        condition_texts=(user_text,) if asks_for_treatment(user_text) else (),
    )
    if advice is None:
        return None
    return _render_otc(advice)


OTC_NONE = (
    "Mình không có hoạt chất không kê đơn nào đủ căn cứ để gợi ý cho tình trạng này. "
    "Với bệnh mạn tính, đau chưa rõ nguyên nhân hoặc triệu chứng kéo dài, bạn nên hỏi bác sĩ "
    "hoặc dược sĩ để được chọn thuốc phù hợp."
)


def _otc_lookup_block(result: TurnResult, profile: Any, user_text: str) -> dict[str, Any]:
    """Medication tab, no medicine named: the Medication agent's own answer."""
    from ai_healthcare.services.otc_suggestions import load_table, suggest_otc

    advice = suggest_otc(result.symptom_output, texts=(user_text,), profile=profile)
    if advice is None and result.symptom_output is not None:
        advice = suggest_otc(None, texts=(user_text,), profile=profile, condition_texts=(user_text,))
    if advice is None:
        return {"type": "otc", "status": "none", "intro": OTC_NONE, "groups": [],
                "notice": load_table()["mandatory_notice_vi"], "source": OTC_SOURCE, "primary": True}
    return {**_render_otc(advice), "primary": True}


def _render_otc(advice: Any) -> dict[str, Any]:
    from ai_healthcare.services.otc_suggestions import ingredient_text

    groups = [
        {
            "title": f"Cho triệu chứng {g.label_vi}",
            "items": [ingredient_text(i) for i in g.ingredients],
            "withheld": [f"Không gợi ý {w}" for w in g.withheld],
            "self_care_only": g.self_care_only,
            "see_doctor": list(g.see_doctor_if),
        }
        for g in advice.groups
    ]
    block = {
        "type": "otc",
        "status": advice.status,
        "intro": advice.eligibility_note,
        "groups": groups,
        "notice": advice.notice,
        "source": OTC_SOURCE,
    }
    if advice.condition_lead:
        # A disease name ("bị cảm") chose the groups: say which symptoms it
        # covers and the cited self-care points before the per-symptom lists.
        block["lead"] = advice.condition_lead
        block["lead_points"] = list(advice.condition_notes)
        block["source"] = f"{OTC_SOURCE}; {advice.condition_source}"
    return block
