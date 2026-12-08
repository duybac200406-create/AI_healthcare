"""Medical RAG answer frame (contract symptom_lexicon_contract_v1, answer_frame):
fixed opening, the four fixed sections of prompt v9 in problem-first order,
fixed closing note; off by default."""

from __future__ import annotations

import json

from ai_healthcare.agents.medical_rag import FRAME_CLOSING, FRAME_SECTIONS, _frame_section
from ai_healthcare.schemas.medical_response import MedicalRAGOutput
from ai_healthcare.services.symptom_lexicon import SymptomLexicon
from tests.unit.test_medical_rag import make_agent, make_generation, make_result, make_task

ACT, CAUSES, CARE, ABOUT = FRAME_SECTIONS


def _claims(*sections):
    return [{"text": f"Nội dung số {n} theo tài liệu y khoa.", "evidence_ids": ["E1"], "section": s}
            for n, s in enumerate(sections, start=1)]


def _run(sections, **kwargs):
    agent, _, _ = make_agent(make_generation(claims=_claims(*sections)), results=[make_result()], **kwargs)
    return agent.execute(make_task(), {"user_message": "Tôi bị ù tai mấy hôm nay, phải làm sao?"})


def test_frame_off_keeps_the_previous_output():
    out = _run([CAUSES, ACT])
    assert out.opening is None and out.closing_note is None
    assert [c.section for c in out.claims] == [CAUSES, ACT]
    assert out.answer_text == "\n".join(c.text for c in out.claims)


def test_frame_orders_sections_problem_first_and_adds_fixed_text():
    out = _run([ABOUT, CAUSES, ACT, CARE, CAUSES], answer_frame=True,
               topic_name=lambda title: "dị ứng latex" if title == "Latex allergy assessment" else None)
    assert [c.section for c in out.claims] == [ACT, CAUSES, CAUSES, CARE, ABOUT]
    assert out.opening.startswith("Về dị ứng latex,")
    assert out.closing_note == FRAME_CLOSING
    text = out.answer_text
    assert text.startswith(out.opening) and text.endswith(FRAME_CLOSING)
    assert text.index(f"**{ACT}**") < text.index(f"**{CAUSES}**") < text.index(f"**{ABOUT}**")


def test_opening_falls_back_to_the_page_title_and_never_uses_the_question():
    out = _run([ACT], answer_frame=True)
    assert out.opening.startswith("Về Latex allergy assessment,")
    assert "ù tai" not in out.opening


def test_unknown_or_free_text_headings_go_last():
    assert _frame_section("Nguyên nhân thường gặp") == ABOUT
    assert _frame_section(None) == ABOUT
    assert _frame_section('  "nên làm gì và khi nào cần đi khám" ') == ACT


def test_abstention_has_no_frame():
    agent, _, _ = make_agent(make_generation(status="insufficient_evidence", reason="không đủ"),
                             results=[make_result()], answer_frame=True)
    out = agent.execute(make_task(), {"user_message": "Tôi bị ù tai"})
    assert out.status == "insufficient_evidence" and out.opening is None and out.closing_note is None


def test_schema_rejects_a_frame_on_an_abstention():
    import pytest
    with pytest.raises(ValueError):
        MedicalRAGOutput(status="no_evidence", abstention_reason="no_evidence", generation_model="m",
                         opening="Về x, ...")


def test_lexicon_gives_the_vietnamese_page_name():
    lex = SymptomLexicon.load()
    assert lex.name_for_title("Tinnitus") == "ù tai"
    assert lex.name_for_title("Abdominal Pain") == "đau bụng"
    assert lex.name_for_title("No Such Page") is None


def test_prompt_v9_lists_exactly_the_frame_sections():
    from pathlib import Path
    text = (Path(__file__).resolve().parents[2] / "prompts" / "medical_rag_system_v9.md").read_text(encoding="utf-8")
    for heading in FRAME_SECTIONS:
        assert f'"{heading}"' in text
    assert "Never restate or paraphrase the user's question" in text
    json.dumps(text)  # plain text file
