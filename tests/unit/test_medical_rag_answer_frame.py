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


def test_frame_text_drops_a_copied_section_name_and_addresses_the_user():
    from ai_healthcare.agents.medical_rag import _frame_text
    assert _frame_text("Nên làm gì và khi nào cần đi khám: nếu đau kéo dài, hãy đi khám.") == \
        "Nếu đau kéo dài, hãy đi khám."
    assert _frame_text("Người dùng nên liên hệ với bác sĩ.") == "Bạn nên liên hệ với bác sĩ."


def test_frame_defect_catches_heading_only_and_diagnosis_statements():
    from ai_healthcare.agents.medical_rag import _frame_defect
    assert _frame_defect("Nguyên nhân có thể")
    assert _frame_defect("Bạn có thể đang bị trào ngược dạ dày thực quản (GERD).")
    assert _frame_defect("Con bạn có thể bị viêm kết mạc.")
    assert _frame_defect("Các triệu chứng bạn mô tả có thể là dấu hiệu của GERD.")
    # A conditional statement of the page and ordinary advice stay.
    assert not _frame_defect("Nếu bạn bị ợ nóng hơn hai lần mỗi tuần, có thể bạn đang bị GERD.")
    assert not _frame_defect("Bạn nên uống nhiều nước.")


def test_prompt_v10_forbids_diagnosis_and_keeps_the_frame():
    from pathlib import Path
    text = (Path(__file__).resolve().parents[2] / "prompts" / "medical_rag_system_v10.md").read_text(encoding="utf-8")
    for heading in FRAME_SECTIONS:
        assert f'"{heading}"' in text
    assert "Never tell the user which disease they have" in text


def test_frame_text_keeps_a_sentence_that_starts_like_a_heading():
    from ai_healthcare.agents.medical_rag import _frame_text
    text = "Nguyên nhân có thể là do thiếu ngủ."
    assert _frame_text(text) == text


def test_frame_defect_catches_the_users_description_restated_as_a_sign_of_disease():
    from ai_healthcare.agents.medical_rag import _frame_defect
    q = "Tai tôi cứ kêu ù ù suốt, như vậy là bị gì?"
    assert _frame_defect("Tai bạn cứ kêu ù ù có thể là triệu chứng của tinnitus.", q)
    assert _frame_defect("Các triệu chứng như đau tai và ù ù có thể là dấu hiệu của barotrauma.", "Tôi đau tai")
    # The page's own statement about a symptom stays.
    assert not _frame_defect("Ngất có thể là dấu hiệu của một vấn đề nghiêm trọng.", "Hôm qua tôi bị ngất")


def test_symptom_mode_uses_the_translator_and_prompt_v11_by_default(monkeypatch):
    from ai_healthcare.services.runtime import RuntimeConfig, SYMPTOM_TRANSLATOR_RAG_PROMPT, SYMPTOM_RAG_PROMPT
    monkeypatch.setenv("AI_HEALTHCARE_SYMPTOM_LEXICON", "on")
    monkeypatch.delenv("AI_HEALTHCARE_RAG_TRANSLATOR", raising=False)
    monkeypatch.delenv("AI_HEALTHCARE_RAG_PROMPT_PATH", raising=False)
    monkeypatch.setenv("AI_HEALTHCARE_RAG_SELECTION", "off")
    cfg = RuntimeConfig.from_env()
    assert cfg.rag_translator_model and cfg.rag_prompt_path == SYMPTOM_TRANSLATOR_RAG_PROMPT
    monkeypatch.delenv("AI_HEALTHCARE_RAG_SELECTION")
    monkeypatch.setenv("AI_HEALTHCARE_RAG_TRANSLATOR", "off")
    assert RuntimeConfig.from_env().rag_prompt_path == SYMPTOM_RAG_PROMPT
    monkeypatch.setenv("AI_HEALTHCARE_SYMPTOM_LEXICON", "off")
    monkeypatch.delenv("AI_HEALTHCARE_RAG_TRANSLATOR", raising=False)
    assert RuntimeConfig.from_env().rag_translator_model is None


def test_prompt_v11_keeps_vietnamese_sections_and_english_text():
    from pathlib import Path
    text = (Path(__file__).resolve().parents[2] / "prompts" / "medical_rag_system_v11.md").read_text(encoding="utf-8")
    for heading in FRAME_SECTIONS:
        assert f'"{heading}"' in text
    assert "plain ENGLISH restatement" in text and "Never tell the user which disease they have" in text


def test_symptom_mode_is_on_by_default_after_the_user_decision(monkeypatch):
    # User decision 2026-12-09: dev6 configuration adopted although blind v7 failed.
    # User decision 2026-12-15: segment selection (lever E, prompt v13) on after blind v1.
    from ai_healthcare.services.runtime import RuntimeConfig, SELECTION_RAG_PROMPT
    for name in ("AI_HEALTHCARE_SYMPTOM_LEXICON", "AI_HEALTHCARE_RAG_TRANSLATOR", "AI_HEALTHCARE_RAG_PROMPT_PATH",
                 "AI_HEALTHCARE_RAG_SELECTION"):
        monkeypatch.delenv(name, raising=False)
    cfg = RuntimeConfig.from_env()
    assert cfg.symptom_lexicon and cfg.rag_translator_model and cfg.rag_selection
    assert cfg.rag_prompt_path == SELECTION_RAG_PROMPT
