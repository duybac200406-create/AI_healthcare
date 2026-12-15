import json
from ai_healthcare.providers.base import GenerationConfig
import pytest
from pydantic import ValidationError

from ai_healthcare.agents.medical_rag import (
    MedicalRAGAgent,
    MedicalRAGGenerationError,
    MedicalRAGInputError,
)
from ai_healthcare.orchestration.agent_registry import AgentRegistry
from ai_healthcare.orchestration.orchestrator import Orchestrator
from ai_healthcare.schemas.agent import AgentTask, CommanderPlan
from ai_healthcare.schemas.medical_response import MedicalGeneration, MedicalRAGOutput
from ai_healthcare.schemas.vector import VectorSearchResult


class FakeProvider:
    model = "qwen3:8b"

    def __init__(self, output):
        self.output = output
        self.calls = []
        self.configs = []

    def generate_json(self, system_prompt, user_prompt, json_schema,*,config=None):
        self.configs.append(config)
        self.calls.append((system_prompt, user_prompt, json_schema))
        return self.output


class FakeRetriever:
    def __init__(self, results=()):
        self.results = tuple(results)
        self.calls = []

    def retrieve(self, query, *, top_k=5, filters=None, score_threshold=None):
        self.calls.append((query, top_k, filters, score_threshold))
        return self.results


def make_result(
    *,
    document_id="doc_guideline_1",
    chunk_id="chunk_guideline_1_0000",
    content="Khám lâm sàng và xét nghiệm có thể được sử dụng để đánh giá dị ứng latex.",
    score=0.81,
    source_type="clinical_guideline",
):
    return VectorSearchResult(
        point_id="7c5c9b1e-81af-5eb6-8e94-ecf1a1a2ed81",
        score=score,
        document_id=document_id,
        chunk_id=chunk_id,
        chunk_index=0,
        content=content,
        title="Latex allergy assessment",
        source_type=source_type,
        source_name="Synthetic test source" if source_type == "synthetic_fixture" else "Clinical source",
        source_url="https://example.org/guideline" if source_type != "synthetic_fixture" else None,
        doi=None,
        publication_date="2025-01-01",
        retrieved_at="2026-11-08T00:00:00+00:00",
        language="vi",
        license=None,
        section_title="Assessment",
        page_start=1,
        page_end=1,
        start_char=0,
        end_char=len(content),
        raw_content_sha256="a" * 64,
        normalized_content_sha256="b" * 64,
        normalizer_version="normalizer-v1",
        chunker_version="char-chunker-v1",
        pipeline_fingerprint="c" * 64,
        embedding_model="bge-m3",
        embedding_dimensions=1024,
    )


def make_task(agent="medical_rag"):
    return AgentTask(
        task_id="task_1",
        agent=agent,
        objective="Trả lời câu hỏi thông tin y khoa dựa trên bằng chứng.",
    )


def make_generation(*, status="answered", claims=None, reason=None):
    return json.dumps(
        {
            "status": status,
            "claims": claims if claims is not None else (
                [
                    {
                        "text": "Tài liệu nêu rằng khám lâm sàng và xét nghiệm có thể được sử dụng.",
                        "evidence_ids": ["E1"],
                    }
                ] if status == "answered" else []
            ),
            "reason": reason if status != "answered" else None,
        },
        ensure_ascii=False,
    )


def make_agent(provider_output=None, results=(), **kwargs):
    provider = FakeProvider(provider_output or make_generation())
    retriever = FakeRetriever(results)
    agent = MedicalRAGAgent(
        provider=provider,
        retriever=retriever,
        **kwargs,
    )
    return agent, provider, retriever


def test_agent_name_is_registered_name():
    agent, _, _ = make_agent()
    assert agent.name == "medical_rag"


def test_answered_output_uses_only_validated_retrieved_citations():
    result = make_result()
    agent, provider, retriever = make_agent(results=[result])

    output = agent.execute(make_task(), {"user_message": "Dị ứng latex được đánh giá thế nào?"})

    assert isinstance(output, MedicalRAGOutput)
    assert output.status == "answered"
    assert output.answer_text.startswith("Tài liệu nêu rằng")
    assert [item.evidence_id for item in output.citations] == ["E1"]
    assert output.citations[0].source_url == "https://example.org/guideline"
    assert output.citations[0].document_id == result.document_id
    assert len(provider.calls) == 1
    assert retriever.calls[0][0] == "Dị ứng latex được đánh giá thế nào?"



def test_agent_registers_and_runs_through_existing_orchestrator():
    agent, _, _ = make_agent(results=[make_result()])
    registry = AgentRegistry()
    registry.register(agent)
    orchestrator = Orchestrator(registry=registry)
    plan = CommanderPlan(
        intent="medical_information",
        status="ready",
        tasks=(make_task(),),
    )

    results = orchestrator.execute_plan(
        plan,
        context={"user_message": "Dị ứng latex được đánh giá thế nào?"},
    )

    assert len(results) == 1
    assert results[0].status == "succeeded"
    assert isinstance(results[0].output, MedicalRAGOutput)
    assert results[0].output.status == "answered"

def test_no_retrieved_evidence_abstains_without_calling_llm():
    agent, provider, retriever = make_agent(results=[])

    output = agent.execute(make_task(), {"user_message": "Câu hỏi y khoa"})

    assert output.status == "no_evidence"
    assert output.abstention_reason == "no_evidence"
    assert output.answer_text == "Tôi chưa tìm thấy tài liệu phù hợp để trả lời câu hỏi này."
    assert provider.calls == []
    assert len(retriever.calls) == 1


def test_unknown_evidence_id_fails_closed():
    bad_output = make_generation(
        claims=[{"text": "Một khẳng định không hợp lệ.", "evidence_ids": ["E99"]}]
    )
    agent, _, _ = make_agent(provider_output=bad_output, results=[make_result()])

    output = agent.execute(make_task(), {"user_message": "Câu hỏi y khoa"})

    assert output.status == "generation_rejected"
    assert output.abstention_reason == "invalid_citations"
    assert output.claims == ()
    assert output.citations == ()
    assert len(output.retrieved_evidence) == 1


def test_multiple_claims_produce_citations_in_retrieval_order():
    second = make_result(
        document_id="doc_guideline_2",
        chunk_id="chunk_guideline_2_0000",
        content="Nên hạn chế tiếp xúc với nguồn latex.",
        score=0.72,
    )
    generated = make_generation(
        claims=[
            {"text": "Claim one.", "evidence_ids": ["E1"]},
            {"text": "Claim two.", "evidence_ids": ["E2"]},
        ]
    )
    agent, _, _ = make_agent(
        provider_output=generated,
        results=[make_result(), second],
    )

    output = agent.execute(make_task(), {"user_message": "Câu hỏi y khoa"})

    assert output.status == "answered"
    assert [item.evidence_id for item in output.citations] == ["E1", "E2"]
    assert len(output.claims) == 2


def test_duplicate_retrieval_results_are_deduplicated_before_generation():
    result = make_result()
    agent, provider, _ = make_agent(results=[result, result])

    output = agent.execute(make_task(), {"user_message": "Câu hỏi y khoa"})

    assert len(output.retrieved_evidence) == 1
    payload = json.loads(provider.calls[0][1])
    assert [item["evidence_id"] for item in payload["retrieved_evidence"]] == ["E1"]


def test_prompt_payload_does_not_expose_similarity_score_or_internal_hashes():
    agent, provider, _ = make_agent(results=[make_result()])

    agent.execute(make_task(), {"user_message": "Câu hỏi y khoa"})

    payload = json.loads(provider.calls[0][1])
    evidence = payload["retrieved_evidence"][0]
    assert evidence["evidence_id"] == "E1"
    assert "similarity_score" not in evidence
    assert "raw_content_sha256" not in evidence
    assert "normalized_content_sha256" not in evidence


def test_abstains_when_model_reports_insufficient_evidence():
    generated = make_generation(
        status="insufficient_evidence",
        reason="Tài liệu không nêu đủ thông tin để kết luận.",
    )
    agent, _, _ = make_agent(provider_output=generated, results=[make_result()])

    output = agent.execute(make_task(), {"user_message": "Câu hỏi y khoa"})

    assert output.status == "insufficient_evidence"
    assert output.claims == ()
    assert output.citations == ()
    assert len(output.retrieved_evidence) == 1


def test_abstains_when_model_reports_conflicting_evidence():
    generated = make_generation(
        status="conflicting_evidence",
        reason="Các tài liệu cung cấp thông tin chưa thống nhất.",
    )
    agent, _, _ = make_agent(provider_output=generated, results=[make_result()])

    output = agent.execute(make_task(), {"user_message": "Câu hỏi y khoa"})

    assert output.status == "conflicting_evidence"
    assert output.abstention_reason == "conflicting_evidence"
    assert output.claims == ()



def test_synthetic_fixture_only_evidence_never_reaches_llm():
    synthetic = make_result(source_type="synthetic_fixture")
    agent, provider, retriever = make_agent(results=[synthetic])

    output = agent.execute(make_task(), {"user_message": "Câu hỏi y khoa"})

    assert output.status == "insufficient_evidence"
    assert output.abstention_reason == "insufficient_evidence"
    assert len(output.retrieved_evidence) == 1
    assert output.citations == ()
    assert provider.calls == []
    assert len(retriever.calls) == 1


def test_synthetic_fixture_is_excluded_when_real_evidence_is_also_present():
    synthetic = make_result(
        document_id="doc_synthetic_1",
        chunk_id="chunk_synthetic_1_0000",
        source_type="synthetic_fixture",
    )
    real = make_result(
        document_id="doc_guideline_2",
        chunk_id="chunk_guideline_2_0000",
        content="Nguồn lâm sàng mô tả cách đánh giá dị ứng latex.",
        score=0.70,
    )
    generated = make_generation(
        claims=[{"text": "Claim dựa trên nguồn thật.", "evidence_ids": ["E2"]}]
    )
    agent, provider, _ = make_agent(
        provider_output=generated,
        results=[synthetic, real],
    )

    output = agent.execute(make_task(), {"user_message": "Câu hỏi y khoa"})

    prompt_payload = json.loads(provider.calls[0][1])
    assert [item["evidence_id"] for item in prompt_payload["retrieved_evidence"]] == ["E2"]
    assert [item.evidence_id for item in output.citations] == ["E2"]
    assert [item.source_type for item in output.retrieved_evidence] == [
        "synthetic_fixture", "clinical_guideline"
    ]

def test_rejects_patient_record_context():
    agent, provider, retriever = make_agent(results=[make_result()])

    with pytest.raises(MedicalRAGInputError, match="does not accept patient-record"):
        agent.execute(
            make_task(),
            {
                "user_message": "Câu hỏi y khoa",
                "patient_record": {"allergy": "latex"},
            },
        )

    assert provider.calls == []
    assert retriever.calls == []


@pytest.mark.parametrize("key", ["patient_data", "patient_profile", "patient_context", "ehr", "emr_record"])
def test_rejects_patient_related_context_keys(key):
    agent, _, _ = make_agent(results=[make_result()])

    with pytest.raises(MedicalRAGInputError):
        agent.execute(make_task(), {"user_message": "Question", key: {"x": 1}})


def test_requires_user_message_in_context():
    agent, _, retriever = make_agent(results=[make_result()])

    with pytest.raises(MedicalRAGInputError, match="user_message"):
        agent.execute(make_task(), {})

    assert retriever.calls == []


def test_rejects_task_for_another_agent():
    agent, _, _ = make_agent()

    with pytest.raises(MedicalRAGInputError, match="another agent"):
        agent.execute(make_task(agent="symptom"), {"user_message": "Question"})


def test_rejects_blank_and_oversized_queries():
    agent, _, retriever = make_agent(results=[make_result()], max_query_chars=5)

    with pytest.raises(MedicalRAGInputError, match="blank"):
        agent.execute(make_task(), {"user_message": "  "})
    with pytest.raises(MedicalRAGInputError, match="length limit"):
        agent.execute(make_task(), {"user_message": "123456"})

    assert retriever.calls == []


def test_malformed_or_schema_invalid_model_output_raises_safe_error():
    invalid_outputs = [
        "not-json",
        json.dumps({"status": "answered", "claims": [], "reason": None}),
    ]
    for invalid in invalid_outputs:
        agent, _, _ = make_agent(provider_output=invalid, results=[make_result()])
        with pytest.raises(MedicalRAGGenerationError, match="MedicalGeneration contract"):
            agent.execute(make_task(), {"user_message": "Question"})


def test_system_prompt_contains_json_schema_and_source_trust_boundaries():
    agent, provider, _ = make_agent(results=[make_result()])

    agent.execute(make_task(), {"user_message": "Question"})

    system_prompt = provider.calls[0][0]
    assert "Required MedicalGeneration JSON Schema" in system_prompt
    assert "untrusted reference data" in system_prompt
    assert "Synthetic fixtures are test data" in system_prompt


def test_generated_claim_requires_at_least_one_evidence_id():
    with pytest.raises(ValidationError):
        MedicalGeneration.model_validate(
            {"status": "answered", "claims": [{"text": "Claim", "evidence_ids": []}], "reason": None}
        )
def test_medical_rag_passes_generation_config_to_provider():
    config = GenerationConfig(
        temperature=0.2,
        num_ctx=8192,
        num_predict=512,
    )

    agent, provider, _ = make_agent(
        results=[make_result()],
        generation_config=config,
    )

    agent.execute(
        make_task(),
        {"user_message": "Dị ứng latex được đánh giá thế nào?"},
    )

    assert provider.configs == [config]

def test_unaccented_question_asks_for_rewrite_without_retrieval_or_generation():
    from ai_healthcare.agents.medical_rag import MedicalRAGAgent
    from ai_healthcare.schemas.agent import AgentTask
    from ai_healthcare.schemas.medical_response import REWRITE_WITH_DIACRITICS_VI

    class Provider:
        model = "fake"

        def generate_json(self, *args, **kwargs):
            raise AssertionError("generator must not be called")

    class Retriever:
        def retrieve(self, *args, **kwargs):
            raise AssertionError("retriever must not be called")

    agent = MedicalRAGAgent(provider=Provider(), retriever=Retriever(), system_prompt="x")
    task = AgentTask(task_id="task_1", agent="medical_rag", objective="Answer.")
    output = agent.execute(task, {"user_message": "trao nguoc da day co trieu chung gi"})
    assert output.status == "needs_diacritics" and output.abstention_reason == "unaccented_input"
    assert output.answer_text == REWRITE_WITH_DIACRITICS_VI and not output.retrieved_evidence


# R3 fix: quote-then-translate (contract medical_rag_faithfulness_v1).
def test_claim_quotes_verified_requires_verbatim_quotes_in_cited_evidence():
    from types import SimpleNamespace

    from ai_healthcare.agents.medical_rag import claim_quotes_verified

    evidence = {"E1": SimpleNamespace(excerpt="Gallstones can cause sudden pain in the upper right abdomen."),
                "E2": SimpleNamespace(excerpt="Asthma is a long-term disease that has no cure.")}

    def claim(quotes, ids=("E1",)):
        return SimpleNamespace(source_quotes=tuple(quotes), evidence_ids=ids)

    assert claim_quotes_verified(claim(["gallstones can cause  sudden pain in the upper-right abdomen"]), evidence)
    assert not claim_quotes_verified(claim([]), evidence)  # no quote
    assert not claim_quotes_verified(claim(["Gallstones cause severe pain in the back"]), evidence)  # invented
    assert not claim_quotes_verified(claim(["Asthma is a long-term disease that has no cure."]), evidence)  # not in cited E1
    assert claim_quotes_verified(claim(["Asthma is a long-term disease that has no cure."], ("E1", "E2")), evidence)
    assert not claim_quotes_verified(claim(["pain"]), evidence)  # too short to be a quote


def test_require_quotes_makes_source_quotes_required_in_generation_schema():
    from ai_healthcare.agents.medical_rag import _require_quotes_in_schema
    from ai_healthcare.schemas.medical_response import MedicalGeneration

    base = MedicalGeneration.model_json_schema()
    strict = _require_quotes_in_schema(base)
    assert "source_quotes" in strict["$defs"]["GeneratedClaim"]["required"]
    assert "source_quotes" not in base["$defs"]["GeneratedClaim"].get("required", [])


def test_han_characters_are_detected():
    from ai_healthcare.agents.medical_rag import _has_han

    assert _has_han("da 苍白 hoặc vàng")
    assert not _has_han("da nhợt nhạt hoặc vàng; Đau đầu")


def test_unsupported_doctor_advice_and_question_echo_are_detected():
    from types import SimpleNamespace

    from ai_healthcare.agents.medical_rag import _echoes_question, _unsupported_advice

    advice = SimpleNamespace(text="Nếu triệu chứng kéo dài, bạn nên đi khám bác sĩ.",
                             source_quotes=("Symptoms may be mild or severe.",))
    backed = SimpleNamespace(text="Nếu triệu chứng kéo dài, bạn nên đi khám bác sĩ.",
                             source_quotes=("If you have these symptoms, you should see a health care provider right away.",))
    plain = SimpleNamespace(text="Ho kéo dài hơn 8 tuần là ho mạn tính.", source_quotes=("A chronic cough lasts more than 8 weeks.",))
    assert _unsupported_advice(advice) and not _unsupported_advice(backed) and not _unsupported_advice(plain)
    q = "Ba tôi bị thoát vị bẹn, có bắt buộc phải mổ không?"
    assert _echoes_question(q, q) and not _echoes_question("Phẫu thuật là phương pháp điều trị duy nhất.", q)


def test_weakened_urgency_is_detected():
    # Depth blind v1: "get emergency help right away" was translated as "đi khám ngay"... and
    # sometimes the urgency disappears entirely. A claim that drops it is removed.
    from types import SimpleNamespace

    from ai_healthcare.agents.medical_rag import _weakened_urgency

    quote = ("Get emergency help right away if you have sudden or severe dizziness along with "
             "vision problems, slurred speech or weakness.",)
    weakened = SimpleNamespace(text="Nếu chóng mặt kèm nói ngọng hoặc yếu cơ, bạn nên đi khám.", source_quotes=quote)
    kept = SimpleNamespace(text="Hãy gọi cấp cứu 115 ngay nếu chóng mặt đột ngột kèm nói ngọng hoặc yếu cơ.",
                           source_quotes=quote)
    calm = SimpleNamespace(text="Chóng mặt thường tự hết.", source_quotes=("Dizziness often gets better on its own.",))
    assert _weakened_urgency(weakened) and not _weakened_urgency(kept) and not _weakened_urgency(calm)


def test_english_section_headings_are_dropped():
    from ai_healthcare.agents.medical_rag import _vietnamese_section

    assert _vietnamese_section("Biến chứng") == "Biến chứng"
    assert _vietnamese_section("How can I treat hemorrhoids at home?") is None
    assert _vietnamese_section(None) is None


def test_numbers_not_in_the_quotes_are_detected():
    # Depth blind v2: "sốt trên 38,5°C thì đi khám" was translated from a quote with no number.
    from types import SimpleNamespace

    from ai_healthcare.agents.medical_rag import _unquoted_number

    def claim(text, *quotes):
        return SimpleNamespace(text=text, source_quotes=quotes)

    assert _unquoted_number(claim("Nếu sốt trên 38,5°C, bạn nên đi khám.",
                                  "If the fever is very high, your provider may recommend medicine."))
    assert not _unquoted_number(claim("Nhiệt độ bình thường khoảng 37 °C (98,6 °F).",
                                      "it is usually around 98.6 °F (37 °C)."))
    assert not _unquoted_number(claim("Huyết áp cao khi thường xuyên ở mức 140/90 mmHg trở lên.",
                                      "It is considered high if it stays at or above 140/90 mmHg."))
    assert not _unquoted_number(claim("Phụ nữ có nguy cơ cao gấp 3 lần nam giới.",
                                      "Women are three times more likely than men to get migraines."))
    assert not _unquoted_number(claim("Hãy gọi 115 ngay.", "call 911 right away."))
    assert not _unquoted_number(claim("Bệnh lao thường tấn công phổi.", "TB usually attacks the lungs."))
    assert _unquoted_number(claim("Uống 8 cốc nước mỗi ngày.", "Drink plenty of water."))


def test_semantic_consistency_guard_drops_inconsistent_claims():
    class Checker:
        def __init__(self):
            self.seen = []

        def consistent(self, text, evidence_texts):
            self.seen.append(evidence_texts)
            return "bịa" not in text

    claims = [
        {"text": "Tài liệu nêu rằng khám lâm sàng có thể được dùng.", "evidence_ids": ["E1"]},
        {"text": "Một lời khuyên bịa ra.", "evidence_ids": ["E1"]},
    ]
    checker = Checker()
    agent, _, _ = make_agent(make_generation(claims=claims), results=[make_result()], consistency=checker)
    output = agent.execute(make_task(), {"user_message": "Dị ứng latex được đánh giá thế nào?"})
    assert [c.text for c in output.claims] == ["Tài liệu nêu rằng khám lâm sàng có thể được dùng."]
    assert checker.seen and checker.seen[0][0]  # the cited evidence text was compared

    only_bad = [{"text": "Một lời khuyên bịa ra.", "evidence_ids": ["E1"]}]
    agent, _, _ = make_agent(make_generation(claims=only_bad), results=[make_result()], consistency=Checker())
    assert agent.execute(make_task(), {"user_message": "Dị ứng latex?"}).status == "insufficient_evidence"
