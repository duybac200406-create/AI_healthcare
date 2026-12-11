"""Psychology reference block (user decision 2026-12-11)."""
import json

from ai_healthcare.agents.psychology_support import PsychologySupportAgent, reference_info
from ai_healthcare.schemas.agent import AgentTask
from ai_healthcare.schemas.evidence import EvidenceReference
from ai_healthcare.schemas.medical_response import GroundedClaim, MedicalRAGOutput
from ai_healthcare.web.presenter import _psychology_block


class FakeProvider:
    model = "qwen3:8b"

    def generate_json(self, system, user, schema, *, config=None):
        return json.dumps({"response_text": "Nghe có vẻ công việc đang làm bạn rất mệt. Điều gì nặng nề nhất?"},
                          ensure_ascii=False)


def _evidence(i):
    return EvidenceReference(
        evidence_id=f"E{i}", point_id=f"p{i}", document_id="doc_psy_mplus_stress", chunk_id=f"c{i}",
        chunk_index=i, title="Stress", source_type="health_topic_summary", source_name="MedlinePlus",
        language="en", excerpt="Regular exercise can help reduce stress.", similarity_score=0.7,
        pipeline_fingerprint="fp", embedding_model="bge-m3", embedding_dimensions=1024)


def _answered(*claims):
    evidence = (_evidence(1), _evidence(2))
    return MedicalRAGOutput(status="answered", claims=claims, citations=evidence,
                            retrieved_evidence=evidence, generation_model="qwen3:8b")


class FakeInfoRag:
    def __init__(self, output=None, error=None):
        self.output, self.error, self.calls = output, error, []

    def execute(self, task, context):
        self.calls.append(context["user_message"])
        if self.error:
            raise self.error
        return self.output


def _claim(text, section, ev="E1", english=None):
    return GroundedClaim(text=text, evidence_ids=(ev,), section=section, english_text=english)


def task():
    return AgentTask(task_id="task_1", agent="psychology_support", objective="Provide emotional support.")


def test_reference_info_orders_sections_and_drops_foreign_contacts():
    rag = FakeInfoRag(_answered(
        _claim("Nếu căng thẳng kéo dài, hãy trao đổi với bác sĩ.", "Khi nào nên tìm hỗ trợ", "E2"),
        _claim("Gọi 988 để được hỗ trợ.", "Khi nào nên tìm hỗ trợ", "E2"),
        _claim("Tập thể dục đều đặn có thể giúp giảm căng thẳng.", "Bạn có thể thử"),
        _claim("Liên hệ đường dây nóng.", "Bạn có thể thử", english="Call the hotline."),
    ))
    info = reference_info(rag, "Dạo này công việc làm tôi căng thẳng quá")
    assert [c.section for c in info.claims] == ["Bạn có thể thử", "Khi nào nên tìm hỗ trợ"]
    assert all("988" not in c.text for c in info.claims)
    assert {c.evidence_id for c in info.citations} == {"E1", "E2"}


def test_reference_info_is_none_on_abstention_or_failure():
    abstain = MedicalRAGOutput(status="no_evidence", abstention_reason="no_evidence", generation_model="m")
    assert reference_info(FakeInfoRag(abstain), "tôi buồn") is None
    assert reference_info(FakeInfoRag(error=RuntimeError("ollama down")), "tôi buồn") is None
    only_foreign = _answered(_claim("Gọi 911.", "Bạn có thể thử"))
    assert reference_info(FakeInfoRag(only_foreign), "tôi buồn") is None


def test_ordinary_reply_gets_the_block_and_presenter_renders_it():
    rag = FakeInfoRag(_answered(_claim("Tập thể dục đều đặn có thể giúp giảm căng thẳng.", "Bạn có thể thử")))
    agent = PsychologySupportAgent(provider=FakeProvider(), system_prompt="test", info_rag=rag)
    out = agent.execute(task(), {"user_message": "Dạo này công việc làm tôi căng thẳng quá"})
    assert out.info is not None and rag.calls == ["Dạo này công việc làm tôi căng thẳng quá"]

    class Result:
        psychology_output = out
    block = _psychology_block(Result())
    assert block["info"]["claims"][0]["refs"] == [1]
    assert block["info"]["sources"][0]["title"] == "Stress"


def test_safety_path_never_gets_the_block():
    rag = FakeInfoRag(_answered(_claim("Tập thể dục có thể giúp.", "Bạn có thể thử")))
    agent = PsychologySupportAgent(provider=FakeProvider(), system_prompt="test", info_rag=rag)
    out = agent.execute(task(), {"user_message": "Tôi sẽ tự sát tối nay"})
    assert out.info is None and rag.calls == []


def test_reference_info_drops_diagnoses_and_caps_claims():
    rag = FakeInfoRag(_answered(
        _claim("Bạn có thể đang bị trầm cảm, và nhiều người bị trầm cảm khó tập trung.", "Khi nào nên tìm hỗ trợ"),
        _claim("Nhiều người khó tập trung khi buồn.", "Thông tin thêm", english="You may be depressed."),
        *[_claim(f"Bước tự chăm sóc số {i}.", "Bạn có thể thử") for i in range(7)],
        _claim("Nếu kéo dài hơn hai tuần, hãy gặp chuyên gia.", "Khi nào nên tìm hỗ trợ"),
    ))
    info = reference_info(rag, "Bà tôi mới mất, tôi hay khóc")
    assert all("trầm cảm" not in c.text for c in info.claims)
    assert [c.section for c in info.claims] == ["Bạn có thể thử"] * 3 + ["Khi nào nên tìm hỗ trợ"]
