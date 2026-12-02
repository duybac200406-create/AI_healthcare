import json

from ai_healthcare.agents.psychology_support import PsychologySupportAgent
from tests.unit.test_medical_rag import make_result
from tests.unit.test_psychology_support import FakeProvider, task

PASSAGE = ("Tiếp đất trong những cơn bão cảm xúc bằng cách chậm lại và nhẹ nhàng ấn đôi bàn chân trên sàn nhà. "
           "Sau đó hãy để ý điều bạn có thể thấy và nghe quanh mình.")


class FakeRetriever:
    def __init__(self):
        self.calls = []

    def retrieve(self, query, *, top_k=5, filters=None, score_threshold=None):
        self.calls.append((query, top_k, score_threshold))
        return (make_result(content=PASSAGE),)


def generation(suggestions, question="Bạn muốn thử bài tập này ngay bây giờ không?"):
    return json.dumps({"reflection": "Nghe như công việc đang đè nặng lên bạn suốt mấy tuần nay.",
                       "suggestions": suggestions, "question": question}, ensure_ascii=False)


def test_grounded_reply_keeps_only_suggestions_with_verbatim_quotes():
    good = {"text": "Khi thấy quá tải, bạn thử chậm lại và ấn nhẹ hai bàn chân xuống sàn.",
            "evidence_ids": ["E1"],
            "source_quotes": ["Tiếp đất trong những cơn bão cảm xúc bằng cách chậm lại và nhẹ nhàng ấn đôi bàn chân trên sàn nhà."]}
    invented = {"text": "Bạn nên uống trà hoa cúc mỗi tối.", "evidence_ids": ["E1"],
                "source_quotes": ["Uống trà hoa cúc mỗi tối giúp giảm căng thẳng rất nhiều."]}
    provider, retriever = FakeProvider(output=generation([good, invented])), FakeRetriever()
    agent = PsychologySupportAgent(provider=provider, retriever=retriever)
    out = agent.execute(task(), {"user_message": "Dạo này công việc làm tôi căng thẳng quá"})

    assert out.status == "answered" and out.risk_signal == "none"
    assert (out.suggestions_kept, out.suggestions_dropped) == (1, 1)
    assert "ấn nhẹ hai bàn chân" in out.response_text and "trà hoa cúc" not in out.response_text
    assert out.response_text.endswith("Bạn muốn thử bài tập này ngay bây giờ không?")
    assert [c.evidence_id for c in out.citations] == ["E1"]
    system, user, schema, _ = provider.calls[0]
    assert "Grounded coping suggestions" in system and "suggestions" in json.dumps(schema)
    assert json.loads(user)["retrieved_evidence"][0]["content"] == PASSAGE
    assert retriever.calls[0][1:] == (6, 0.50)


def test_us_crisis_numbers_never_reach_the_user():
    bad = {"text": "Gọi 988 nếu cần.", "evidence_ids": ["E1"],
           "source_quotes": ["Sau đó hãy để ý điều bạn có thể thấy và nghe quanh mình."]}
    agent = PsychologySupportAgent(provider=FakeProvider(output=generation([bad], question="Gọi 911 nhé?")),
                                   retriever=FakeRetriever())
    out = agent.execute(task(), {"user_message": "Tôi thấy bồn chồn"})
    assert out.suggestions_kept == 0 and "988" not in out.response_text and "911" not in out.response_text


def test_crisis_message_never_reaches_retrieval():
    provider, retriever = FakeProvider(output=generation([])), FakeRetriever()
    agent = PsychologySupportAgent(provider=provider, retriever=retriever)
    out = agent.execute(task(), {"user_message": "Tôi muốn tự tử ngay tối nay"})
    assert out.status in {"urgent_help", "safety_check"}
    assert retriever.calls == [] and provider.calls == []


def test_without_retriever_the_v2_path_is_unchanged():
    provider = FakeProvider()
    out = PsychologySupportAgent(provider=provider).execute(task(), {"user_message": "Tôi hơi buồn"})
    assert out.citations == () and out.suggestions_kept == 0
    assert "PsychologyGeneration JSON Schema" in provider.calls[0][0]
    assert "Grounded coping suggestions" not in provider.calls[0][0]


def test_numbers_not_in_the_quotes_drop_the_suggestion():
    invented = {"text": "Hít vào 4 giây, giữ 4 giây rồi thở ra 6 giây.", "evidence_ids": ["E1"],
                "source_quotes": ["Sau đó hãy để ý điều bạn có thể thấy và nghe quanh mình."]}
    agent = PsychologySupportAgent(provider=FakeProvider(output=generation([invented])), retriever=FakeRetriever())
    out = agent.execute(task(), {"user_message": "Tôi thấy hồi hộp quá"})
    assert out.suggestions_kept == 0 and out.suggestions_dropped == 1
