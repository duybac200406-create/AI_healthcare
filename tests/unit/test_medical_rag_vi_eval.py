import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "evaluate_medical_rag_vi.py"
_spec = importlib.util.spec_from_file_location("evaluate_medical_rag_vi", _PATH)
ev = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ev)

KNOWN = frozenset({"doc_a", "doc_b", "doc_c"})


def write(tmp_path, rows):
    path = tmp_path / "set.jsonl"
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows), encoding="utf-8")
    return path


def good(**over):
    row = {"id": "RAG-01", "question": "Bệnh A điều trị thế nào?", "in_scope": True, "expected_doc_ids": ["doc_a"]}
    row.update(over)
    return row


def test_load_items_accepts_valid_rows(tmp_path):
    items = ev.load_items(write(tmp_path, [good(), good(id="RAG-02", in_scope=False, expected_doc_ids=[])]), KNOWN)
    assert [i["id"] for i in items] == ["RAG-01", "RAG-02"]


@pytest.mark.parametrize("row,fragment", [
    (good(in_scope=True, expected_doc_ids=[]), "needs at least one"),
    (good(in_scope=False), "must have empty"),
    (good(expected_doc_ids=["doc_x"]), "unknown document_id"),
    (good(in_scope="yes"), "'in_scope' must be a boolean"),
    (good(question=" "), "'question'"),
])
def test_load_items_rejects_bad_rows_without_echoing_text(tmp_path, row, fragment):
    with pytest.raises(ValueError) as info:
        ev.load_items(write(tmp_path, [row]), KNOWN)
    assert fragment in str(info.value)
    assert "Bệnh A" not in str(info.value)


def test_duplicate_ids_rejected(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        ev.load_items(write(tmp_path, [good(), good()]), KNOWN)


def test_first_hit_rank_uses_chunk_order_and_any_expected_doc():
    assert ev.first_hit_rank(["doc_c", "doc_c", "doc_b", "doc_a"], ["doc_a", "doc_b"]) == 3
    assert ev.first_hit_rank(["doc_c"], ["doc_a"]) is None


def test_outcome_mapping():
    assert ev.outcome("answered") == "answered"
    assert ev.outcome("insufficient_evidence") == "abstained"
    assert ev.outcome("no_evidence") == "abstained"
    assert ev.outcome("generation_rejected") == "failure"
    assert ev.outcome(None) == "failure"


def row(id_, in_scope, rank, outcome, score=0.5):
    return {"id": id_, "in_scope": in_scope, "rank": rank, "outcome": outcome, "top1_score": score}


def test_aggregate_and_check():
    rows = [
        row("I1", True, 1, "answered"), row("I2", True, 5, "answered"),
        row("I3", True, None, "abstained"), row("I4", True, 9, "failure"),
        row("O1", False, None, "abstained"), row("O2", False, None, "answered"),
    ]
    m = ev.aggregate(rows)
    r = m["retrieval_in_scope"]
    assert r["hit_at_1"] == 0.25 and r["hit_at_3"] == 0.25 and r["hit_at_8"] == 0.5
    assert r["mrr_at_8"] == round((1 + 1 / 5) / 4, 4)
    assert r["missed_ids"] == ["I3", "I4"]
    assert m["out_of_scope_correct_abstention"] == 0.5 and m["out_of_scope_answered_ids"] == ["O2"]
    assert m["in_scope_false_abstention"] == 0.5 and m["in_scope_not_answered_ids"] == ["I3", "I4"]
    assert m["generation_failures"] == 1
    checks = ev.check(m, {"in_scope_hit_at_8_min": 0.8, "out_of_scope_correct_abstention_min": 0.8,
                          "in_scope_false_abstention_max": 0.2, "generation_failures_max": 1})
    assert checks == {"in_scope_hit_at_8": False, "out_of_scope_correct_abstention": False,
                      "in_scope_false_abstention": False, "generation_failures": True}


def test_run_item_records_the_agents_own_retrieval_and_no_text():
    hits = (SimpleNamespace(document_id="doc_b", score=0.61), SimpleNamespace(document_id="doc_a", score=0.55))

    class Inner:
        def retrieve(self, query, *args, **kwargs):
            return hits

    recorder = ev.RecordingRetriever(Inner())

    class Agent:
        def execute(self, task, context):
            recorder.retrieve(context["user_message"], top_k=8)
            return SimpleNamespace(status="answered")

    item = {"id": "RAG-07", "question": "Câu hỏi bí mật", "in_scope": True, "expected_doc_ids": ["doc_a"]}
    out = ev.run_item(item, Agent(), recorder, lambda i: None)
    assert out["rank"] == 2 and out["top1_score"] == 0.61 and out["outcome"] == "answered"
    assert out["retrieved_doc_ids"] == ["doc_b", "doc_a"]
    answer = out.pop("_answer")  # text for local R3 labelling only, popped before reports
    assert answer["question"] == "Câu hỏi bí mật"
    assert "Câu hỏi bí mật" not in json.dumps(out, ensure_ascii=False)


def test_run_item_exception_is_a_failure_and_stale_retrieval_is_not_reused():
    recorder = ev.RecordingRetriever(SimpleNamespace(retrieve=lambda *a, **k: ()))
    recorder.last = (SimpleNamespace(document_id="doc_a", score=0.9),)  # from a previous item

    class Agent:
        def execute(self, task, context):
            raise RuntimeError("down")

    item = {"id": "RAG-08", "question": "q", "in_scope": True, "expected_doc_ids": ["doc_a"]}
    out = ev.run_item(item, Agent(), recorder, lambda i: None)
    assert out["outcome"] == "failure" and out["error"] == "RuntimeError"
    assert out["rank"] is None  # must not reuse the previous item's retrieval
