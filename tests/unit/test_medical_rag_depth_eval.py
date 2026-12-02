import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "depth_eval", Path(__file__).resolve().parents[2] / "scripts" / "evaluate_medical_rag_depth.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

CRITERIA = {"in_scope_answered_min": 0.85, "out_of_scope_abstained_min": 0.9,
            "mean_claims_per_in_scope_answer_min": 6.0, "latency_p50_max_seconds": 75}


def row(**kw):
    base = {"id": "x", "kind": "condition", "in_scope": True, "status": "answered", "claims": 8, "sections": 3,
            "topic_retrieved": True, "seconds": 40}
    return {**base, **kw}


def test_summary_and_automatic_checks():
    rows = [row(id="a"), row(id="b", status="insufficient_evidence", claims=0),
            row(id="c", in_scope=False, kind="out_of_scope", status="insufficient_evidence", claims=0)]
    s = ev.summarise(rows, CRITERIA)
    assert s["in_scope_answered"] == 0.5 and s["false_abstention_ids"] == ["b"]
    assert s["out_of_scope_abstained"] == 1.0 and s["mean_claims_per_in_scope_answer"] == 8
    assert not s["checks_automatic"]["in_scope_answered"] and s["checks_automatic"]["mean_claims"]
