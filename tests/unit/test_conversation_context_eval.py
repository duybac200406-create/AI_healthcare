import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "context_eval", Path(__file__).resolve().parents[2] / "scripts" / "evaluate_conversation_context_vi.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)

CRITERIA = {"no_extra_agents_min": 0.95, "exact_agents_min": 0.8, "outcome_accuracy_min": 0.8,
            "referent_resolution_min": 0.8, "topic_leaks_max": 1, "errors_max": 1}


def row(**kw):
    base = {"id": "x", "category": "c", "nodiac": False, "expected_outcome": "answer", "outcome": "answer",
            "outcome_ok": True, "no_extra_agents": True, "exact_agents": True, "expected_drug": None,
            "drug_ok": True, "leak": False}
    return {**base, **kw}


def test_same_drug_uses_inn_us_synonyms():
    assert ev.same_drug("paracetamol", ["acetaminophen"])
    assert ev.same_drug("Metformin", ["metformin"])
    assert not ev.same_drug("ibuprofen", ["acetaminophen"])


def test_referent_failures_and_leaks_fail_the_run():
    rows = [row(id="a", expected_drug="metformin", drug_ok=False), row(id="b", leak=True), row(id="c", leak=True)]
    summary = ev.aggregate(rows, CRITERIA)
    assert summary["referent_resolution"] == 0.0 and summary["topic_leaks"] == 2
    assert not summary["checks"]["referent_resolution"] and not summary["checks"]["topic_leaks"]
    assert summary["failed_ids"] == ["a", "b", "c"]
