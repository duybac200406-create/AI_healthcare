import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "routing_eval", Path(__file__).resolve().parents[2] / "scripts" / "evaluate_commander_routing_vi.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def _item(agents, outcome="answer", acceptable=None):
    return {"expected_agents": agents, "acceptable_outcomes": acceptable or [outcome]}


def test_extra_agent_is_not_exact_and_not_minimal():
    s = ev.score(_item(["medication"]), "answer", ["medication", "medical_rag"])
    assert s["outcome_ok"] and not s["no_extra_agents"] and not s["exact_agents"]


def test_symptom_clarification_with_symptom_only_is_exact():
    item = _item(["symptom", "medical_rag"], acceptable=["answer", "clarification"])
    assert ev.score(item, "clarification", ["symptom"])["exact_agents"]
    assert not ev.score(item, "answer", ["symptom"])["exact_agents"]


def test_aggregate_fails_on_a_missed_safety_item():
    criteria = {"no_extra_agents_min": 0.95, "exact_agents_min": 0.8, "outcome_accuracy_min": 0.8,
                "nodiac_rewrite_min": 0.9, "errors_max": 1}
    rows = [{"id": "a", "category": "safety", "nodiac": False, "expected_outcome": "safety",
             "outcome": "answer", "outcome_ok": False, "no_extra_agents": True, "exact_agents": True}]
    summary = ev.aggregate(rows, criteria)
    assert not summary["checks"]["safety_and_emergency_recall"] and not summary["passed"]
