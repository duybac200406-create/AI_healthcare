import importlib.util
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "scripts" / "tune_medical_rag_retrieval.py"
_spec = importlib.util.spec_from_file_location("tune_rag", _PATH)
tune = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tune)


def row(id_, in_scope, **modes):
    base = {"id": id_, "in_scope": in_scope}
    for m in tune.MODES:
        rank, top1 = modes.get(m, (None, 0.5))
        base[m] = {"rank": rank, "top1": top1, "docs": []}
    return base


def test_choose_mode_prefers_hit8_then_hit1_then_fewer_llm_calls():
    same = {"hit_at_8": 0.8, "hit_at_1": 0.6}
    assert tune.choose_mode({"original": same, "english": same, "both": same}) == "original"
    assert tune.choose_mode({"original": same, "english": {"hit_at_8": 0.9, "hit_at_1": 0.5},
                             "both": {"hit_at_8": 0.9, "hit_at_1": 0.7}}) == "both"


def test_threshold_keeps_at_least_90_percent_of_hits():
    rows = [row(f"I{i}", True, english=(1, 0.50 + i / 100)) for i in range(10)]  # 0.50..0.59
    rows += [row("O1", False, english=(None, 0.45)), row("M1", True, english=(None, 0.40))]
    table = tune.threshold_sweep(rows, "english")
    x = tune.choose_threshold(table)
    assert x == 0.51  # 9/10 hits keep top1 >= 0.51; 0.52 keeps only 8/10
    at = next(r for r in table if r["x"] == x)
    assert at["out_of_scope_rejected"] == 1.0 and at["in_scope_misses_rejected"] == 1.0


def test_mode_metrics_counts_misses():
    rows = [row("I1", True, original=(1, 0.6)), row("I2", True, original=(None, 0.4)), row("O1", False)]
    m = tune.mode_metrics(rows, "original")
    assert m["hit_at_1"] == 0.5 and m["missed_ids"] == ["I2"]
