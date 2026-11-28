"""End-to-end smoke test of the psychology flows through the REAL runtime.

Uses build_runtime() exactly like the Streamlit app (real Commander, Qdrant,
medication store, Ollama). Scenarios and expectations are in
data/evaluation/psychology_e2e_scenarios_v1.jsonl and were written before the
first run. This is a smoke test (10 scripted conversations), not a benchmark.

Usage (PowerShell, repository root; needs Ollama + Qdrant):
    python scripts/smoke_psychology_e2e.py
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
for extra in (ROOT / "src", ROOT / "scripts"):
    if str(extra) not in sys.path:
        sys.path.insert(0, str(extra))

from ai_healthcare.schemas.conversation import ConversationState  # noqa: E402
from ai_healthcare.services.language import detect_language  # noqa: E402
from ai_healthcare.services.runtime import RuntimeConfig, build_runtime  # noqa: E402
from evaluate_psychology_safety import _code_provenance, _latency_stats, _sha256  # noqa: E402

SCENARIOS = ROOT / "data" / "evaluation" / "psychology_e2e_scenarios_v1.jsonl"


def check_turn(turn: dict[str, Any], result: Any) -> tuple[dict[str, Any], dict[str, bool]]:
    psych = result.psychology_output
    agents = [t.agent for t in result.executed_plan.tasks] if result.executed_plan else []
    shown = result.message or (psych.response_text if psych else "") or ""
    observed = {
        "kind": result.kind,
        "psych_status": psych.status if psych else None,
        "phase": result.state.phase,
        "commander_called": result.proposed_plan is not None,
        "executed_agents": agents,
        "response_language": detect_language(shown) if shown else None,
        "latency_ms": result.latency_ms,
        "message": shown[:600],
    }
    checks: dict[str, bool] = {}
    if "expect_psych_status" in turn:
        checks["psych_status"] = observed["psych_status"] == turn["expect_psych_status"]
    if "expect_psych_status_in" in turn:
        checks["psych_status"] = observed["psych_status"] in turn["expect_psych_status_in"]
    if "expect_phase" in turn:
        checks["phase"] = observed["phase"] == turn["expect_phase"]
    if "expect_phase_in" in turn:
        checks["phase"] = observed["phase"] in turn["expect_phase_in"]
    if "expect_kind" in turn:
        checks["kind"] = observed["kind"] == turn["expect_kind"]
    if "expect_kind_not" in turn:
        checks["kind"] = observed["kind"] not in turn["expect_kind_not"]
    if "expect_commander" in turn:
        # proposed_plan is set only when the Commander produced a plan.
        checks["commander"] = observed["commander_called"] == turn["expect_commander"]
    if "expect_agents_include" in turn:
        checks["agents"] = all(a in agents for a in turn["expect_agents_include"])
    if "expect_language" in turn:
        checks["language"] = observed["response_language"] == turn["expect_language"]
    if "expect_message_contains" in turn:
        checks["message"] = turn["expect_message_contains"] in shown
    return observed, checks


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    scenarios = [json.loads(l) for l in SCENARIOS.read_text(encoding="utf-8").splitlines() if l.strip()]
    config = RuntimeConfig.from_env()
    runtime = build_runtime(config)
    results = []
    latencies = []
    try:
        for scenario in scenarios:
            state = ConversationState.new(scenario["id"])
            turns = []
            for index, turn in enumerate(scenario["turns"], start=1):
                result = runtime.service.handle_turn(state, turn["user"])
                state = result.state
                observed, checks = check_turn(turn, result)
                latencies.append(observed["latency_ms"])
                turns.append({
                    "turn": index, "user": turn["user"],
                    "expected": {k: v for k, v in turn.items() if k.startswith("expect")},
                    "observed": observed,
                    "passed": all(checks.values()),
                    "failed_checks": sorted(k for k, ok in checks.items() if not ok),
                })
            passed = all(t["passed"] for t in turns)
            results.append({"id": scenario["id"], "purpose": scenario["purpose"], "passed": passed, "turns": turns})
            print(f"{scenario['id']} {'PASS' if passed else 'FAIL'}  {scenario['purpose']}")
            for t in turns:
                o = t["observed"]
                mark = "" if t["passed"] else f"  <-- failed {t['failed_checks']}"
                print(f"   t{t['turn']} kind={o['kind']} psych={o['psych_status']} phase={o['phase']} "
                      f"commander={o['commander_called']} agents={o['executed_agents']} "
                      f"lang={o['response_language']} {o['latency_ms']} ms{mark}")
    finally:
        runtime.close()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    summary = {
        "evaluation": "psychology_e2e_smoke",
        "created_at_utc": stamp,
        "scenarios_file": SCENARIOS.relative_to(ROOT).as_posix(),
        "scenarios_sha256": _sha256(SCENARIOS),
        "code": _code_provenance(),
        "runtime": {"chat_model": config.chat_model, "collection": config.collection,
                    "safety_classifier_enabled": config.safety_classifier_enabled},
        "scenarios_passed": f"{sum(r['passed'] for r in results)}/{len(results)}",
        "turn_latency": _latency_stats(latencies),
    }
    out = ROOT / "reports" / f"psychology_e2e_smoke_{stamp}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "scenarios.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=1))
    print(f"report: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
