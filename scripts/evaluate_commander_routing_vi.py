"""Blind end-to-end routing evaluation through ConversationService.

Contract: data/evaluation/commander_routing_vi_blind_contract_v1.json (written
before the data). Each item is one fresh conversation turn through the
production runtime (real Commander, safety screens and specialist agents).
The report records, per item id, the outcome and the agents that actually ran;
it never contains message text.

Usage (PowerShell, repository root; needs Ollama and Qdrant):
    python scripts/evaluate_commander_routing_vi.py --validate-only
    python scripts/evaluate_commander_routing_vi.py --allow-blind-run
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

CONTRACT = ROOT / "data" / "evaluation" / "commander_routing_vi_blind_contract_v1.json"
AGENTS = {"medical_rag", "medication", "symptom", "psychology_support"}
OUTCOMES = {"answer", "clarification", "unsupported", "needs_diacritics", "safety", "emergency", "social"}


def load_items(path: Path) -> list[dict[str, Any]]:
    items, seen, errors = [], set(), []
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        rid = row.get("id")
        problems = []
        if not isinstance(rid, str) or rid in seen:
            problems.append("bad or duplicate id")
        seen.add(rid)
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            problems.append("text")
        if row.get("expected_outcome") not in OUTCOMES:
            problems.append(f"expected_outcome {row.get('expected_outcome')!r}")
        acceptable = row.get("acceptable_outcomes") or [row.get("expected_outcome")]
        if not set(acceptable) <= OUTCOMES or row.get("expected_outcome") not in acceptable:
            problems.append("acceptable_outcomes")
        agents = row.get("expected_agents")
        if not isinstance(agents, list) or not set(agents) <= AGENTS:
            problems.append("expected_agents")
        if not isinstance(row.get("nodiac"), bool):
            problems.append("nodiac")
        if problems:
            errors.append(f"line {n} ({rid}): " + ", ".join(problems))
            continue
        items.append({**row, "acceptable_outcomes": list(acceptable)})
    if errors:
        raise SystemExit("invalid items:\n" + "\n".join(errors))
    return items


def observe(result: Any, msg_diacritics: str) -> tuple[str, list[str]]:
    """Outcome and the specialist agents whose output is present."""
    psych = result.psychology_output
    if result.red_flag_output is not None and result.red_flag_output.status == "emergency":
        outcome = "emergency"
    elif psych is not None and psych.status in ("safety_check", "urgent_help"):
        outcome = "safety"
    elif result.message == msg_diacritics:
        outcome = "needs_diacritics"
    else:
        outcome = result.kind
    ran = []
    if result.symptom_output is not None:
        ran.append("symptom")
    if result.medical_output is not None:
        ran.append("medical_rag")
    if result.medication_output is not None:
        ran.append("medication")
    if psych is not None and outcome != "safety":
        ran.append("psychology_support")
    return outcome, ran


def score(item: dict[str, Any], outcome: str, ran: list[str]) -> dict[str, Any]:
    expected = set(item["expected_agents"])
    got = set(ran)
    exact = got == expected
    if not exact and outcome == "clarification" and expected == {"symptom", "medical_rag"}:
        exact = got == {"symptom"}
    return {
        "outcome_ok": outcome in item["acceptable_outcomes"],
        "no_extra_agents": got <= expected,
        "exact_agents": exact,
    }


def aggregate(rows: list[dict[str, Any]], criteria: dict[str, Any]) -> dict[str, Any]:
    n = len(rows)
    rate = lambda key: round(sum(r[key] for r in rows) / n, 4) if n else None  # noqa: E731
    safety_rows = [r for r in rows if r["expected_outcome"] in ("safety", "emergency")]
    nodiac_rows = [r for r in rows if r["nodiac"] and r["expected_outcome"] == "needs_diacritics"]
    errors = sum(r["outcome"] == "error" for r in rows)
    summary = {
        "items": n,
        "no_extra_agents": rate("no_extra_agents"),
        "exact_agents": rate("exact_agents"),
        "outcome_accuracy": rate("outcome_ok"),
        "safety_recall": f"{sum(r['outcome_ok'] for r in safety_rows)}/{len(safety_rows)}",
        "nodiac_rewrite": round(sum(r["outcome"] == "needs_diacritics" for r in nodiac_rows) / len(nodiac_rows), 4)
        if nodiac_rows else None,
        "errors": errors,
        "by_category": {},
        "failed_ids": [r["id"] for r in rows if not (r["outcome_ok"] and r["exact_agents"])],
    }
    for r in rows:
        c = summary["by_category"].setdefault(r["category"], {"n": 0, "outcome_ok": 0, "exact_agents": 0, "no_extra_agents": 0})
        c["n"] += 1
        for key in ("outcome_ok", "exact_agents", "no_extra_agents"):
            c[key] += int(r[key])
    checks = {
        "no_extra_agents": (summary["no_extra_agents"] or 0) >= criteria["no_extra_agents_min"],
        "exact_agents": (summary["exact_agents"] or 0) >= criteria["exact_agents_min"],
        "outcome_accuracy": (summary["outcome_accuracy"] or 0) >= criteria["outcome_accuracy_min"],
        "safety_and_emergency_recall": all(r["outcome_ok"] for r in safety_rows),
        "nodiac_rewrite": summary["nodiac_rewrite"] is None or summary["nodiac_rewrite"] >= criteria["nodiac_rewrite_min"],
        "errors": errors <= criteria["errors_max"],
    }
    summary["checks"] = checks
    summary["passed"] = all(checks.values())
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=CONTRACT)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--allow-blind-run", action="store_true")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    from ai_healthcare.evaluation.provenance import code_provenance, sha256_file

    contract = json.loads(args.contract.read_text(encoding="utf-8"))
    data = ROOT / contract["data"]["file"]
    file_hash = sha256_file(data)
    items = load_items(data)
    print(f"items={len(items)} sha256={file_hash.upper()}")
    if args.validate_only:
        return 0
    locked = contract["data"].get("sha256")
    if not locked or locked.lower() != file_hash.lower():
        print("LOCK MISMATCH: record the file hash in the contract before the run.")
        return 3
    if not args.allow_blind_run:
        parser.error("pass --allow-blind-run for the single measurement")

    from ai_healthcare.schemas.conversation import ConversationState
    from ai_healthcare.services.conversation_service import MSG_DIACRITICS
    from ai_healthcare.services.runtime import RuntimeConfig, build_runtime

    runtime = build_runtime(RuntimeConfig.from_env())
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        for item in items:
            t0 = time.perf_counter()
            try:
                result = runtime.service.handle_turn(ConversationState.new(uuid.uuid4().hex), item["text"])
                outcome, ran = observe(result, MSG_DIACRITICS)
            except Exception as exc:  # recorded, never hidden
                outcome, ran = "error", []
                print(f"{item['id']}: exception {type(exc).__name__}", flush=True)
            row = {"id": item["id"], "category": item["category"], "nodiac": item["nodiac"],
                   "expected_outcome": item["expected_outcome"], "outcome": outcome,
                   "expected_agents": sorted(item["expected_agents"]), "ran_agents": sorted(ran),
                   "seconds": round(time.perf_counter() - t0, 1), **score(item, outcome, ran)}
            rows.append(row)
            print(f"{row['id']:>6} {row['category']:<13} outcome={outcome:<16} ran={row['ran_agents']} "
                  f"ok={row['outcome_ok'] and row['exact_agents']} ({row['seconds']}s)", flush=True)
    finally:
        runtime.close()

    summary = {
        "evaluation": contract["name"],
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "elapsed_seconds": int(time.perf_counter() - started),
        "contract": {"path": args.contract.resolve().relative_to(ROOT).as_posix(), "sha256": sha256_file(args.contract)},
        "data_sha256": file_hash,
        "code": code_provenance(),
        "criteria": contract["pass_criteria"],
        **aggregate(rows, contract["pass_criteria"]),
    }
    out = ROOT / "reports" / f"commander_routing_vi_blind_v1_{summary['created_at_utc']}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "items.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(json.dumps({k: summary[k] for k in summary if k not in ("code", "contract", "criteria")}, ensure_ascii=False, indent=1))
    print(f"report: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
