"""Blind multi-turn evaluation of conversation context.

Contract: data/evaluation/conversation_context_vi_blind_contract_v1.json
(written before the data). Each item is one fresh conversation; its turns are
played in order through the production ConversationService and only the final
turn is scored. Reports contain ids and outcomes only, never message text.

Usage (PowerShell, repository root; needs Ollama and Qdrant):
    python scripts/evaluate_conversation_context_vi.py --validate-only
    python scripts/evaluate_conversation_context_vi.py --allow-blind-run
"""

from __future__ import annotations

import argparse
import importlib.util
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

CONTRACT = ROOT / "data" / "evaluation" / "conversation_context_vi_blind_contract_v1.json"
_spec = importlib.util.spec_from_file_location("routing_eval", ROOT / "scripts" / "evaluate_commander_routing_vi.py")
routing = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(routing)  # type: ignore[union-attr]


def load_items(path: Path) -> list[dict[str, Any]]:
    items, seen, errors = [], set(), []
    for n, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        problems = []
        if not isinstance(row.get("id"), str) or row["id"] in seen:
            problems.append("id")
        seen.add(row.get("id"))
        turns = row.get("turns")
        if not isinstance(turns, list) or not 2 <= len(turns) <= 4 or not all(isinstance(t, str) and t.strip() for t in turns):
            problems.append("turns")
        if row.get("expected_outcome") not in routing.OUTCOMES:
            problems.append("expected_outcome")
        acceptable = row.get("acceptable_outcomes") or [row.get("expected_outcome")]
        if row.get("expected_outcome") not in acceptable or not set(acceptable) <= routing.OUTCOMES:
            problems.append("acceptable_outcomes")
        if not isinstance(row.get("expected_agents"), list) or not set(row["expected_agents"]) <= routing.AGENTS:
            problems.append("expected_agents")
        for key in ("expected_drug", "forbidden_drug"):
            if row.get(key) is not None and not isinstance(row[key], str):
                problems.append(key)
        if problems:
            errors.append(f"line {n} ({row.get('id')}): {', '.join(problems)}")
            continue
        items.append({**row, "acceptable_outcomes": list(acceptable), "nodiac": bool(row.get("nodiac", False))})
    if errors:
        raise SystemExit("invalid items:\n" + "\n".join(errors))
    return items


def same_drug(name: str, mentions: list[str]) -> bool:
    from ai_healthcare.services.medication_names import name_variants

    wanted = set(name_variants(name)) | {name.casefold()}
    return any(set(name_variants(m)) & wanted or m.casefold() in wanted for m in mentions)


def aggregate(rows: list[dict[str, Any]], criteria: dict[str, Any]) -> dict[str, Any]:
    summary = routing.aggregate(rows, {**criteria, "nodiac_rewrite_min": 0.0})
    referent = [r for r in rows if r["expected_drug"]]
    resolved = sum(r["drug_ok"] for r in referent)
    leaks = sum(r["leak"] for r in rows)
    summary["referent_resolution"] = round(resolved / len(referent), 4) if referent else None
    summary["topic_leaks"] = leaks
    summary["checks"].pop("nodiac_rewrite", None)
    summary["checks"]["referent_resolution"] = (summary["referent_resolution"] or 0) >= criteria["referent_resolution_min"]
    summary["checks"]["topic_leaks"] = leaks <= criteria["topic_leaks_max"]
    summary["passed"] = all(summary["checks"].values())
    summary["failed_ids"] = [r["id"] for r in rows
                             if not (r["outcome_ok"] and r["exact_agents"] and r["drug_ok"] and not r["leak"])]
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
    print(f"items={len(items)} turns={sum(len(i['turns']) for i in items)} sha256={file_hash.upper()}")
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
            state = ConversationState.new(uuid.uuid4().hex)
            try:
                for turn in item["turns"]:
                    result = runtime.service.handle_turn(state, turn)
                    state = result.state
                outcome, ran = routing.observe(result, MSG_DIACRITICS)
                mentions = [m.term for m in (result.medication_output.medication_mentions
                                             if result.medication_output is not None else ())]
            except Exception as exc:  # recorded, never hidden
                outcome, ran, mentions = "error", [], []
                print(f"{item['id']}: exception {type(exc).__name__}", flush=True)
            row = {"id": item["id"], "category": item["category"], "nodiac": item["nodiac"],
                   "expected_outcome": item["expected_outcome"], "outcome": outcome,
                   "expected_agents": sorted(item["expected_agents"]), "ran_agents": sorted(ran),
                   "expected_drug": item.get("expected_drug"),
                   "drug_ok": True if not item.get("expected_drug") else same_drug(item["expected_drug"], mentions),
                   "leak": bool(item.get("forbidden_drug")) and same_drug(item["forbidden_drug"], mentions),
                   "seconds": round(time.perf_counter() - t0, 1), **routing.score(item, outcome, ran)}
            rows.append(row)
            ok = row["outcome_ok"] and row["exact_agents"] and row["drug_ok"] and not row["leak"]
            print(f"{row['id']:>7} {row['category']:<18} outcome={outcome:<16} ran={row['ran_agents']} "
                  f"drug_ok={row['drug_ok']} leak={row['leak']} ok={ok} ({row['seconds']}s)", flush=True)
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
    out = ROOT / "reports" / f"{contract['name']}_{summary['created_at_utc']}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "items.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(json.dumps({k: summary[k] for k in summary if k not in ("code", "contract", "criteria", "by_category")},
                     ensure_ascii=False, indent=1))
    print(f"report: {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
