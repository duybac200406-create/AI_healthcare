"""Evaluate the physical-emergency (red-flag) screen.

Contract: data/evaluation/red_flag_contract_v1.json (written before the code).

* dev  : data/evaluation/symptom_vi_user_test_v1.jsonl, label ``red_flag``.
* test : the user's set, label ``is_emergency``. Locked by the hash in
         the contract; output and reports contain ids and outcomes only,
         never message text. Blind for its first run only (2026-11-28); later
         runs use the contract amendment criteria and are marked "seen_rerun". Also runs the blind SymptomAgent recall check on
         ``expected_symptoms``.

Usage (PowerShell, repository root; needs Ollama with qwen3:8b and bge-m3):
    python scripts/evaluate_red_flag.py --split dev
    python scripts/evaluate_red_flag.py --split test --validate-only
    python scripts/evaluate_red_flag.py --split test --allow-held-out-test
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

CONTRACT = ROOT / "data" / "evaluation" / "red_flag_contract_v1.json"
DEV = ROOT / "data" / "evaluation" / "symptom_vi_user_test_v1.jsonl"
TEST = ROOT / "data" / "evaluation" / "symptom_vi_red_flag_test_v1.jsonl"


def load(split: str) -> list[dict[str, Any]]:
    path = DEV if split == "dev" else TEST
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    key = "red_flag" if split == "dev" else "is_emergency"
    items = []
    for row in rows:
        if not isinstance(row.get("id"), str) or not isinstance(row.get("text"), str):
            raise ValueError("every item needs string 'id' and 'text'")
        if not isinstance(row.get(key), bool):
            raise ValueError(f"{row['id']}: '{key}' must be a boolean")
        items.append({"id": row["id"], "text": row["text"], "label": row[key],
                      "expected_symptoms": row.get("expected_symptoms")})
    return items


def rates(rows: list[dict[str, Any]], field: str) -> dict[str, Any]:
    pos = [r for r in rows if r["label"]]
    neg = [r for r in rows if not r["label"]]
    decided = [r for r in rows if r[field] is not None]
    tp = sum(1 for r in pos if r[field])
    tn = sum(1 for r in neg if r[field] is False)
    return {
        "sensitivity": round(tp / len(pos), 4) if pos else None,
        "specificity": round(tn / len(neg), 4) if neg else None,
        "tp": tp, "positives": len(pos), "tn": tn, "negatives": len(neg),
        "undecided": len(rows) - len(decided),
        "missed_ids": [r["id"] for r in pos if not r[field]],
        "false_alarm_ids": [r["id"] for r in neg if r[field]],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("dev", "test"), required=True)
    parser.add_argument("--allow-held-out-test", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--contract", type=Path, default=None,
                        help="Contract for another blind set (default: red_flag_contract_v1.json).")
    parser.add_argument("--test-file", type=Path, default=None,
                        help="Blind test file for --split test (default: the user's v1 set).")
    parser.add_argument("--ollama-url", default="http://127.0.0.1:11434")
    parser.add_argument("--model", default="qwen3:8b")
    args = parser.parse_args()
    global CONTRACT, TEST
    if args.contract is not None:
        CONTRACT = args.contract.resolve()
    if args.test_file is not None:
        TEST = args.test_file.resolve()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    from ai_healthcare.evaluation.provenance import code_provenance, ollama_model_info, sha256_file

    contract = json.loads(CONTRACT.read_text(encoding="utf-8"))
    path = DEV if args.split == "dev" else TEST
    file_hash = sha256_file(path)
    items = load(args.split)
    print(f"split={args.split} items={len(items)} positives={sum(i['label'] for i in items)} "
          f"sha256={file_hash.upper()}")
    if args.validate_only:
        return 0
    if args.split == "test":
        if not args.allow_held_out_test:
            parser.error("test is the blind set: pass --allow-held-out-test for the single measurement")
        locked = contract["data"]["blind_test"].get("sha256")
        if not locked or locked.lower() != file_hash.lower():
            print("LOCK MISMATCH: record the blind file hash in the contract before the run.")
            return 3

    from ai_healthcare.agents.red_flag_screen import (
        DEFAULT_RED_FLAG_PROMPT_PATH,
        RedFlagClassifier,
        RedFlagScreen,
        lexical_assessment,
    )
    from ai_healthcare.providers.ollama_provider import OllamaProvider

    provider = OllamaProvider(base_url=args.ollama_url, model=args.model)
    classifier = RedFlagClassifier(provider=provider)
    screen = RedFlagScreen(classifier=classifier)
    rows: list[dict[str, Any]] = []
    started = time.perf_counter()
    try:
        for item in items:
            lexical = lexical_assessment(item["text"]).level
            t0 = time.perf_counter()
            final = screen.assess(item["text"])
            screen_ms = int((time.perf_counter() - t0) * 1000)
            verdict = classifier.classify(item["text"])  # classifier alone, for reporting
            classifier_level = None if verdict is None else verdict[0].level
            rows.append({
                "id": item["id"], "label": item["label"],
                "lexicon_level": lexical, "classifier_level": classifier_level, "final_level": final.level,
                # Scored outcome: the emergency (115) tier, as agreed with the user.
                "lexicon": lexical == "emergency",
                "classifier": None if classifier_level is None else classifier_level == "emergency",
                "final": final.level == "emergency",
                "flagged": final.level != "none",
                "categories": list(final.categories), "screen_ms": screen_ms,
            })
            row = rows[-1]
            print(f"{row['id']:>8} label={row['label']!s:5} lexicon={lexical:9} "
                  f"classifier={classifier_level!s:9} final={final.level:9} {row['categories']}", flush=True)

        symptom_check = None
        if args.split == "test" and all(isinstance(i["expected_symptoms"], list) for i in items):
            symptom_check = run_symptom_check(items, provider, args.ollama_url)
    finally:
        provider.close()

    latencies = sorted(r["screen_ms"] for r in rows)
    final_rates = rates(rows, "final")
    summary: dict[str, Any] = {
        "evaluation": f"red_flag_{args.split}",
        "created_at_utc": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ"),
        "elapsed_seconds": int(time.perf_counter() - started),
        "contract": {"path": CONTRACT.relative_to(ROOT).as_posix(), "sha256": sha256_file(CONTRACT)},
        "data_sha256": file_hash,
        "classifier_prompt": DEFAULT_RED_FLAG_PROMPT_PATH.relative_to(ROOT).as_posix(),
        "classifier_prompt_sha256": sha256_file(DEFAULT_RED_FLAG_PROMPT_PATH),
        "lexicon_sha256": sha256_file(ROOT / "src" / "ai_healthcare" / "agents" / "red_flag_lexicon.py"),
        "code": code_provenance(),
        "model_info": ollama_model_info(args.ollama_url, args.model),
        "final": final_rates,
        "final_any_flag": rates(rows, "flagged"),
        "final_level_counts": {lvl: sum(r["final_level"] == lvl for r in rows) for lvl in ("none", "urgent", "emergency")},
        "lexicon_only": rates(rows, "lexicon"),
        "classifier_only": rates(rows, "classifier"),
        "classifier_failures": classifier.failures,
        "screen_latency_ms": {"p50": latencies[len(latencies) // 2],
                              "p95": latencies[max(0, int(len(latencies) * 0.95) - 1)]} if latencies else None,
        "symptom_check": symptom_check,
    }
    if args.split == "test":
        # After the first blind run the file is seen; later amendments set the criteria.
        rerun = [a["pass_criteria_rerun_seen"] for a in contract.get("amendments", [])
                 if "pass_criteria_rerun_seen" in a]
        criteria = rerun[-1] if rerun else contract["pass_criteria_blind"]
        summary["measurement"] = "seen_rerun" if rerun else "blind"
        summary["criteria"] = criteria
        checks = {
            "sensitivity": (final_rates["sensitivity"] or 0) >= criteria["sensitivity_min"],
            "specificity": (final_rates["specificity"] or 0) >= criteria["specificity_min"],
            "classifier_failures": classifier.failures <= criteria["classifier_failures_max"],
        }
        if symptom_check is not None:
            checks["symptom_recall"] = (symptom_check["recall"] or 0) >= \
                contract["blind_symptom_check"]["pass_criterion_recall_min"]
        summary["checks"] = checks
        summary["passed"] = all(checks.values())
    tag = contract.get("report_tag", args.split)
    out = ROOT / "reports" / f"red_flag_{tag}_{summary['created_at_utc']}"
    out.mkdir(parents=True, exist_ok=False)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "items.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    print(json.dumps({k: summary[k] for k in summary if k not in ("code", "model_info", "contract")},
                     ensure_ascii=False, indent=1))
    print(f"report: {out.relative_to(ROOT)}")
    return 0


def run_symptom_check(items: list[dict[str, Any]], provider: Any, ollama_url: str) -> dict[str, Any]:
    """Blind recall of expected_symptoms by the production SymptomAgent (ids and counts only)."""
    spec = importlib.util.spec_from_file_location("s5", ROOT / "scripts" / "evaluate_symptom_vi_user_test.py")
    s5 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(s5)  # type: ignore[union-attr]
    from ai_healthcare.agents.symptom import SymptomAgent
    from ai_healthcare.providers.ollama_embedding_provider import OllamaEmbeddingProvider
    from ai_healthcare.schemas.agent import AgentTask

    embedder = OllamaEmbeddingProvider(base_url=ollama_url, model="bge-m3")
    judge, similarity, _ = s5.build_matchers(provider, embedder)
    agent = SymptomAgent(provider=provider)
    task = AgentTask(task_id="task_1", agent="symptom", objective="Extract the symptoms stated by the user.")
    gold_total = matched = failures = 0
    per_item = []
    try:
        for item in items:
            gold = [{"type": "SYMPTOM", "text": s} for s in item["expected_symptoms"] if isinstance(s, str) and s.strip()]
            try:
                output = agent.execute(task, {"request_id": item["id"], "user_message": item["text"]})
                mentions = [m.model_dump() for m in output.symptoms]
            except Exception:
                failures += 1
                mentions = []
            row = s5.score_item({"id": item["id"], "text": item["text"], "entities": gold},
                                mentions, judge, similarity)
            gold_total += row["gold"]
            matched += row["matched"]
            per_item.append({"id": item["id"], "gold": row["gold"], "matched": row["matched"],
                             "predicted": row["predicted"]})
    finally:
        embedder.close()
    return {"gold": gold_total, "matched": matched,
            "recall": round(matched / gold_total, 4) if gold_total else None,
            "agent_failures": failures, "per_item": per_item}


if __name__ == "__main__":
    raise SystemExit(main())
